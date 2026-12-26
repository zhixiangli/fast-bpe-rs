use crate::types::{BASE_VOCAB_SIZE, TokenId, TokenIdPair};
use rustc_hash::FxHashMap;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Upper bound (exclusive) for the dense token-ID span table (~8 MiB max).
pub(crate) const MAX_DENSE_IDS: usize = 1 << 20;
/// Sentinel arena offset marking an absent dense slot (distinct from empty `(offset, 0)`).
const ABSENT_OFFSET: u32 = u32::MAX;

/// Flat contiguous byte arena and O(1) span lookup table used by `BPE::decode`.
#[derive(Debug)]
pub(crate) struct DecodeIndex {
    arena: Vec<u8>,
    /// `(offset, len)` into `arena` for `id < dense.len()`. Absent slots store `(ABSENT_OFFSET, 0)`.
    dense: Vec<(u32, u32)>,
    /// Fallback spans for token IDs `>= MAX_DENSE_IDS` (e.g., huge sparse special-token IDs).
    sparse: FxHashMap<TokenId, (u32, u32)>,
}

impl DecodeIndex {
    /// Builds a deterministic flat-arena decode index from the model vocabulary.
    pub(crate) fn build(vocab: &FxHashMap<TokenId, Vec<u8>>) -> Self {
        let mut entries: Vec<(TokenId, &[u8])> = vocab
            .iter()
            .map(|(&id, bytes)| (id, bytes.as_slice()))
            .collect();
        entries.sort_unstable_by_key(|&(id, _)| id);

        let total_bytes: usize = entries.iter().map(|(_, bytes)| bytes.len()).sum();
        assert!(
            total_bytes < ABSENT_OFFSET as usize,
            "vocabulary byte arena exceeds u32::MAX - 1 bytes"
        );
        let dense_len = entries
            .iter()
            .rev()
            .find_map(|&(id, _)| ((id as usize) < MAX_DENSE_IDS).then_some(id as usize + 1))
            .unwrap_or(0);

        let mut arena = Vec::with_capacity(total_bytes);
        let mut dense = vec![(ABSENT_OFFSET, 0); dense_len];
        let mut sparse = FxHashMap::default();

        for (id, bytes) in entries {
            let offset = u32::try_from(arena.len()).expect("arena length already checked");
            debug_assert_ne!(offset, ABSENT_OFFSET);
            let len = u32::try_from(bytes.len()).expect("token length fits in u32");
            arena.extend_from_slice(bytes);
            if let Some(slot) = dense.get_mut(id as usize) {
                *slot = (offset, len);
            } else {
                sparse.insert(id, (offset, len));
            }
        }

        Self {
            arena,
            dense,
            sparse,
        }
    }

    /// Returns the raw byte slice for `id`, or `None` if `id` is unknown.
    #[inline]
    pub(crate) fn get(&self, id: TokenId) -> Option<&[u8]> {
        if let Some(&(offset, len)) = self.dense.get(id as usize) {
            if offset != ABSENT_OFFSET {
                let start = offset as usize;
                return Some(&self.arena[start..start + len as usize]);
            }
            return None;
        }
        self.get_sparse(id)
    }

    #[cold]
    #[inline(never)]
    fn get_sparse(&self, id: TokenId) -> Option<&[u8]> {
        if self.sparse.is_empty() {
            return None;
        }
        let &(offset, len) = self.sparse.get(&id)?;
        let start = offset as usize;
        Some(&self.arena[start..start + len as usize])
    }

    /// Decodes token IDs into raw bytes, silently skipping unknown IDs.
    pub(crate) fn decode(&self, token_ids: impl IntoIterator<Item = TokenId>) -> Vec<u8> {
        let iter = token_ids.into_iter();
        let (lower, _) = iter.size_hint();
        let mut out = Vec::with_capacity(lower.saturating_mul(4));
        for id in iter {
            if let Some(bytes) = self.get(id) {
                out.extend_from_slice(bytes);
            }
        }
        out
    }
}

/// Sentinel used inside `EncodeMode::Canonical` (strictly `< MAX_DENSE_IDS < u32::MAX`).
#[allow(dead_code)]
const SENTINEL: u32 = u32::MAX;
/// Max byte length for the zero-allocation stack merge loop on uncached pieces.
#[allow(dead_code)]
const SHORT_STACK_LIMIT: usize = 32;

#[allow(dead_code)]
#[derive(Debug)]
struct PairTable {
    pair2: Box<[u32; 65536]>,
    pairs: FxHashMap<u64, u32>,
}

#[allow(dead_code)]
impl PairTable {
    fn new(extra_capacity: usize) -> Self {
        let pair2: Box<[u32; 65536]> = vec![SENTINEL; 65536]
            .into_boxed_slice()
            .try_into()
            .expect("fixed 65536-entry byte-pair table");
        let mut pairs = FxHashMap::default();
        pairs.reserve(extra_capacity);
        Self { pair2, pairs }
    }

    #[inline]
    fn pack(left: u32, right: u32) -> u64 {
        (u64::from(left) << 32) | u64::from(right)
    }

    fn insert(&mut self, left: u32, right: u32, merged: u32) {
        if (left | right) < BASE_VOCAB_SIZE {
            self.pair2[((left << 8) | right) as usize] = merged;
        } else {
            self.pairs.insert(Self::pack(left, right), merged);
        }
    }

    #[inline]
    fn get(&self, left: u32, right: u32) -> u32 {
        if (left | right) < BASE_VOCAB_SIZE {
            self.pair2[((left << 8) | right) as usize]
        } else {
            self.pairs
                .get(&Self::pack(left, right))
                .copied()
                .unwrap_or(SENTINEL)
        }
    }
}

/// Returns `true` iff `(left, right)` can sit adjacent in the exact left-to-right
/// lowest-rank-first BPE tokenization of `bytes(left) ++ bytes(right)`.
#[allow(dead_code)]
#[inline]
fn is_valid_token_pair(left: u32, right: u32, pairs: &PairTable, splits: &[(u32, u32)]) -> bool {
    let (mut u, mut v) = (left, right);
    if pairs.get(u, v) != SENTINEL {
        return false;
    }
    loop {
        let u_rank = if u >= BASE_VOCAB_SIZE { u } else { 0 };
        let v_rank = if v >= BASE_VOCAB_SIZE { v } else { 0 };
        if u_rank == 0 && v_rank == 0 {
            return true;
        }
        if u_rank > v_rank {
            // `u` formed strictly after `v`; `(u_r, v)` sits to its right so it wins only if `<`.
            let limit = u_rank;
            u = splits[u as usize].1;
            if pairs.get(u, v) < limit {
                return false;
            }
        } else {
            // `v` formed after `u` (or equal rank, merged left-to-right after `u`);
            // `(u, v_l)` sits to the left of `v` so it steals `v_l` if `<=`.
            let limit = v_rank;
            v = splits[v as usize].0;
            if pairs.get(u, v) <= limit {
                return false;
            }
        }
    }
}

#[allow(dead_code)]
struct CanonicalTables {
    pairs: PairTable,
    splits: Vec<(u32, u32)>,
    token_len: Vec<u16>,
}

/// Validates that `merges` (sorted ascending by `merged_id`) forms a dense, canonical
/// BPE merge tree strictly below `MAX_DENSE_IDS < u32::MAX`.
#[allow(dead_code)]
fn build_canonical_tables(
    merges: &[(TokenIdPair, TokenId)],
    vocab: &FxHashMap<TokenId, Vec<u8>>,
) -> Option<CanonicalTables> {
    let max_merge_id = merges
        .last()
        .map_or((BASE_VOCAB_SIZE - 1) as usize, |&(_, id)| id as usize);
    if max_merge_id >= MAX_DENSE_IDS || max_merge_id > merges.len().saturating_mul(4) + 4096 {
        return None;
    }
    let table_len = max_merge_id + 1;
    let mut splits = vec![(0u32, 0u32); table_len];
    let mut token_len = vec![0u16; table_len];
    let mut valid = vec![false; table_len];
    for b in 0..BASE_VOCAB_SIZE as usize {
        splits[b] = (b as u32, b as u32);
        token_len[b] = 1;
        valid[b] = true;
    }

    let extra_cap = merges
        .iter()
        .filter(|&&((l, r), _)| (l | r) >= BASE_VOCAB_SIZE)
        .count();
    let mut pairs = PairTable::new(extra_cap);
    let mut prev_id = 0u32;

    for &((l, r), id) in merges {
        if id < BASE_VOCAB_SIZE || id <= prev_id || l >= id || r >= id {
            return None;
        }
        prev_id = id;
        let (li, ri, ii) = (l as usize, r as usize, id as usize);
        if ii >= table_len || !valid[li] || !valid[ri] || valid[ii] {
            return None;
        }
        let bytes = vocab.get(&id)?;
        let len_u16 = u16::try_from(bytes.len()).ok()?;
        if usize::from(len_u16) != usize::from(token_len[li]) + usize::from(token_len[ri]) {
            return None;
        }
        if !is_valid_token_pair(l, r, &pairs, &splits) {
            return None;
        }
        pairs.insert(l, r, id);
        splits[ii] = (l, r);
        token_len[ii] = len_u16;
        valid[ii] = true;
    }

    Some(CanonicalTables {
        pairs,
        splits,
        token_len,
    })
}

#[allow(dead_code)]
#[inline]
fn encode_short_stack_with(
    piece: &[u8],
    out: &mut Vec<TokenId>,
    lookup: impl Fn(u32, u32) -> Option<u32>,
) {
    debug_assert!(piece.len() <= SHORT_STACK_LIMIT);
    let mut buf = [0u32; SHORT_STACK_LIMIT];
    let mut n = piece.len();
    for (slot, &byte) in buf.iter_mut().zip(piece.iter()) {
        *slot = TokenId::from(byte);
    }
    while n >= 2 {
        let mut best_rank = 0u32;
        let mut best_pos = usize::MAX;
        for i in 0..n - 1 {
            if let Some(rank) = lookup(buf[i], buf[i + 1]) {
                if best_pos == usize::MAX || rank < best_rank {
                    best_rank = rank;
                    best_pos = i;
                }
            }
        }
        if best_pos == usize::MAX {
            break;
        }
        buf[best_pos] = best_rank;
        buf.copy_within(best_pos + 2..n, best_pos + 1);
        n -= 1;
    }
    out.extend_from_slice(&buf[..n]);
}

const NONE_SLOT: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct HeapNode {
    token: TokenId,
    prev: u32,
    next: u32,
    alive: bool,
}

#[allow(dead_code)]
fn encode_heap_into(piece: &[u8], map: &FxHashMap<TokenIdPair, TokenId>, out: &mut Vec<TokenId>) {
    let n = piece.len();
    if n == 0 {
        return;
    }
    assert!(
        n < NONE_SLOT as usize,
        "piece length exceeds u32::MAX - 1 slots"
    );
    let mut nodes = Vec::with_capacity(n);
    for (i, &byte) in piece.iter().enumerate() {
        let iu = i as u32;
        nodes.push(HeapNode {
            token: TokenId::from(byte),
            prev: if i == 0 { NONE_SLOT } else { iu - 1 },
            next: if i + 1 == n { NONE_SLOT } else { iu + 1 },
            alive: true,
        });
    }

    let mut heap: BinaryHeap<Reverse<(TokenId, u32, u32)>> = BinaryHeap::new();
    for i in 0..n - 1 {
        if let Some(&rank) = map.get(&(nodes[i].token, nodes[i + 1].token)) {
            heap.push(Reverse((rank, i as u32, (i + 1) as u32)));
        }
    }

    while let Some(Reverse((rank, left_idx, right_idx))) = heap.pop() {
        let li = left_idx as usize;
        let ri = right_idx as usize;
        if !nodes[li].alive || !nodes[ri].alive || nodes[li].next != right_idx {
            continue;
        }
        if map.get(&(nodes[li].token, nodes[ri].token)) != Some(&rank) {
            continue;
        }
        let prev_idx = nodes[li].prev;
        let next_idx = nodes[ri].next;
        nodes[li].token = rank;
        nodes[li].next = next_idx;
        nodes[ri].alive = false;
        if next_idx != NONE_SLOT {
            nodes[next_idx as usize].prev = left_idx;
        }
        if prev_idx != NONE_SLOT {
            if let Some(&new_rank) = map.get(&(nodes[prev_idx as usize].token, rank)) {
                heap.push(Reverse((new_rank, prev_idx, left_idx)));
            }
        }
        if next_idx != NONE_SLOT {
            if let Some(&new_rank) = map.get(&(rank, nodes[next_idx as usize].token)) {
                heap.push(Reverse((new_rank, left_idx, next_idx)));
            }
        }
    }

    let mut cursor = 0u32;
    while cursor != NONE_SLOT {
        let node = nodes[cursor as usize];
        out.push(node.token);
        cursor = node.next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_index_handles_empty_bytes_utf8_and_unknown_ids() {
        let mut vocab = FxHashMap::default();
        vocab.insert(0, vec![0]);
        vocab.insert(b'a' as u32, vec![b'a']);
        vocab.insert(256, "東京".as_bytes().to_vec());
        vocab.insert(257, vec![0xff, 0xfe]);

        let index = DecodeIndex::build(&vocab);
        assert_eq!(index.decode([]), b"");
        assert_eq!(index.decode([12345]), b"");
        let mut expected = vec![b'a'];
        expected.extend_from_slice("東京".as_bytes());
        expected.extend_from_slice(&[0xff, 0xfe]);
        assert_eq!(index.decode([b'a' as u32, 12345, 256, 257]), expected);
    }

    #[test]
    fn decode_index_handles_sparse_ids_including_u32_max() {
        let mut vocab = FxHashMap::default();
        for b in 0..=255u32 {
            vocab.insert(b, vec![b as u8]);
        }
        vocab.insert(900, b"<eos>".to_vec());
        vocab.insert(u32::MAX - 1, b"<pad>".to_vec());
        vocab.insert(u32::MAX, b"<max>".to_vec());

        let index = DecodeIndex::build(&vocab);
        assert_eq!(index.dense.len(), 901);
        assert_eq!(index.get(900), Some(b"<eos>".as_slice()));
        assert_eq!(index.get(u32::MAX - 1), Some(b"<pad>".as_slice()));
        assert_eq!(index.get(u32::MAX), Some(b"<max>".as_slice()));
        assert_eq!(index.get(1_500_000), None);
        assert_eq!(
            index.decode([900, u32::MAX - 1, 1_500_000, u32::MAX]),
            b"<eos><pad><max>"
        );
    }

    #[test]
    fn decode_index_distinguishes_empty_slice_from_absent() {
        let mut vocab = FxHashMap::default();
        vocab.insert(300, vec![]);
        let index = DecodeIndex::build(&vocab);
        assert_eq!(index.get(300), Some(&[][..]));
        assert_eq!(index.get(301), None);
    }

    fn reference_encode(piece: &[u8], map: &FxHashMap<TokenIdPair, TokenId>) -> Vec<TokenId> {
        let mut seq: Vec<TokenId> = piece.iter().map(|&b| TokenId::from(b)).collect();
        loop {
            let mut best: Option<(TokenId, usize)> = None;
            for i in 0..seq.len().saturating_sub(1) {
                if let Some(&rank) = map.get(&(seq[i], seq[i + 1])) {
                    if best.is_none_or(|(best_rank, _)| rank < best_rank) {
                        best = Some((rank, i));
                    }
                }
            }
            let Some((rank, pos)) = best else {
                break;
            };
            seq[pos] = rank;
            seq.remove(pos + 1);
        }
        seq
    }

    fn vocab_from_merges(merges: &[(TokenIdPair, TokenId)]) -> FxHashMap<TokenId, Vec<u8>> {
        let mut vocab: FxHashMap<TokenId, Vec<u8>> =
            (0..=255u32).map(|b| (b, vec![b as u8])).collect();
        let mut sorted = merges.to_vec();
        sorted.sort_unstable_by_key(|&(_, id)| id);
        for ((l, r), id) in sorted {
            let mut bytes = vocab[&l].clone();
            bytes.extend_from_slice(&vocab[&r]);
            vocab.insert(id, bytes);
        }
        vocab
    }

    #[test]
    fn is_valid_token_pair_truth_table() {
        let b = |c: u8| u32::from(c);

        // ('a','a') -> 256
        let m1 = [((b(b'a'), b(b'a')), 256)];
        let t1 = build_canonical_tables(&m1, &vocab_from_merges(&m1)).unwrap();
        assert!(!is_valid_token_pair(b(b'a'), 256, &t1.pairs, &t1.splits));
        assert!(is_valid_token_pair(256, b(b'a'), &t1.pairs, &t1.splits));
        assert!(is_valid_token_pair(256, 256, &t1.pairs, &t1.splits));

        // ('b','a') -> 256, ('a','b') -> 257
        let m2 = [((b(b'b'), b(b'a')), 256), ((b(b'a'), b(b'b')), 257)];
        let t2 = build_canonical_tables(&m2, &vocab_from_merges(&m2)).unwrap();
        assert!(!is_valid_token_pair(257, 257, &t2.pairs, &t2.splits));

        // ('a','b') -> 256, ('b','a') -> 257
        let m3 = [((b(b'a'), b(b'b')), 256), ((b(b'b'), b(b'a')), 257)];
        let t3 = build_canonical_tables(&m3, &vocab_from_merges(&m3)).unwrap();
        assert!(is_valid_token_pair(256, 256, &t3.pairs, &t3.splits));

        // ('a','b') -> 256, ('b','c') -> 257
        let m4 = [((b(b'a'), b(b'b')), 256), ((b(b'b'), b(b'c')), 257)];
        let t4 = build_canonical_tables(&m4, &vocab_from_merges(&m4)).unwrap();
        assert!(!is_valid_token_pair(b(b'a'), 257, &t4.pairs, &t4.splits));
        assert!(is_valid_token_pair(256, b(b'c'), &t4.pairs, &t4.splits));

        // ('a','b') -> 256, (256,'a') -> 257, ('a','c') -> 258
        let m5 = [
            ((b(b'a'), b(b'b')), 256),
            ((256, b(b'a')), 257),
            ((b(b'a'), b(b'c')), 258),
        ];
        let t5 = build_canonical_tables(&m5, &vocab_from_merges(&m5)).unwrap();
        assert!(!is_valid_token_pair(256, 258, &t5.pairs, &t5.splits));

        // Multi-level: ('x','a')->257, ('b','c')->258, ('c','y')->259, (257,'b')->260
        let m6 = [
            ((b(b'x'), b(b'a')), 257),
            ((b(b'b'), b(b'c')), 258),
            ((b(b'c'), b(b'y')), 259),
            ((257, b(b'b')), 260),
        ];
        let t6 = build_canonical_tables(&m6, &vocab_from_merges(&m6)).unwrap();
        assert!(!is_valid_token_pair(260, 259, &t6.pairs, &t6.splits));
    }

    #[test]
    fn build_canonical_tables_rejects_non_canonical_sparse_and_u32_max() {
        let b = |c: u8| u32::from(c);

        let non_canon = [
            ((b(b'a'), b(b'b')), 256),
            ((b(b'b'), b(b'c')), 257),
            ((b(b'a'), 257), 258),
        ];
        assert!(build_canonical_tables(&non_canon, &vocab_from_merges(&non_canon)).is_none());

        let huge = [((b(b'a'), b(b'b')), 2_000_000)];
        assert!(build_canonical_tables(&huge, &vocab_from_merges(&huge)).is_none());

        let sparse = [((b(b'a'), b(b'b')), 50_000)];
        assert!(build_canonical_tables(&sparse, &vocab_from_merges(&sparse)).is_none());

        let max_id = [((b(b'a'), b(b'b')), u32::MAX)];
        assert!(build_canonical_tables(&max_id, &vocab_from_merges(&max_id)).is_none());

        let valid = [((b(b'a'), b(b'b')), 256)];
        assert!(build_canonical_tables(&valid, &vocab_from_merges(&valid)).is_some());
    }

    #[test]
    fn general_encoders_preserve_u32_max_and_match_reference() {
        let mut map = FxHashMap::default();
        map.insert((u32::from(b'a'), u32::from(b'b')), u32::MAX);

        for sample in [
            b"ab".to_vec(),
            b"xaby".to_vec(),
            format!("{}abab{}", "x".repeat(40), "y".repeat(40)).into_bytes(),
        ] {
            let expected = reference_encode(&sample, &map);
            assert!(expected.contains(&u32::MAX));
            if sample.len() <= SHORT_STACK_LIMIT {
                let mut out = Vec::new();
                encode_short_stack_with(&sample, &mut out, |l, r| map.get(&(l, r)).copied());
                assert_eq!(out, expected);
            }
            let mut heap_out = Vec::new();
            encode_heap_into(&sample, &map, &mut heap_out);
            assert_eq!(heap_out, expected);
        }

        let mut overlap = FxHashMap::default();
        overlap.insert((u32::from(b'a'), u32::from(b'a')), u32::MAX);
        let run = vec![b'a'; 65];
        let mut out = Vec::new();
        encode_heap_into(&run, &overlap, &mut out);
        assert_eq!(out.len(), 33);
        assert!(out[..32].iter().all(|&id| id == u32::MAX));
        assert_eq!(out[32], u32::from(b'a'));
    }
}
