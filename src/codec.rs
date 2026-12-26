use crate::types::{BASE_VOCAB_SIZE, TokenId, TokenIdPair};
use hashbrown::HashTable;
use rustc_hash::{FxHashMap, FxHasher};
use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
use std::hash::Hasher;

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
const SENTINEL: u32 = u32::MAX;
/// Max byte length for the zero-allocation stack merge loop on uncached pieces.
const SHORT_STACK_LIMIT: usize = 32;

#[derive(Debug)]
struct PairTable {
    pair2: Box<[u32; 65536]>,
    pairs: FxHashMap<u64, u32>,
}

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

struct CanonicalTables {
    pairs: PairTable,
    splits: Vec<(u32, u32)>,
    token_len: Vec<u16>,
}

/// Validates that `merges` (sorted ascending by `merged_id`) forms a dense, canonical
/// BPE merge tree strictly below `MAX_DENSE_IDS < u32::MAX`.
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

const DAT_FIRST_FREE: u32 = BASE_VOCAB_SIZE + 1;
const MAX_FREE_PROBES: usize = 256;

#[derive(Clone, Copy, Debug)]
struct DatCell {
    /// `0` means no outgoing children; otherwise `>= DAT_FIRST_FREE` (except root `0` which is `1`).
    base: u32,
    /// Parent state index, or `SENTINEL` when unused.
    check: u32,
    /// Terminal token ID at this state, or `SENTINEL` when non-terminal.
    token: u32,
}

const EMPTY_CELL: DatCell = DatCell {
    base: 0,
    check: SENTINEL,
    token: SENTINEL,
};

struct TrieNode {
    token: u32,
    children: Vec<(u8, u32)>,
}

struct DatBuilder {
    cells: Vec<DatCell>,
    prev_free: Vec<u32>,
    next_free: Vec<u32>,
    free_head: u32,
    free_tail: u32,
    high_water: u32,
}

impl DatBuilder {
    fn new(initial_cap: usize) -> Self {
        let fixed = DAT_FIRST_FREE as usize;
        let mut cells = vec![EMPTY_CELL; fixed];
        cells[0].base = 1;
        for b in 0..BASE_VOCAB_SIZE {
            cells[1 + b as usize] = DatCell {
                base: 0,
                check: 0,
                token: b,
            };
        }
        let mut builder = Self {
            cells,
            prev_free: vec![SENTINEL; fixed],
            next_free: vec![SENTINEL; fixed],
            free_head: SENTINEL,
            free_tail: SENTINEL,
            high_water: DAT_FIRST_FREE,
        };
        builder.extend_to(initial_cap.max(fixed + 512));
        builder
    }

    fn extend_to(&mut self, min_len: usize) {
        if min_len <= self.cells.len() {
            return;
        }
        let old_len = self.cells.len();
        let new_len = min_len.max(old_len + (old_len / 2).max(512));
        assert!(
            new_len < (SENTINEL as usize) - BASE_VOCAB_SIZE as usize,
            "prefix DAT exceeds u32 index space"
        );
        self.cells.resize(new_len, EMPTY_CELL);
        self.prev_free.reserve(new_len - old_len);
        self.next_free.reserve(new_len - old_len);
        for idx in old_len..new_len {
            let slot = idx as u32;
            let prev = if idx == old_len {
                self.free_tail
            } else {
                slot - 1
            };
            let next = if idx + 1 == new_len {
                SENTINEL
            } else {
                slot + 1
            };
            self.prev_free.push(prev);
            self.next_free.push(next);
        }
        if self.free_tail != SENTINEL {
            self.next_free[self.free_tail as usize] = old_len as u32;
        } else {
            self.free_head = old_len as u32;
        }
        self.free_tail = (new_len - 1) as u32;
    }

    fn alloc_slot(&mut self, slot: u32, parent: u32, token: u32) {
        let idx = slot as usize;
        debug_assert_eq!(self.cells[idx].check, SENTINEL);
        let prev = self.prev_free[idx];
        let next = self.next_free[idx];
        if prev != SENTINEL {
            self.next_free[prev as usize] = next;
        } else {
            self.free_head = next;
        }
        if next != SENTINEL {
            self.prev_free[next as usize] = prev;
        } else {
            self.free_tail = prev;
        }
        self.prev_free[idx] = SENTINEL;
        self.next_free[idx] = SENTINEL;
        self.cells[idx].check = parent;
        self.cells[idx].token = token;
        if slot >= self.high_water {
            self.high_water = slot + 1;
        }
    }

    fn find_base(&mut self, children: &[(u8, u32)]) -> u32 {
        let first_c = u32::from(children[0].0);
        let last_c = u32::from(children.last().expect("non-empty children").0);
        let min_slot = DAT_FIRST_FREE + first_c;
        let mut slot = self.free_head;
        let mut probes = 0usize;

        while slot != SENTINEL {
            if slot >= min_slot {
                let base = slot - first_c;
                let mut fits = true;
                for &(c, _) in &children[1..] {
                    let target = base as usize + usize::from(c);
                    if target < self.cells.len() && self.cells[target].check != SENTINEL {
                        fits = false;
                        break;
                    }
                }
                if fits {
                    self.extend_to(base as usize + last_c as usize + 1);
                    return base;
                }
                probes += 1;
                if probes >= MAX_FREE_PROBES {
                    break;
                }
            }
            slot = self.next_free[slot as usize];
        }

        let base = self.high_water.max(DAT_FIRST_FREE);
        self.extend_to(base as usize + last_c as usize + 1);
        base
    }

    fn finish(mut self) -> PrefixDat {
        let used = self.high_water as usize;
        // Pad with 256 empty cells so `base + byte` stays in bounds for every placed `base`.
        self.cells.truncate(used);
        self.cells
            .resize(used + BASE_VOCAB_SIZE as usize, EMPTY_CELL);
        PrefixDat {
            cells: self.cells.into_boxed_slice(),
        }
    }
}

/// Compact prefix-only Double-Array Trie over canonical vocabulary tokens (`0..=255` + merges).
#[derive(Debug)]
struct PrefixDat {
    cells: Box<[DatCell]>,
}

impl PrefixDat {
    fn build(
        merges: &[(TokenIdPair, TokenId)],
        vocab: &FxHashMap<TokenId, Vec<u8>>,
        table_len: usize,
    ) -> (Self, Vec<u32>) {
        let mut trie = Vec::with_capacity(DAT_FIRST_FREE as usize + merges.len());
        trie.push(TrieNode {
            token: SENTINEL,
            children: Vec::new(),
        });
        for b in 0..BASE_VOCAB_SIZE {
            trie.push(TrieNode {
                token: b,
                children: Vec::new(),
            });
        }

        for &(_, id) in merges {
            let bytes = &vocab[&id];
            debug_assert!(bytes.len() >= 2);
            let mut node = 1 + usize::from(bytes[0]);
            for &byte in &bytes[1..] {
                match trie[node].children.binary_search_by_key(&byte, |&(c, _)| c) {
                    Ok(pos) => node = trie[node].children[pos].1 as usize,
                    Err(pos) => {
                        let child =
                            u32::try_from(trie.len()).expect("prefix trie node count fits in u32");
                        trie.push(TrieNode {
                            token: SENTINEL,
                            children: Vec::new(),
                        });
                        trie[node].children.insert(pos, (byte, child));
                        node = child as usize;
                    }
                }
            }
            trie[node].token = id;
        }

        let mut builder = DatBuilder::new(trie.len() + trie.len() / 2);
        let mut next_prefix = vec![SENTINEL; table_len];
        let mut queue: VecDeque<(usize, u32, u32)> = VecDeque::with_capacity(trie.len());
        for b in 0..BASE_VOCAB_SIZE {
            let idx = 1 + b as usize;
            if !trie[idx].children.is_empty() {
                queue.push_back((idx, idx as u32, b));
            }
        }

        while let Some((trie_idx, dat_state, ancestor_tok)) = queue.pop_front() {
            let base = builder.find_base(&trie[trie_idx].children);
            builder.cells[dat_state as usize].base = base;
            for &(byte, child_trie) in &trie[trie_idx].children {
                let child_trie_idx = child_trie as usize;
                let child_dat = base + u32::from(byte);
                let child_tok = trie[child_trie_idx].token;
                builder.alloc_slot(child_dat, dat_state, child_tok);
                let next_ancestor = if child_tok != SENTINEL {
                    next_prefix[child_tok as usize] = ancestor_tok;
                    child_tok
                } else {
                    ancestor_tok
                };
                if !trie[child_trie_idx].children.is_empty() {
                    queue.push_back((child_trie_idx, child_dat, next_ancestor));
                }
            }
        }

        (builder.finish(), next_prefix)
    }

    #[inline]
    fn longest_match(&self, bytes: &[u8]) -> u32 {
        debug_assert!(!bytes.is_empty());
        let first = u32::from(bytes[0]);
        let mut state = 1 + first;
        let mut best = first;
        let cells = self.cells.as_ref();
        for &byte in &bytes[1..] {
            let base = cells[state as usize].base;
            let next = base + u32::from(byte);
            let cell = cells[next as usize];
            if cell.check != state {
                break;
            }
            state = next;
            if cell.token != SENTINEL {
                best = cell.token;
            }
        }
        best
    }
}

#[inline]
fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut hasher = FxHasher::default();
    hasher.write(bytes);
    hasher.finish()
}

#[derive(Debug)]
struct CanonicalEncoder {
    pairs: PairTable,
    piece_to_id: HashTable<TokenId>,
    max_token_len: usize,
    dat: PrefixDat,
    next_prefix: Vec<u32>,
    token_len: Vec<u16>,
    splits: Vec<(u32, u32)>,
}

impl CanonicalEncoder {
    #[inline]
    fn lookup_whole_piece(&self, piece: &[u8], decode: &DecodeIndex) -> Option<TokenId> {
        let hash = hash_bytes(piece);
        self.piece_to_id
            .find(hash, |&id| decode.get(id) == Some(piece))
            .copied()
    }

    fn encode_backtrack_into(&self, bytes: &[u8], out: &mut Vec<TokenId>) {
        thread_local! {
            static SCRATCH: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
        }
        let len = bytes.len();
        let needed = (len >> 6) + 1;
        let out_base = out.len();

        SCRATCH.with(|cell| {
            let mut blocked = cell.borrow_mut();
            if blocked.len() < needed {
                blocked.resize(needed, 0);
            }
            blocked[..needed].fill(0);

            let mut pos = 0usize;
            let mut tok = self.dat.longest_match(bytes);
            loop {
                let end = pos + usize::from(self.token_len[tok as usize]);
                let end_blocked = (blocked[end >> 6] & (1u64 << (end & 63))) != 0;
                if !end_blocked
                    && (out.len() == out_base
                        || is_valid_token_pair(
                            *out.last()
                                .expect("out has at least one token past out_base"),
                            tok,
                            &self.pairs,
                            &self.splits,
                        ))
                {
                    out.push(tok);
                    pos = end;
                    if pos == len {
                        return;
                    }
                    tok = if len - pos == 1 {
                        u32::from(bytes[pos])
                    } else {
                        self.dat.longest_match(&bytes[pos..])
                    };
                    continue;
                }

                let shorter = self.next_prefix[tok as usize];
                if shorter != SENTINEL {
                    tok = shorter;
                    continue;
                }

                // Mark exhausted positions dead and unwind past any single-byte tokens
                // until reaching an emitted token with a shorter prefix still untried.
                loop {
                    blocked[pos >> 6] |= 1u64 << (pos & 63);
                    assert!(
                        out.len() > out_base,
                        "canonical BPE must have a valid encoding"
                    );
                    let prev = out.pop().expect("checked non-empty above");
                    pos -= usize::from(self.token_len[prev as usize]);
                    let prev_shorter = self.next_prefix[prev as usize];
                    if prev_shorter != SENTINEL {
                        tok = prev_shorter;
                        break;
                    }
                }
            }
        });
    }
}

#[derive(Debug)]
enum EncodeMode {
    /// Canonical, dense merges strictly `< MAX_DENSE_IDS < u32::MAX`.
    Canonical(Box<CanonicalEncoder>),
    /// Non-canonical, sparse, `bytes.len() > u16::MAX`, or `merged_id == u32::MAX`.
    General(FxHashMap<TokenIdPair, TokenId>),
}

/// Lazily initialized encoder index accelerating `BPE::encode*`.
#[allow(dead_code)]
#[derive(Debug)]
pub(crate) struct EncodeIndex {
    mode: EncodeMode,
}

#[allow(dead_code)]
impl EncodeIndex {
    pub(crate) fn build(
        merge_map: &FxHashMap<TokenIdPair, TokenId>,
        vocab: &FxHashMap<TokenId, Vec<u8>>,
        decode: &DecodeIndex,
    ) -> Self {
        let mut merges: Vec<(TokenIdPair, TokenId)> = merge_map
            .iter()
            .map(|(&pair, &merged_id)| (pair, merged_id))
            .collect();
        merges.sort_unstable_by_key(|&(_, merged_id)| merged_id);

        let Some(tables) = build_canonical_tables(&merges, vocab) else {
            return Self {
                mode: EncodeMode::General(merge_map.clone()),
            };
        };

        let table_len = tables.token_len.len();
        let long_count = merges
            .iter()
            .filter(|&&(_, id)| usize::from(tables.token_len[id as usize]) >= 3)
            .count();
        let mut piece_to_id = HashTable::with_capacity(long_count);
        let mut max_token_len = 1usize;
        for &(_, id) in &merges {
            let len = usize::from(tables.token_len[id as usize]);
            if len > max_token_len {
                max_token_len = len;
            }
            if len >= 3 {
                let bytes = &vocab[&id];
                let hash = hash_bytes(bytes);
                piece_to_id.insert_unique(hash, id, |&existing| {
                    hash_bytes(
                        decode
                            .get(existing)
                            .expect("canonical token in DecodeIndex"),
                    )
                });
            }
        }

        let (dat, next_prefix) = PrefixDat::build(&merges, vocab, table_len);
        Self {
            mode: EncodeMode::Canonical(Box::new(CanonicalEncoder {
                pairs: tables.pairs,
                piece_to_id,
                max_token_len,
                dat,
                next_prefix,
                token_len: tables.token_len,
                splits: tables.splits,
            })),
        }
    }

    #[inline]
    pub(crate) fn encode_piece_into(
        &self,
        piece: &[u8],
        decode: &DecodeIndex,
        out: &mut Vec<TokenId>,
    ) {
        match piece.len() {
            0 => return,
            1 => {
                out.push(TokenId::from(piece[0]));
                return;
            }
            _ => {}
        }

        match &self.mode {
            EncodeMode::Canonical(enc) => {
                if piece.len() == 2 {
                    let merged =
                        enc.pairs.pair2[(usize::from(piece[0]) << 8) | usize::from(piece[1])];
                    if merged != SENTINEL {
                        out.push(merged);
                    } else {
                        out.push(TokenId::from(piece[0]));
                        out.push(TokenId::from(piece[1]));
                    }
                    return;
                }
                if piece.len() <= enc.max_token_len {
                    if let Some(id) = enc.lookup_whole_piece(piece, decode) {
                        out.push(id);
                        return;
                    }
                }
                if piece.len() <= SHORT_STACK_LIMIT {
                    encode_short_stack_with(piece, out, |l, r| {
                        let m = enc.pairs.get(l, r);
                        (m != SENTINEL).then_some(m)
                    });
                } else {
                    enc.encode_backtrack_into(piece, out);
                }
            }
            EncodeMode::General(map) => {
                if piece.len() <= SHORT_STACK_LIMIT {
                    encode_short_stack_with(piece, out, |l, r| map.get(&(l, r)).copied());
                } else {
                    encode_heap_into(piece, map, out);
                }
            }
        }
    }

    #[cfg(test)]
    fn is_canonical(&self) -> bool {
        matches!(self.mode, EncodeMode::Canonical(_))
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

    fn next_u64(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    #[test]
    fn prefix_dat_longest_match_and_next_prefix() {
        let b = |c: u8| u32::from(c);
        let e_utf8 = "é".as_bytes();
        let merges = [
            ((b(b'a'), b(b'b')), 256),
            ((256, b(b'c')), 257),
            ((257, b(b'd')), 258),
            ((b(b'a'), b(b'x')), 259),
            ((b(e_utf8[0]), b(e_utf8[1])), 260),
        ];
        let vocab = vocab_from_merges(&merges);
        let (dat, next_prefix) = PrefixDat::build(&merges, &vocab, 261);

        assert_eq!(dat.longest_match(b"a"), b(b'a'));
        assert_eq!(dat.longest_match(b"ab"), 256);
        assert_eq!(dat.longest_match(b"abz"), 256);
        assert_eq!(dat.longest_match(b"abc"), 257);
        assert_eq!(dat.longest_match(b"abcdef"), 258);
        assert_eq!(dat.longest_match(b"axy"), 259);
        assert_eq!(dat.longest_match("é!".as_bytes()), 260);
        assert_eq!(dat.longest_match(&[e_utf8[0], b'!']), b(e_utf8[0]));

        assert_eq!(next_prefix[258], 257);
        assert_eq!(next_prefix[257], 256);
        assert_eq!(next_prefix[256], b(b'a'));
        assert_eq!(next_prefix[b(b'a') as usize], SENTINEL);
        assert_eq!(next_prefix[259], b(b'a'));
        assert_eq!(next_prefix[260], b(e_utf8[0]));
        assert_eq!(next_prefix[b(e_utf8[0]) as usize], SENTINEL);
    }

    #[test]
    fn backtrack_multi_pop_cascade_and_prior_output_preserved() {
        let b = |c: u8| u32::from(c);
        let merges = [
            ((b(b'c'), b(b'd')), 256),
            ((b(b'b'), 256), 257),
            ((b(b'a'), b(b'b')), 258),
        ];
        let merge_map: FxHashMap<_, _> = merges.iter().copied().collect();
        let vocab = vocab_from_merges(&merges);
        let decode = DecodeIndex::build(&vocab);
        let encode = EncodeIndex::build(&merge_map, &vocab, &decode);
        assert!(encode.is_canonical());

        let mut input = b"abcd".to_vec();
        input.extend(std::iter::repeat_n(b'x', 30));
        assert!(input.len() > SHORT_STACK_LIMIT);

        let mut out = vec![999, 888];
        encode.encode_piece_into(&input, &decode, &mut out);
        assert_eq!(&out[..2], &[999, 888]);
        let mut expected = vec![b(b'a'), 257];
        expected.extend(std::iter::repeat_n(b(b'x'), 30));
        assert_eq!(&out[2..], expected.as_slice());
        assert_eq!(&out[2..], reference_encode(&input, &merge_map).as_slice());
    }

    #[test]
    fn encode_index_differential_parity_10k_random_strings() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let alphabets: [Vec<u8>; 4] = [
            b"ab".to_vec(),
            b"abc".to_vec(),
            (b'a'..=b'p').collect(),
            vec![
                b'a', b'b', b'c', b' ', b'\n', 0xc3, 0xa9, 0xe6, 0x9d, 0xb1, 0xff,
            ],
        ];

        for model_idx in 0..20usize {
            let alphabet = &alphabets[model_idx % alphabets.len()];
            let has_gaps = model_idx >= 18;
            let reserved: [u32; 3] = if has_gaps {
                [256, 260, 275]
            } else {
                [u32::MAX, u32::MAX, u32::MAX]
            };
            let target_vocab = 260 + (next_u64(&mut seed) as usize % 121);

            let mut vocab: FxHashMap<TokenId, Vec<u8>> =
                (0..=255u32).map(|b| (b, vec![b as u8])).collect();
            if has_gaps {
                for &rid in &reserved {
                    vocab.insert(rid, format!("<sp{rid}>").into_bytes());
                }
            }
            let mut active: Vec<u32> = alphabet.iter().map(|&c| u32::from(c)).collect();
            let mut merges: Vec<(TokenIdPair, TokenId)> = Vec::new();
            let mut pairs = PairTable::new(128);
            let mut splits = vec![(0u32, 0u32); target_vocab + 16];
            for (b, slot) in splits.iter_mut().enumerate().take(256) {
                *slot = (b as u32, b as u32);
            }

            let mut next_id = 256u32;
            while (next_id as usize) < target_vocab {
                if reserved.contains(&next_id) {
                    next_id += 1;
                    continue;
                }
                let mut picked = None;
                for _ in 0..64 {
                    let l = active[next_u64(&mut seed) as usize % active.len()];
                    let r = active[next_u64(&mut seed) as usize % active.len()];
                    if is_valid_token_pair(l, r, &pairs, &splits) {
                        let mut combined = vocab[&l].clone();
                        combined.extend_from_slice(&vocab[&r]);
                        if combined.len() <= u16::MAX as usize {
                            picked = Some(((l, r), combined));
                            break;
                        }
                    }
                }
                let Some(((l, r), combined)) = picked else {
                    break;
                };
                pairs.insert(l, r, next_id);
                splits[next_id as usize] = (l, r);
                vocab.insert(next_id, combined);
                merges.push(((l, r), next_id));
                active.push(next_id);
                next_id += 1;
            }

            let merge_map: FxHashMap<_, _> = merges.iter().copied().collect();
            let decode = DecodeIndex::build(&vocab);
            let encode = EncodeIndex::build(&merge_map, &vocab, &decode);
            assert!(
                encode.is_canonical(),
                "model {model_idx} should be canonical"
            );

            let mut actual = Vec::new();
            for case_idx in 0..500usize {
                let len = match case_idx {
                    0 => 0,
                    1 => 1,
                    2 => 2,
                    3 => SHORT_STACK_LIMIT,
                    4 => SHORT_STACK_LIMIT + 1,
                    5..480 => next_u64(&mut seed) as usize % 129,
                    _ => 129 + (next_u64(&mut seed) as usize % 384),
                };
                let mut sample = Vec::with_capacity(len);
                for _ in 0..len {
                    sample.push(alphabet[next_u64(&mut seed) as usize % alphabet.len()]);
                }
                actual.clear();
                encode.encode_piece_into(&sample, &decode, &mut actual);
                let expected = reference_encode(&sample, &merge_map);
                assert_eq!(
                    actual, expected,
                    "mismatch on model {model_idx} case {case_idx} (len={len})"
                );
            }
        }
    }

    #[test]
    fn encode_index_excludes_special_tokens_from_whole_piece_lookup() {
        let mut vocab: FxHashMap<TokenId, Vec<u8>> =
            (0..=255u32).map(|b| (b, vec![b as u8])).collect();
        vocab.insert(256, b"<eos>".to_vec());
        vocab.insert(u32::MAX - 1, b"<pad>".to_vec());
        let merge_map = FxHashMap::default();
        let decode = DecodeIndex::build(&vocab);
        let encode = EncodeIndex::build(&merge_map, &vocab, &decode);
        assert!(encode.is_canonical());

        let mut out = Vec::new();
        encode.encode_piece_into(b"<eos>", &decode, &mut out);
        assert_eq!(out, vec![60, 101, 111, 115, 62]);

        out.clear();
        encode.encode_piece_into(b"<pad>", &decode, &mut out);
        assert_eq!(out, vec![60, 112, 97, 100, 62]);
    }

    #[test]
    fn encode_index_non_canonical_and_u32_max_match_reference() {
        let b = |c: u8| u32::from(c);

        let non_canon = [
            ((b(b'a'), b(b'b')), 256),
            ((b(b'b'), b(b'c')), 257),
            ((b(b'a'), 257), 258),
        ];
        let nc_map: FxHashMap<_, _> = non_canon.iter().copied().collect();
        let nc_vocab = vocab_from_merges(&non_canon);
        let nc_decode = DecodeIndex::build(&nc_vocab);
        let nc_encode = EncodeIndex::build(&nc_map, &nc_vocab, &nc_decode);
        assert!(!nc_encode.is_canonical());

        let max_merges = [((b(b'a'), b(b'b')), u32::MAX)];
        let max_map: FxHashMap<_, _> = max_merges.iter().copied().collect();
        let max_vocab = vocab_from_merges(&max_merges);
        let max_decode = DecodeIndex::build(&max_vocab);
        let max_encode = EncodeIndex::build(&max_map, &max_vocab, &max_decode);
        assert!(!max_encode.is_canonical());

        let long_abc = "abc".repeat(30).into_bytes();
        for sample in [b"ab".as_slice(), b"abc", b"aabc", long_abc.as_slice()] {
            let mut out = Vec::new();
            nc_encode.encode_piece_into(sample, &nc_decode, &mut out);
            assert_eq!(out, reference_encode(sample, &nc_map));

            out.clear();
            max_encode.encode_piece_into(sample, &max_decode, &mut out);
            assert_eq!(out, reference_encode(sample, &max_map));
        }
    }
}
