use crate::types::TokenId;
use rustc_hash::FxHashMap;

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
}
