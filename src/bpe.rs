use crate::codec::{DecodeIndex, EncodeIndex};
use crate::error::BPEError;
use crate::merge_candidate_buckets::MergeCandidateBuckets;
use crate::merge_sequence::MergeSequence;
use crate::types::{
    BASE_VOCAB_SIZE, MergeNodeSlot, MergeSequenceIndex, SeedMap, TokenId, TokenIdPair,
    TokenIdPairOccurrences,
};
use fancy_regex::{Regex, escape};
use hashbrown::HashMap as HbHashMap;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHasher};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet};
use std::hash::BuildHasherDefault;
use std::sync::OnceLock;
use std::time::Instant;

/// One unique training chunk plus the number of corpus occurrences it represents.
#[derive(Debug)]
struct WeightedMergeSequence {
    merge_sequence: MergeSequence,
    frequency: u64,
}

#[derive(Debug, Default)]
struct TokenIdPairInfo {
    count: u64,
    occurrences: TokenIdPairOccurrences,
}

#[derive(Debug, Default)]
struct BucketUpdateBatch {
    original_counts: FxHashMap<TokenIdPair, u64>,
}

enum Segment<'a> {
    Regular(&'a str),
    Special(&'a str),
}

/// Controls which configured special tokens are recognized as atomic tokens during encoding.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum AllowedSpecial {
    /// Ignore all special tokens and encode their literal text as ordinary bytes.
    None,
    /// Recognize every configured special token.
    #[default]
    All,
    /// Recognize only the listed special tokens (names not configured on the model are ignored).
    Only(HashSet<String>),
}

/// Byte Pair Encoding model with optional special-token support.
///
/// The core design treats each tokenized chunk as a mutable linked structure (`MergeSequence`) and tracks
/// adjacent token-id-pair statistics in a frequency-indexed table. This avoids repeated full rescans of the
/// corpus during training: after each merge, only neighborhoods around changed nodes are updated.
///
/// Training data flow (coarse):
///
/// ```text
/// docs
///   |
///   v
/// split into regular segments + special-token boundaries
///   regular segments -> regex chunk matches (bytes)
///   |
///   v
/// build_training_merge_sequences (deduplicate chunks -> weighted merge_sequences)
///   |
///   v
/// build_initial_token_id_pair_stats (token-id pair -> {count, locations})
///   |
///   v
/// repeat until vocab full:
///   pick highest-frequency token-id pair (stable tie-break: lexical pair order)
///   materialize merged token bytes
///   splice every recorded occurrence in-place
///   adjust only affected neighboring token-id pairs
/// ```
#[derive(Debug)]
pub struct BPE {
    /// Compiled regex used to split regular text segments into mergeable chunks.
    split_pattern: Regex,
    /// Compiled regex matching all configured special tokens longest-first, if any.
    special_split_pattern: Option<Regex>,
    /// Mapping from literal special-token text to the externally-visible token id.
    special_tokens: FxHashMap<String, TokenId>,
    /// Vocabulary entries materialized as raw bytes for decode/inspection.
    pub(crate) vocab: FxHashMap<TokenId, Vec<u8>>, // id -> bytes
    /// Learned merge rules keyed by `(left, right)` token pairs.
    pub(crate) merge_map: FxHashMap<TokenIdPair, TokenId>, // token-id pair -> merged id
    /// Lazily initialized flat-arena index for fast `decode` (and shared with `EncodeIndex`).
    decode_index: OnceLock<DecodeIndex>,
    /// Lazily initialized encoder index (whole-piece lookup + DAT backtracking / heap fallback).
    encode_index: OnceLock<EncodeIndex>,

    // Training-time index structures.
    //
    // `merge_sequences` stores each unique training chunk once with its corpus multiplicity.
    // `token_id_pair_info` + `merge_candidate_buckets` form a bidirectional index:
    //
    //   token-id pair ----------------------> metadata
    //   (A,B)       token_id_pair_info[(A,B)] = {count, locations}
    //
    //   count -----------------------------> set of token-id pairs at that count
    //   17          merge_candidate_buckets bucket(17) = {(A,B), (C,D), ...}
    //
    // `merge_candidate_buckets` keeps frequency buckets linked in descending count order, so selecting
    // the current best candidate is O(1) for highest-bucket lookup plus tie-break inside that bucket.
    merge_sequences: Vec<WeightedMergeSequence>,
    merge_candidate_buckets: MergeCandidateBuckets,
    token_id_pair_info: FxHashMap<TokenIdPair, TokenIdPairInfo>, // token-id pair -> {frequency, (merge_sequence_idx, node_pos)}
}

impl BPE {
    pub const DEFAULT_SPLIT_PATTERN: &str = r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s";

    fn split_matches<'a>(
        split_pattern: &'a Regex,
        segment: &'a str,
    ) -> impl Iterator<Item = &'a str> + 'a {
        split_pattern
            .find_iter(segment)
            .map(|matched| matched.expect("split regex evaluation should succeed"))
            .map(|matched| matched.as_str())
    }

    fn for_each_segment_between_specials<'doc>(
        doc: &'doc str,
        special_split_pattern: Option<&Regex>,
        mut on_segment: impl FnMut(Segment<'doc>),
    ) {
        let mut cursor = 0;
        if let Some(special_split_pattern) = special_split_pattern {
            for matched in special_split_pattern
                .find_iter(doc)
                .map(|matched| matched.expect("special token regex evaluation should succeed"))
            {
                on_segment(Segment::Regular(&doc[cursor..matched.start()]));
                on_segment(Segment::Special(matched.as_str()));
                cursor = matched.end();
            }
        }
        on_segment(Segment::Regular(&doc[cursor..]));
    }

    /// Parallel fold+reduce over all docs, producing byte-chunk frequencies.
    ///
    /// Think of this stage as a distributed "word histogram", but at regex-chunk byte granularity:
    ///
    /// ```text
    /// worker 1: {"the": 2, "cat": 1}
    /// worker 2: {"the": 1, "sat": 3}
    /// --------------------------------
    /// reduce  : {"the": 3, "cat": 1, "sat": 3}
    /// ```
    ///
    /// Later, each unique chunk becomes exactly one merge_sequence with a `frequency` weight, so repeated
    /// text does not allocate duplicate merge_sequence structures.
    fn build_training_merge_sequences<'a>(
        &self,
        docs: impl IntoIterator<Item = impl Into<Cow<'a, str>>>,
    ) -> Vec<WeightedMergeSequence> {
        type FxBuildHasher = BuildHasherDefault<FxHasher>;
        type BorrowedSplitChunk<'doc> = &'doc [u8];

        #[inline]
        fn count_chunk<'doc>(
            counts: &mut HbHashMap<BorrowedSplitChunk<'doc>, u64, FxBuildHasher>,
            chunk_bytes: BorrowedSplitChunk<'doc>,
        ) {
            *counts.entry(chunk_bytes).or_default() += 1;
        }

        let docs: Vec<Cow<'a, str>> = docs.into_iter().map(Into::into).collect();
        docs.par_iter()
            .fold(
                HbHashMap::<BorrowedSplitChunk<'_>, u64, FxBuildHasher>::default,
                |mut local_counts, doc| {
                    Self::for_each_segment_between_specials(
                        doc.as_ref(),
                        self.special_split_pattern.as_ref(),
                        |segment| {
                            if let Segment::Regular(segment) = segment {
                                for chunk in Self::split_matches(&self.split_pattern, segment) {
                                    count_chunk(&mut local_counts, chunk.as_bytes());
                                }
                            }
                        },
                    );
                    local_counts
                },
            )
            .reduce(
                HbHashMap::<BorrowedSplitChunk<'_>, u64, FxBuildHasher>::default,
                |mut global_counts, local_counts| {
                    for (chunk, frequency) in local_counts {
                        *global_counts.entry(chunk).or_default() += frequency;
                    }
                    global_counts
                },
            )
            .into_iter()
            .map(|(chunk, frequency)| WeightedMergeSequence {
                merge_sequence: MergeSequence::new(chunk),
                frequency,
            })
            .collect()
    }

    /// Counts every adjacent token-id pair in parallel and records all left-node locations.
    ///
    /// The resulting map is used to seed `token_id_pair_info` and `merge_candidate_buckets` in one
    /// pass with one bucket insertion per unique token-id pair.
    fn build_initial_token_id_pair_stats(
        merge_sequences: &[WeightedMergeSequence],
    ) -> SeedMap<(u64, Vec<(MergeSequenceIndex, MergeNodeSlot)>)> {
        merge_sequences
            .par_iter()
            .enumerate()
            .fold(
                SeedMap::<(u64, Vec<(MergeSequenceIndex, MergeNodeSlot)>)>::default,
                |mut local_token_id_pairs, (merge_sequence_index, weighted_merge_sequence)| {
                    let token_id_pair_capacity = weighted_merge_sequence
                        .merge_sequence
                        .slots
                        .len()
                        .saturating_sub(1);
                    if token_id_pair_capacity > 0 {
                        local_token_id_pairs.reserve(token_id_pair_capacity);
                    }

                    let frequency = weighted_merge_sequence.frequency;
                    let mut previous = None;
                    for (pos, node) in weighted_merge_sequence.merge_sequence.iter() {
                        if let Some((left_slot, left_id)) = previous {
                            let token_id_pair = (left_id, node.token_id);
                            let (count, occurrences) = local_token_id_pairs
                                .entry(token_id_pair)
                                .or_insert_with(|| (0, Vec::with_capacity(1)));
                            *count += frequency;
                            occurrences.push((merge_sequence_index, left_slot));
                        }
                        previous = Some((pos, node.token_id));
                    }
                    local_token_id_pairs
                },
            )
            .reduce(
                SeedMap::<(u64, Vec<(MergeSequenceIndex, MergeNodeSlot)>)>::default,
                |mut global_token_id_pairs, local_token_id_pairs| {
                    global_token_id_pairs.reserve(local_token_id_pairs.len());
                    for (token_id_pair, (count, mut occurrences)) in local_token_id_pairs {
                        let (global_count, global_occurrences) = global_token_id_pairs
                            .entry(token_id_pair)
                            .or_insert_with(|| (0, Vec::with_capacity(occurrences.len())));
                        *global_count += count;
                        global_occurrences.append(&mut occurrences);
                    }
                    global_token_id_pairs
                },
            )
    }

    /// Constructs a model with optional split regex and optional special tokens.
    ///
    /// When `split_pattern` is `None`, the default split regex is used.
    /// When `special_tokens` is `None`, no special tokens are configured.
    ///
    /// Special-token ids must live above the byte vocabulary so the base 0..=255 range remains a
    /// lossless representation of raw bytes.
    pub fn new(
        split_pattern: Option<&str>,
        special_tokens: Option<impl IntoIterator<Item = (impl Into<String>, TokenId)>>,
    ) -> Result<Self, BPEError> {
        let split_pattern = Regex::new(split_pattern.unwrap_or(Self::DEFAULT_SPLIT_PATTERN))
            .map_err(BPEError::from)?;
        let mut vocab: FxHashMap<TokenId, Vec<u8>> = (0..BASE_VOCAB_SIZE)
            .map(|byte| (byte, vec![byte as u8]))
            .collect();
        let mut special_token_map = FxHashMap::default();
        let mut used_special_ids = HashSet::new();

        for (token, token_id) in special_tokens
            .map(IntoIterator::into_iter)
            .into_iter()
            .flatten()
        {
            let token = token.into();
            if token_id < BASE_VOCAB_SIZE {
                return Err(BPEError::SpecialTokenIdOverlapsBaseVocab { token, token_id });
            }
            if !used_special_ids.insert(token_id) {
                return Err(BPEError::DuplicateSpecialTokenId { token_id });
            }
            vocab.insert(token_id, token.as_bytes().to_vec());
            special_token_map.insert(token, token_id);
        }

        let special_split_pattern = Self::build_special_token_pattern(&special_token_map)
            .as_deref()
            .map(Regex::new)
            .transpose()
            .map_err(BPEError::from)?;

        Ok(Self {
            split_pattern,
            special_split_pattern,
            special_tokens: special_token_map,
            vocab,
            merge_map: FxHashMap::default(),
            decode_index: OnceLock::new(),
            encode_index: OnceLock::new(),
            merge_sequences: Vec::new(),
            merge_candidate_buckets: MergeCandidateBuckets::default(),
            token_id_pair_info: FxHashMap::default(),
        })
    }

    /// Builds an alternation regex matching literal tokens from longest to shortest.
    ///
    /// Ordering by length prevents a short token like `<e>` from stealing the prefix of a longer
    /// token like `<eos>`.
    fn build_alternation_pattern<'a>(tokens: impl IntoIterator<Item = &'a str>) -> Option<String> {
        let mut tokens: Vec<&str> = tokens.into_iter().collect();
        if tokens.is_empty() {
            return None;
        }
        tokens.sort_by(|left, right| right.len().cmp(&left.len()).then_with(|| left.cmp(right)));
        Some(tokens.into_iter().map(escape).collect::<Vec<_>>().join("|"))
    }

    fn build_special_token_pattern(special_tokens: &FxHashMap<String, TokenId>) -> Option<String> {
        Self::build_alternation_pattern(special_tokens.keys().map(String::as_str))
    }

    fn resolve_special_pattern(&self, allowed_special: &AllowedSpecial) -> Option<Cow<'_, Regex>> {
        match allowed_special {
            AllowedSpecial::None => None,
            AllowedSpecial::All => self.special_split_pattern.as_ref().map(Cow::Borrowed),
            AllowedSpecial::Only(allowed) => {
                let pattern = Self::build_alternation_pattern(
                    self.special_tokens
                        .keys()
                        .filter(|token| allowed.contains(token.as_str()))
                        .map(String::as_str),
                )?;
                Some(Cow::Owned(
                    Regex::new(&pattern).expect("escaped special token regex should be valid"),
                ))
            }
        }
    }

    /// Updates token-id-pair frequency and location indexes after one local topology change.
    ///
    /// `delta` is weighted by the source chunk frequency, so one splice in a merge_sequence that
    /// represents N duplicate corpus chunks contributes N increments/decrements.
    ///
    /// Index-mutation flow:
    ///
    /// ```text
    /// input: (token_id_pair, location, delta)
    ///   |
    ///   v
    /// mutate token_id_pair_info[token_id_pair]:
    ///   count += delta
    ///   locations +/- (merge_sequence_index, pos)
    ///   |
    ///   +--> old_count bucket: remove token_id_pair
    ///   |
    ///   +--> notify merge_candidate_buckets of (old_count -> new_count)
    ///   |
    ///   +--> if new_count == 0:
    ///          delete token_id_pair_info entry
    /// ```
    ///
    /// Keeping both directions synchronized prevents stale bucket membership and ensures the
    /// "next best token-id pair" query remains unambiguous after overlapping merges.
    fn adjust(
        &mut self,
        token_id_pair: TokenIdPair,
        merge_sequence_index: MergeSequenceIndex,
        pos: MergeNodeSlot,
        delta: i128,
        bucket_update_batch: &mut BucketUpdateBatch,
    ) {
        let (old_count, new_count) = {
            let token_id_pair_info = self.token_id_pair_info.entry(token_id_pair).or_default();
            let old_count = token_id_pair_info.count;
            let new_count_i128 = i128::from(old_count) + delta;
            debug_assert!(
                new_count_i128 >= 0,
                "token-id pair counts must stay non-negative"
            );
            let new_count = u64::try_from(new_count_i128)
                .expect("token-id pair counts must fit in u64 after adjustment");

            token_id_pair_info.count = new_count;
            if delta > 0 {
                token_id_pair_info
                    .occurrences
                    .insert((merge_sequence_index, pos));
            } else {
                token_id_pair_info
                    .occurrences
                    .remove(&(merge_sequence_index, pos));
            }
            (old_count, new_count)
        };

        bucket_update_batch
            .original_counts
            .entry(token_id_pair)
            .or_insert(old_count);

        if new_count == 0 {
            self.token_id_pair_info.remove(&token_id_pair);
        }
    }

    fn flush_bucket_updates(&mut self, bucket_update_batch: BucketUpdateBatch) {
        for (token_id_pair, old_count) in bucket_update_batch.original_counts {
            let new_count = self
                .token_id_pair_info
                .get(&token_id_pair)
                .map(|token_id_pair_info| token_id_pair_info.count)
                .unwrap_or(0);
            self.merge_candidate_buckets
                .update_token_id_pair(token_id_pair, old_count, new_count);
        }
    }

    /// Returns the current best merge candidate:
    /// - highest observed frequency bucket
    /// - deterministic tie-break by `(left_id, right_id)` order.
    fn best_token_id_pair(&self) -> Option<TokenIdPair> {
        self.merge_candidate_buckets.best_token_id_pair()
    }

    pub(crate) fn register_merged_token(&mut self, merged_id: TokenId, token_id_pair: TokenIdPair) {
        let left_bytes = &self.vocab[&token_id_pair.0];
        let right_bytes = &self.vocab[&token_id_pair.1];
        let mut new_bytes = Vec::with_capacity(left_bytes.len() + right_bytes.len());
        new_bytes.extend_from_slice(left_bytes);
        new_bytes.extend_from_slice(right_bytes);
        self.vocab.insert(merged_id, new_bytes);
        self.merge_map.insert(token_id_pair, merged_id);
    }

    fn take_token_id_pair_occurrences(
        &mut self,
        token_id_pair: TokenIdPair,
    ) -> Vec<(MergeSequenceIndex, MergeNodeSlot)> {
        let removed_token_id_pair_info = self.token_id_pair_info.remove(&token_id_pair);
        let mut token_id_pair_occurrences: Vec<(MergeSequenceIndex, MergeNodeSlot)> =
            removed_token_id_pair_info
                .as_ref()
                .map(|info| info.occurrences.iter().copied().collect())
                .unwrap_or_default();
        token_id_pair_occurrences.sort_unstable();

        if let Some(token_id_pair_info) = removed_token_id_pair_info {
            self.merge_candidate_buckets.update_token_id_pair(
                token_id_pair,
                token_id_pair_info.count,
                0,
            );
        }

        token_id_pair_occurrences
    }

    fn apply_token_id_pair_merge_at(
        &mut self,
        merge_sequences: &mut [WeightedMergeSequence],
        token_id_pair: TokenIdPair,
        merged_id: TokenId,
        merge_sequence_index: MergeSequenceIndex,
        left_slot: MergeNodeSlot,
        bucket_update_batch: &mut BucketUpdateBatch,
    ) {
        let frequency = i128::from(merge_sequences[merge_sequence_index].frequency);
        let Some(left_node) =
            merge_sequences[merge_sequence_index].merge_sequence.slots[left_slot as usize]
        else {
            return;
        };
        let Some(right_slot) = left_node.next else {
            return;
        };
        let Some(right_node) =
            merge_sequences[merge_sequence_index].merge_sequence.slots[right_slot as usize]
        else {
            return;
        };
        if (left_node.token_id, right_node.token_id) != token_id_pair {
            return;
        }

        let prev = left_node.prev;
        let next = right_node.next;
        let prev_id = prev.map(|pos| {
            merge_sequences[merge_sequence_index].merge_sequence.slots[pos as usize]
                .expect("previous node must exist")
                .token_id
        });
        let next_id = next.map(|pos| {
            merge_sequences[merge_sequence_index].merge_sequence.slots[pos as usize]
                .expect("next node must exist")
                .token_id
        });

        let new_slot = merge_sequences[merge_sequence_index]
            .merge_sequence
            .splice(left_slot, right_slot, merged_id);

        if let (Some(prev_id), Some(prev_slot)) = (prev_id, prev) {
            let left_neighbor = (prev_id, token_id_pair.0);
            if left_neighbor != token_id_pair {
                self.adjust(
                    left_neighbor,
                    merge_sequence_index,
                    prev_slot,
                    -frequency,
                    bucket_update_batch,
                );
            }
            self.adjust(
                (prev_id, merged_id),
                merge_sequence_index,
                prev_slot,
                frequency,
                bucket_update_batch,
            );
        }
        if let Some(next_id) = next_id {
            let right_neighbor = (token_id_pair.1, next_id);
            if right_neighbor != token_id_pair {
                self.adjust(
                    right_neighbor,
                    merge_sequence_index,
                    right_slot,
                    -frequency,
                    bucket_update_batch,
                );
            }
            self.adjust(
                (merged_id, next_id),
                merge_sequence_index,
                new_slot,
                frequency,
                bucket_update_batch,
            );
        }
    }

    /// Learns merge rules until `vocab_size` is reached or no mergeable token-id pair remains.
    ///
    /// Detailed training loop:
    ///
    /// ```text
    /// [1] reset_training_state
    ///      |
    ///      v
    /// [2] build weighted merge_sequences from docs
    ///      (deduplicate identical chunks -> frequency weight)
    ///      |
    ///      v
    /// [3] build initial token-id-pair stats
    ///      token_id_pair_info[(L,R)] = {weighted_count, all left-node locations}
    ///      merge_candidate_buckets.insert(count, (L,R))
    ///      |
    ///      v
    /// [4] for merged_id in vocabulary-growth order (skipping reserved special-token ids):
    ///      |
    ///      +--> select best_token_id_pair from merge_candidate_buckets
    ///      |      (deterministic tie break by lexical token-id-pair order)
    ///      |
    ///      +--> vocab[merged_id] = vocab[left] ++ vocab[right]
    ///      |    merge_map[(left,right)] = merged_id
    ///      |
    ///      +--> for each recorded occurrence of best_token_id_pair:
    ///             verify nodes still match (skip stale locations)
    ///             splice(left,right -> merged_id)
    ///             adjust frequencies for old neighbors removed
    ///             adjust frequencies for new neighbors created
    /// ```
    ///
    /// Local splice/update picture for one occurrence:
    ///
    /// ```text
    /// before:   P <-> L <-> R <-> N
    /// pair:            (L,R)              chosen best pair
    ///
    /// after :   P <->  M  <-> N
    ///                merged_id
    ///
    /// counters:
    ///   remove (P,L) and (R,N)   [if those neighbors exist]
    ///   add    (P,M) and (M,N)
    /// ```
    ///
    /// Because only local neighborhoods are re-counted after each splice, training scales with
    /// actual edits rather than repeatedly scanning every adjacency in every merge_sequence.
    pub fn train<'a>(
        &mut self,
        vocab_size: TokenId,
        docs: impl IntoIterator<Item = impl Into<Cow<'a, str>>>,
    ) {
        let train_started_at = Instant::now();
        self.reset_training_state();
        let target_vocab_size = vocab_size as usize;
        if target_vocab_size > self.vocab.len() {
            self.vocab.reserve(target_vocab_size - self.vocab.len());
        }

        let reserved_ids: HashSet<_> = self.special_tokens.values().copied().collect();
        let target_merge_capacity = (BASE_VOCAB_SIZE..vocab_size)
            .filter(|token_id| !reserved_ids.contains(token_id))
            .count();
        if target_merge_capacity > self.merge_map.len() {
            self.merge_map
                .reserve(target_merge_capacity - self.merge_map.len());
        }

        self.merge_sequences = self.build_training_merge_sequences(docs);

        // Take ownership so we can mutate merge_sequences freely while still updating `self`'s indexes.
        let mut merge_sequences = std::mem::take(&mut self.merge_sequences);

        // Seed all token-id pair indexes from a parallel count/location aggregation.
        let initial_token_id_pair_stats = Self::build_initial_token_id_pair_stats(&merge_sequences);
        if !initial_token_id_pair_stats.is_empty() {
            self.token_id_pair_info
                .reserve(initial_token_id_pair_stats.len());

            for (token_id_pair, (count, occurrences)) in initial_token_id_pair_stats {
                self.token_id_pair_info.insert(
                    token_id_pair,
                    TokenIdPairInfo {
                        count,
                        occurrences: occurrences.into_iter().collect(),
                    },
                );
                self.merge_candidate_buckets.insert(count, token_id_pair);
            }
        }

        for merged_id in
            (BASE_VOCAB_SIZE..vocab_size).filter(|token_id| !reserved_ids.contains(token_id))
        {
            let Some(best_token_id_pair) = self.best_token_id_pair() else {
                break;
            };
            self.register_merged_token(merged_id, best_token_id_pair);
            let best_token_id_pair_occurrences =
                self.take_token_id_pair_occurrences(best_token_id_pair);
            let mut bucket_update_batch = BucketUpdateBatch::default();

            for (merge_sequence_index, left_slot) in best_token_id_pair_occurrences {
                self.apply_token_id_pair_merge_at(
                    &mut merge_sequences,
                    best_token_id_pair,
                    merged_id,
                    merge_sequence_index,
                    left_slot,
                    &mut bucket_update_batch,
                );
            }
            self.flush_bucket_updates(bucket_update_batch);
        }

        drop(merge_sequences);
        self.clear_training_buffers();
        let elapsed = train_started_at.elapsed();
        log::info!(
            "rust.bpe.train duration_s={:.6} vocab_size={} learned_merges={}",
            elapsed.as_secs_f64(),
            vocab_size,
            self.merge_map.len()
        );
    }

    /// Encodes text by repeatedly applying the currently available merge with the lowest token id.
    ///
    /// Priority resolution mirrors training chronology because merge ids are assigned in learning
    /// order (lower id => earlier, higher-priority merge).
    ///
    /// Per-merge_sequence encode flow:
    ///
    /// ```text
    /// merge_sequence nodes
    ///   |
    ///   v
    /// scan adjacent token-id pairs -> candidate merges from merge_map
    ///   |
    ///   v
    /// choose candidate with smallest merge_id across the whole merge_sequence
    ///   |
    ///   +--> none: emit merge_sequence token_ids
    ///   |
    ///   +--> some: splice token-id pair and rescan merge_sequence
    /// ```
    pub fn encode(&self, doc: impl AsRef<str>) -> Vec<TokenId> {
        self.encode_with_special_pattern(doc.as_ref(), self.special_split_pattern.as_ref())
    }

    /// Encodes text as ordinary input, ignoring all configured special tokens.
    pub fn encode_ordinary(&self, doc: impl AsRef<str>) -> Vec<TokenId> {
        self.encode_with_special_pattern(doc.as_ref(), None)
    }

    /// Encodes text while recognizing only the special tokens permitted by `allowed_special`.
    pub fn encode_with_special(
        &self,
        doc: impl AsRef<str>,
        allowed_special: &AllowedSpecial,
    ) -> Vec<TokenId> {
        let special_pattern = self.resolve_special_pattern(allowed_special);
        self.encode_with_special_pattern(doc.as_ref(), special_pattern.as_deref())
    }

    /// Encodes a batch of documents in parallel using Rayon, recognizing all configured special tokens.
    pub fn encode_batch<S: AsRef<str> + Sync>(&self, docs: &[S]) -> Vec<Vec<TokenId>> {
        docs.par_iter()
            .map(|doc| {
                self.encode_with_special_pattern(doc.as_ref(), self.special_split_pattern.as_ref())
            })
            .collect()
    }

    /// Encodes a batch of documents in parallel using Rayon, ignoring all configured special tokens.
    pub fn encode_ordinary_batch<S: AsRef<str> + Sync>(&self, docs: &[S]) -> Vec<Vec<TokenId>> {
        docs.par_iter()
            .map(|doc| self.encode_with_special_pattern(doc.as_ref(), None))
            .collect()
    }

    /// Encodes a batch of documents in parallel using Rayon with the given special-token policy.
    pub fn encode_batch_with_special<S: AsRef<str> + Sync>(
        &self,
        docs: &[S],
        allowed_special: &AllowedSpecial,
    ) -> Vec<Vec<TokenId>> {
        let special_pattern = self.resolve_special_pattern(allowed_special);
        let special_ref = special_pattern.as_deref();
        docs.par_iter()
            .map(|doc| self.encode_with_special_pattern(doc.as_ref(), special_ref))
            .collect()
    }

    /// Returns the regex pattern source used to split regular text into chunks.
    pub fn pattern(&self) -> &str {
        self.split_pattern.as_str()
    }

    /// Returns the total vocabulary size (256 base bytes, learned merges, and special tokens).
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Returns all configured special tokens mapped to their assigned IDs, ordered by token text.
    pub fn special_tokens(&self) -> BTreeMap<String, TokenId> {
        self.special_tokens
            .iter()
            .map(|(token, &id)| (token.clone(), id))
            .collect()
    }

    /// Returns all learned merge rules as `((left_id, right_id), merged_id)`, sorted by `merged_id`.
    pub fn merges(&self) -> Vec<(TokenIdPair, TokenId)> {
        let mut merges: Vec<(TokenIdPair, TokenId)> = self
            .merge_map
            .iter()
            .map(|(&pair, &merged_id)| (pair, merged_id))
            .collect();
        merges.sort_unstable_by_key(|&(_, merged_id)| merged_id);
        merges
    }

    /// Returns `tiktoken`-compatible `(token_bytes, rank)` entries for the base byte vocabulary
    /// (`0..=255`) and all learned merges, excluding special tokens, sorted by ascending rank.
    pub fn get_mergeable_ranks(&self) -> Vec<(Vec<u8>, TokenId)> {
        let special_ids: HashSet<TokenId> = self.special_tokens.values().copied().collect();
        let mut ranks: Vec<(Vec<u8>, TokenId)> = self
            .vocab
            .iter()
            .filter(|(id, _)| !special_ids.contains(id))
            .map(|(&id, bytes)| (bytes.clone(), id))
            .collect();
        ranks.sort_unstable_by_key(|&(_, id)| id);
        ranks
    }

    pub(crate) fn encode_bytes_with_merges(&self, bytes: &[u8]) -> Vec<TokenId> {
        let mut merge_sequence = MergeSequence::new(bytes);
        self.apply_merges_in_place(&mut merge_sequence);
        merge_sequence
            .iter()
            .map(|(_, node)| node.token_id)
            .collect()
    }

    fn apply_merges_in_place(&self, merge_sequence: &mut MergeSequence) {
        loop {
            let mut best: Option<(TokenId, MergeNodeSlot, MergeNodeSlot)> = None;
            let mut previous: Option<(MergeNodeSlot, TokenId)> = None;

            for (pos, node) in merge_sequence.iter() {
                if let Some((prev_slot, prev_id)) = previous {
                    let token_id_pair = (prev_id, node.token_id);
                    if let Some(&merge_id) = self.merge_map.get(&token_id_pair)
                        && best.is_none_or(|(best_id, _, _)| merge_id < best_id)
                    {
                        best = Some((merge_id, prev_slot, pos));
                    }
                }
                previous = Some((pos, node.token_id));
            }

            let Some((merge_id, left_slot, right_slot)) = best else {
                break;
            };
            merge_sequence.splice(left_slot, right_slot, merge_id);
        }
    }

    fn encode_with_special_pattern(
        &self,
        doc: &str,
        special_split_pattern: Option<&Regex>,
    ) -> Vec<TokenId> {
        if doc.is_empty() && special_split_pattern.is_none() {
            return Vec::new();
        }
        let decode = self.decode_index();
        let encode = self.encode_index(decode);
        let cap = if doc.is_empty() { 0 } else { doc.len() / 2 + 1 };
        let mut encoded = Vec::with_capacity(cap);

        Self::for_each_segment_between_specials(
            doc,
            special_split_pattern,
            |segment| match segment {
                Segment::Regular(segment) => {
                    if !segment.is_empty() {
                        for chunk in Self::split_matches(&self.split_pattern, segment) {
                            encode.encode_piece_into(chunk.as_bytes(), decode, &mut encoded);
                        }
                    }
                }
                Segment::Special(special) => {
                    if let Some(&token_id) = self.special_tokens.get(special) {
                        encoded.push(token_id);
                    }
                }
            },
        );

        encoded
    }

    pub(crate) fn decode_index(&self) -> &DecodeIndex {
        self.decode_index
            .get_or_init(|| DecodeIndex::build(&self.vocab))
    }

    fn encode_index(&self, decode: &DecodeIndex) -> &EncodeIndex {
        self.encode_index
            .get_or_init(|| EncodeIndex::build(&self.merge_map, &self.vocab, decode))
    }

    /// Decodes token ids back into bytes, skipping unknown ids.
    pub fn decode(&self, token_ids: impl IntoIterator<Item = TokenId>) -> Vec<u8> {
        self.decode_index().decode(token_ids)
    }

    /// Splits input text into independently-encodable merge_sequences.
    ///
    /// Special tokens act like pre-tokenized islands. Everything between them is split by the
    /// normal regex, but the special-token literals themselves become single-node merge_sequences so they
    /// never merge with surrounding text.
    #[cfg(test)]
    fn split(&self, doc: impl AsRef<str>) -> Vec<MergeSequence> {
        let mut merge_sequences = Vec::new();
        Self::for_each_segment_between_specials(
            doc.as_ref(),
            self.special_split_pattern.as_ref(),
            |segment| match segment {
                Segment::Regular(segment) => {
                    merge_sequences.extend(
                        Self::split_matches(&self.split_pattern, segment)
                            .map(|matched| MergeSequence::new(matched.as_bytes())),
                    );
                }
                Segment::Special(special) => {
                    if let Some(&token_id) = self.special_tokens.get(special) {
                        merge_sequences.push(MergeSequence::from_token_id(token_id));
                    }
                }
            },
        );
        merge_sequences
    }

    /// Releases training-only index buffers after a training run finishes.
    fn clear_training_buffers(&mut self) {
        self.merge_sequences.clear();
        self.merge_sequences.shrink_to_fit();
        self.merge_candidate_buckets.clear();
        self.token_id_pair_info.clear();
        self.token_id_pair_info.shrink_to_fit();
    }

    /// Clears all learned merges while preserving the immutable base vocabulary.
    fn reset_training_state(&mut self) {
        let special_token_ids: HashSet<_> = self.special_tokens.values().copied().collect();
        self.vocab.retain(|token_id, _| {
            *token_id < BASE_VOCAB_SIZE || special_token_ids.contains(token_id)
        });
        self.merge_map.clear();
        self.decode_index = OnceLock::new();
        self.encode_index = OnceLock::new();
        self.clear_training_buffers();
    }
}

impl Default for BPE {
    fn default() -> Self {
        Self::new(None, None::<Vec<(String, TokenId)>>)
            .expect("default configuration should be valid")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split_chunks(bpe: &BPE, doc: &str) -> Vec<Box<[u8]>> {
        let mut chunks = Vec::new();
        BPE::for_each_segment_between_specials(
            doc,
            bpe.special_split_pattern.as_ref(),
            |segment| {
                if let Segment::Regular(segment) = segment {
                    chunks.extend(
                        BPE::split_matches(&bpe.split_pattern, segment)
                            .map(|matched| matched.as_bytes().to_vec().into_boxed_slice()),
                    );
                }
            },
        );
        chunks
    }

    #[test]
    fn train_learns_most_frequent_pair_and_roundtrips() {
        let mut bpe = BPE::new(Some("(?s).+"), None::<Vec<(String, TokenId)>>)
            .expect("valid regex should construct");
        bpe.train(257, ["abababa"]);

        assert_eq!(bpe.vocab.get(&256), Some(&b"ab".to_vec()));
        assert_eq!(bpe.merge_map.get(&(b'a' as u32, b'b' as u32)), Some(&256));

        let encoded = bpe.encode("abababa");
        assert_eq!(encoded, vec![256, 256, 256, b'a' as u32]);
        assert_eq!(bpe.decode(encoded), b"abababa");
    }

    #[test]
    fn train_aggregates_identical_chunks_and_weights_pair_counts() {
        let mut bpe = BPE::new(Some("\\S+"), None::<Vec<(String, TokenId)>>)
            .expect("valid regex should construct");
        let sequences = bpe.build_training_merge_sequences(["the the", "the"]);
        assert_eq!(sequences.len(), 1);
        assert_eq!(sequences[0].frequency, 3);

        bpe.train(258, ["the the", "the"]);

        assert!(bpe.merge_sequences.is_empty());
        assert_eq!(bpe.vocab.get(&256), Some(&b"he".to_vec()));
        assert_eq!(bpe.vocab.get(&257), Some(&b"the".to_vec()));
        assert!(bpe.token_id_pair_info.is_empty());
        assert_eq!(bpe.encode("the the"), vec![257, 257]);
    }

    #[test]
    fn split_for_training_bytes_uses_special_tokens_as_boundaries() {
        let bpe = BPE::new(Some("(?s).+"), Some([("<|eot|>", BASE_VOCAB_SIZE)]))
            .expect("valid config should construct");
        let chunks = split_chunks(&bpe, "left<|eot|>right");
        assert_eq!(
            chunks.iter().map(Box::as_ref).collect::<Vec<_>>(),
            vec![b"left".as_slice(), b"right".as_slice()]
        );
    }

    #[test]
    fn training_handles_overlapping_pairs_without_corrupting_state() {
        let mut bpe = BPE::new(Some("(?s).+"), None::<Vec<(String, TokenId)>>)
            .expect("valid regex should construct");
        bpe.train(258, ["aaaa"]);

        assert_eq!(bpe.vocab.get(&256), Some(&b"aa".to_vec()));
        assert_eq!(bpe.vocab.get(&257), Some(&b"aaaa".to_vec()));
        assert_eq!(bpe.encode("aaaa"), vec![257]);
        assert_eq!(bpe.decode(vec![257]), b"aaaa");
    }

    #[test]
    fn split_pattern_keeps_merges_scoped_to_each_match() {
        let mut bpe = BPE::new(Some("\\S+"), None::<Vec<(String, TokenId)>>)
            .expect("valid regex should construct");
        bpe.train(257, ["go go", "go stop"]);

        assert_eq!(bpe.vocab.get(&256), Some(&b"go".to_vec()));
        assert_eq!(
            bpe.encode("go stop go"),
            vec![256, b's' as u32, b't' as u32, b'o' as u32, b'p' as u32, 256]
        );
        assert_eq!(
            bpe.decode(vec![
                256,
                b's' as u32,
                b't' as u32,
                b'o' as u32,
                b'p' as u32,
                256
            ]),
            b"gostopgo"
        );
    }

    #[test]
    fn training_with_empty_input_keeps_base_state() {
        let mut bpe = BPE::new(Some("(?s).+"), None::<Vec<(String, TokenId)>>)
            .expect("valid regex should construct");
        bpe.train(300, std::iter::empty::<&str>());

        assert!(bpe.encode("").is_empty());
        assert!(bpe.decode(Vec::new()).is_empty());
        assert_eq!(bpe.decode(vec![999_999]), Vec::<u8>::new());
        assert!(bpe.merge_map.is_empty());
        assert!(bpe.merge_sequences.is_empty());
        assert!(bpe.merge_candidate_buckets.is_empty());
        assert!(bpe.token_id_pair_info.is_empty());
    }

    #[test]
    fn requesting_base_vocab_size_keeps_byte_level_encoding() {
        let mut bpe = BPE::new(Some("(?s).+"), None::<Vec<(String, TokenId)>>)
            .expect("valid regex should construct");
        bpe.train(BASE_VOCAB_SIZE, ["banana"]);

        let encoded = bpe.encode("banana");
        assert_eq!(
            encoded,
            b"banana"
                .iter()
                .map(|&byte| TokenId::from(byte))
                .collect::<Vec<_>>()
        );
        assert_eq!(bpe.decode(encoded), b"banana");
        assert!(bpe.merge_map.is_empty());
    }

    #[test]
    fn retraining_replaces_previous_merge_state() {
        let mut bpe = BPE::new(Some("(?s).+"), None::<Vec<(String, TokenId)>>)
            .expect("valid regex should construct");
        bpe.train(257, ["aaaa"]);
        let first_encoding = bpe.encode("aaaa");
        assert_eq!(first_encoding, vec![256, 256]);

        bpe.train(257, ["bbbb"]);

        assert_eq!(bpe.vocab.get(&256), Some(&b"bb".to_vec()));
        assert_eq!(bpe.encode("bbbb"), vec![256, 256]);
        assert_eq!(bpe.encode("aaaa"), vec![b'a' as u32; 4]);
        assert_eq!(bpe.vocab.len() as u32, BASE_VOCAB_SIZE + 1);
    }

    #[test]
    fn encode_prefers_lowest_merge_id_when_multiple_pairs_match() {
        let mut bpe = BPE::new(Some("(?s).+"), None::<Vec<(String, TokenId)>>)
            .expect("valid regex should construct");
        bpe.train(259, ["abba"]);

        assert_eq!(bpe.merge_map.get(&(b'a' as u32, b'b' as u32)), Some(&256));
        assert_eq!(bpe.merge_map.get(&(b'b' as u32, b'a' as u32)), Some(&257));
        assert_eq!(bpe.merge_map.get(&(256, 257)), Some(&258));
        assert_eq!(bpe.encode("abba"), vec![258]);
    }

    #[test]
    fn try_new_with_special_tokens_rejects_ids_in_base_vocab() {
        let err = BPE::new(Some("(?s).+"), Some([("<pad>", 42)]))
            .expect_err("special token ids below the byte vocabulary should be rejected");

        assert!(matches!(
            err,
            BPEError::SpecialTokenIdOverlapsBaseVocab { token_id: 42, .. }
        ));
        assert!(err.to_string().contains("must be >= 256"));
    }

    #[test]
    fn try_new_with_special_tokens_rejects_duplicate_ids() {
        let err = BPE::new(Some("(?s).+"), Some([("<pad>", 512), ("<eos>", 512)]))
            .expect_err("duplicate special token ids should be rejected");

        assert!(matches!(
            err,
            BPEError::DuplicateSpecialTokenId { token_id: 512 }
        ));
        assert!(err.to_string().contains("assigned more than once"));
    }

    #[test]
    fn try_new_returns_error_for_invalid_regex() {
        assert!(BPE::new(Some("("), None::<Vec<(String, TokenId)>>).is_err());
    }

    #[test]
    fn training_split_uses_special_tokens_as_boundaries_without_emitting_them() {
        let bpe = BPE::new(Some(r"\S+"), Some([("<pad>", 300), ("<eos>", 301)]))
            .expect("valid config should construct");
        assert_eq!(
            split_chunks(&bpe, "hi<pad><eos>there")
                .iter()
                .map(Box::as_ref)
                .collect::<Vec<_>>(),
            vec![b"hi".as_slice(), b"there".as_slice()]
        );
    }

    #[test]
    fn special_tokens_keep_custom_ids_and_roundtrip_without_splitting() {
        let bpe = BPE::new(Some("\\S+"), Some([("<pad>", 1024), ("<eos>", 2048)]))
            .expect("valid config should construct");

        assert_eq!(
            bpe.encode("hi<pad><eos>there"),
            vec![
                b'h' as u32,
                b'i' as u32,
                1024,
                2048,
                b't' as u32,
                b'h' as u32,
                b'e' as u32,
                b'r' as u32,
                b'e' as u32,
            ]
        );
        assert_eq!(bpe.decode([1024, 2048]), b"<pad><eos>");
    }

    #[test]
    fn special_tokens_do_not_merge_with_neighbors_or_each_other() {
        let mut bpe = BPE::new(Some("(?s).+"), Some([("<pad>", 300), ("<eos>", 301)]))
            .expect("valid config should construct");
        bpe.train(305, ["a<pad>a<pad>", "<pad><eos><pad>"]);

        assert!(!bpe.merge_map.keys().any(|token_id_pair| {
            token_id_pair.0 == 300
                || token_id_pair.1 == 300
                || token_id_pair.0 == 301
                || token_id_pair.1 == 301
        }));
        assert_eq!(
            bpe.encode("a<pad><eos>a"),
            vec![b'a' as u32, 300, 301, b'a' as u32]
        );
    }

    #[test]
    fn split_includes_special_tokens_as_single_node_merge_sequences() {
        let bpe = BPE::new(Some(r"\S+"), Some([("<pad>", 300), ("<eos>", 301)]))
            .expect("valid config should construct");

        let merge_sequences = bpe.split("hi<pad>there<eos>");
        let tokens_per_merge_sequence: Vec<Vec<TokenId>> = merge_sequences
            .iter()
            .map(|merge_sequence| {
                merge_sequence
                    .iter()
                    .map(|(_, node)| node.token_id)
                    .collect()
            })
            .collect();

        assert_eq!(
            tokens_per_merge_sequence,
            vec![
                vec![b'h' as u32, b'i' as u32],
                vec![300],
                vec![
                    b't' as u32,
                    b'h' as u32,
                    b'e' as u32,
                    b'r' as u32,
                    b'e' as u32
                ],
                vec![301]
            ]
        );
    }

    #[test]
    fn build_special_token_pattern_prefers_longer_tokens_before_prefixes() {
        let bpe = BPE::new(Some(r"\S+"), Some([("<e>", 400), ("<eos>", 401)]))
            .expect("valid config should construct");

        assert_eq!(bpe.encode("<eos><e>"), vec![401, 400]);
    }

    #[test]
    fn split_preserves_document_order_across_regular_and_special_segments() {
        let bpe = BPE::new(Some(r"\S+"), Some([("<pad>", 300), ("<eos>", 301)]))
            .expect("valid config should construct");

        let merge_sequences = bpe.split("x<eos>y<pad>z");
        let tokens_per_merge_sequence: Vec<Vec<TokenId>> = merge_sequences
            .iter()
            .map(|merge_sequence| {
                merge_sequence
                    .iter()
                    .map(|(_, node)| node.token_id)
                    .collect()
            })
            .collect();

        assert_eq!(
            tokens_per_merge_sequence,
            vec![
                vec![b'x' as u32],
                vec![301],
                vec![b'y' as u32],
                vec![300],
                vec![b'z' as u32]
            ]
        );
    }

    #[test]
    fn train_skips_reserved_special_token_ids_when_assigning_merges() {
        let mut bpe = BPE::new(Some("(?s).+"), Some([("<pad>", 256), ("<eos>", 257)]))
            .expect("valid config should construct");
        bpe.train(260, ["abab"]);

        assert_eq!(bpe.merge_map.get(&(b'a' as u32, b'b' as u32)), Some(&258));
        assert_eq!(bpe.vocab.get(&256), Some(&b"<pad>".to_vec()));
        assert_eq!(bpe.vocab.get(&257), Some(&b"<eos>".to_vec()));
        assert_eq!(bpe.encode("<pad>ab<eos>"), vec![256, 258, 257]);
    }

    #[test]
    fn train_stops_when_no_mergeable_pairs_exist() {
        let mut bpe = BPE::new(Some("(?s).+"), None::<Vec<(String, TokenId)>>)
            .expect("valid regex should construct");
        bpe.train(300, ["a", "b", "c"]);

        assert!(bpe.merge_map.is_empty());
        assert_eq!(bpe.vocab.len() as u32, BASE_VOCAB_SIZE);
        assert_eq!(
            bpe.encode("abc"),
            vec![b'a' as u32, b'b' as u32, b'c' as u32]
        );
    }

    #[test]
    fn encode_returns_only_special_tokens_when_input_is_only_specials() {
        let bpe = BPE::new(Some(r"\S+"), Some([("<pad>", 600), ("<eos>", 601)]))
            .expect("valid config should construct");

        assert_eq!(bpe.encode("<pad><eos><pad>"), vec![600, 601, 600]);
    }

    #[test]
    fn train_deduplicates_chunks_across_split_batches() {
        let mut bpe = BPE::new(Some("(?s).+"), None::<Vec<(String, TokenId)>>)
            .expect("valid regex should construct");
        let doc_count = 1_017;
        let sequences = bpe.build_training_merge_sequences(std::iter::repeat_n("xy", doc_count));
        assert_eq!(sequences.len(), 1);
        assert_eq!(sequences[0].frequency as usize, doc_count);

        bpe.train(257, std::iter::repeat_n("xy", doc_count));

        assert!(bpe.merge_sequences.is_empty());
        assert_eq!(bpe.vocab.get(&256), Some(&b"xy".to_vec()));
    }

    #[test]
    fn reset_training_state_preserves_special_tokens_between_retrains() {
        let mut bpe = BPE::new(Some("(?s).+"), Some([("<pad>", 700)]))
            .expect("valid config should construct");
        bpe.train(258, ["abab"]);
        assert!(bpe.vocab.contains_key(&700));

        bpe.train(258, ["cdcd"]);

        assert_eq!(bpe.vocab.get(&700), Some(&b"<pad>".to_vec()));
        assert_eq!(bpe.merge_map.get(&(b'c' as u32, b'd' as u32)), Some(&256));
        assert_eq!(bpe.encode("<pad>cd"), vec![700, 256]);
    }

    #[test]
    fn train_uses_stable_pair_order_when_frequencies_tie() {
        let mut bpe = BPE::new(Some("\\S+"), None::<Vec<(String, TokenId)>>)
            .expect("valid regex should construct");
        bpe.train(258, ["ab ac"]);

        assert_eq!(bpe.merge_map.get(&(b'a' as u32, b'b' as u32)), Some(&256));
        assert_eq!(bpe.merge_map.get(&(b'a' as u32, b'c' as u32)), Some(&257));
        assert_eq!(bpe.encode("ab ac"), vec![256, 257]);
    }

    #[test]
    fn encode_of_empty_string_is_empty_even_with_special_tokens_configured() {
        let bpe =
            BPE::new(Some(r"\S+"), Some([("<pad>", 900)])).expect("valid config should construct");

        assert!(bpe.encode("").is_empty());
        assert!(bpe.split("").is_empty());
    }

    #[test]
    fn train_releases_training_buffers_after_completion() {
        let mut bpe = BPE::new(Some(r"\S+"), None::<Vec<(String, TokenId)>>)
            .expect("valid regex should construct");
        bpe.train(258, ["the quick brown fox", "the quick blue fox"]);

        assert!(bpe.merge_sequences.is_empty());
        assert_eq!(bpe.merge_sequences.capacity(), 0);
        assert!(bpe.token_id_pair_info.is_empty());
        assert_eq!(bpe.token_id_pair_info.capacity(), 0);
        assert!(bpe.merge_candidate_buckets.is_empty());
    }

    #[test]
    fn train_merges_overlapping_runs_deterministically_left_to_right() {
        let docs: Vec<String> = (0..64).map(|i| format!("aaab{i:02}")).collect();
        let mut bpe = BPE::new(Some(r"\S+"), None::<Vec<(String, TokenId)>>)
            .expect("valid regex should construct");
        // Merge 256: (a, a) appears 2 * 64 = 128 times.
        // Left-to-right turns every "aaabXX" into [256, a, b, X, X], so (256, a) and (a, b) each
        // appear 64 times while (a, 256) appears 0 times. (a, b) < (256, a) by tie-break, so
        // 257 is (a, b), leaving [256, 257, X, X] -> 258 is (256, 257).
        bpe.train(259, docs.iter().map(String::as_str));

        assert_eq!(bpe.vocab.get(&256), Some(&b"aa".to_vec()));
        assert_eq!(bpe.vocab.get(&257), Some(&b"ab".to_vec()));
        assert_eq!(bpe.vocab.get(&258), Some(&b"aaab".to_vec()));
        assert_eq!(bpe.encode("aaa"), vec![256, b'a' as u32]);
        assert_eq!(bpe.encode("aaaaa"), vec![256, 256, b'a' as u32]);
    }

    #[test]
    fn take_token_id_pair_occurrences_returns_sorted_locations() {
        let mut bpe = BPE::default();
        let pair = (b'a' as u32, b'a' as u32);
        let mut occurrences = TokenIdPairOccurrences::default();
        for seq in 0..8 {
            for slot in 0..8 {
                occurrences.insert((seq, slot));
            }
        }
        bpe.token_id_pair_info.insert(
            pair,
            TokenIdPairInfo {
                count: occurrences.len() as u64,
                occurrences,
            },
        );
        bpe.merge_candidate_buckets.insert(64, pair);

        let taken = bpe.take_token_id_pair_occurrences(pair);
        let mut expected = taken.clone();
        expected.sort_unstable();
        assert_eq!(taken.len(), 64);
        assert_eq!(taken, expected);
    }

    #[test]
    fn encode_ordinary_ignores_configured_special_tokens() {
        let mut bpe = BPE::new(Some("(?s).+"), Some([("<pad>", 600), ("<eos>", 601)]))
            .expect("valid config should construct");
        bpe.train(257, ["a<pad>a"]);

        let ordinary = bpe.encode_ordinary("a<pad><eos>a");
        assert!(!ordinary.contains(&600));
        assert!(!ordinary.contains(&601));
        assert_eq!(bpe.decode(ordinary), b"a<pad><eos>a");
    }

    #[test]
    fn encode_with_special_respects_all_none_and_only_sets() {
        let bpe = BPE::new(Some("(?s).+"), Some([("<pad>", 600), ("<eos>", 601)]))
            .expect("valid config should construct");

        assert_eq!(
            bpe.encode_with_special("x<pad><eos>y", &AllowedSpecial::All),
            vec![b'x' as u32, 600, 601, b'y' as u32]
        );
        assert_eq!(
            bpe.encode_with_special("x<pad><eos>y", &AllowedSpecial::None),
            bpe.encode_ordinary("x<pad><eos>y")
        );

        let only_pad = AllowedSpecial::Only(HashSet::from([
            "<pad>".to_owned(),
            "<unconfigured>".to_owned(),
        ]));
        let encoded = bpe.encode_with_special("x<pad><eos><unconfigured>y", &only_pad);
        assert!(encoded.contains(&600));
        assert!(!encoded.contains(&601));
        assert_eq!(bpe.decode(encoded), b"x<pad><eos><unconfigured>y");
    }

    #[test]
    fn encode_batch_matches_single_document_encoding_in_order() {
        let mut bpe = BPE::new(Some(r"(?s).+"), Some([("<eos>", 700), ("<pad>", 701)]))
            .expect("valid config should construct");
        bpe.train(260, ["banana banana", "bandana banana"]);
        let docs = [
            "banana",
            "banana<eos><pad>",
            "",
            "<pad>bandana<eos>",
            "banana banana",
        ];

        assert_eq!(
            bpe.encode_batch(&docs),
            docs.iter().map(|doc| bpe.encode(doc)).collect::<Vec<_>>()
        );
        assert_eq!(
            bpe.encode_ordinary_batch(&docs),
            docs.iter()
                .map(|doc| bpe.encode_ordinary(doc))
                .collect::<Vec<_>>()
        );
        let only_eos = AllowedSpecial::Only(HashSet::from(["<eos>".to_owned()]));
        assert_eq!(
            bpe.encode_batch_with_special(&docs, &only_eos),
            docs.iter()
                .map(|doc| bpe.encode_with_special(doc, &only_eos))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn inspection_accessors_return_sorted_deterministic_metadata() {
        let mut bpe = BPE::new(Some(r"(?s).+"), Some([("<eos>", 257), ("<pad>", 256)]))
            .expect("valid config should construct");
        bpe.train(260, ["ababab"]);

        assert_eq!(bpe.pattern(), r"(?s).+");
        assert_eq!(bpe.vocab_size(), 256 + 2 + 2);
        assert_eq!(
            bpe.special_tokens(),
            std::collections::BTreeMap::from([
                ("<eos>".to_owned(), 257),
                ("<pad>".to_owned(), 256)
            ])
        );

        let merges = bpe.merges();
        assert_eq!(merges.len(), 2);
        assert_eq!(merges[0], ((b'a' as u32, b'b' as u32), 258));
        assert_eq!(merges[1], ((258, 258), 259));

        let ranks = bpe.get_mergeable_ranks();
        assert_eq!(ranks.len(), 256 + 2);
        assert!(
            ranks
                .iter()
                .all(|(bytes, id)| *id != 256 && *id != 257 && bytes != b"<pad>")
        );
        assert!(ranks.windows(2).all(|w| w[0].1 < w[1].1));
        assert_eq!(ranks.last(), Some(&(b"abab".to_vec(), 259)));
    }

    #[test]
    fn decode_resets_cached_index_after_retrain() {
        let mut bpe = BPE::new(Some(r"(?s).+"), None::<Vec<(&str, u32)>>).expect("valid pattern");
        bpe.train(257, ["abab"]);
        assert_eq!(bpe.decode([256]), b"ab");

        bpe.train(257, ["cdcd"]);
        assert_eq!(bpe.decode([256]), b"cd");
    }

    #[test]
    fn bpe_is_send_sync_and_debug() {
        fn assert_traits<T: Send + Sync + std::fmt::Debug>() {}
        assert_traits::<BPE>();
    }

    #[test]
    fn encode_ordinary_ignores_in_range_and_sparse_special_tokens() {
        let mut bpe =
            BPE::new(None, Some([("<eos>", 256), ("<pad>", u32::MAX - 1)])).expect("valid config");
        bpe.train(280, ["hello world <eos> hi <pad> hello hi there"]);

        let input = "<eos>hi<pad>";
        let ordinary = bpe.encode_ordinary(input);
        assert!(!ordinary.contains(&256));
        assert!(!ordinary.contains(&(u32::MAX - 1)));
        assert_eq!(bpe.decode(ordinary), input.as_bytes());

        let with_special = bpe.encode(input);
        assert!(with_special.contains(&256));
        assert!(with_special.contains(&(u32::MAX - 1)));
        assert_eq!(bpe.decode(with_special), input.as_bytes());
    }

    #[test]
    fn encode_retrain_invalidates_encode_index() {
        let mut bpe = BPE::new(Some(r"(?s).+"), None::<Vec<(&str, u32)>>).expect("valid pattern");
        bpe.train(257, ["abab"]);
        assert!(bpe.encode_index.get().is_none());
        assert_eq!(bpe.encode("ab"), vec![256]);
        assert!(bpe.encode_index.get().is_some());

        bpe.train(257, ["cdcd"]);
        assert!(bpe.encode_index.get().is_none());
        assert_eq!(bpe.encode("ab"), vec![b'a' as u32, b'b' as u32]);
        assert_eq!(bpe.encode("cd"), vec![256]);
    }

    #[test]
    fn encode_batch_concurrent_init_matches_sequential() {
        let mut bpe = BPE::new(None, None::<Vec<(&str, u32)>>).expect("valid config");
        let corpus = [
            "the quick brown fox jumps over the lazy dog",
            "pack my box with five dozen liquor jugs",
            "sphinx of black quartz judge my vow",
            "how vexingly quick daft zebras jump",
        ];
        bpe.train(300, corpus);

        let path = std::env::temp_dir().join(format!(
            "fast_bpe_rs_concurrent_init_{}.json",
            std::process::id()
        ));
        bpe.save(&path).expect("save should succeed");
        let loaded_batch = BPE::load(&path).expect("load should succeed");
        let loaded_seq = BPE::load(&path).expect("load should succeed");
        let _ = std::fs::remove_file(&path);

        assert!(loaded_batch.encode_index.get().is_none());
        let docs: Vec<String> = (0..256)
            .map(|i| {
                format!(
                    "doc {i}: {} {}",
                    corpus[i % corpus.len()],
                    "ab".repeat(i % 25)
                )
            })
            .collect();
        let batch_out = loaded_batch.encode_ordinary_batch(&docs);
        let seq_out: Vec<Vec<u32>> = docs.iter().map(|d| loaded_seq.encode_ordinary(d)).collect();
        assert_eq!(batch_out, seq_out);
    }

    #[test]
    fn load_u32_max_and_non_canonical_merges_encode_and_decode_correctly() {
        let pid = std::process::id();
        let max_path = std::env::temp_dir().join(format!("fast_bpe_rs_u32_max_{pid}.json"));
        let max_json = format!(
            r#"{{"version":1,"split_pattern":"(?s).+","special_tokens":{{}},"merges":[[[97,98],{}]]}}"#,
            u32::MAX
        );
        std::fs::write(&max_path, max_json).expect("write should succeed");
        let max_bpe = BPE::load(&max_path).expect("load u32::MAX merge should succeed");
        let _ = std::fs::remove_file(&max_path);

        let long_max = format!("{}abab{}", "x".repeat(30), "y".repeat(30));
        for sample in ["ab", "xaby", long_max.as_str()] {
            let encoded = max_bpe.encode(sample);
            assert!(encoded.contains(&u32::MAX));
            assert_eq!(encoded, max_bpe.encode_bytes_with_merges(sample.as_bytes()));
            assert_eq!(max_bpe.decode(encoded), sample.as_bytes());
        }

        let nc_path = std::env::temp_dir().join(format!("fast_bpe_rs_non_canon_{pid}.json"));
        let nc_json = r#"{"version":1,"split_pattern":"(?s).+","special_tokens":{},"merges":[[[97,98],256],[[98,99],257],[[97,257],258]]}"#;
        std::fs::write(&nc_path, nc_json).expect("write should succeed");
        let nc_bpe = BPE::load(&nc_path).expect("load non-canonical merges should succeed");
        let _ = std::fs::remove_file(&nc_path);

        let long_nc = "abc".repeat(25);
        for sample in ["ab", "abc", "aabc", long_nc.as_str()] {
            let encoded = nc_bpe.encode(sample);
            assert_eq!(encoded, nc_bpe.encode_bytes_with_merges(sample.as_bytes()));
            assert_eq!(nc_bpe.decode(encoded), sample.as_bytes());
        }
    }

    #[test]
    fn encode_whole_string_pattern_with_specials_and_newlines() {
        let mut bpe = BPE::new(Some(r"(?s).+"), Some([("<eos>", 500)])).expect("valid config");
        bpe.train(258, ["a\na\n", "b\ncb\nc"]);

        assert_eq!(bpe.encode(""), Vec::<u32>::new());
        assert_eq!(bpe.encode("<eos>"), vec![500]);

        let text = "a\n<eos>b\nc";
        let encoded = bpe.encode(text);
        let mut expected = bpe.encode_bytes_with_merges(b"a\n");
        expected.push(500);
        expected.extend(bpe.encode_bytes_with_merges(b"b\nc"));
        assert_eq!(encoded, expected);
        assert_eq!(bpe.decode(encoded), text.as_bytes());
    }
}
