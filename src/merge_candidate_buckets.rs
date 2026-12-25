use crate::types::TokenIdPair;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::BTreeSet;

#[derive(Debug, Clone)]
struct MergeCandidateBucketNode {
    /// All token-id pairs currently observed exactly `count` times.
    token_id_pairs: FxHashSet<TokenIdPair>,
    /// Previous (higher-frequency) non-empty bucket.
    prev: Option<usize>,
    /// Next (lower-frequency) non-empty bucket.
    next: Option<usize>,
}

/// Frequency-indexed merge-candidate buckets linked in descending frequency order.
///
/// The highest-frequency non-empty bucket is tracked explicitly for O(1) access.
#[derive(Debug, Default, Clone)]
pub(crate) struct MergeCandidateBuckets {
    nodes: Vec<Option<MergeCandidateBucketNode>>,
    free_nodes: Vec<usize>,
    count_to_node: FxHashMap<u64, usize>,
    sorted_counts: BTreeSet<u64>,
    head: Option<usize>,
}

impl MergeCandidateBuckets {
    /// Clears all buckets and internal node indexes, releasing heap allocations.
    pub(crate) fn clear(&mut self) {
        self.nodes.clear();
        self.nodes.shrink_to_fit();
        self.free_nodes.clear();
        self.free_nodes.shrink_to_fit();
        self.count_to_node.clear();
        self.count_to_node.shrink_to_fit();
        self.sorted_counts.clear();
        self.head = None;
    }

    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.head.is_none()
    }

    /// Returns the lexicographically-smallest pair in the highest-frequency bucket.
    pub(crate) fn best_token_id_pair(&self) -> Option<TokenIdPair> {
        let head = self.head?;
        self.node(head).token_id_pairs.iter().min().copied()
    }

    /// Adds a pair to the given frequency bucket, creating the bucket if needed.
    pub(crate) fn insert(&mut self, count: u64, token_id_pair: TokenIdPair) {
        debug_assert!(count > 0, "count buckets must be positive");
        let node_index = self.ensure_bucket(count);
        self.node_mut(node_index)
            .token_id_pairs
            .insert(token_id_pair);
    }

    /// Moves a pair from `old_count` to `new_count`.
    ///
    /// A zero count means "not present in buckets".
    pub(crate) fn update_token_id_pair(
        &mut self,
        token_id_pair: TokenIdPair,
        old_count: u64,
        new_count: u64,
    ) {
        if old_count > 0 {
            self.remove_from_bucket(old_count, token_id_pair);
        }
        if new_count > 0 {
            self.insert(new_count, token_id_pair);
        }
    }

    /// Returns an immutable reference to a bucket node by slab index.
    fn node(&self, index: usize) -> &MergeCandidateBucketNode {
        self.nodes[index]
            .as_ref()
            .expect("merge-candidate bucket node must exist")
    }

    /// Returns a mutable reference to a bucket node by slab index.
    fn node_mut(&mut self, index: usize) -> &mut MergeCandidateBucketNode {
        self.nodes[index]
            .as_mut()
            .expect("merge-candidate bucket node must exist")
    }

    /// Allocates a new bucket node, reusing a previously-freed slab slot when possible.
    fn allocate_node(&mut self) -> usize {
        let node = MergeCandidateBucketNode {
            token_id_pairs: FxHashSet::default(),
            prev: None,
            next: None,
        };

        if let Some(index) = self.free_nodes.pop() {
            self.nodes[index] = Some(node);
            index
        } else {
            self.nodes.push(Some(node));
            self.nodes.len() - 1
        }
    }

    /// Ensures a bucket for `count` exists and is linked in descending count order.
    ///
    /// Complexity:
    /// - O(1) when the bucket already exists (hash-map lookup).
    /// - O(log k) when creating a new bucket, where `k` is the number of
    ///   non-empty buckets, by using an ordered set to find adjacent counts.
    fn ensure_bucket(&mut self, count: u64) -> usize {
        if let Some(&existing) = self.count_to_node.get(&count) {
            return existing;
        }

        let new_index = self.allocate_node();
        self.count_to_node.insert(count, new_index);
        self.sorted_counts.insert(count);

        let prev = self
            .sorted_counts
            .range((std::ops::Bound::Excluded(count), std::ops::Bound::Unbounded))
            .next()
            .and_then(|adjacent_count| self.count_to_node.get(adjacent_count).copied());
        let next = self
            .sorted_counts
            .range((std::ops::Bound::Unbounded, std::ops::Bound::Excluded(count)))
            .next_back()
            .and_then(|adjacent_count| self.count_to_node.get(adjacent_count).copied());

        self.node_mut(new_index).prev = prev;
        self.node_mut(new_index).next = next;

        if let Some(prev) = prev {
            self.node_mut(prev).next = Some(new_index);
        } else {
            self.head = Some(new_index);
        }
        if let Some(next) = next {
            self.node_mut(next).prev = Some(new_index);
        }

        new_index
    }

    /// Removes a pair from `count`, unlinking and recycling the bucket if it becomes empty.
    fn remove_from_bucket(&mut self, count: u64, token_id_pair: TokenIdPair) {
        let node_index = *self
            .count_to_node
            .get(&count)
            .expect("existing merge-candidate bucket must exist");
        let became_empty = {
            let node = self.node_mut(node_index);
            node.token_id_pairs.remove(&token_id_pair);
            node.token_id_pairs.is_empty()
        };

        if !became_empty {
            return;
        }

        let (prev, next) = {
            let node = self.node(node_index);
            (node.prev, node.next)
        };

        if let Some(prev) = prev {
            self.node_mut(prev).next = next;
        } else {
            self.head = next;
        }
        if let Some(next) = next {
            self.node_mut(next).prev = prev;
        }

        self.count_to_node.remove(&count);
        self.sorted_counts.remove(&count);
        self.nodes[node_index] = None;
        self.free_nodes.push(node_index);
    }
}

#[cfg(test)]
mod tests {
    use super::MergeCandidateBuckets;

    #[test]
    fn returns_none_when_empty() {
        let buckets = MergeCandidateBuckets::default();
        assert!(buckets.best_token_id_pair().is_none());
        assert!(buckets.is_empty());
    }

    #[test]
    fn tracks_highest_count_bucket_after_inserts() {
        let mut buckets = MergeCandidateBuckets::default();
        buckets.insert(2, (1, 2));
        buckets.insert(5, (4, 5));
        buckets.insert(5, (3, 8));

        assert_eq!(buckets.best_token_id_pair(), Some((3, 8)));
    }

    #[test]
    fn updates_bucket_membership_when_count_changes() {
        let mut buckets = MergeCandidateBuckets::default();
        buckets.insert(3, (1, 1));
        buckets.insert(2, (2, 2));

        buckets.update_token_id_pair((2, 2), 2, 6);
        assert_eq!(buckets.best_token_id_pair(), Some((2, 2)));

        buckets.update_token_id_pair((2, 2), 6, 0);
        assert_eq!(buckets.best_token_id_pair(), Some((1, 1)));
    }

    #[test]
    fn clears_all_state() {
        let mut buckets = MergeCandidateBuckets::default();
        buckets.insert(3, (9, 9));
        buckets.clear();

        assert!(buckets.is_empty());
        assert!(buckets.best_token_id_pair().is_none());
    }

    #[test]
    fn tracks_counts_above_u32_max() {
        let mut buckets = MergeCandidateBuckets::default();
        let low = u64::from(u32::MAX) + 1;
        let high = u64::from(u32::MAX) + 10;
        buckets.insert(low, (1, 2));
        buckets.insert(high, (3, 4));

        assert_eq!(buckets.best_token_id_pair(), Some((3, 4)));
        buckets.update_token_id_pair((3, 4), high, low);
        assert_eq!(buckets.best_token_id_pair(), Some((1, 2)));
    }

    #[test]
    fn clear_releases_internal_capacity() {
        let mut buckets = MergeCandidateBuckets::default();
        for count in 1..=32 {
            buckets.insert(count, (count as u32, count as u32 + 1));
        }
        buckets.clear();

        assert!(buckets.is_empty());
        assert_eq!(buckets.nodes.capacity(), 0);
        assert_eq!(buckets.free_nodes.capacity(), 0);
        assert_eq!(buckets.count_to_node.capacity(), 0);
    }
}
