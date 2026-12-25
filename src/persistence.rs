use crate::bpe::BPE;
use crate::error::BPEError;
use crate::types::{BASE_VOCAB_SIZE, TokenId, TokenIdPair};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use rustc_hash::FxHashSet;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

const FORMAT_VERSION: u32 = 1;

#[derive(Debug, Serialize, Deserialize)]
struct SerializedBPE {
    version: u32,
    split_pattern: String,
    special_tokens: BTreeMap<String, TokenId>,
    merges: Vec<(TokenIdPair, TokenId)>,
}

impl BPE {
    /// Saves the complete tokenizer state (split pattern, special tokens, and learned merges) to a
    /// JSON file at `path`.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), BPEError> {
        let payload = SerializedBPE {
            version: FORMAT_VERSION,
            split_pattern: self.pattern().to_owned(),
            special_tokens: self.special_tokens(),
            merges: self.merges(),
        };
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        serde_json::to_writer_pretty(&mut writer, &payload)
            .map_err(|err| BPEError::InvalidFormat(err.to_string()))?;
        writer.write_all(b"\n")?;
        writer.flush()?;
        Ok(())
    }

    /// Loads a tokenizer previously saved with [`Self::save`].
    pub fn load(path: impl AsRef<Path>) -> Result<Self, BPEError> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        let payload: SerializedBPE = serde_json::from_reader(reader)
            .map_err(|err| BPEError::InvalidFormat(err.to_string()))?;

        if payload.version != FORMAT_VERSION {
            return Err(BPEError::InvalidFormat(format!(
                "unsupported format version {}; expected {FORMAT_VERSION}",
                payload.version
            )));
        }

        let special_ids: HashSet<TokenId> = payload.special_tokens.values().copied().collect();
        let mut bpe = Self::new(Some(&payload.split_pattern), Some(payload.special_tokens))?;

        let mut merges = payload.merges;
        merges.sort_unstable_by_key(|&(_, merged_id)| merged_id);

        let mut seen_bytes: FxHashSet<Vec<u8>> =
            (0..BASE_VOCAB_SIZE).map(|byte| vec![byte as u8]).collect();

        for (pair, merged_id) in merges {
            if merged_id < BASE_VOCAB_SIZE {
                return Err(BPEError::InvalidFormat(format!(
                    "merge id {merged_id} overlaps reserved base byte vocabulary 0..{BASE_VOCAB_SIZE}"
                )));
            }
            if special_ids.contains(&merged_id) {
                return Err(BPEError::InvalidFormat(format!(
                    "merge id {merged_id} collides with a configured special token"
                )));
            }
            if bpe.vocab.contains_key(&merged_id) {
                return Err(BPEError::InvalidFormat(format!(
                    "duplicate merge id {merged_id}"
                )));
            }
            if bpe.merge_map.contains_key(&pair) {
                return Err(BPEError::InvalidFormat(format!(
                    "duplicate merge pair {pair:?}"
                )));
            }
            if pair.0 >= merged_id || pair.1 >= merged_id {
                return Err(BPEError::InvalidFormat(format!(
                    "merge pair {pair:?} must reference token ids strictly smaller than {merged_id}"
                )));
            }
            if special_ids.contains(&pair.0) || special_ids.contains(&pair.1) {
                return Err(BPEError::InvalidFormat(format!(
                    "merge pair {pair:?} references a special token id"
                )));
            }
            let Some(left_bytes) = bpe.vocab.get(&pair.0) else {
                return Err(BPEError::InvalidFormat(format!(
                    "merge pair {pair:?} references unknown left token id {}",
                    pair.0
                )));
            };
            let Some(right_bytes) = bpe.vocab.get(&pair.1) else {
                return Err(BPEError::InvalidFormat(format!(
                    "merge pair {pair:?} references unknown right token id {}",
                    pair.1
                )));
            };
            let mut merged_bytes = Vec::with_capacity(left_bytes.len() + right_bytes.len());
            merged_bytes.extend_from_slice(left_bytes);
            merged_bytes.extend_from_slice(right_bytes);
            if !seen_bytes.insert(merged_bytes) {
                return Err(BPEError::InvalidFormat(format!(
                    "merge id {merged_id} duplicates an existing token byte sequence"
                )));
            }
            bpe.register_merged_token(merged_id, pair);
        }

        Ok(bpe)
    }

    /// Exports mergeable ranks (base bytes `0..=255` and learned merges, excluding special tokens)
    /// in `tiktoken`'s line-delimited `<base64> <rank>` format, sorted by ascending rank.
    pub fn save_tiktoken(&self, path: impl AsRef<Path>) -> Result<(), BPEError> {
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        for (token_bytes, rank) in self.get_mergeable_ranks() {
            let encoded = STANDARD.encode(&token_bytes);
            writeln!(writer, "{encoded} {rank}")?;
        }
        writer.flush()?;
        Ok(())
    }

    /// Loads mergeable ranks from a `tiktoken`-format `<base64> <rank>` file.
    ///
    /// Because `.tiktoken` files store only mergeable token ranks, pass `split_pattern` (defaults
    /// to [`Self::DEFAULT_SPLIT_PATTERN`] when `None`) and any `special_tokens`.
    ///
    /// `fast-bpe-rs` reserves `0..=255` for raw byte values, so the file must contain all 256
    /// single-byte tokens mapped to their identity ranks (`[b] -> b`).
    pub fn load_tiktoken(
        path: impl AsRef<Path>,
        split_pattern: Option<&str>,
        special_tokens: Option<impl IntoIterator<Item = (impl Into<String>, TokenId)>>,
    ) -> Result<Self, BPEError> {
        let mut bpe = Self::new(split_pattern, special_tokens)?;
        let special_ids: HashSet<TokenId> = bpe.special_tokens().into_values().collect();

        let file = File::open(path)?;
        let reader = BufReader::new(file);

        let mut seen_base_bytes = [false; BASE_VOCAB_SIZE as usize];
        let mut seen_ranks = HashSet::new();
        let mut seen_bytes = FxHashSet::default();
        let mut merged_entries: Vec<(TokenId, Vec<u8>)> = Vec::new();

        for (line_idx, line) in reader.lines().enumerate() {
            let line_no = line_idx + 1;
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut parts = trimmed.split_ascii_whitespace();
            let (Some(b64_token), Some(rank_str), None) =
                (parts.next(), parts.next(), parts.next())
            else {
                return Err(BPEError::InvalidFormat(format!(
                    "line {line_no}: expected '<base64> <rank>'"
                )));
            };
            let token_bytes = STANDARD.decode(b64_token).map_err(|err| {
                BPEError::InvalidFormat(format!("line {line_no}: invalid base64 token: {err}"))
            })?;
            if token_bytes.is_empty() {
                return Err(BPEError::InvalidFormat(format!(
                    "line {line_no}: empty token bytes are not allowed"
                )));
            }
            let rank: TokenId = rank_str.parse().map_err(|err| {
                BPEError::InvalidFormat(format!("line {line_no}: invalid rank {rank_str:?}: {err}"))
            })?;
            if !seen_ranks.insert(rank) {
                return Err(BPEError::InvalidFormat(format!(
                    "line {line_no}: duplicate rank {rank}"
                )));
            }
            if !seen_bytes.insert(token_bytes.clone()) {
                return Err(BPEError::InvalidFormat(format!(
                    "line {line_no}: duplicate token bytes for rank {rank}"
                )));
            }

            if rank < BASE_VOCAB_SIZE {
                if token_bytes.len() != 1 || TokenId::from(token_bytes[0]) != rank {
                    return Err(BPEError::InvalidFormat(format!(
                        "line {line_no}: fast-bpe-rs requires identity base byte ranks (expected [{}], got {token_bytes:?} at rank {rank})",
                        rank
                    )));
                }
                seen_base_bytes[rank as usize] = true;
            } else {
                if token_bytes.len() < 2 {
                    return Err(BPEError::InvalidFormat(format!(
                        "line {line_no}: merged token at rank {rank} must have at least 2 bytes"
                    )));
                }
                if special_ids.contains(&rank) {
                    return Err(BPEError::InvalidFormat(format!(
                        "line {line_no}: rank {rank} collides with a configured special token"
                    )));
                }
                merged_entries.push((rank, token_bytes));
            }
        }

        if let Some(missing) = seen_base_bytes.iter().position(|&present| !present) {
            return Err(BPEError::InvalidFormat(format!(
                "missing base byte rank {missing} in tiktoken file"
            )));
        }

        merged_entries.sort_unstable_by_key(|&(rank, _)| rank);
        for (rank, token_bytes) in merged_entries {
            let parts = bpe.encode_bytes_with_merges(&token_bytes);
            if parts.len() != 2 {
                return Err(BPEError::InvalidFormat(format!(
                    "rank {rank} ({token_bytes:?}) cannot be decomposed into two lower-rank tokens (got {} pieces)",
                    parts.len()
                )));
            }
            let pair = (parts[0], parts[1]);
            if bpe.merge_map.contains_key(&pair) {
                return Err(BPEError::InvalidFormat(format!(
                    "rank {rank} reproduces an already registered merge pair {pair:?}"
                )));
            }
            bpe.register_merged_token(rank, pair);
        }

        Ok(bpe)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TempFile {
        path: PathBuf,
    }

    impl TempFile {
        fn new(suffix: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "fast_bpe_rs_test_{}_{}_{}",
                std::process::id(),
                id,
                suffix
            ));
            Self { path }
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    #[test]
    fn json_save_and_load_roundtrip_preserves_pattern_specials_and_merges() {
        let mut bpe = BPE::new(Some(r"(?s).+"), Some([("<pad>", 256), ("<eos>", 900)]))
            .expect("valid config");
        bpe.train(270, ["banana banana bandana", "aaa aaaaa <eos>"]);

        let tmp = TempFile::new("model.json");
        bpe.save(&tmp.path).expect("save should succeed");
        let loaded = BPE::load(&tmp.path).expect("load should succeed");

        assert_eq!(loaded.pattern(), bpe.pattern());
        assert_eq!(loaded.special_tokens(), bpe.special_tokens());
        assert_eq!(loaded.merges(), bpe.merges());
        assert_eq!(loaded.get_mergeable_ranks(), bpe.get_mergeable_ranks());
        assert_eq!(loaded.vocab_size(), bpe.vocab_size());

        let sample = "<pad>banana bandana aaaaa<eos>";
        assert_eq!(loaded.encode(sample), bpe.encode(sample));
        assert_eq!(loaded.decode(loaded.encode(sample)), sample.as_bytes());
    }

    #[test]
    fn json_load_rejects_unsupported_version_and_invalid_merges() {
        let tmp = TempFile::new("bad.json");

        std::fs::write(
            &tmp.path,
            r#"{"version": 99, "split_pattern": ".", "special_tokens": {}, "merges": []}"#,
        )
        .unwrap();
        assert!(matches!(
            BPE::load(&tmp.path),
            Err(BPEError::InvalidFormat(msg)) if msg.contains("unsupported format version")
        ));

        std::fs::write(
            &tmp.path,
            r#"{"version": 1, "split_pattern": ".", "special_tokens": {"<p>": 256}, "merges": [[[97, 98], 256]]}"#,
        )
        .unwrap();
        assert!(matches!(
            BPE::load(&tmp.path),
            Err(BPEError::InvalidFormat(msg)) if msg.contains("collides with a configured special token")
        ));

        std::fs::write(
            &tmp.path,
            r#"{"version": 1, "split_pattern": ".", "special_tokens": {}, "merges": [[[97, 300], 256]]}"#,
        )
        .unwrap();
        assert!(matches!(
            BPE::load(&tmp.path),
            Err(BPEError::InvalidFormat(msg)) if msg.contains("strictly smaller")
        ));
    }

    #[test]
    fn load_missing_file_returns_io_error() {
        let tmp = TempFile::new("missing.json");
        assert!(matches!(BPE::load(&tmp.path), Err(BPEError::Io(_))));
        assert!(matches!(
            BPE::load_tiktoken(&tmp.path, None, None::<Vec<(String, TokenId)>>),
            Err(BPEError::Io(_))
        ));
    }

    #[test]
    fn tiktoken_save_and_load_roundtrip_handles_special_token_gaps() {
        let specials = [("<pad>", 256_u32), ("<eos>", 259_u32)];
        let mut bpe =
            BPE::new(Some(BPE::DEFAULT_SPLIT_PATTERN), Some(specials)).expect("valid config");
        bpe.train(
            290,
            ["the quick brown fox jumps over the lazy dog. the quick fox aaaaa"],
        );

        let tmp = TempFile::new("model.tiktoken");
        bpe.save_tiktoken(&tmp.path)
            .expect("save_tiktoken should succeed");

        let contents = std::fs::read_to_string(&tmp.path).unwrap();
        let lines: Vec<&str> = contents.lines().collect();
        assert_eq!(lines.len(), bpe.get_mergeable_ranks().len());
        assert_eq!(lines[0], "AA== 0");
        assert_eq!(lines[b'a' as usize], "YQ== 97");
        assert!(
            !lines
                .iter()
                .any(|l| l.ends_with(" 256") || l.ends_with(" 259"))
        );

        let loaded = BPE::load_tiktoken(&tmp.path, None, Some(specials))
            .expect("load_tiktoken should succeed");
        assert_eq!(loaded.get_mergeable_ranks(), bpe.get_mergeable_ranks());
        assert_eq!(loaded.merges(), bpe.merges());
        let sample = "<pad>the quick fox aaaaa<eos>";
        assert_eq!(loaded.encode(sample), bpe.encode(sample));
    }

    #[test]
    fn tiktoken_load_rejects_missing_base_byte_non_identity_rank_and_bad_merge() {
        let tmp = TempFile::new("bad.tiktoken");

        // Missing base bytes.
        std::fs::write(&tmp.path, "AA== 0\n").unwrap();
        assert!(matches!(
            BPE::load_tiktoken(&tmp.path, None, None::<Vec<(String, TokenId)>>),
            Err(BPEError::InvalidFormat(msg)) if msg.contains("missing base byte rank")
        ));

        // Non-identity base byte rank.
        let mut buf = String::new();
        for b in 0..256_u32 {
            let val = if b == 0 {
                1_u8
            } else if b == 1 {
                0_u8
            } else {
                b as u8
            };
            buf.push_str(&format!("{} {b}\n", STANDARD.encode([val])));
        }
        std::fs::write(&tmp.path, &buf).unwrap();
        assert!(matches!(
            BPE::load_tiktoken(&tmp.path, None, None::<Vec<(String, TokenId)>>),
            Err(BPEError::InvalidFormat(msg)) if msg.contains("identity base byte ranks")
        ));

        // Non-decomposable 3-byte token without intermediate 2-byte merge.
        let mut valid_base = String::new();
        for b in 0..256_u32 {
            valid_base.push_str(&format!("{} {b}\n", STANDARD.encode([b as u8])));
        }
        valid_base.push_str(&format!("{} 256\n", STANDARD.encode(b"abc")));
        std::fs::write(&tmp.path, &valid_base).unwrap();
        assert!(matches!(
            BPE::load_tiktoken(&tmp.path, None, None::<Vec<(String, TokenId)>>),
            Err(BPEError::InvalidFormat(msg)) if msg.contains("cannot be decomposed")
        ));
    }
}
