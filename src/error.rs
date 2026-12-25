use crate::types::{BASE_VOCAB_SIZE, TokenId};
use std::fmt;

/// Errors that can occur while constructing, loading, or saving a [`crate::BPE`] instance.
#[derive(Debug)]
pub enum BPEError {
    /// The caller supplied an invalid regex for splitting documents into chunks.
    InvalidSplitRegex(Box<fancy_regex::Error>),
    /// A special token attempted to reuse an id reserved for raw byte values.
    SpecialTokenIdOverlapsBaseVocab { token: String, token_id: TokenId },
    /// Two different special tokens were assigned the same token id.
    DuplicateSpecialTokenId { token_id: TokenId },
    /// An I/O error occurred while reading or writing a serialized tokenizer file.
    Io(std::io::Error),
    /// A serialized tokenizer file had an unsupported version, syntax error, or invalid vocabulary.
    InvalidFormat(String),
}

impl fmt::Display for BPEError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSplitRegex(err) => write!(f, "invalid split regex: {err}"),
            Self::SpecialTokenIdOverlapsBaseVocab { token, token_id } => write!(
                f,
                "special token {token:?} uses reserved token id {token_id}; special token ids must be >= {BASE_VOCAB_SIZE}"
            ),
            Self::DuplicateSpecialTokenId { token_id } => {
                write!(f, "special token id {token_id} is assigned more than once")
            }
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::InvalidFormat(msg) => write!(f, "invalid tokenizer format: {msg}"),
        }
    }
}

impl std::error::Error for BPEError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidSplitRegex(err) => Some(err.as_ref()),
            Self::Io(err) => Some(err),
            Self::SpecialTokenIdOverlapsBaseVocab { .. }
            | Self::DuplicateSpecialTokenId { .. }
            | Self::InvalidFormat(_) => None,
        }
    }
}

impl From<fancy_regex::Error> for BPEError {
    fn from(value: fancy_regex::Error) -> Self {
        Self::InvalidSplitRegex(Box::new(value))
    }
}

impl From<std::io::Error> for BPEError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}
