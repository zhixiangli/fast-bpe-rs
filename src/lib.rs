//! Fast byte-level Byte Pair Encoding (BPE) tokenizer trainer and encoder.
//!
//! By default, `fast-bpe-rs` builds as a pure-Rust library with no Python dependency and without
//! registering a global allocator, making it safe to embed in downstream Rust crates and binaries.
//!
//! # Quick Start
//!
//! ```rust
//! use fast_bpe_rs::BPE;
//!
//! let mut bpe = BPE::default();
//! bpe.train(258, ["banana banana", "banana split"]);
//!
//! let ids = bpe.encode("banana");
//! assert_eq!(bpe.decode(ids), b"banana");
//! ```
//!
//! # Split Patterns and Special Tokens
//!
//! Pass `None` to [`BPE::new`] (or call [`BPE::default`]) to use [`BPE::DEFAULT_SPLIT_PATTERN`],
//! a GPT-style regex that preserves whitespace. Special tokens are matched literally (longest
//! match first), require unique IDs `>= 256`, and never merge with surrounding text:
//!
//! ```rust
//! use fast_bpe_rs::BPE;
//!
//! let bpe = BPE::new(Some(r"(?s).+"), Some([("<eos>", 900_u32)]))
//!     .expect("valid configuration");
//! assert_eq!(bpe.encode("hi<eos>"), vec![b'h' as u32, b'i' as u32, 900]);
//! ```
//!
//! # Persistence, Export, and Batch Encoding
//!
//! - Use [`BPE::save`] / [`BPE::load`] for complete versioned JSON serialization (split pattern,
//!   special tokens, and learned merges).
//! - Use [`BPE::save_tiktoken`] / [`BPE::load_tiktoken`] and [`BPE::get_mergeable_ranks`] for
//!   `tiktoken`-compatible base64/rank export (excluding special tokens).
//! - Use [`BPE::encode_ordinary`], [`BPE::encode_with_special`] (with [`AllowedSpecial`]), and
//!   Rayon-backed [`BPE::encode_batch`] / [`BPE::encode_ordinary_batch`] /
//!   [`BPE::encode_batch_with_special`] for multi-document encoding.
//!
//! # Cargo Features
//!
//! - `python`: Enables the PyO3 bindings (`PyBPE` and the `fast_bpe_rs` extension module) and
//!   `pyo3-log`. Disabled by default.
//! - `mimalloc`: Registers `mimalloc` (v3) as `#[global_allocator]`. Disabled by default so
//!   downstream Rust consumers keep control of their allocator; enabled for Python wheels via
//!   `pyproject.toml`.
//! - `arrow`: Enables zero-copy PyArrow `Array` / `ChunkedArray` training (`train_arrow`). Implies
//!   `python`. Disabled by default.

mod bpe;
mod codec;
mod error;
mod merge_candidate_buckets;
mod merge_sequence;
mod persistence;
#[cfg(feature = "python")]
mod python;
mod types;

pub use crate::bpe::{AllowedSpecial, BPE};
pub use crate::error::BPEError;
#[cfg(feature = "python")]
pub use crate::python::PyBPE;

#[cfg(feature = "mimalloc")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// Registers the `fast_bpe_rs` Python module and exposes the `BPE` class.
#[cfg(feature = "python")]
#[pyo3::pymodule]
fn fast_bpe_rs(
    _py: pyo3::Python<'_>,
    module: &pyo3::Bound<'_, pyo3::types::PyModule>,
) -> pyo3::PyResult<()> {
    use pyo3::types::PyModuleMethods;

    let _ = pyo3_log::try_init();
    module.add_class::<PyBPE>()?;
    module.add("DEFAULT_SPLIT_PATTERN", BPE::DEFAULT_SPLIT_PATTERN)?;
    Ok(())
}

#[cfg(all(not(feature = "python"), doctest))]
/// ```compile_fail,E0432
/// use fast_bpe_rs::PyBPE;
/// ```
#[allow(dead_code)]
fn _pybpe_is_not_exported_without_python_feature() {}

#[cfg(all(test, feature = "python"))]
mod tests {
    use super::*;
    use pyo3::prelude::*;

    /// Ensures the embedded Python interpreter is initialized before using PyO3 APIs.
    fn prepare_python() {
        Python::initialize();
    }

    #[test]
    fn module_registration_exports_bpe_class() {
        prepare_python();
        Python::attach(|py| -> PyResult<()> {
            let module = PyModule::new(py, "fast_bpe_rs")?;
            fast_bpe_rs(py, &module)?;

            let exported = module.getattr("BPE")?;
            assert_eq!(exported.getattr("__name__")?.extract::<&str>()?, "BPE");
            assert_eq!(
                module.getattr("DEFAULT_SPLIT_PATTERN")?.extract::<&str>()?,
                BPE::DEFAULT_SPLIT_PATTERN
            );
            Ok(())
        })
        .expect("module should register the Python BPE class");
    }
}
