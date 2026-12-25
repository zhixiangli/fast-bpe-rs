use crate::bpe::{AllowedSpecial, BPE};
use crate::error::BPEError;
use crate::types::TokenId;
use pyo3::exceptions::{PyTypeError, PyUnicodeDecodeError, PyValueError};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;
use pyo3::types::{PyBytes, PyDict, PyFrozenSet, PySet, PyString, PyType};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;

#[cfg(feature = "arrow")]
use arrow::array::{Array, ArrayRef, AsArray, make_array};
#[cfg(feature = "arrow")]
use arrow::datatypes::DataType;
#[cfg(feature = "arrow")]
use arrow::pyarrow::FromPyArrow;

fn bpe_error_to_py(err: BPEError) -> PyErr {
    match err {
        BPEError::Io(io_err) => PyErr::from(io_err),
        other => PyValueError::new_err(other.to_string()),
    }
}

fn parse_allowed_special(
    py: Python<'_>,
    value: Option<&Bound<'_, PyAny>>,
) -> PyResult<AllowedSpecial> {
    let Some(obj) = value else {
        return Ok(AllowedSpecial::All);
    };
    if let Ok(text) = obj.cast::<PyString>() {
        return match text.to_str()? {
            "all" => Ok(AllowedSpecial::All),
            "none" => Ok(AllowedSpecial::None),
            _ => Err(PyValueError::new_err(
                "allowed_special must be 'all', 'none', or a set of strings",
            )),
        };
    }
    if obj.is_instance_of::<PySet>() || obj.is_instance_of::<PyFrozenSet>() {
        return Ok(AllowedSpecial::Only(obj.extract::<HashSet<String>>()?));
    }
    let abc_set = py.import("collections.abc")?.getattr("Set")?;
    if obj.is_instance(&abc_set)? {
        let mut allowed = HashSet::new();
        for item in obj.try_iter()? {
            allowed.insert(item?.extract::<String>()?);
        }
        return Ok(AllowedSpecial::Only(allowed));
    }
    Err(PyTypeError::new_err(
        "allowed_special must be 'all', 'none', or a set of strings",
    ))
}

/// Thin PyO3 wrapper that exposes [`BPE`] to Python callers.
#[pyclass(name = "BPE")]
pub struct PyBPE {
    /// Pure-Rust implementation that does the actual work.
    inner: BPE,
}

impl PyBPE {
    fn train_from_docs<'a>(&mut self, vocab_size: TokenId, docs: impl Iterator<Item = &'a str>) {
        self.inner.train(vocab_size, docs);
    }
}

#[pymethods]
impl PyBPE {
    /// Default GPT-style split regex that preserves whitespace.
    #[classattr]
    const DEFAULT_SPLIT_PATTERN: &'static str = BPE::DEFAULT_SPLIT_PATTERN;

    /// Creates a Python-facing BPE model and translates construction errors into `ValueError`.
    ///
    /// When `split_pattern` is omitted or `None`, `BPE.DEFAULT_SPLIT_PATTERN` is used.
    #[new]
    #[pyo3(signature = (split_pattern=None, special_tokens=None))]
    fn py_new(
        split_pattern: Option<&str>,
        special_tokens: Option<HashMap<String, TokenId>>,
    ) -> PyResult<Self> {
        let inner = BPE::new(split_pattern, special_tokens).map_err(bpe_error_to_py)?;
        Ok(Self { inner })
    }

    /// Trains the model in place from Python strings without copying each document into Rust-owned `String`s.
    ///
    /// `PyBackedStr` keeps references to Python-owned immutable `str` objects so the Rust trainer can
    /// read the corpus directly, then `detach` releases the GIL while heavy work runs in Rust.
    fn train(&mut self, py: Python<'_>, vocab_size: TokenId, docs: Vec<PyBackedStr>) {
        py.detach(|| self.train_from_docs(vocab_size, docs.iter().map(PyBackedStr::as_str)));
    }

    /// Trains the model from a PyArrow `Array` or `ChunkedArray` of strings.
    ///
    /// Arrow buffers are accessed with zero copy — gigabytes of text pass from
    /// Python to Rust without serialisation or duplication.
    #[cfg(feature = "arrow")]
    fn train_arrow(
        &mut self,
        py: Python<'_>,
        vocab_size: TokenId,
        arrow_data: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        // Extract ArrayRef(s) from PyArrow Array or ChunkedArray.
        let arrays: Vec<ArrayRef> = if arrow_data.hasattr("chunks")? {
            let py_chunks = arrow_data.getattr("chunks")?;
            let n: usize = py_chunks.len()?;
            let mut v = Vec::with_capacity(n);
            for i in 0..n {
                let data = arrow::array::ArrayData::from_pyarrow_bound(&py_chunks.get_item(i)?)?;
                v.push(make_array(data));
            }
            v
        } else {
            let data = arrow::array::ArrayData::from_pyarrow_bound(arrow_data)?;
            vec![make_array(data)]
        };

        // Validate data types BEFORE dropping the GIL, so we can return a Python exception.
        for array in &arrays {
            match array.data_type() {
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {}
                other => {
                    return Err(PyValueError::new_err(format!(
                        "expected a string array, got {other}"
                    )));
                }
            }
        }

        // Move the `ArrayRef`s into the detached thread and build a lazy iterator.
        py.detach(move || {
            let docs = arrays
                .iter()
                .flat_map(|array| -> Box<dyn Iterator<Item = &str>> {
                    // .iter() yields Option<&str>, and .flatten() seamlessly skips the nulls.
                    let non_null: Box<dyn Iterator<Item = &str>> = match array.data_type() {
                        DataType::Utf8 => Box::new(array.as_string::<i32>().iter().flatten()),
                        DataType::LargeUtf8 => Box::new(array.as_string::<i64>().iter().flatten()),
                        DataType::Utf8View => Box::new(array.as_string_view().iter().flatten()),
                        _ => unreachable!("Array types were pre-validated"),
                    };
                    Box::new(non_null.filter(|s| !s.trim().is_empty()))
                });

            self.inner.train(vocab_size, docs);
        });

        Ok(())
    }

    /// Encodes a string into token ids while releasing the GIL.
    #[pyo3(signature = (doc, allowed_special=None))]
    fn encode(
        &self,
        py: Python<'_>,
        doc: &str,
        allowed_special: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<TokenId>> {
        let allowed = parse_allowed_special(py, allowed_special)?;
        Ok(py.detach(|| self.inner.encode_with_special(doc, &allowed)))
    }

    /// Encodes a string as ordinary text, ignoring all special tokens, while releasing the GIL.
    fn encode_ordinary(&self, py: Python<'_>, doc: &str) -> Vec<TokenId> {
        py.detach(|| self.inner.encode_ordinary(doc))
    }

    /// Encodes a sequence of strings in parallel using Rayon while releasing the GIL.
    #[pyo3(signature = (docs, allowed_special=None))]
    fn encode_batch(
        &self,
        py: Python<'_>,
        docs: Vec<PyBackedStr>,
        allowed_special: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<Vec<TokenId>>> {
        let allowed = parse_allowed_special(py, allowed_special)?;
        Ok(py.detach(|| self.inner.encode_batch_with_special(&docs, &allowed)))
    }

    /// Encodes a sequence of strings as ordinary text in parallel using Rayon while releasing the GIL.
    fn encode_ordinary_batch(&self, py: Python<'_>, docs: Vec<PyBackedStr>) -> Vec<Vec<TokenId>> {
        py.detach(|| self.inner.encode_ordinary_batch(&docs))
    }

    /// Returns the regex pattern source used to split regular text into chunks.
    fn pattern(&self) -> &str {
        self.inner.pattern()
    }

    /// Returns the total vocabulary size (base bytes, learned merges, and special tokens).
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    /// Returns configured special tokens mapped to their assigned IDs.
    fn special_tokens(&self) -> BTreeMap<String, TokenId> {
        self.inner.special_tokens()
    }

    /// Returns learned merges as `((left_id, right_id), merged_id)` ordered by `merged_id`.
    fn merges(&self) -> Vec<((TokenId, TokenId), TokenId)> {
        self.inner.merges()
    }

    /// Returns `tiktoken`-compatible `dict[bytes, int]` mergeable ranks (excluding special tokens),
    /// inserted in ascending rank order.
    fn get_mergeable_ranks<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let ranks = self.inner.get_mergeable_ranks();
        let dict = PyDict::new(py);
        for (token_bytes, rank) in ranks {
            dict.set_item(PyBytes::new(py, &token_bytes), rank)?;
        }
        Ok(dict)
    }

    /// Saves the complete tokenizer state (pattern, special tokens, merges) as JSON.
    fn save(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        py.detach(|| self.inner.save(path)).map_err(bpe_error_to_py)
    }

    /// Loads a tokenizer previously saved with `save()`.
    #[classmethod]
    fn load(_cls: &Bound<'_, PyType>, py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        let inner = py.detach(|| BPE::load(path)).map_err(bpe_error_to_py)?;
        Ok(Self { inner })
    }

    /// Exports mergeable ranks in `tiktoken` base64 line format (excluding special tokens).
    fn save_tiktoken(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        py.detach(|| self.inner.save_tiktoken(path))
            .map_err(bpe_error_to_py)
    }

    /// Loads mergeable ranks from a `tiktoken` base64 file.
    #[classmethod]
    #[pyo3(signature = (path, split_pattern=None, special_tokens=None))]
    fn load_tiktoken(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        path: PathBuf,
        split_pattern: Option<&str>,
        special_tokens: Option<HashMap<String, TokenId>>,
    ) -> PyResult<Self> {
        let inner = py
            .detach(|| BPE::load_tiktoken(path, split_pattern, special_tokens))
            .map_err(bpe_error_to_py)?;
        Ok(Self { inner })
    }

    /// Decodes token ids into raw Python `bytes`.
    fn decode<'py>(&self, py: Python<'py>, token_ids: Vec<TokenId>) -> Bound<'py, PyBytes> {
        let bytes = self.inner.decode(token_ids);
        PyBytes::new(py, &bytes)
    }

    /// Decodes token ids into a Python `str`, surfacing UTF-8 errors when bytes are invalid text.
    fn decode_to_string<'py>(
        &self,
        py: Python<'py>,
        token_ids: Vec<TokenId>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let bytes = self.inner.decode(token_ids);
        match String::from_utf8(bytes) {
            Ok(text) => Ok(text.into_pyobject(py)?.into_any()),
            Err(err) => {
                let utf8_err = err.utf8_error();
                Err(PyUnicodeDecodeError::new_utf8(py, err.as_bytes(), utf8_err)?.into())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ensures the embedded Python interpreter is initialized before using PyO3 APIs.
    fn prepare_python() {
        Python::initialize();
    }

    #[test]
    fn py_new_defaults_to_default_split_pattern_when_none() {
        let bpe = PyBPE::py_new(None, None).expect("default pattern should construct");
        assert_eq!(bpe.pattern(), BPE::DEFAULT_SPLIT_PATTERN);
    }

    #[test]
    fn py_new_returns_value_error_for_invalid_regex() {
        let err = match PyBPE::py_new(Some("("), None) {
            Ok(_) => panic!("invalid regex should fail"),
            Err(err) => err,
        };
        prepare_python();
        Python::attach(|py| {
            assert!(err.is_instance_of::<PyValueError>(py));
            assert!(
                err.to_string().contains("invalid split regex"),
                "unexpected error message: {err}"
            );
        });
    }

    #[test]
    fn py_new_returns_value_error_for_invalid_special_token_ids() {
        let err = match PyBPE::py_new(
            Some("(?s).+"),
            Some(HashMap::from([("<pad>".to_owned(), 42)])),
        ) {
            Ok(_) => panic!("special token ids in the base vocabulary should fail"),
            Err(err) => err,
        };
        prepare_python();
        Python::attach(|py| {
            assert!(err.is_instance_of::<PyValueError>(py));
            assert!(err.to_string().contains("must be >= 256"));
        });
    }

    #[test]
    fn python_wrapper_trains_encodes_and_decodes() {
        let mut bpe = PyBPE::py_new(Some("(?s).+"), None).expect("valid regex should construct");
        bpe.train_from_docs(257, ["abab"].into_iter());

        prepare_python();
        Python::attach(|py| {
            assert_eq!(
                bpe.encode(py, "abab", None).expect("encode should succeed"),
                vec![256, 256]
            );
            let decoded = bpe.decode(py, vec![256, 256]);
            assert_eq!(decoded.as_bytes(), b"abab");

            let text = bpe
                .decode_to_string(py, vec![256, 256])
                .expect("valid utf-8 should decode to string");
            let py_str = text
                .cast::<PyString>()
                .expect("decoded text should be a string");
            assert_eq!(
                py_str.to_str().expect("python string should be utf-8"),
                "abab"
            );
        });
    }

    #[test]
    fn python_wrapper_supports_special_tokens() {
        let mut bpe = PyBPE::py_new(
            Some("(?s).+"),
            Some(HashMap::from([
                ("<pad>".to_owned(), 600),
                ("<eos>".to_owned(), 601),
            ])),
        )
        .expect("valid regex should construct");
        bpe.train_from_docs(605, ["a<pad>a"].into_iter());

        prepare_python();
        Python::attach(|py| {
            assert_eq!(
                bpe.encode(py, "a<pad><eos>a", None)
                    .expect("encode should succeed"),
                vec![b'a' as u32, 600, 601, b'a' as u32]
            );
            let decoded = bpe.decode(py, vec![600, 601]);
            assert_eq!(decoded.as_bytes(), b"<pad><eos>");
        });
    }

    #[test]
    fn decode_to_string_surfaces_unicode_decode_errors() {
        let mut bpe = PyBPE::py_new(Some("(?s).+"), None).expect("valid regex should construct");
        bpe.train_from_docs(257, ["éa"].into_iter());

        prepare_python();
        Python::attach(|py| {
            let err = bpe
                .decode_to_string(py, vec![256, b'a' as u32])
                .expect_err("invalid utf-8 should raise");
            assert!(err.is_instance_of::<PyUnicodeDecodeError>(py));
        });
    }
}
