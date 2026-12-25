# fast-bpe-rs

[![CI](https://github.com/zhixiangli/fast-bpe-rs/workflows/CI/badge.svg)](https://github.com/zhixiangli/fast-bpe-rs/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/fast-bpe-rs)](https://pypi.org/project/fast-bpe-rs/)
[![crates.io](https://img.shields.io/crates/v/fast-bpe-rs)](https://crates.io/crates/fast-bpe-rs)
[![docs.rs](https://img.shields.io/docsrs/fast-bpe-rs)](https://docs.rs/fast-bpe-rs)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://pypi.org/project/fast-bpe-rs/)
[![Rust 1.85+](https://img.shields.io/badge/rust-1.85%2B-orange)](https://crates.io/crates/fast-bpe-rs)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

English | [中文](README_zh.md)

fast-bpe-rs is an Apache-2.0 Rust and Python library for byte-level Byte Pair Encoding (BPE) tokenizer training and tokenization, with zero-copy PyArrow string input and caller-defined special tokens.

The repository currently exposes:

- a Rust `BPE` type via `fast_bpe_rs::BPE`
- a Python `BPE` class via `from fast_bpe_rs import BPE`
- training from Python strings with `train(...)`
- training from PyArrow string arrays with `train_arrow(...)`
- `encode(...)`, `decode(...)`, and `decode_to_string(...)`
- caller-defined special tokens with fixed token IDs

It does not currently expose a save/load or merge-export API.

## Requirements

- Python `>= 3.10`
- Rust `>= 1.85`

## Install

Install the Python package:

```bash
pip install fast-bpe-rs
```

If you want to use `train_arrow(...)`, install the Arrow extra so `pyarrow` is available:

```bash
pip install "fast-bpe-rs[arrow]"
```

If you want to use the Rust crate directly:

```bash
cargo add fast-bpe-rs
```

## Python Quick Start

`fast-bpe-rs` is published on PyPI as `fast-bpe-rs`, while the Python import name is `fast_bpe_rs`.

```python
from fast_bpe_rs import BPE

bpe = BPE(r"(?s).+")
bpe.train(258, ["banana banana"])

ids = bpe.encode("banana banana")
raw = bpe.decode(ids)
text = bpe.decode_to_string(ids)

print(ids)   # [257, 256, 97, 32, 257, 256, 97]
print(raw)   # b'banana banana'
print(text)  # banana banana
```

Here token `256` is the learned merge `b'an'` (ties break by lexicographically smallest `(left_id, right_id)`) and `257` is `b'ban'`.

## Split Patterns

In Python, `split_pattern` is required. Each regex match becomes its own chunk, and merges never cross chunk boundaries.

Common choices:

- `r"(?s).+"`: treat each input string as one mergeable chunk
- `r"\S+"`: keep merges inside non-whitespace spans (drops unmatched whitespace; see warning below)
- a GPT-style pattern: closer to common tokenizer behavior for natural language while preserving whitespace

> **Warning:** `fast-bpe-rs` only encodes substrings matched by `split_pattern`. With `r"\S+"`, unmatched whitespace characters (spaces, tabs, and newlines) are silently dropped during encoding. For example, `"go stop go"` encoded with `BPE(r"\S+")` decodes to `b'gostopgo'`. Use a pattern that also matches whitespace (such as `r"(?s).+"` or the GPT-style pattern below) if you need lossless round-tripping.

Example GPT-style pattern:

```python
GPT_SPLIT_PATTERN = (
    r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+"
    r"| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"
)

bpe = BPE(GPT_SPLIT_PATTERN)
```

The Rust API exposes this same pattern as `BPE::DEFAULT_SPLIT_PATTERN` and uses it by default in `BPE::default()` and `BPE::new(None, ...)`.

## Special Tokens

Special tokens are matched literally (longest match first) and keep the exact IDs you assign them.

```python
from fast_bpe_rs import BPE

bpe = BPE(
    r"(?s).+",
    {
        "<pad>": 900,
        "<eos>": 901,
    },
)

bpe.train(905, ["a<pad>a", "<pad><eos><pad>"])
ids = bpe.encode("a<pad><eos>a")

print(ids)                     # [97, 900, 901, 97]
print(bpe.decode([900, 901]))  # b'<pad><eos>'
```

Rules enforced by the code:

- special token IDs must be unique
- special token IDs must be `>= 256`
- learned merge IDs in `256..vocab_size` skip reserved special token IDs
- special tokens do not merge with surrounding text
- special tokens do not merge with each other

## Training from PyArrow

The Python bindings can train directly from a PyArrow string `Array` or `ChunkedArray`.

```python
import pyarrow as pa
from fast_bpe_rs import BPE

bpe = BPE(r"(?s).+")
docs = pa.array(["hello world", "hello there", "hello again"])

bpe.train_arrow(257, docs)
print(bpe.encode("hello world"))  # [256, 108, 108, 111, 32, 119, 111, 114, 108, 100]
```

Behavior to know:

- `train_arrow(...)` accepts `string` (`Utf8`), `large_string` (`LargeUtf8`), and `string_view` (`Utf8View`) Arrow `Array` and `ChunkedArray` inputs
- null entries are skipped
- whitespace-only strings are skipped
- Arrow buffers are read without copying the text into Python-owned `str` objects first, and the Python GIL is released while training runs in Rust
- Parquet text columns can be passed after loading them into memory (for example, `pyarrow.parquet.read_table(path, columns=["text"])["text"]`)

## Rust Quick Start

```rust
use fast_bpe_rs::BPE;

let mut bpe = BPE::default();
bpe.train(257, ["banana banana"]);

let ids = bpe.encode("banana banana");
let bytes = bpe.decode(ids);

assert_eq!(bytes, b"banana banana");
```

If you want a custom split pattern or special tokens in Rust:

```rust
use fast_bpe_rs::BPE;

let mut bpe = BPE::new(
    Some(r"\S+"),
    Some([("<pad>", 900_u32), ("<eos>", 901_u32)]),
)
.expect("valid config");
```

## Public API

Python:

- `BPE(split_pattern, special_tokens=None)`
- `train(vocab_size, docs)`
- `train_arrow(vocab_size, arrow_data)`
- `encode(text) -> list[int]`
- `decode(token_ids) -> bytes`
- `decode_to_string(token_ids) -> str`

Rust:

- `BPE::default()`
- `BPE::new(split_pattern, special_tokens) -> Result<BPE, BPEError>`
- `BPE::train(vocab_size, docs)`
- `BPE::encode(text) -> Vec<u32>`
- `BPE::decode(token_ids) -> Vec<u8>`

## Behavior Notes

- The base vocabulary is the raw byte range `0..=255`.
- `decode(...)` silently skips unknown token IDs.
- `decode_to_string(...)` raises `UnicodeDecodeError` if the decoded bytes are not valid UTF-8.
- Calling `train(...)` or `train_arrow(...)` again replaces previously learned merges while keeping the byte vocabulary and configured special tokens.

## Why It Is Fast

Compared with a textbook BPE trainer, `fast-bpe-rs` avoids repeated full-corpus rescans during training.

| Bottleneck | Naive approach | `fast-bpe-rs` |
| --- | --- | --- |
| Best-pair lookup | Recount or rescan every round | Frequency buckets for the current best pair |
| Applying a merge | Rewrite token arrays | In-place splice in a sparse linked structure |
| Pair-count updates | Rebuild counts from scratch | Update only neighboring pairs touched by the merge |
| Repeated chunks | Process each copy independently | Deduplicate chunks and weight them by frequency |
| Initial counting | Often sequential | Parallelized with Rayon |

At a high level, training is `O(N)` setup plus local `O(k)` updates per learned merge, rather than repeated `O(N)` full rescans.

## Comparison

Feature comparison against common BPE libraries (reflecting `fast-bpe-rs` `v0.6.1`):

| Library | License | Primary language | BPE training | Zero-copy PyArrow input | Save/load or export | Best fit |
| --- | --- | --- | --- | --- | --- | --- |
| **fast-bpe-rs** (`v0.6.1`) | Apache-2.0 | Rust (Python via PyO3) | Yes (byte-level, Rayon) | Yes (`train_arrow`, `Array` / `ChunkedArray`) | No (tracked in Issues) | In-memory byte-level BPE training from Python strings or PyArrow arrays |
| [openai/tiktoken](https://github.com/openai/tiktoken) | MIT | Rust + Python | No (inference-only public API) | No | Loads `.tiktoken` / `mergeable_ranks` | Fast inference with OpenAI or exported `mergeable_ranks` vocabularies |
| [huggingface/tokenizers](https://github.com/huggingface/tokenizers) | Apache-2.0 | Rust (Python, Node.js, WASM) | `0.23`: yes (plus WordPiece, Unigram, WordLevel); `v1.0.x`: no Python training yet (pin `0.23` to train, then load saved `tokenizer.json` in `v1`; unstable Rust `tk-train` crate; JS training undecided) | No (`0.23` takes files or Python string iterators) | Yes (`tokenizer.json`; loading standalone `vocab.json`/`merges.txt` via `from_file` is `0.23`-only; `v1` uses `tokenizer.json` or passes vocab/merges to the Python model constructor) | Full tokenizer pipelines and the Hugging Face ecosystem |
| [karpathy/rustbpe](https://github.com/karpathy/rustbpe) | MIT | Rust (Python via PyO3) | Yes (byte-level, Rayon) | No (Python string iterators) | Yes (`get_mergeable_ranks` / `get_pattern` for `tiktoken`) | Training a GPT-style BPE tokenizer and exporting directly to `tiktoken` |
| [karpathy/minbpe](https://github.com/karpathy/minbpe) | MIT | Python | Yes (byte-level, single-threaded) | No | Yes (`.model` / `.vocab` files) | Learning and experimenting with BPE in pure Python |
| [github/rust-gems](https://github.com/github/rust-gems) (`bpe`) | MIT | Rust | No (inference / chunking) | No | Yes (`serde` serialize/deserialize) | Pure-Rust BPE encoding, counting, and document chunking |

## When NOT to Use / Limitations

- **No save/load or `tiktoken` merge export yet** (tracked in [Issues](https://github.com/zhixiangli/fast-bpe-rs/issues)). Trained merges stay only in memory on the `BPE` instance today.
- **No comparative benchmark numbers yet** (tracked in [Issues](https://github.com/zhixiangli/fast-bpe-rs/issues)). This repository does not currently publish measured throughput or memory comparisons against other tokenizers.
- **Single-document `encode()` targets correctness over maximum inference throughput.** There is currently no `encode_batch` API, and `encode()` runs on one string at a time (without releasing the Python GIL, and recompiling the split regex on each call).
- **The Rust crate currently enables `pyo3` and `mimalloc` unconditionally** (tracked in [Issues](https://github.com/zhixiangli/fast-bpe-rs/issues)). `Cargo.toml` pulls in `pyo3` and `pyo3-log` without a feature gate, and `src/lib.rs` registers `mimalloc` as the global allocator (`#[global_allocator]`), which can conflict with downstream Rust binaries.
- **No WordPiece, Unigram, or SentencePiece support.** Only byte-level BPE is implemented.

## FAQ

### Does it support `tiktoken` export?

Not yet (as of `v0.6.1`). `fast-bpe-rs` does not currently expose `mergeable_ranks`, a save/load API, or `.tiktoken` export. Persistence and export are tracked in [Issues](https://github.com/zhixiangli/fast-bpe-rs/issues).

### Can I train from PyArrow or Parquet?

Yes, for in-memory PyArrow string columns. Install `fast-bpe-rs[arrow]` and pass a PyArrow `Array` or `ChunkedArray` of type `string`, `large_string`, or `string_view` to `train_arrow(vocab_size, arrow_data)`. For Parquet files, read the text column with `pyarrow.parquet.read_table(path, columns=["text"])["text"]` and pass it to `train_arrow(...)`. Streaming `RecordBatchReader` input is not supported yet.

### Why is the import name `fast_bpe_rs`?

Python module names cannot contain hyphens. The package is distributed as `fast-bpe-rs` on PyPI and crates.io, while the importable Python module and Rust crate name is `fast_bpe_rs`.

### Does `r"\S+"` keep spaces?

No. `fast-bpe-rs` only encodes substrings matched by `split_pattern`, so unmatched characters (including spaces, tabs, and newlines when using `r"\S+"`) are silently dropped. For example, encoding `"go stop go"` with `BPE(r"\S+")` decodes to `b'gostopgo'`. Use a pattern that matches whitespace too (such as `r"(?s).+"` or the GPT-style pattern above) for lossless round-tripping.

### How do special token IDs work?

Pass a `{token: token_id}` mapping when constructing `BPE`. Every ID must be unique and `>= 256` so `0..=255` remains reserved for raw bytes. During training, learned merges are assigned IDs from `256` up to `vocab_size - 1`, skipping any reserved special token IDs. Special tokens are matched literally (longest match first), keep their exact assigned IDs, and never merge with surrounding text or with each other.

## Repository Notes

This repository also includes:

- `python/tests/` for Python binding and parity tests
- `python/train_hf_dataset.py` for timing training on a few supported Hugging Face datasets

## Links & License

- PyPI: [https://pypi.org/project/fast-bpe-rs/](https://pypi.org/project/fast-bpe-rs/)
- crates.io: [https://crates.io/crates/fast-bpe-rs](https://crates.io/crates/fast-bpe-rs)
- docs.rs: [https://docs.rs/fast-bpe-rs](https://docs.rs/fast-bpe-rs)
- Contributing: [CONTRIBUTING.md](CONTRIBUTING.md)
- Changelog: [CHANGELOG.md](CHANGELOG.md)
- Author / more projects: [https://github.com/zhixiangli](https://github.com/zhixiangli)
- License: [Apache-2.0](LICENSE)
