# fast-bpe-rs

[![CI](https://github.com/zhixiangli/fast-bpe-rs/workflows/CI/badge.svg)](https://github.com/zhixiangli/fast-bpe-rs/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/fast-bpe-rs)](https://pypi.org/project/fast-bpe-rs/)
[![crates.io](https://img.shields.io/crates/v/fast-bpe-rs)](https://crates.io/crates/fast-bpe-rs)
[![docs.rs](https://img.shields.io/docsrs/fast-bpe-rs)](https://docs.rs/fast-bpe-rs)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://pypi.org/project/fast-bpe-rs/)
[![Rust 1.85+](https://img.shields.io/badge/rust-1.85%2B-orange)](https://crates.io/crates/fast-bpe-rs)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

English | [中文](README_zh.md)

fast-bpe-rs is an Apache-2.0 Rust and Python library for byte-level Byte Pair Encoding (BPE) tokenizer training and tokenization, with zero-copy PyArrow string input, `tiktoken`-compatible merge export, and caller-defined special tokens.

The repository exposes:

- a pure-Rust `BPE` type via `fast_bpe_rs::BPE` (no Python dependency or global allocator by default)
- a typed Python `BPE` class via `from fast_bpe_rs import BPE` (with `fast_bpe_rs.pyi` and `py.typed`)
- training from Python strings with `train(...)` and from PyArrow string arrays with `train_arrow(...)`
- `encode(...)` (with `allowed_special`), `encode_ordinary(...)`, parallel `encode_batch(...)` / `encode_ordinary_batch(...)`, `decode(...)`, and `decode_to_string(...)`
- caller-defined special tokens with fixed token IDs
- inspection, versioned JSON `save(...)` / `load(...)`, and `tiktoken`-compatible `get_mergeable_ranks()`, `save_tiktoken(...)`, and `load_tiktoken(...)`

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

In Python, `split_pattern` is optional and defaults to `BPE.DEFAULT_SPLIT_PATTERN` (also exported as `fast_bpe_rs.DEFAULT_SPLIT_PATTERN`) when omitted or `None`. Each regex match becomes its own chunk, and merges never cross chunk boundaries.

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

## Persistence and `tiktoken` Export

Save and reload the full tokenizer (split pattern, special tokens, and learned merges) as versioned JSON:

```python
from fast_bpe_rs import BPE

bpe = BPE(special_tokens={"<|eos|>": 500})
bpe.train(300, ["hello world " * 10])
bpe.save("tokenizer.json")
reloaded = BPE.load("tokenizer.json")
```

Export mergeable ranks directly to `tiktoken` (special tokens are kept separate):

```python
import tiktoken

enc = tiktoken.Encoding(
    name="custom",
    pat_str=bpe.pattern(),
    mergeable_ranks=bpe.get_mergeable_ranks(),
    special_tokens=bpe.special_tokens(),
)

# Or write/read the standard base64 .tiktoken line format:
bpe.save_tiktoken("tokenizer.tiktoken")
from_tiktoken = BPE.load_tiktoken("tokenizer.tiktoken", special_tokens={"<|eos|>": 500})
```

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

By default, the Rust crate enables no optional features (pure Rust, no Python dependency, and no `#[global_allocator]`). Optional Cargo features:

- `python`: enables PyO3 bindings (`PyBPE` and the `fast_bpe_rs` extension module) and `pyo3-log`
- `mimalloc`: registers `mimalloc` v3 as `#[global_allocator]` (enabled for Python wheels via `pyproject.toml`)
- `arrow`: enables `train_arrow(...)` zero-copy PyArrow input (implies `python`)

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

Python (ships with `fast_bpe_rs.pyi` and `py.typed` type markers):

- `BPE(split_pattern=None, special_tokens=None)` (`BPE.DEFAULT_SPLIT_PATTERN` / `DEFAULT_SPLIT_PATTERN`)
- `train(vocab_size, docs)`
- `train_arrow(vocab_size, arrow_data)`
- `encode(doc, allowed_special="all") -> list[int]` (`"all"`, `"none"`, or a set of special-token strings; releases the GIL)
- `encode_ordinary(doc) -> list[int]`
- `encode_batch(docs, allowed_special="all") -> list[list[int]]` (Rayon parallel; releases the GIL)
- `encode_ordinary_batch(docs) -> list[list[int]]`
- `decode(token_ids) -> bytes`
- `decode_to_string(token_ids) -> str`
- `pattern() -> str`, `vocab_size() -> int`, `special_tokens() -> dict[str, int]`, `merges() -> list[tuple[tuple[int, int], int]]`, `get_mergeable_ranks() -> dict[bytes, int]`
- `save(path)`, `BPE.load(path)` (JSON)
- `save_tiktoken(path)`, `BPE.load_tiktoken(path, split_pattern=None, special_tokens=None)` (`.tiktoken` base64)

Rust:

- `BPE::default()`, `BPE::new(split_pattern, special_tokens) -> Result<BPE, BPEError>`
- `BPE::train(vocab_size, docs)`
- `BPE::encode(doc) -> Vec<u32>`, `BPE::encode_ordinary(doc) -> Vec<u32>`, `BPE::encode_with_special(doc, &AllowedSpecial) -> Vec<u32>`
- `BPE::encode_batch(docs)`, `BPE::encode_ordinary_batch(docs)`, `BPE::encode_batch_with_special(docs, &AllowedSpecial)`
- `BPE::decode(token_ids) -> Vec<u8>`
- `BPE::pattern()`, `BPE::vocab_size()`, `BPE::special_tokens()`, `BPE::merges()`, `BPE::get_mergeable_ranks()`
- `BPE::save(path)`, `BPE::load(path)`, `BPE::save_tiktoken(path)`, `BPE::load_tiktoken(path, split_pattern, special_tokens)`

## Behavior Notes

- The base vocabulary is the raw byte range `0..=255` (and `load_tiktoken` requires identity base byte ranks `0..=255`).
- `decode(...)` silently skips unknown token IDs.
- `decode_to_string(...)` raises `UnicodeDecodeError` if the decoded bytes are not valid UTF-8.
- Calling `train(...)` or `train_arrow(...)` again replaces previously learned merges while keeping the byte vocabulary and configured special tokens.
- Training scratch buffers are cleared and shrunk once `train(...)` / `train_arrow(...)` finishes, and overlapping pair occurrences (such as `"aaa"` / `"aaaaa"`) merge deterministically left-to-right.
- Chunk frequencies and pair counts use `u64` counters to avoid `u32` overflow on very large corpora.

## Why It Is Fast

Compared with a textbook BPE implementation, `fast-bpe-rs` avoids repeated full-corpus rescans during training and builds lazy, zero-dependency inference indexes on first encode/decode.

| Bottleneck | Naive approach | `fast-bpe-rs` |
| --- | --- | --- |
| Best-pair lookup (train) | Recount or rescan every round | Frequency buckets for the current best pair |
| Applying a merge (train) | Rewrite token arrays | In-place splice in a sparse linked structure |
| Pair-count updates (train) | Rebuild counts from scratch | Update only neighboring pairs touched by the merge |
| Repeated chunks (train) | Process each copy independently | Deduplicate chunks and weight them by frequency |
| Initial counting (train) | Often sequential | Parallelized with Rayon |
| Encoding | Per-match heap allocations + `O(L²)` rescan | Streaming regex splits + lazy whole-piece lookup, 2-byte pair table, stack merge loop, and prefix-only DAT `O(L)` backtracking (with `O(L log L)` heap fallback for non-canonical/sparse merges) |
| Decoding | Hash map lookup per token + unreserved byte collect | Lazy flat contiguous byte arena + dense span table (sparse fallback for huge special-token IDs) |

At a high level, training is `O(N)` setup plus local `O(k)` updates per learned merge, while inference indexes initialize lazily via `OnceLock` so `train()` / `train_arrow()` incur zero inference-index overhead.

## Comparison

Feature comparison against common BPE libraries (reflecting `fast-bpe-rs` on `main` / upcoming `v0.7.0`):

| Library | License | Primary language | BPE training | Zero-copy PyArrow input | Save/load or export | Best fit |
| --- | --- | --- | --- | --- | --- | --- |
| **fast-bpe-rs** (`v0.7.0` prep) | Apache-2.0 | Rust (Python via PyO3) | Yes (byte-level, Rayon) | Yes (`train_arrow`, `Array` / `ChunkedArray`) | Yes (JSON `save`/`load`, `.tiktoken` base64, `get_mergeable_ranks`) | Byte-level BPE training from Python strings or PyArrow arrays with `tiktoken` export |
| [openai/tiktoken](https://github.com/openai/tiktoken) | MIT | Rust + Python | No (inference-only public API) | No | Loads `.tiktoken` / `mergeable_ranks` | Fast inference with OpenAI or exported `mergeable_ranks` vocabularies |
| [huggingface/tokenizers](https://github.com/huggingface/tokenizers) | Apache-2.0 | Rust (Python, Node.js, WASM) | `0.23`: yes (plus WordPiece, Unigram, WordLevel); `v1.0.x`: no Python training yet (pin `0.23` to train, then load saved `tokenizer.json` in `v1`; unstable Rust `tk-train` crate; JS training undecided) | No (`0.23` takes files or Python string iterators) | Yes (`tokenizer.json`; loading standalone `vocab.json`/`merges.txt` via `from_file` is `0.23`-only; `v1` uses `tokenizer.json` or passes vocab/merges to the Python model constructor) | Full tokenizer pipelines and the Hugging Face ecosystem |
| [karpathy/rustbpe](https://github.com/karpathy/rustbpe) | MIT | Rust (Python via PyO3) | Yes (byte-level, Rayon) | No (Python string iterators) | Yes (`get_mergeable_ranks` / `get_pattern` for `tiktoken`) | Training a GPT-style BPE tokenizer and exporting directly to `tiktoken` |
| [karpathy/minbpe](https://github.com/karpathy/minbpe) | MIT | Python | Yes (byte-level, single-threaded) | No | Yes (`.model` / `.vocab` files) | Learning and experimenting with BPE in pure Python |
| [github/rust-gems](https://github.com/github/rust-gems) (`bpe`) | MIT | Rust | No (inference / chunking) | No | Yes (`serde` serialize/deserialize) | Pure-Rust BPE encoding, counting, and document chunking |

## Benchmarks

Official comparative benchmarks run on public GitHub Actions `ubuntu-latest` (4 CPUs, 15.6 GiB RAM) via [`.github/workflows/benchmark.yml`](.github/workflows/benchmark.yml) — see [workflow run `51873401053`](https://github.com/zhixiangli/fast-bpe-rs/actions/runs/51873401053) (`wikitext-103-raw-v1`, vocab `32768`, 3 interleaved timed runs after 1 warmup, exact token-ID parity verified on all shared-vocab inference harnesses). Full harnesses and methodology live in [`benchmarks/README.md`](benchmarks/README.md) ([`bench_train.py`](benchmarks/bench_train.py), [`bench_encode.py`](benchmarks/bench_encode.py), [`benchmarks/rust-compare/`](benchmarks/rust-compare/)), alongside a pure-Rust Criterion suite in [`benches/bpe_bench.rs`](benches/bpe_bench.rs).

### Training (`wikitext-103-raw-v1`, 1,165,029 docs, 539.30 MB UTF-8, vocab `32768`)

Runner: `AMD EPYC 9V45` (4 CPUs), Python 3.12.16.

| Library | Version | Input / Mode | Median (s) | Throughput (MB/s) | Peak RSS (MiB) | Relative |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **`fast-bpe-rs`** (`train_arrow`) | `0.7.0` | arrow-ipc (Utf8) | **10.85** | **49.72** | **1183.2** | **1.00× (#1)** |
| **`fast-bpe-rs`** (`train`) | `0.7.0` | python `list[str]` | **11.29** | **47.75** | 1523.9 | 1.04× |
| `rustbpe` | `0.1.0` | python `list[str]` | 17.16 | 31.42 | 1269.5 | 1.58× |
| `tokenizers` | `0.23.3` | python `list[str]` | 33.23 | 16.23 | 1531.8 | 3.06× |

On the small training slice (`wikitext-2-raw-v1`, 200 docs, vocab `1024`, `AMD EPYC 9V74`), `fast-bpe-rs` is also **#1** at **`0.0115 s`** vs. `rustbpe` (`0.0136 s`, `1.18×`), `tokenizers` (`0.0311 s`, `2.70×`), and `minbpe` (`9.3644 s`, `814×`).

### Python Inference (`wikitext-103-raw-v1` test, 2,891 docs, 1.29 MB UTF-8, vocab `32768`)

Runner: `AMD EPYC 9V45` (4 CPUs), Python 3.12.16. `fast-bpe-rs` ranks **#1 across all four Python operations** with the **lowest peak RSS (`66.4 MiB`)**.

| Operation | **`fast-bpe-rs` `0.7.0`** | `tiktoken` `0.14.0` | `rustbpe` `0.1.0` | `tokenizers` `0.23.3` | Speedup vs. #2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `encode` (2,891 docs) | **0.0516 s** (`24.93 MB/s`) | 0.0570 s | 0.1044 s | 0.2415 s | **1.10×** (`tiktoken`) |
| `encode_long` (1 × 1.29 MB doc) | **0.0425 s** (`30.37 MB/s`) | 0.0540 s | 0.0955 s | 0.4454 s | **1.27×** (`tiktoken`) |
| `encode_batch` (2,891 docs, parallel) | **0.0236 s** (`54.49 MB/s`) | 0.0645 s | 0.0475 s | 0.1233 s | **2.01×** (`rustbpe`) / **2.73×** (`tiktoken`) |
| `decode` (2,891 docs → `str`) | **0.0054 s** (`237.91 MB/s`) | 0.0095 s | 7.3939 s | 0.0288 s | **1.76×** (`tiktoken`) |
| Peak RSS (MiB) | **66.4** | 68.4 | 1273.0* | 262.4 | — |

*\*`rustbpe` has no external vocabulary loader, so its harness trains on the same split during untimed setup (included in Peak RSS); exact token-ID match was verified. On the 200-doc `minbpe` slice (`0.10 MB`), `fast-bpe-rs` is #1 on `encode` (`0.0039 s` vs. `tiktoken` `0.0042 s`, `minbpe` `0.1406 s`), `encode_batch` (`0.0017 s` vs. `tiktoken` `0.0043 s`, `minbpe` `0.1424 s`), and `decode` (`0.0005 s` vs. `tiktoken` `0.0007 s`, `minbpe` `0.0013 s`).*

### Pure-Rust Inference (`wikitext-103-raw-v1` test, 2,891 docs, 1.29 MB UTF-8, vocab `32768`)

Runner: `Intel Xeon Platinum 8573C` (4 CPUs), `rustc 1.101.0`, both crates compiled with the **default Rust system allocator** (no `mimalloc`).

| Operation | **`fast-bpe-rs` `0.7.0`** | `rust-gems-bpe` `0.2.4` | Speedup |
| --- | ---: | ---: | ---: |
| `encode_split` (GPT regex + encode) | **0.0439 s** (`29.31 MB/s`) | 0.0513 s (`25.09 MB/s`) | **1.17× (#1)** |
| `encode_split_batch` (Rayon parallel) | **0.0232 s** (`55.54 MB/s`) | 0.0266 s (`48.34 MB/s`) | **1.15× (#1)** |
| `decode_split` (`&[u32] -> Vec<u8>`) | **0.0029 s** (`447.03 MB/s`) | 0.0036 s (`362.52 MB/s`) | **1.23× (#1)** |

*Fairness notes: Python wheels for `fast-bpe-rs` ship with `mimalloc` v3 (matching PyPI), while pure-Rust `rust-compare` uses the default allocator for both crates. For unsplit raw text (`encode_raw`), `fast-bpe-rs` evaluates `(?s).+` uniformly through `fancy-regex` with no pattern-specific shortcuts (`0.0264 s` vs. `rust-gems-bpe`'s regex-free `encode_via_backtracking(&[u8])` at `0.0241 s`, `1.10×`). See [`benchmarks/README.md`](benchmarks/README.md) for full methodology disclosures.*

## When NOT to Use / Limitations

- **`load_tiktoken` requires identity base byte ranks `0..=255`.** Vocabularies that permute the single-byte range (such as `cl100k_base`) are rejected cleanly with a format error.
- **No streaming Arrow / Parquet training yet.** Input `Array` / `ChunkedArray` columns must fit in memory; `RecordBatchReader` streaming is planned for a later release.
- **No WordPiece, Unigram, or SentencePiece support.** Only byte-level BPE is implemented.

## FAQ

### Does it support `tiktoken` export?

Yes. Call `bpe.get_mergeable_ranks()` and `bpe.special_tokens()` to pass directly into `tiktoken.Encoding(...)`, or use `bpe.save_tiktoken(path)` / `BPE.load_tiktoken(path, ...)` for the standard base64 `.tiktoken` line format. For full tokenizer state (including `split_pattern` and `special_tokens`), use `bpe.save(path)` / `BPE.load(path)`.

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
