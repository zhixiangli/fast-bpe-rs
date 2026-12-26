# fast-bpe-rs

[![CI](https://github.com/zhixiangli/fast-bpe-rs/workflows/CI/badge.svg)](https://github.com/zhixiangli/fast-bpe-rs/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/fast-bpe-rs)](https://pypi.org/project/fast-bpe-rs/)
[![crates.io](https://img.shields.io/crates/v/fast-bpe-rs)](https://crates.io/crates/fast-bpe-rs)
[![docs.rs](https://img.shields.io/docsrs/fast-bpe-rs)](https://docs.rs/fast-bpe-rs)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://pypi.org/project/fast-bpe-rs/)
[![Rust 1.85+](https://img.shields.io/badge/rust-1.85%2B-orange)](https://crates.io/crates/fast-bpe-rs)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

English | [中文](README_zh.md)

`fast-bpe-rs` is an Apache-2.0 Rust and Python library for byte-level Byte Pair Encoding (BPE) tokenizer training and inference, with zero-copy PyArrow input, `tiktoken`-compatible export, and caller-defined special tokens.

On public GitHub Actions benchmarks (`wikitext-103-raw-v1`, vocab `32768`, [run `51873401053`](https://github.com/zhixiangli/fast-bpe-rs/actions/runs/51873401053)), `fast-bpe-rs` ranks **#1** in BPE training, **#1** across all four Python inference operations with the lowest peak RSS, and **#1** across all three GPT-split pure-Rust inference operations against [openai/tiktoken](https://github.com/openai/tiktoken), [huggingface/tokenizers](https://github.com/huggingface/tokenizers), [karpathy/rustbpe](https://github.com/karpathy/rustbpe), [karpathy/minbpe](https://github.com/karpathy/minbpe), and [github/rust-gems](https://github.com/github/rust-gems) (`bpe`).

## Benchmarks

All results below come from public GitHub Actions `ubuntu-latest` (4 CPUs, 15.6 GiB RAM) via [`.github/workflows/benchmark.yml`](.github/workflows/benchmark.yml) ([run `51873401053`](https://github.com/zhixiangli/fast-bpe-rs/actions/runs/51873401053), commit `687bd74`, identical Rust/Python source to `v0.7.2`; 1 warmup + 3 interleaved timed runs; exact token-ID parity verified on every shared-vocab harness). See [`benchmarks/README.md`](benchmarks/README.md) for scripts and full methodology.

### Training

Corpus: `wikitext-103-raw-v1` (1,165,029 docs, 539.30 MB UTF-8, vocab `32768`). Runner: `AMD EPYC 9V45` (4 CPUs), Python `3.12.16`.

| Rank | Library | Version | Input | Median (s) | Throughput (MB/s) | Peak RSS (MiB) | Relative |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| **1** | **`fast-bpe-rs`** (`train_arrow`) | `0.7.2`\* | arrow-ipc (`Utf8`) | **10.85** | **49.72** | **1183.2** | **1.00×** |
| **1** | **`fast-bpe-rs`** (`train`) | `0.7.2`\* | Python `list[str]` | **11.29** | **47.75** | 1523.9 | 1.04× |
| 2 | [karpathy/rustbpe](https://github.com/karpathy/rustbpe) | `0.1.0` | Python `list[str]` | 17.16 | 31.42 | 1269.5 | 1.58× |
| 3 | [huggingface/tokenizers](https://github.com/huggingface/tokenizers) | `0.23.3` | Python `list[str]` | 33.23 | 16.23 | 1531.8 | 3.06× |

On the small slice (`wikitext-2-raw-v1`, 200 docs, vocab `1024`, `AMD EPYC 9V74`), `fast-bpe-rs` also ranks **#1** at **`0.0115 s`** vs. `rustbpe` (`0.0136 s`, `1.18×`), `tokenizers` (`0.0311 s`, `2.70×`), and [karpathy/minbpe](https://github.com/karpathy/minbpe) (`9.3644 s`, `814×`).

### Python Inference

Corpus: `wikitext-103-raw-v1` test split (2,891 docs, 1.29 MB UTF-8, vocab `32768`). Runner: `AMD EPYC 9V45` (4 CPUs), Python `3.12.16`.

| Operation | **`fast-bpe-rs` `0.7.2`\*** | `tiktoken` `0.14.0` | `rustbpe` `0.1.0` | `tokenizers` `0.23.3` | Speedup vs. #2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `encode` (2,891 docs) | **0.0516 s** (`24.93 MB/s`) | 0.0570 s | 0.1044 s | 0.2415 s | **1.10×** (`tiktoken`) |
| `encode_long` (1 × 1.29 MB doc) | **0.0425 s** (`30.37 MB/s`) | 0.0540 s | 0.0955 s | 0.4454 s | **1.27×** (`tiktoken`) |
| `encode_batch` (2,891 docs, parallel) | **0.0236 s** (`54.49 MB/s`) | 0.0645 s | 0.0475 s | 0.1233 s | **2.01×** (`rustbpe`) / **2.73×** (`tiktoken`) |
| `decode` (2,891 docs → `str`) | **0.0054 s** (`237.91 MB/s`) | 0.0095 s | 7.3939 s | 0.0288 s | **1.76×** (`tiktoken`) |
| Peak RSS (MiB) | **66.4** | 68.4 | 1273.0† | 262.4 | - |

On the 200-doc `minbpe` slice (`0.10 MB`), `fast-bpe-rs` ranks **#1** on `encode` (`0.0039 s` vs. `tiktoken` `0.0042 s`, `minbpe` `0.1406 s`), `encode_batch` (`0.0017 s` vs. `tiktoken` `0.0043 s`, `minbpe` `0.1424 s`), and `decode` (`0.0005 s` vs. `tiktoken` `0.0007 s`, `minbpe` `0.0013 s`).

### Pure-Rust Inference

Corpus: `wikitext-103-raw-v1` test split (2,891 docs, 1.29 MB UTF-8, vocab `32768`). Runner: `Intel Xeon Platinum 8573C` (4 CPUs), `rustc 1.101.0`, both crates compiled with the **default Rust system allocator** (no `mimalloc`).

| Operation | **`fast-bpe-rs` `0.7.2`\*** | `rust-gems-bpe` `0.2.4` | Speedup |
| --- | ---: | ---: | ---: |
| `encode_split` (GPT regex + encode) | **0.0439 s** (`29.31 MB/s`) | 0.0513 s (`25.09 MB/s`) | **1.17× (#1)** |
| `encode_split_batch` (Rayon parallel) | **0.0232 s** (`55.54 MB/s`) | 0.0266 s (`48.34 MB/s`) | **1.15× (#1)** |
| `decode_split` (`&[u32] -> Vec<u8>`) | **0.0029 s** (`447.03 MB/s`) | 0.0036 s (`362.52 MB/s`) | **1.23× (#1)** |

*Disclosures: \*Run `51873401053` executed commit `687bd74` (logged as `0.7.0` prior to the release-please bump to `0.7.2`; zero Rust or Python code changed between `687bd74` and `v0.7.2`). †`rustbpe` has no external vocabulary loader, so its harness trains on the same split during untimed setup (included in Peak RSS); exact token-ID match was verified. Python wheels for `fast-bpe-rs` ship with `mimalloc` v3 (matching PyPI), while pure-Rust `rust-compare` uses the default allocator for both crates. On unsplit raw text (`encode_raw`), `fast-bpe-rs` runs `(?s).+` through `fancy-regex` with no pattern-specific shortcuts (`0.0264 s` vs. `rust-gems-bpe`'s regex-free `encode_via_backtracking(&[u8])` at `0.0241 s`, `1.10×`).*

## Comparison

| Library | License | Language | BPE training | Zero-copy PyArrow | Persistence / export | Best fit |
| --- | --- | --- | --- | --- | --- | --- |
| **`fast-bpe-rs`** (`v0.7.2`) | Apache-2.0 | Rust + Python (PyO3) | Yes (byte-level, Rayon) | Yes (`train_arrow`) | JSON `save`/`load`, `.tiktoken` base64, `get_mergeable_ranks` | Fast byte-level BPE training and inference in Rust or Python with PyArrow and `tiktoken` export |
| [openai/tiktoken](https://github.com/openai/tiktoken) | MIT | Rust + Python | No (inference-only public API) | No | Loads `.tiktoken` / `mergeable_ranks` | Inference with OpenAI or exported `mergeable_ranks` vocabularies |
| [huggingface/tokenizers](https://github.com/huggingface/tokenizers) | Apache-2.0 | Rust (Python, Node.js, WASM) | `0.23`: yes (BPE, WordPiece, Unigram, WordLevel); `v1.0.x`: no Python training yet (pin `0.23` to train, load in `v1`; unstable Rust `tk-train`) | No (`0.23` takes files or Python iterators) | `tokenizer.json` (`vocab.json`/`merges.txt` via `from_file` in `0.23`) | Full tokenizer pipelines and the Hugging Face ecosystem |
| [karpathy/rustbpe](https://github.com/karpathy/rustbpe) | MIT | Rust + Python (PyO3) | Yes (byte-level, Rayon) | No | `get_mergeable_ranks` / `get_pattern` | Minimal GPT-style BPE trainer exporting to `tiktoken` |
| [karpathy/minbpe](https://github.com/karpathy/minbpe) | MIT | Python | Yes (byte-level, single-threaded) | No | `.model` / `.vocab` files | Learning and experimenting with BPE in pure Python |
| [github/rust-gems](https://github.com/github/rust-gems) (`bpe`) | MIT | Rust | No (inference / chunking) | No | `serde` serialize/deserialize | Pure-Rust BPE encoding, counting, and document chunking |

## Install

Requires Python `>= 3.10` or Rust `>= 1.85`.

```bash
pip install fast-bpe-rs              # Python (import as fast_bpe_rs)
pip install "fast-bpe-rs[arrow]"     # With pyarrow for train_arrow(...)
cargo add fast-bpe-rs                # Pure Rust crate (no Python or global allocator by default)
```

## Quick Start

### Python

`split_pattern` is optional and defaults to `BPE.DEFAULT_SPLIT_PATTERN` (GPT-style regex, also exported as `fast_bpe_rs.DEFAULT_SPLIT_PATTERN`). Each regex match is an independent chunk; merges never cross chunk boundaries.

```python
from fast_bpe_rs import BPE

bpe = BPE(r"(?s).+", special_tokens={"<|eos|>": 500})
bpe.train(258, ["banana banana"])

ids = bpe.encode("banana banana<|eos|>")   # [257, 256, 97, 32, 257, 256, 97, 500]
raw = bpe.decode(ids)                      # b'banana banana<|eos|>'
text = bpe.decode_to_string(ids)           # 'banana banana<|eos|>'
```

Token `256` is `b'an'` (ties break by lexicographically smallest `(left_id, right_id)`) and `257` is `b'ban'`.

> **Warning:** `fast-bpe-rs` encodes only substrings matched by `split_pattern`. With `r"\S+"`, unmatched whitespace is silently dropped (for example `"go stop go"` decodes to `b'gostopgo'`). Use `BPE()` (default GPT-style pattern) or `r"(?s).+"` for lossless round-tripping.

### Zero-Copy PyArrow Training

`train_arrow(...)` accepts `string` (`Utf8`), `large_string` (`LargeUtf8`), and `string_view` (`Utf8View`) Arrow `Array` and `ChunkedArray` columns without copying text into Python `str` objects, releases the GIL during training, and skips nulls and whitespace-only strings.

```python
import pyarrow as pa
from fast_bpe_rs import BPE

bpe = BPE(r"(?s).+")
bpe.train_arrow(257, pa.array(["hello world", "hello there", "hello again"]))
# For Parquet: pyarrow.parquet.read_table(path, columns=["text"])["text"]
```

### Persistence and `tiktoken` Export

```python
import tiktoken
from fast_bpe_rs import BPE

bpe = BPE(special_tokens={"<|eos|>": 500})
bpe.train(300, ["hello world " * 10])

# Full tokenizer state (pattern, special tokens, merges) as versioned JSON:
bpe.save("tokenizer.json")
reloaded = BPE.load("tokenizer.json")

# Standard base64 .tiktoken line format or direct tiktoken.Encoding handoff:
bpe.save_tiktoken("tokenizer.tiktoken")
from_tiktoken = BPE.load_tiktoken("tokenizer.tiktoken", special_tokens={"<|eos|>": 500})
enc = tiktoken.Encoding(
    name="custom",
    pat_str=bpe.pattern(),
    mergeable_ranks=bpe.get_mergeable_ranks(),
    special_tokens=bpe.special_tokens(),
)
```

### Rust

Default Cargo features enable pure Rust with no Python dependency and no `#[global_allocator]`. Optional features: `python` (PyO3 bindings + `pyo3-log`), `mimalloc` (`mimalloc` v3 global allocator, enabled for Python wheels), and `arrow` (`train_arrow`, implies `python`).

```rust
use fast_bpe_rs::BPE;

let mut bpe = BPE::default();
bpe.train(257, ["banana banana"]);

let ids = bpe.encode("banana banana");
assert_eq!(bpe.decode(ids), b"banana banana");
```

Use `BPE::new(Some(pattern), Some([("<pad>", 900_u32)]))` for custom split patterns or special tokens.

## Why It Is Fast

| Stage | Naive approach | `fast-bpe-rs` |
| --- | --- | --- |
| Best-pair lookup (train) | Full recount every merge round | Frequency buckets tracking the current best pair |
| Applying a merge (train) | Rewrite token arrays | In-place splice in a sparse linked list |
| Pair-count updates (train) | Rebuild counts from scratch | Update only adjacent pairs touched by the merge |
| Repeated chunks (train) | Process every copy separately | Deduplicate chunks and weight by `u64` frequency |
| Initial counting (train) | Single-threaded | Parallelized with Rayon |
| Encoding | Per-match allocations + `O(L²)` rescan | Streaming regex splits + lazy whole-piece lookup, 2-byte pair table, stack merge loop, and prefix-only DAT `O(L)` backtracking (`O(L log L)` heap fallback for non-canonical/sparse merges) |
| Decoding | Per-token hash lookup + unreserved collect | Lazy flat contiguous byte arena + dense span table (sparse fallback for huge special-token IDs) |

Training takes `O(N)` setup plus local `O(k)` updates per learned merge. Inference indexes initialize lazily via `OnceLock`, so `train()` and `train_arrow()` pay zero inference-index overhead.

## API and Behavior

| Surface | Methods |
| --- | --- |
| Python (`fast_bpe_rs`, ships `.pyi` + `py.typed`) | `BPE(split_pattern=None, special_tokens=None)`, `train(vocab_size, docs)`, `train_arrow(vocab_size, arrow_data)`, `encode(doc, allowed_special="all")`, `encode_ordinary(doc)`, `encode_batch(docs, allowed_special="all")` (Rayon + GIL release), `encode_ordinary_batch(docs)`, `decode(ids) -> bytes`, `decode_to_string(ids) -> str`, `pattern()`, `vocab_size()`, `special_tokens()`, `merges()`, `get_mergeable_ranks()`, `save(path)`, `BPE.load(path)`, `save_tiktoken(path)`, `BPE.load_tiktoken(path, split_pattern=None, special_tokens=None)` |
| Rust (`fast_bpe_rs::BPE`) | `default()`, `new(split_pattern, special_tokens)`, `train(vocab_size, docs)`, `encode(doc)`, `encode_ordinary(doc)`, `encode_with_special(doc, &AllowedSpecial)`, `encode_batch(docs)`, `encode_ordinary_batch(docs)`, `encode_batch_with_special(docs, &AllowedSpecial)`, `decode(ids) -> Vec<u8>`, `pattern()`, `vocab_size()`, `special_tokens()`, `merges()`, `get_mergeable_ranks()`, `save(path)`, `load(path)`, `save_tiktoken(path)`, `load_tiktoken(path, split_pattern, special_tokens)` |

Behavior rules:

- Base vocabulary is raw bytes `0..=255`. Special token IDs must be unique and `>= 256`, match literally (longest match first), and never merge with surrounding text or each other; learned merges skip reserved IDs.
- `decode(...)` skips unknown token IDs; `decode_to_string(...)` raises `UnicodeDecodeError` on invalid UTF-8.
- Retraining replaces learned merges while preserving base bytes and special tokens. Training scratch buffers are freed on return, overlapping pairs (`"aaa"`, `"aaaaa"`) merge left-to-right deterministically, and counters use `u64`.

## Limitations

- **`load_tiktoken` requires identity base byte ranks `0..=255`:** vocabularies that permute single bytes (such as `cl100k_base`) are rejected with a format error.
- **In-memory Arrow input only:** `train_arrow(...)` requires the input `Array` / `ChunkedArray` to fit in RAM; streaming `RecordBatchReader` support is not implemented yet.
- **Byte-level BPE only:** WordPiece, Unigram, and SentencePiece are not supported.

## Links and License

- [PyPI](https://pypi.org/project/fast-bpe-rs/) · [crates.io](https://crates.io/crates/fast-bpe-rs) · [docs.rs](https://docs.rs/fast-bpe-rs)
- [Benchmarks (`benchmarks/README.md`)](benchmarks/README.md) · [Criterion suite (`benches/bpe_bench.rs`)](benches/bpe_bench.rs) · [HF dataset script (`python/train_hf_dataset.py`)](python/train_hf_dataset.py)
- [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Apache-2.0 License](LICENSE) · [More projects by @zhixiangli](https://github.com/zhixiangli)
