# Benchmarks

This directory holds reproducible comparative training and inference benchmarks for `fast-bpe-rs` against all five peer libraries listed in the root `README.md` **Comparison** table:

| Peer | Training | Inference | Harness |
| --- | --- | --- | --- |
| `fast-bpe-rs` | Yes (`train`, `train_arrow`) | Yes (Python & Rust) | All |
| `openai/tiktoken` | No (inference-only) | Yes (Python) | `bench_encode.py` |
| `huggingface/tokenizers` (`<1.0`) | Yes (Python) | Yes (Python) | `bench_train.py`, `bench_encode.py` |
| `karpathy/rustbpe` | Yes (Python) | Yes (Python, self-trained) | `bench_train.py`, `bench_encode.py` |
| `karpathy/minbpe` | Yes (Python, small slice) | Yes (Python, small slice) | `bench_train.py`, `bench_encode.py` |
| `github/rust-gems` (`bpe`) | No (inference-only) | Yes (pure Rust) | `benchmarks/rust-compare/` |

## Published Results Policy

Official comparative benchmark numbers are generated **only** on public GitHub Actions runners via the manual [`Benchmark`](../.github/workflows/benchmark.yml) workflow (`workflow_dispatch`), reporting median, min, max wall-clock time, throughput (MB/s), peak RSS (MiB), installed library versions, runner hardware specs, and the workflow run URL. Developer workstation measurements are not committed as official results.

## Running in GitHub Actions

1. Open the repository's **Actions** tab and select **Benchmark** (or run `gh workflow run benchmark.yml --ref <branch> -f suite=all`).
2. Choose `suite` (`all`, `train`, `train-small`, `encode-python`, or `encode-rust`), `dataset` (`wikitext-103-raw-v1`, `wikitext-2-raw-v1`, `tinystories`, or `synthetic`), `vocab_size` (default `32768`), `runs` (default `3`), `warmup` (default `1`), optional `threads`, and `libraries`.
3. Inspect the Markdown summaries on the workflow run page and download the `benchmark-results-*` artifacts (`*.json`, `*.md`, `*.svg`).

## Running Locally

Create a Python 3.12 benchmark environment (matching CI for `tokenizers <1.0` and `rustbpe` wheels):

```bash
uv venv --python 3.12 .bench-venv
uv pip install --python .bench-venv/bin/python \
  "maturin>=1.12,<2.0" "pyarrow>=14.0" "datasets>=2.0" \
  "tiktoken>=0.12" "tokenizers>=0.20,<1.0" regex
uv pip install --python .bench-venv/bin/python rustbpe \
  || uv pip install --python .bench-venv/bin/python "git+https://github.com/karpathy/rustbpe.git"
# karpathy/minbpe has no pyproject.toml or setup.py; expose via .pth instead.
git clone --depth 1 https://github.com/karpathy/minbpe.git .bench-venv/minbpe-repo
echo "$PWD/.bench-venv/minbpe-repo" > .bench-venv/lib/python3.12/site-packages/minbpe.pth
VIRTUAL_ENV="$PWD/.bench-venv" .bench-venv/bin/maturin develop --release
```

### Training (`benchmarks/bench_train.py`)

```bash
.bench-venv/bin/python benchmarks/bench_train.py \
  --dataset wikitext-103-raw-v1 \
  --vocab-size 32768 \
  --warmup 1 \
  --runs 3 \
  --output-json bench-results/train.json \
  --output-markdown bench-results/train.md \
  --output-svg bench-results/train.svg
```

### Python Inference (`benchmarks/bench_encode.py`)

```bash
.bench-venv/bin/python benchmarks/bench_encode.py \
  --dataset wikitext-103-raw-v1 \
  --vocab-size 32768 \
  --warmup 1 \
  --runs 5 \
  --save-model-dir bench-results/model \
  --output-json bench-results/encode-py.json \
  --output-markdown bench-results/encode-py.md \
  --output-svg bench-results/encode-py.svg
```

### Rust Inference (`benchmarks/rust-compare/`)

`benchmarks/rust-compare/` is an independent Cargo workspace (empty `[workspace]` table) so its `bpe` dependency never enters root `Cargo.toml`, `Cargo.lock`, or CI `udeps`.

```bash
cargo run --manifest-path benchmarks/rust-compare/Cargo.toml --release -- \
  --tiktoken bench-results/model/model.tiktoken \
  --corpus-jsonl bench-results/model/eval.jsonl \
  --dataset wikitext-103-raw-v1 \
  --warmup 1 \
  --runs 5 \
  --output-json bench-results/encode-rust.json \
  --output-markdown bench-results/encode-rust.md

python3 benchmarks/_common.py render-svg \
  --input-json bench-results/encode-rust.json \
  --output-svg bench-results/encode-rust.svg
```

## Fairness Methodology & Disclosures

- **Interleaved rounds & warmup:** All harnesses discard `--warmup` rounds first, then run `--runs` timed rounds interleaved with deterministic per-round rotation to prevent order bias.
- **Isolated peak RSS:** Python workers run in fresh subprocesses per round; `rust-compare` runs an isolated `--measure-rss` self-spawn per crate while keeping timed rounds in-process with `std::hint::black_box`. On Linux, peak RSS reads `max(VmHWM, VmRSS)` from `/proc/self/status` so forked children never inherit the parent's `ru_maxrss` across `execve`.
- **Arrow IPC vs. Python `list[str]`:** `bench_train.py` writes the corpus once to both JSONL and Arrow IPC (`pa.string()`). `fast-bpe-rs-arrow` reads Arrow IPC eagerly into RAM (`read_all()`, avoiding lazy mmap page faults) without simultaneously holding a `list[str]` copy. Input format is disclosed on every row (`arrow-ipc (Utf8)` vs. `python list[str]`).
- **Symmetric training timer:** `bench_train.py` includes model/regex construction inside the timed block for every library (because `rustbpe` accepts `pattern` only inside `train_from_iterator`), sets `min_frequency=1` on `tokenizers.trainers.BpeTrainer`, and reports `actual_vocab_size` alongside the target.
- **Oniguruma regex compatibility:** Hugging Face `tokenizers` uses Oniguruma, which parses `{1,3}+` as `({1,3})+` rather than possessive `{1,3}`. Both Python harnesses rewrite `{m,n}+` to `{m,n}` for `tokenizers` only (disclosed as `onig ({1,3}+->{1,3})`) so pre-tokenization matches `fancy-regex` and Python `regex` identically.
- **Exact parity gate (inference):** Before timing, `bench_encode.py` and `rust-compare` assert exact token-ID equality (against `fast-bpe-rs` for shared-vocab encoders) and lossless UTF-8 round-trip on the first `--parity-docs` documents. Mismatches are flagged `parity_mismatch` and excluded from ranked speed tables.
- **Allocator:** The `fast-bpe-rs` Python wheel is built with `mimalloc` v3 (matching `pyproject.toml` and what PyPI users install), while peer wheels use their default allocators; this is disclosed in row notes. `benchmarks/rust-compare/` compiles `fast-bpe-rs` with no default features so both `fast-bpe-rs` and `bpe` run on the exact same Rust default allocator.
- **Lookup/caching differences:** `fast-bpe-rs` lazily builds a whole-piece vocabulary lookup table (plus a 2-byte pair table, stack merge loop for short misses, and prefix-only DAT backtracking for longer inputs); `tiktoken` performs a whole-piece vocabulary lookup before falling back to BPE merges; `tokenizers` uses its default `cache_capacity=10000` (and its `encode`/`encode_batch` timings include `.ids` extraction so return types match `list[int]` / `list[list[int]]`).
- **Threads:** `--threads` sets `RAYON_NUM_THREADS` (and `TOKENIZERS_PARALLELISM=false` when `1`) and is explicitly passed as `num_threads` to `tiktoken.encode_ordinary_batch` (which otherwise defaults to `8` and ignores `RAYON_NUM_THREADS`).
- **`rustbpe` inference:** `rustbpe` has no external vocabulary loader, so `bench_encode.py` trains it on the same training split during untimed setup, verifies lossless UTF-8 round-trip, labels `self-trained`, discloses that its peak RSS includes untimed setup training, and reports whether token IDs match (`ID parity: match|diff`).
- **`minbpe`:** Pure-Python single-threaded. `RegexTokenizer.train` takes a single string, so `bench_train.py` joins docs with `"\n"` and reports `+<N-1> sep bytes`. `minbpe` has no native batch encode API, so `encode_batch` runs a sequential loop.
- **Rust `bpe` (`github/rust-gems`):** Benchmarked both raw (`encode_via_backtracking` vs. `fast-bpe-rs` `(?s).+`) and GPT-split (wrapped with the exact same `fancy-regex` crate version and pattern), plus Rayon parallel batch and `decode_tokens`.

## Rust Microbenchmarks (Criterion)

Run the pure-Rust Criterion suite in [`benches/bpe_bench.rs`](../benches/bpe_bench.rs):

```bash
cargo bench --no-default-features
```
