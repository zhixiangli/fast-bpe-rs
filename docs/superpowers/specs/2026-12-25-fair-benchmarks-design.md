# Fair Comparative Benchmark Suite Design

Date: 2026-12-25
Status: Approved
Repository: `fast-bpe-rs`

## 1. Intent and Why

The repository's `README.md` **Comparison** table lists five peer BPE libraries alongside `fast-bpe-rs`:

1. `openai/tiktoken` (MIT, Rust + Python, inference-only)
2. `huggingface/tokenizers` (Apache-2.0, Rust + Python, training in `<1.0` / `0.23`, inference in all versions)
3. `karpathy/rustbpe` (MIT, Rust + Python, training; check inference API availability at runtime)
4. `karpathy/minbpe` (MIT, pure Python, single-threaded training and inference)
5. `github/rust-gems` (`bpe` crate on crates.io, MIT, pure Rust, inference-only)

The author wants to run fair, reproducible benchmarks against **all five** libraries to verify whether `fast-bpe-rs` is actually the fastest. Numbers must be reported honestly regardless of outcome (for example, `fast-bpe-rs`'s current `apply_merges_in_place` in `src/bpe.rs` performs an uncached `O(L²)` rescan per merge, so inference may trail specialized engines like `tiktoken` and `rust-gems`).

Per `benchmarks/README.md`, official published numbers must come **only** from public GitHub Actions `ubuntu-latest` runners via `.github/workflows/benchmark.yml` (`workflow_dispatch`), not from developer workstations.

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- Benchmark **both training and inference** across all five peers in the operations each supports:
  - **Training (Python):** `fast-bpe-rs` (`train`), `fast-bpe-rs-arrow` (`train_arrow`), `rustbpe`, `tokenizers` (`<1.0`), and `minbpe` (dedicated small-scale run). Explicitly report `tiktoken` and `github/rust-gems` (`bpe`) as inference-only (not applicable).
  - **Inference (Python):** `fast-bpe-rs`, `tiktoken`, `tokenizers`, `rustbpe` (if it exposes `encode`/`decode`), and `minbpe` (small-scale run) across `encode` (per-doc loop), `encode_long` (single concatenated doc), `encode_batch` (parallel batch), and `decode` (per-doc `-> str`).
  - **Inference (Rust):** `fast-bpe-rs` vs the `bpe` crate (`github/rust-gems`) across `encode_raw` (no regex split), `encode_split` (GPT-style split via shared `fancy-regex`), `encode_split_batch` (Rayon parallel), and `decode_split` (`-> Vec<u8>`), both compiled with the default Rust system allocator.
- Fix the fairness defects in the existing `benchmarks/bench_train.py`:
  - Interleaved round-robin execution with per-round rotation after discarded warmup round(s).
  - Materialize the corpus once to **both** UTF-8 JSONL and Apache Arrow IPC (`pa.string()`) so `fast-bpe-rs-arrow` never holds `list[str]` and `pa.array` simultaneously (fixing artificial peak-RSS inflation) and loads directly into RAM via `pa.ipc.open_file(...).read_all()` (avoiding lazy mmap page faults during timing).
  - Symmetric regex/model initialization inside the training timer for every library (since `rustbpe` accepts `pattern` only inside `train_from_iterator`).
  - Explicit thread-count pinning/recording (`RAYON_NUM_THREADS`, `TOKENIZERS_PARALLELISM`, and `tiktoken`'s `num_threads`).
  - Post-run correctness verification: learned `vocab_size` checks for training; **exact token-ID parity** and UTF-8 round-trip checks before timing for inference.
  - Explicit disclosure of unavoidable asymmetries (`mimalloc` v3 in the `fast-bpe-rs` Python wheel vs. peer default allocators; Arrow-native vs. `list[str]` input format; regex engines; default chunk caching; `minbpe` `"\n"`-joined single-string input).
- Preserve backward compatibility for existing `benchmarks/bench_train.py` CLI flags and `python/tests/test_bench_train.py` JSON schema keys.
- Keep the root Rust crate (`Cargo.toml`, `Cargo.lock`, crates.io tarball) and `.github/workflows/ci.yml` (`clippy`, `udeps`, MSRV `1.85`) untouched by peer benchmark dependencies.
- Update `.github/workflows/benchmark.yml` to run all suites, publish Markdown summaries to `GITHUB_STEP_SUMMARY`, and upload unified JSON/Markdown/SVG artifacts; push via two small focused PRs and trigger a `workflow_dispatch` run on the PR 2 branch for official `ubuntu-latest` numbers.

### Non-Goals
- Optimizing `fast-bpe-rs`'s `train` or `encode` code in these PRs.
- Committing benchmark result tables into `README.md` or `benchmarks/` automatically (results from GitHub Actions will be presented to the user first).
- Modifying `benches/bpe_bench.rs` (remains the pure-Rust Criterion microbenchmark suite).
- Adding libraries outside `README.md`'s Comparison table (e.g., `sentencepiece`, `tiktoken-rs`).
- Rebuilding a non-`mimalloc` variant of the `fast-bpe-rs` Python wheel (Python benchmarks measure the actual shipped wheel configuration, while disclosing `mimalloc` v3; `benchmarks/rust-compare/` already tests both Rust crates on the exact same system allocator).

### Anti-Goals
- Reporting speed numbers for a library that silently failed parity or trained a smaller vocabulary without flagging it (`parity_mismatch` / `error` must be excluded from speed rankings and shown explicitly).
- Masking failures of `fast-bpe-rs` itself (optional missing peers become `skipped`; a failure in `fast-bpe-rs` must exit non-zero).
- Pulling `bpe` (or its transitive dependencies) into root `Cargo.toml` / `Cargo.lock`.

## 3. Constraints

- **Python:** `requires-python = ">=3.10"`. Benchmark venvs (`.bench-venv`) use Python `3.12` to match CI and maximize wheel availability for `tokenizers <1.0` and `rustbpe`.
- **Python lint/format:** `ruff` (`target-version = "py310"`, `select = ["E", "F", "I"]`) runs across `.` (including `benchmarks/`).
- **Rust:** Root crate uses edition `2024`, MSRV `1.85`, default features empty (`[features] default = []`), and `include = ["/src", "/Cargo.toml", "/README.md", "/LICENSE"]`. Root CI runs `cargo fmt --all --check`, `cargo check --all-targets`, `cargo clippy --all-targets --all-features -- -D warnings`, `cargo +nightly udeps --all-targets --all-features`, and `cargo test`.
- **Git / PRs:** Conventional Commits enforced by `commitlint.config.cjs` and `.pre-commit-config.yaml`. No `TAG=` or `CONV=` lines in commit messages. Split into two small, focused PRs.
- **GitHub Actions:** `.github/workflows/benchmark.yml` already exists on `main`, so `gh workflow run benchmark.yml --ref <branch>` executes the workflow definition from `<branch>`.
- **Published Results Policy:** Official numbers come solely from public `ubuntu-latest` GitHub Actions runs.

## 4. Approaches Considered

### Approach A — Modular sibling harnesses + standalone Rust crate *(Selected)*
- Add `benchmarks/_common.py` for shared corpus materialization (JSONL + Arrow IPC), metadata, environment setup, stats, and Markdown/SVG rendering.
- Harden `benchmarks/bench_train.py` in place; add `benchmarks/bench_encode.py` alongside it.
- Add an isolated standalone Cargo package `benchmarks/rust-compare/` (with its own `Cargo.toml` containing `[workspace]` and its own `Cargo.lock`) that runs interleaved, warmed-up rounds with `std::hint::black_box` and emits the same JSON/Markdown report schema (with SVG rendered by Python via `_common.py`).
- Extend `.github/workflows/benchmark.yml` with a `suite` selector and separate jobs (`train`, `train-small`, `encode-python`, `encode-rust`).
- **Trade-offs:** Slightly more files and a small custom Rust timing loop instead of Criterion, but enables interleaved A/B rounds across Rust implementations (which Criterion does not do), keeps root `Cargo.toml`/`Cargo.lock`/`udeps`/MSRV untouched, avoids duplicating ~250 lines of Python boilerplate, and produces uniform Markdown/SVG outputs.

### Approach B — Unified Python CLI + root `[dev-dependencies]` Criterion bench *(Rejected)*
- Merge training and inference into `benchmarks/bench.py` and add `bpe` to root `Cargo.toml` `[dev-dependencies]` as a `[[bench]]` target.
- **Trade-offs:** Fewer files and one `Cargo.lock`, but pulls `bpe`'s transitive dependencies into every root `cargo test`/`clippy --all-targets`/`udeps` CI run, risks MSRV `1.85` drift, breaks existing `bench_train.py` entry points unless shimmed, and requires parsing Criterion output to build summary tables.

### Approach C — Self-contained Python scripts + Criterion-only `benchmarks/rust-compare/` *(Rejected)*
- Same standalone Rust crate isolation as A, but no `_common.py` and Criterion-only Rust output.
- **Trade-offs:** Zero cross-file coupling in Python and reuses Criterion's statistics, but duplicates ~250 lines of corpus/metadata/rendering code and drops interleaved Rust A/B execution plus unified Markdown/SVG/RSS output.

## 5. Architecture and Component Specifications

### 5.1 Shared Module: `benchmarks/_common.py`
`benchmarks/` remains a script directory (no `__init__.py`). Both `bench_train.py` and `bench_encode.py` ensure `str(Path(__file__).resolve().parent)` is on `sys.path` before `import _common  # noqa: E402`, so they work regardless of current working directory and pass `ruff` `E402`.

Key responsibilities:
- **Constants:**
  - `DEFAULT_SPLIT_PATTERN` (exact match to `BPE.DEFAULT_SPLIT_PATTERN`).
  - `DATASET_SPECS`: maps dataset name to `(repo, config, train_split, eval_split)`:
    - `wikitext-103-raw-v1`: `("Salesforce/wikitext", "wikitext-103-raw-v1", "train", "test")`
    - `wikitext-2-raw-v1`: `("Salesforce/wikitext", "wikitext-2-raw-v1", "train", "test")`
    - `tinystories`: `("roneneldan/TinyStories", None, "train", "validation")`
  - `SUPPORTED_DATASETS = (*DATASET_SPECS.keys(), "synthetic")`, `DEFAULT_SYNTHETIC_DOCS = 2000`.
  - `LIBRARY_COLORS`: color palette covering `fast-bpe-rs-arrow`, `fast-bpe-rs`, `rustbpe`, `tokenizers`, `minbpe`, `tiktoken`, `rust-gems-bpe`.
- **GPT-2 byte-to-unicode helper:** `bytes_to_unicode() -> dict[int, str]` (standard 15-line GPT-2 mapping used by Hugging Face `pre_tokenizers.ByteLevel`, avoiding any `transformers` dependency). Used by `bench_encode.py` to load `fast-bpe-rs`'s raw-byte merges into `tokenizers.models.BPE`.
- **Corpus materialization:**
  - `generate_synthetic_docs(count: int, seed_offset: int = 0) -> list[str]` (deterministic; `seed_offset` creates distinct eval docs).
  - `materialize_corpus(dataset, max_docs, jsonl_path, arrow_path=None, *, split="train", seed_offset=0, repeat=1) -> tuple[int, int]`: streams non-empty (`.strip() != ""`) UTF-8 documents once without buffering the full corpus in memory when `repeat == 1`, writes JSONL, and when `arrow_path` is provided writes an Arrow IPC file (`pa.ipc.new_file` with schema `text: pa.string()`) in batches (e.g., 16,384 docs per batch). Returns `(doc_count, total_utf8_bytes)`. When `repeat > 1`, repeats the materialized base docs (after applying `max_docs`) in order to scale small eval splits without downloading extra datasets.
  - `load_jsonl(path) -> list[str]`.
  - `load_arrow_column(path) -> pa.ChunkedArray`: reads eagerly into RAM via `pa.ipc.open_file(pa.OSFile(str(path), "rb")).read_all()["text"]` (not memory-mapped) so timing excludes page faults, matching `load_jsonl`.
- **Environment and metadata:**
  - `worker_env(threads: int | None) -> dict[str, str]`: starts from `os.environ.copy()`. When `threads is not None`, sets `RAYON_NUM_THREADS=str(threads)` and `TOKENIZERS_PARALLELISM="false"` if `threads == 1` else `"true"`. When `threads is None`, leaves `RAYON_NUM_THREADS` unset (or preserves caller env) and sets `TOKENIZERS_PARALLELISM` to `"true"` if unset so `tokenizers` isn't artificially crippled or noisy on subprocess fork warnings.
  - `collect_metadata(...)`: records `timestamp_utc`, `suite`, `dataset`, `vocab_size`, `runs`, `warmup`, `interleaved: True`, `max_docs`, `threads_requested`, `rayon_num_threads`, `tokenizers_parallelism`, `label`, `split_pattern`, `os`, `arch`, `cpu_model`, `cpu_count`, `ram_gb`, `python_version`, `git_sha`, `run_url`, and optional `extra` keys.
  - `summarize_runs(durations: list[float], rss_values: list[float] | None, total_bytes: int) -> dict`: computes `median_s`, `min_s`, `max_s`, `throughput_mb_s` (`(total_bytes / 1_000_000.0) / median_s`), and `peak_rss_mb_median` (or `None`).
- **Rendering:**
  - **Canonical JSON schemas** (shared across `bench_train.py`, `bench_encode.py`, and `benchmarks/rust-compare/`):
    - Single-table (`bench_train.py`):
      ```json
      {
        "metadata": { "...": "..." },
        "corpus": { "doc_count": 100, "total_bytes": 12345 },
        "results": [
          {
            "library": "fast-bpe-rs",
            "status": "ok",
            "version": "0.7.0",
            "reason": null,
            "input_format": "python list[str]",
            "actual_vocab_size": 32768,
            "notes": "fancy-regex; default wheel allocator (mimalloc v3); vocab=32768",
            "runs_s": [1.0, 1.1, 0.9],
            "median_s": 1.0,
            "min_s": 0.9,
            "max_s": 1.1,
            "throughput_mb_s": 12.345,
            "peak_rss_mb_median": 250.0
          }
        ],
        "not_applicable": [
          { "library": "tiktoken", "status": "not_applicable", "reason": "inference-only public API" }
        ]
      }
      ```
    - Multi-operation (`bench_encode.py` and `benchmarks/rust-compare/`):
      ```json
      {
        "metadata": { "...": "..." },
        "corpus": { "doc_count": 100, "total_bytes": 12345 },
        "operations": {
          "encode": {
            "doc_count": 100,
            "total_bytes": 12345,
            "results": [ { "...same row shape as above..." } ]
          }
        },
        "not_applicable": [
          { "library": "rust-gems-bpe", "status": "not_applicable", "reason": "pure-Rust crate (benchmarked in benchmarks/rust-compare/)" }
        ]
      }
      ```
      Each operation carries its own `doc_count` and `total_bytes` so `encode_long` (which adds `N - 1` newline bytes when joining docs) reports exact throughput independently of `encode` / `encode_batch` / `decode`. Row `status` values are strictly one of `"ok"`, `"skipped"`, `"parity_mismatch"`, `"error"`, or `"not_applicable"`.
  - `render_markdown(report, *, title, subtitle_lines=None) -> str`:
    - Supports both **single-table** reports (`report["results"]`) and **multi-operation** reports (`report["operations"]`, dict of `op_name -> {doc_count, total_bytes, results}`).
    - Table columns: `Library | Version | Input / Mode | Median (s) | Min (s) | Max (s) | Throughput (MB/s) | Peak RSS (MiB) | Relative | Notes` (showing `-` when Peak RSS is `None`).
    - Only rows with `status == "ok"` appear in the ranked speed table (sorted by ascending `median_s`).
    - A `Skipped / Not applicable / Failed` section explicitly separates `not_applicable`, `skipped`, `parity_mismatch`, and `error` rows with their exact `reason`.
  - `render_svg(report, *, title, subtitle) -> str`:
    - Renders a single-panel bar chart for single-table reports, or a vertically stacked multi-panel bar chart for multi-operation reports (one panel per operation that has at least one `ok` row).
    - Median bar with min–max whiskers; left margin sized (`>= 200px`) and right margin sized (`>= 180px`) so labels like `fast-bpe-rs-arrow` and `rust-gems-bpe` do not clip.
    - Also expose a CLI entry point on `_common.py` (`python benchmarks/_common.py render-svg --input-json ... --output-svg ...`) so `encode-rust` (and CI) can render SVGs from the Rust JSON report without duplicating SVG code in Rust.

### 5.2 Training Harness: `benchmarks/bench_train.py`
- **CLI (backward compatible):**
  - Existing: `--dataset`, `--vocab-size` (default `32768`), `--runs` (default `3`), `--max-docs`, `--libraries` (default `fast-bpe-rs-arrow,fast-bpe-rs,rustbpe,tokenizers`), `--label`, `--output-json`, `--output-markdown`, `--output-svg`.
  - Added: `--warmup` (default `1`, non-negative int), `--threads` (default `None`, positive int).
- **Corpus staging:** Always writes `corpus.jsonl`. Writes `corpus.arrow` when `fast-bpe-rs-arrow` is in `--libraries` and `pyarrow` is importable (if `pyarrow` is missing, the `fast-bpe-rs-arrow` worker reports `skipped`).
- **Execution order (interleaved, isolated subprocesses):**
  - Maintain `active` list of libraries.
  - Warmup rounds `0..warmup`: spawn one fresh worker subprocess per library in `active`. If a worker returns `skipped` or `error` (or exits non-zero), finalize its `LibraryResult` immediately and remove it from `active`. Discard timings for `ok` warmup runs.
  - Timed rounds `r` in `0..runs`: rotate `active` by `r % len(active)` (`active[r:] + active[:r]`). Spawn one fresh worker subprocess per library in rotated order with `env=worker_env(args.threads)`.
  - If `fast-bpe-rs` fails to import when explicitly requested, record `status == "error"` (not `skipped`); if `fast-bpe-rs-arrow` is missing `pyarrow`, record `status == "skipped"`. If any `fast-bpe-rs*` library fails with `status == "error"` or `parity_mismatch`, exit non-zero after still writing JSON/Markdown/SVG outputs so CI surfaces the diagnostic report and marks the job failed. (Optional peers returning `skipped` due to missing packages do not fail the exit code.)
- **Worker behavior (`--worker-library`):**
  - Load input **before** starting the timer:
    - `fast-bpe-rs-arrow`: `load_arrow_column(arrow_path)` (`input_format="arrow-ipc (Utf8)"`).
    - `fast-bpe-rs`, `rustbpe`, `tokenizers`: `load_jsonl(jsonl_path)` (`input_format="python list[str]"`).
    - `minbpe`: `"\n".join(load_jsonl(jsonl_path))` (`input_format="python str (\\n-joined)"`).
  - **Symmetric timing window:** Start `time.perf_counter_ns()` immediately before constructing the model/trainer and regex pattern, stop immediately after training finishes. (Required for symmetry because `rustbpe` accepts `pattern` only in `train_from_iterator`.)
    - `fast-bpe-rs`: `bpe = BPE(DEFAULT_SPLIT_PATTERN); bpe.train(vocab_size, docs)`. Notes: `"fancy-regex; default wheel allocator (mimalloc v3)"`.
    - `fast-bpe-rs-arrow`: `bpe = BPE(DEFAULT_SPLIT_PATTERN); bpe.train_arrow(vocab_size, arrow_docs)`. Notes: `"fancy-regex; default wheel allocator (mimalloc v3); Arrow-native"`.
    - `rustbpe`: `tok = rustbpe.Tokenizer(); tok.train_from_iterator(iter(docs), vocab_size, pattern=DEFAULT_SPLIT_PATTERN)`. Notes: `"fancy-regex"`.
    - `tokenizers`: construct `Tokenizer(models.BPE())`, `pre_tokenizers.Sequence([Split(Regex(DEFAULT_SPLIT_PATTERN), behavior="isolated", invert=False), ByteLevel(add_prefix_space=False, use_regex=False)])`, `trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=1, show_progress=False, initial_alphabet=pre_tokenizers.ByteLevel.alphabet())`, then `tok.train_from_iterator(docs, trainer=trainer, length=len(docs))`. Notes: `"onig; min_frequency=1"`. (Verify during implementation that `DEFAULT_SPLIT_PATTERN` compiles in `tokenizers`'s `onig` backend; if not, report `error` clearly.)
    - `minbpe`: `tok = RegexTokenizer(pattern=DEFAULT_SPLIT_PATTERN); tok.train(text, vocab_size, verbose=False)`. Notes: `"python regex; single-threaded; +<N-1> sep bytes"`.
  - **Post-run checks:** Measure `actual_vocab_size` (`bpe.vocab_size()`, `len(tok.get_mergeable_ranks())`, `tok.get_vocab_size()`, `len(tok.vocab)`). Include `actual_vocab_size` in JSON and append `vocab=<actual>` to `notes` (if `actual != vocab_size`, append `(!= target <vocab_size>)` so early stopping from corpus exhaustion or `min_frequency` differences is immediately visible).
- **Not-applicable entries:** Always include `not_applicable` rows in JSON and Markdown for `tiktoken` (`"inference-only public API"`) and `rust-gems-bpe` (`"inference-only pure-Rust crate"`).
- **Backward compatibility:** Retain all existing top-level and per-result JSON keys; new fields (`input_format`, `actual_vocab_size`, `notes`, `not_applicable`) are strictly additive.

### 5.3 Python Inference Harness: `benchmarks/bench_encode.py`
- **CLI:**
  - `--dataset` (default `wikitext-103-raw-v1`), `--vocab-size` (default `32768`), `--train-max-docs` (default `None`), `--eval-max-docs` (default `None`), `--eval-repeat` (default `1`).
  - `--model-dir` (optional existing directory containing `model.json`, `model.tiktoken`, and optionally `eval.jsonl` and `train.jsonl`).
  - `--save-model-dir` (optional directory to write `model.json`, `model.tiktoken`, `eval.jsonl` for reuse by `rust-compare` or repeat runs).
  - `--prepare-only` (flag: materialize model + `eval.jsonl` into `--save-model-dir` and exit `0` without running benchmarks).
  - `--runs` (default `5`), `--warmup` (default `1`), `--threads` (default `None`), `--parity-docs` (default `64`, non-negative int).
  - `--libraries` (default `fast-bpe-rs,tiktoken,tokenizers,rustbpe`; `minbpe` supported when passed explicitly).
  - `--operations` (default `encode,encode_long,encode_batch,decode`).
  - `--label`, `--output-json`, `--output-markdown`, `--output-svg`.
- **Shared vocabulary preparation:**
  - Unless `--model-dir` provides `model.json` and `model.tiktoken`, materialize the train split (using `seed_offset=0` for `synthetic`), train `fast-bpe-rs` (`BPE(DEFAULT_SPLIT_PATTERN).train(vocab_size, train_docs)`), and save both `model.json` and `model.tiktoken`.
  - Materialize `eval.jsonl` from `eval_split` (`seed_offset=1_000_000` for `synthetic`, `--eval-repeat` applied). Also write `reference_tokens.json` (the first `--parity-docs` docs encoded via `fast-bpe-rs.encode_ordinary`) and `metadata.json` (`doc_count`, `total_bytes`, `vocab_size_actual`).
  - Pre-encode the full `eval.jsonl`? Each worker that loads the shared vocab pre-encodes its own `eval_docs` before the `decode` timer (or loads `fast-bpe-rs`'s `encoded_docs` — since parity is enforced, they are identical; pre-encoding with the worker's own encoder also supports a self-trained `rustbpe` fallback cleanly without risking invalid IDs).
- **Library adapters:**
  - `fast-bpe-rs`: `BPE.load(model.json)`. `encode_ordinary`, `encode_ordinary_batch`, `decode_to_string`. Notes: `"uncached merge loop; default wheel allocator (mimalloc v3)"`.
  - `tiktoken`: `tiktoken.Encoding(name="bench", pat_str=pattern, mergeable_ranks=ranks, special_tokens={})`. `encode_ordinary`, `encode_ordinary_batch(docs, num_threads=effective_threads)` (explicit `num_threads` because `tiktoken` defaults to `8`, ignoring `RAYON_NUM_THREADS`), `decode`. Notes: `"whole-piece vocab lookup; num_threads=<T>"`.
  - `tokenizers`: build `vocab` (`bytes_to_unicode` encoding of every rank's bytes) and `merges` (list of `(left_str, right_str)` pairs in ascending `merged_id` order from `model.json`), construct `Tokenizer(models.BPE(vocab=vocab, merges=merges, byte_fallback=False))`, attach `pre_tokenizers.Sequence([Split(Regex(pattern), behavior="isolated", invert=False), ByteLevel(add_prefix_space=False, use_regex=False)])` and `decoders.ByteLevel()` (passing `add_prefix_space=False, use_regex=False` only if accepted by the installed version). Disable any implicit padding/truncation.
    - `encode`: `[tok.encode(d, add_special_tokens=False).ids for d in docs]`
    - `encode_long`: `tok.encode(long_doc, add_special_tokens=False).ids`
    - `encode_batch`: `[e.ids for e in tok.encode_batch(docs, add_special_tokens=False)]` (includes `.ids` extraction so output type matches `list[list[int]]`)
    - `decode`: `[tok.decode(ids, skip_special_tokens=False) for ids in encoded]`
    - Notes: `"cache_capacity=10000 (default); onig; includes .ids"`.
    - **Regex engine caveat:** if `tokenizers`'s `onig` backend produces different splits than `fancy-regex` on `DEFAULT_SPLIT_PATTERN` and fails parity, the parity gate will catch and report `parity_mismatch` with the first differing doc index and sample diff rather than silently reporting bogus numbers.
  - `rustbpe`: inspect its installed API at runtime.
    - If `encode`/`decode` are absent, return `skipped` (`"no encode/decode API"`).
    - If an external vocab loader exists, load the shared vocab and enforce strict token-ID parity.
    - Otherwise, train on `train.jsonl` (materialized whenever `rustbpe` is requested and `--model-dir` is not given; if `--model-dir` is given without `train.jsonl`, return `skipped` with `"rustbpe requires train.jsonl (cannot load external vocab)"` rather than re-downloading silently, and do not upload `train.jsonl` into the `bench-model` CI artifact) with the same `vocab_size` and `DEFAULT_SPLIT_PATTERN` during untimed setup, verify exact UTF-8 decode round-trip on the parity sample, record `vocab_source="self-trained"`, and note `"self-trained (cannot load external vocab); ID parity: match|diff"` in `notes` (do not emit `parity_mismatch` solely for tie-break differences against a different training implementation, *only* if decode round-trip fails).
  - `minbpe`: `RegexTokenizer(pattern=pattern)`, populate `merges` and `vocab` from `model.json` / `ranks`. `encode_ordinary`, `[encode_ordinary(d) for d in docs]` for `encode_batch` (noted `"no native batch API; sequential"`), `decode`.
- **Operations and parity gate:**
  - `encode`: per-doc loop over `eval_docs` returning `list[list[int]]`.
  - `encode_long`: single call on `"\n".join(eval_docs)` returning `list[int]` (measures throughput using `len(long_doc.encode("utf-8"))`).
  - `encode_batch`: single batch call over `eval_docs` returning `list[list[int]]`.
  - `decode`: per-doc loop over pre-encoded `eval_docs` returning `list[str]` (throughput measured against `total_utf8_bytes` of `eval_docs`).
  - Before timing (on the first round, or once per worker on the small `--parity-docs` subset), compare each encoded doc against `reference_tokens.json` and check `decode(ids) == doc` (UTF-8 lossless round-trip). On mismatch (for shared-vocab libraries) or decode mismatch (for any library), return `status="parity_mismatch"` with a concise diagnostic (doc index, expected/actual lengths and prefix).
- **Execution order:** Isolated subprocess per `(round, library)`, interleaved round-robin with per-round rotation after `--warmup` discarded rounds, using `worker_env(args.threads)`. Inside each worker, all requested operations run sequentially on the loaded model; peak RSS is the subprocess `ru_maxrss` across that worker.
- **Not-applicable note:** Record `rust-gems-bpe` as `"pure-Rust crate (benchmarked in benchmarks/rust-compare/)"`.

### 5.4 Standalone Rust Inference Harness: `benchmarks/rust-compare/`
- **Isolation:**
  - `benchmarks/rust-compare/Cargo.toml` includes an explicit empty `[workspace]` table so Cargo treats it as an independent workspace, never pulled into root `cargo test`, `clippy`, `fmt`, or `udeps`.
  - `benchmarks/rust-compare/Cargo.lock` is committed for reproducible CI builds.
  - Add `benchmarks/rust-compare/target/` to root `.gitignore`.
  - `[profile.release]` matches root: `lto = "fat"`, `codegen-units = 1`.
  - `fast-bpe-rs = { path = "../.." }` with default features (empty — no `python`, no `arrow`, **no `mimalloc`**), so `fast-bpe-rs` and `bpe` share the exact same Rust default allocator.
  - `bpe` crate pinned to the latest release on crates.io (verified during implementation against `github/rust-gems`). Also pin `fancy-regex = "0.21.0"`, `rayon = "1.12.0"`, `base64 = "0.22"`, `serde`, `serde_json`.
  - Minimal hand-rolled CLI parser (no `clap` dependency) and small `libc` / `/proc/self/status` `VmHWM` reader on Linux for optional per-library peak RSS (avoiding `unsafe` where possible by reading `/proc/self/status` `VmHWM:` on Linux, returning `None` on non-Linux).
- **CLI:**
  - `--tiktoken <path>` (required)
  - `--corpus-jsonl <path>` (required)
  - `--pattern <str>` (optional, defaults to `BPE::DEFAULT_SPLIT_PATTERN`)
  - `--runs <usize>` (default `5`), `--warmup <usize>` (default `1`), `--threads <usize>` (optional; configures `rayon::ThreadPoolBuilder::new().num_threads(n).build_global()`)
  - `--parity-docs <usize>` (default `64`)
  - `--dataset <str>` (optional metadata label), `--label <str>` (optional metadata label)
  - `--output-json <path>`, `--output-markdown <path>`
  - Internal `--measure-rss <impl>` flag: spawns itself once per implementation (`fast-bpe-rs`, `rust-gems-bpe`) to run a single full pass and print isolated `peak_rss_mb` (from `/proc/self/status` `VmHWM` on Linux), so per-library peak RSS is never contaminated by the other crate while timed rounds stay in-process for low-jitter interleaving.
- **Operations and parity:**
  - Parse `--tiktoken` into `Vec<Vec<u8>>` sorted by rank `0..V`.
  - Build:
    - `fast_raw = BPE::load_tiktoken(&tiktoken, Some("(?s).+"), None::<...>)`
    - `fast_split = BPE::load_tiktoken(&tiktoken, Some(&pattern), None::<...>)`
    - `gems = bpe::BytePairEncoding::from_dictionary(tokens, None)` (using the `bpe` crate's recommended fastest exact encoding method, verified from docs during implementation — expected `encode_via_backtracking`, and `decode_tokens` for decode; record exact method name in `notes`).
    - `regex = fancy_regex::Regex::new(&pattern)` (same compiled regex crate and pattern for `gems`'s split modes).
  - Operations:
    1. `encode_raw`: per-doc `fast_raw.encode_ordinary(doc)` vs `gems.encode_via_backtracking(doc.as_bytes())`.
    2. `encode_split`: per-doc `fast_split.encode_ordinary(doc)` vs iterating `regex.find_iter(doc)` and calling `gems.encode_via_backtracking(m.as_bytes())` per match.
    3. `encode_split_batch`: `fast_split.encode_ordinary_batch(&docs)` vs `docs.par_iter().map(...)` with the same `regex` + `gems`.
    4. `decode_split`: per-doc `fast_split.decode(ids.iter().copied())` vs `gems.decode_tokens(ids)` (or decoding slice).
  - **Strict parity gate:** Before timing, compare the first `--parity-docs` docs for exact `Vec<u32>` equality on `encode_raw`, `encode_split`, and `encode_split_batch`, and exact `Vec<u8>` equality with `doc.as_bytes()` on `decode_split`. On any mismatch, record `status: "parity_mismatch"` for that operation and exit non-zero if `fast-bpe-rs` fails round-trip.
  - **Timing:** Interleaved round-robin with per-round rotation after `--warmup` discarded rounds, using `std::hint::black_box` on both input slices and encoded/decoded outputs (plus accumulating total token/byte count).
  - **Output:** Emits the exact same multi-operation JSON schema consumed by `benchmarks/_common.py` (so `render-svg` works directly) plus a matching Markdown summary table.

### 5.5 GitHub Actions Workflow: `.github/workflows/benchmark.yml`
- **Inputs:**
  - `suite`: choice `all` (default), `train`, `train-small`, `encode-python`, `encode-rust`
  - `dataset`: choice `wikitext-103-raw-v1` (default), `wikitext-2-raw-v1`, `tinystories`, `synthetic`
  - `vocab_size`: string `"32768"`
  - `runs`: string `"3"`
  - `warmup`: string `"1"`
  - `threads`: string `""` (blank = runner default)
  - `libraries`: string `"fast-bpe-rs-arrow,fast-bpe-rs,rustbpe,tokenizers"`
  - `max_docs`: string `""`
  - `small_max_docs`: string `"200"`
  - `small_vocab_size`: string `"1024"`
- **Jobs** (all `runs-on: ubuntu-latest`, `timeout-minutes: 45`, `permissions: contents: read`):
  1. `train`: runs when `suite` is `all` or `train`. Builds `fast-bpe-rs` release wheel in `.bench-venv` (Python 3.12), installs requested peers (`tokenizers>=0.20,<1.0`, `rustbpe` with fallback to `git+https://github.com/karpathy/rustbpe.git`, `minbpe` from git if listed), runs `bench_train.py`.
  2. `train-small`: runs when `suite` is `all` or `train-small`. Uses `wikitext-2-raw-v1` (or `synthetic` if `inputs.dataset == 'synthetic'`), `--max-docs ${{ inputs.small_max_docs }}`, `--vocab-size ${{ inputs.small_vocab_size }}`, `--libraries fast-bpe-rs-arrow,fast-bpe-rs,rustbpe,tokenizers,minbpe`.
  3. `encode-python`: runs when `suite` is `all` or `encode-python`. Installs `tiktoken`, `tokenizers>=0.20,<1.0`, `rustbpe` (with git fallback), `minbpe` (from git). Runs `bench_encode.py` saving the shared model (`--save-model-dir bench-model`), then runs a small slice (`--model-dir bench-model --eval-max-docs ${{ inputs.small_max_docs }} --libraries fast-bpe-rs,tiktoken,tokenizers,minbpe`) for `minbpe`. Uploads `bench-model` artifact (`retention-days: 1`) for `encode-rust`.
  4. `encode-rust`: `needs: [encode-python]`, `if: ${{ !cancelled() && (inputs.suite == 'encode-rust' || (inputs.suite == 'all' && needs.encode-python.result == 'success')) }}` (using `!cancelled()` so `encode-rust` is not auto-skipped when `encode-python` is skipped). Downloads `bench-model` when `suite == 'all'`, otherwise builds the wheel and runs `bench_encode.py --prepare-only --save-model-dir bench-model`. Runs `cargo test --manifest-path benchmarks/rust-compare/Cargo.toml`, then `cargo run --manifest-path benchmarks/rust-compare/Cargo.toml --release -- ...`, then renders SVG via `_common.py render-svg`.
- Each job appends its Markdown report(s) to `$GITHUB_STEP_SUMMARY` and uploads its `bench-results-*` artifact.

### 5.6 Documentation and Tests
- `benchmarks/README.md`: update with usage for `bench_train.py`, `bench_encode.py`, `benchmarks/rust-compare/`, the fairness methodology, and explicit disclosure notes.
- `python/tests/test_bench_train.py`: retain existing tests; add tests covering `--warmup`, `--threads`, Arrow IPC loading, `actual_vocab_size` / `input_format` / `not_applicable` fields, and `ruff` compliance.
- `python/tests/test_bench_encode.py`: synthetic smoke tests comparing `fast-bpe-rs` and `tiktoken` (already in `dev` dependencies) covering all 4 operations, `--prepare-only` / `--model-dir` reuse, JSON/Markdown/SVG generation, missing-peer skipping, and `parity_mismatch` detection.
- `benchmarks/rust-compare` unit tests: `.tiktoken` parsing, exact parity between `fast-bpe-rs` and `bpe` (raw, split, decode) on a small trained model, and JSON/Markdown report formatting.

## 6. PR Split and Rollout Plan

1. **PR 1 (`perf(bench): harden training benchmark fairness and extract shared helper`):** (branched from latest `origin/main`, currently `a9556b8c`, after `git fetch origin`)
   - `docs/superpowers/specs/2026-12-25-fair-benchmarks-design.md`
   - `benchmarks/_common.py`
   - `benchmarks/bench_train.py`
   - `python/tests/test_bench_train.py`
2. **PR 2 (`perf(bench): add Python and Rust inference benchmarks and update workflow`):**
   - `benchmarks/bench_encode.py`
   - `benchmarks/rust-compare/` (`Cargo.toml`, `Cargo.lock`, `src/main.rs`)
   - `.github/workflows/benchmark.yml`
   - `.gitignore`
   - `benchmarks/README.md`
   - `python/tests/test_bench_encode.py`
3. **Verification:**
   - Locally: `ruff check .`, `ruff format --check .`, `pytest`, root `cargo fmt --all --check`, `cargo clippy --all-targets --all-features -- -D warnings`, `cargo test`, `rust-compare` `fmt`/`clippy`/`test`, plus an end-to-end local run in `.bench-venv` (Python 3.12) to verify every peer installs/runs cleanly and confirm `small_max_docs=200` / `small_vocab_size=1024` completes quickly with `minbpe`.
   - Remote: push PR 2 branch, trigger `gh workflow run benchmark.yml --ref <pr2-branch> -f suite=all`, wait for completion, download/inspect results, and present the official `ubuntu-latest` tables to the user (before deciding on any `README.md` update or optimization follow-up).

## 7. Decisions Made as Proposals (Check While Reading)

The user requested training + inference across all 5 peers, repo-ready harnesses, and a GitHub Actions run, and approved Approach A. The following details were proposed by the designer and can be adjusted before implementation:

- **Default datasets:** `wikitext-103-raw-v1` train (`vocab_size=32768`) for full training and shared inference vocab; `wikitext-103-raw-v1` `test` split for inference; `wikitext-2-raw-v1` (`max_docs=200`, `vocab_size=1024`) for `minbpe` small-scale runs (subject to local timing check so `minbpe` stays well under a minute).
- **Default counts:** `warmup=1`, `runs=3` in CI (and `5` default for local inference scripts), `parity_docs=64`.
- **Thread pinning in CI:** `threads` left blank by default (runner default, typically 4 vCPUs on `ubuntu-latest`) and explicitly passed to `tiktoken.encode_ordinary_batch(..., num_threads=...)` and recorded in report metadata.
- **Python `decode` return type:** standardized on `str` (`decode_to_string` for `fast-bpe-rs`); Rust `decode_split` standardized on `Vec<u8>`.
- **Allocator:** `fast-bpe-rs` Python wheel keeps its shipped `mimalloc` v3 (disclosed in `notes`); `benchmarks/rust-compare/` uses default system allocator for both `fast-bpe-rs` and `bpe`.
- **`README.md` numbers:** kept unchanged until the user reviews the completed GitHub Actions output.

## 8. Left to the Builder

- Exact CLI argument parsing code in `benchmarks/rust-compare/src/main.rs`.
- Exact latest compatible version of the `bpe` crate on crates.io and exact method names matching its docs (e.g., `encode_via_backtracking` vs `encode_via_table`, `decode_tokens`).
- Runtime API inspection and adapter wiring for `rustbpe`'s installed version (external vocab load vs. self-trained vs. skipped).
- Internal helper naming, SVG layout/padding constants, and exact wording of diagnostic messages.
- Tuning `small_max_docs` / `small_vocab_size` defaults if local verification shows `minbpe` takes longer than ~60 seconds.
