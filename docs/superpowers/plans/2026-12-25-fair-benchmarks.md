# Fair Comparative Benchmark Suite Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and run a fair, reproducible training and inference benchmark suite comparing `fast-bpe-rs` against all five peers in `README.md`'s Comparison table (`tiktoken`, `tokenizers`, `rustbpe`, `minbpe`, `github/rust-gems` `bpe`), delivered as two stacked PRs plus a GitHub Actions `ubuntu-latest` run.

**Architecture:** Extract shared corpus staging (JSONL + eager Arrow IPC), metadata, environment control, stats, and single/multi-operation Markdown/SVG rendering into `benchmarks/_common.py`. Harden `benchmarks/bench_train.py` (PR 1), then add `benchmarks/bench_encode.py`, an isolated standalone Rust crate `benchmarks/rust-compare/` (using the default system allocator and sharing `fancy-regex` for split mode), updated `.github/workflows/benchmark.yml`, and docs (PR 2).

**Tech Stack:** Python `>=3.10` (`3.12` in `.bench-venv` / CI), `uv`, `maturin`, `pyarrow`, `datasets`, `tiktoken`, `tokenizers <1.0`, `rustbpe`, `minbpe`, `pytest`, `ruff`; Rust (edition 2024, MSRV 1.85), `fast-bpe-rs`, `bpe` (`github/rust-gems`), `fancy-regex`, `rayon`, `base64`, `serde`, `serde_json`; GitHub Actions (`ubuntu-latest`).

**Spec:** `docs/superpowers/specs/2026-12-25-fair-benchmarks-design.md`

## Global Constraints

- Base PR 1 on latest `origin/main` (`a9556b8c`, after `git fetch origin`); base PR 2 on PR 1's branch.
- Python `>=3.10`; `.bench-venv` and CI use Python `3.12`.
- `ruff` (`target-version = "py310"`, `select = ["E", "F", "I"]`) must pass across `.` (`uv run ruff check .` and `uv run ruff format --check .`).
- Root `Cargo.toml`, `Cargo.lock`, crates.io package, and `.github/workflows/ci.yml` must remain untouched by peer benchmark dependencies; `benchmarks/rust-compare/Cargo.toml` must declare an empty `[workspace]` table.
- Conventional Commits required (`commitlint.config.cjs`); never include `TAG=` or `CONV=` lines in commit messages.
- Do not include diff line/file counts (`+N/-M`), commit SHA ranges, or test pass-count numbers in PR descriptions.
- Preserve backward compatibility for existing `benchmarks/bench_train.py` CLI flags and `python/tests/test_bench_train.py` JSON schema keys.
- `benchmarks/rust-compare/` compiles `fast-bpe-rs = { path = "../.." }` with no default features (no `mimalloc`, no `python`, no `arrow`).
- Report all benchmark numbers honestly; never edit `README.md` with numbers before user review of the GitHub Actions run.
- Use `Gemini Pro Next` if dispatching subagents; do not fall back to Gemini 4 Neon (execute natively in this session while `Gemini Pro Next` subagent quota is exhausted).

## Review Focus

1. **`--warmup 0` with a missing or failing peer:** `bench_train.py` and `bench_encode.py` must record `skipped`/`error` on round 1 and drop the library instead of retrying all `runs` rounds or crashing. (Pinned in Tasks 2 and 3.)
2. **`fast-bpe-rs` import failure vs. optional peer skip:** A broken/missing `fast-bpe-rs` must record `status == "error"`, still write JSON/Markdown/SVG diagnostics, and exit non-zero; missing optional peers (and missing `pyarrow` for `fast-bpe-rs-arrow`) must record `status == "skipped"` and exit `0`. (Pinned in Tasks 2 and 3.)
3. **`--model-dir` without `train.jsonl` when `rustbpe` needs self-training:** `bench_encode.py` must return `status == "skipped"` with `"rustbpe requires train.jsonl (cannot load external vocab)"` instead of crashing or re-downloading the training split. (Pinned in Task 3.)
4. **Parity mismatch detection (Python and Rust):** Any shared-vocab encoder returning different token IDs on `--parity-docs` (or any decoder failing UTF-8 round-trip) must be marked `status == "parity_mismatch"`, excluded from the ranked speed table, and report the first differing doc index. (Pinned in Tasks 3 and 4.)
5. **Corpus `repeat` + `max_docs` ordering and `bytes_to_unicode()` bijectivity:** `materialize_corpus` must repeat *after* applying `max_docs` (and stream without buffering when `repeat == 1`), and `bytes_to_unicode()` must bijectively map all 256 byte values (`0..=255`) so `tokenizers` round-trips ASCII, whitespace, CJK, and emoji identically to `fast-bpe-rs`. (Pinned in Tasks 1 and 3.)

---

## File Structure

### PR 1 (`feat/bench-train-fairness`)
- Create: `docs/superpowers/specs/2026-12-25-fair-benchmarks-design.md` (already written; update `Status: Approved`)
- Create: `docs/superpowers/plans/2026-12-25-fair-benchmarks.md` (this file)
- Create: `benchmarks/_common.py` — shared constants, `bytes_to_unicode`, corpus staging (JSONL + Arrow IPC), env/metadata, stats, single/multi-operation Markdown & SVG rendering, `render-svg` CLI.
- Create: `python/tests/test_bench_common.py` — unit tests for `_common.py`.
- Modify: `benchmarks/bench_train.py` — reuse `_common.py`; add `--warmup`, `--threads`, Arrow IPC staging, interleaved rotated rounds, symmetric init+train timing, `min_frequency=1`, `actual_vocab_size`, `not_applicable`, and exit-code rules.
- Modify: `python/tests/test_bench_train.py` — preserve existing assertions and add fairness/edge-case tests.

### PR 2 (`feat/bench-encode-and-rust-compare`)
- Create: `benchmarks/bench_encode.py` — Python inference harness (`encode`, `encode_long`, `encode_batch`, `decode`) with shared vocab prep/reuse, parity gate, and interleaved isolated subprocesses.
- Create: `python/tests/test_bench_encode.py` — unit/smoke tests against `tiktoken` and parity/error edge cases.
- Create: `benchmarks/rust-compare/Cargo.toml` — standalone Cargo workspace package (`[workspace]`).
- Create: `benchmarks/rust-compare/Cargo.lock` — committed lockfile generated by Cargo.
- Create: `benchmarks/rust-compare/build.rs` — reads `fast-bpe-rs` and `bpe` crate versions from `Cargo.lock` (plus `rustc --version`) for report metadata.
- Create: `benchmarks/rust-compare/src/main.rs` — Rust inference harness (`encode_raw`, `encode_split`, `encode_split_batch`, `decode_split`), `--measure-rss` self-spawn, parity gate, canonical JSON/Markdown output, unit tests.
- Modify: `.gitignore` — add `benchmarks/rust-compare/target/`.
- Modify: `.github/workflows/benchmark.yml` — multi-job suite (`train`, `train-small`, `encode-python`, `encode-rust`) with `suite` input and shared `bench-model` artifact.
- Modify: `benchmarks/README.md` — document all harnesses, fairness methodology, and disclosure notes.

---

## PR 1 Tasks

### Task 1: Create Branch from `origin/main` and Build `benchmarks/_common.py`

**Files:**
- Create: `benchmarks/_common.py`
- Test: `python/tests/test_bench_common.py`
- Modify: `docs/superpowers/specs/2026-12-25-fair-benchmarks-design.md` (`Status: Draft (awaiting review)` -> `Status: Approved`)

**Interfaces:**
- Consumes: Python stdlib + optional `pyarrow` (only when `arrow_path` is passed or `load_arrow_column` is called) + optional `datasets` (only for non-synthetic datasets).
- Produces (in `benchmarks/_common.py`):
  - `DEFAULT_SPLIT_PATTERN: str`
  - `DATASET_SPECS: dict[str, tuple[str, str | None, str, str]]` (`repo, config, train_split, eval_split`)
  - `SUPPORTED_DATASETS: tuple[str, ...]`
  - `DEFAULT_SYNTHETIC_DOCS: int = 2000`
  - `LIBRARY_COLORS: dict[str, str]`
  - `positive_int(value: str) -> int`
  - `non_negative_int(value: str) -> int`
  - `pkg_version(dist_name: str) -> str | None`
  - `peak_rss_mb() -> float`
  - `bytes_to_unicode() -> dict[int, str]`
  - `generate_synthetic_docs(count: int, seed_offset: int = 0) -> list[str]`
  - `materialize_corpus(dataset: str, max_docs: int | None, jsonl_path: Path, arrow_path: Path | None = None, *, split: str = "train", seed_offset: int = 0, repeat: int = 1) -> tuple[int, int]`
  - `load_jsonl(path: Path) -> list[str]`
  - `load_arrow_column(path: Path) -> Any` (returns `pyarrow.ChunkedArray` read eagerly via `pa.ipc.open_file(pa.OSFile(str(path), "rb")).read_all()["text"]`)
  - `worker_env(threads: int | None) -> dict[str, str]`
  - `collect_metadata(*, suite: str, dataset: str, vocab_size: int, runs: int, warmup: int, max_docs: int | None, threads: int | None, label: str | None, split_pattern: str = DEFAULT_SPLIT_PATTERN, extra: dict[str, Any] | None = None) -> dict[str, Any]`
  - `summarize_runs(durations: list[float], rss_values: list[float] | None, total_bytes: int) -> dict[str, Any]`
  - `render_markdown(report: dict[str, Any], *, title: str, subtitle_lines: list[str] | None = None) -> str`
  - `render_svg(report: dict[str, Any], *, title: str, subtitle: str) -> str`
  - `main(argv: list[str] | None = None) -> int` supporting `render-svg --input-json <path> --output-svg <path> [--title <str>] [--subtitle <str>]`.

- [ ] **Step 1: Fetch `origin/main` and create `feat/bench-train-fairness` branch**

Run:
```bash
git fetch origin main && git checkout -b feat/bench-train-fairness origin/main
```
Expected: Switched to new branch `feat/bench-train-fairness` at `a9556b8c` with untracked `docs/superpowers/` intact. Also rebuild the editable release extension in `.venv` so tests run against `0.7.0`:
```bash
export PATH="$HOME/.cargo/bin:$PATH" && uv run maturin develop --release
```

- [ ] **Step 2: Write failing tests in `python/tests/test_bench_common.py`**

```python
from __future__ import annotations

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parents[2] / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import _common  # noqa: E402


def test_bytes_to_unicode_is_bijective_over_256_bytes() -> None:
    mapping = _common.bytes_to_unicode()
    assert set(mapping.keys()) == set(range(256))
    assert len(set(mapping.values())) == 256
    assert mapping[ord("a")] == "a"
    assert mapping[ord(" ")] == "\u0120"
    assert mapping[ord("\n")] == "\u010a"


def test_materialize_corpus_repeats_after_max_docs_and_writes_arrow(
    tmp_path: Path,
) -> None:
    jsonl_path = tmp_path / "corpus.jsonl"
    arrow_path = tmp_path / "corpus.arrow"
    count, total_bytes = _common.materialize_corpus(
        "synthetic", 5, jsonl_path, arrow_path=arrow_path, repeat=3, seed_offset=10
    )
    docs = _common.load_jsonl(jsonl_path)
    assert count == 15
    assert len(docs) == 15
    assert docs[:5] == docs[5:10] == docs[10:15]
    assert docs[0] != _common.generate_synthetic_docs(1, seed_offset=0)[0]
    assert total_bytes == sum(len(d.encode("utf-8")) for d in docs)

    arrow_col = _common.load_arrow_column(arrow_path)
    assert arrow_col.to_pylist() == docs


def test_worker_env_controls_rayon_and_tokenizers() -> None:
    env_one = _common.worker_env(1)
    assert env_one["RAYON_NUM_THREADS"] == "1"
    assert env_one["TOKENIZERS_PARALLELISM"] == "false"

    env_four = _common.worker_env(4)
    assert env_four["RAYON_NUM_THREADS"] == "4"
    assert env_four["TOKENIZERS_PARALLELISM"] == "true"


def test_render_markdown_and_svg_multi_operation_and_cli(tmp_path: Path) -> None:
    report = {
        "metadata": {
            "suite": "encode-rust",
            "dataset": "synthetic",
            "vocab_size": 512,
            "runs": 2,
            "warmup": 1,
            "interleaved": True,
            "threads_requested": 4,
            "rayon_num_threads": "4",
            "tokenizers_parallelism": "true",
            "os": "Linux",
            "cpu_model": "TestCPU",
            "cpu_count": 4,
            "ram_gb": 16.0,
            "python_version": "3.12.0",
            "git_sha": "abc1234",
            "timestamp_utc": "2026-12-25T00:00:00+00:00",
        },
        "corpus": {"doc_count": 10, "total_bytes": 1000},
        "operations": {
            "encode_raw": {
                "doc_count": 10,
                "total_bytes": 1000,
                "results": [
                    {
                        "library": "fast-bpe-rs",
                        "status": "ok",
                        "version": "0.7.0",
                        "input_format": "raw &str",
                        "runs_s": [0.02, 0.03],
                        "median_s": 0.025,
                        "min_s": 0.02,
                        "max_s": 0.03,
                        "throughput_mb_s": 0.04,
                        "peak_rss_mb_median": None,
                        "notes": "default allocator",
                    },
                    {
                        "library": "broken-lib",
                        "status": "parity_mismatch",
                        "reason": "doc 0 differs",
                    },
                ],
            }
        },
        "not_applicable": [
            {"library": "tiktoken", "status": "not_applicable", "reason": "Python only"}
        ],
    }
    md = _common.render_markdown(report, title="Rust Encode")
    assert "`fast-bpe-rs`" in md
    assert "| - |" in md
    assert "parity_mismatch" in md
    assert "doc 0 differs" in md
    assert "tiktoken" in md
    # broken-lib must not appear in the ranked table row (before Skipped section).
    ranked_part = md.split("### Skipped / Not applicable / Failed")[0]
    assert "broken-lib" not in ranked_part

    json_path = tmp_path / "r.json"
    svg_path = tmp_path / "r.svg"
    json_path.write_text(json.dumps(report), encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            str(BENCH_DIR / "_common.py"),
            "render-svg",
            "--input-json",
            str(json_path),
            "--output-svg",
            str(svg_path),
        ],
        check=True,
    )
    root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
    assert root.tag.endswith("svg")
```

- [ ] **Step 3: Run test to verify it fails**

Run: `uv run pytest python/tests/test_bench_common.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named '_common'`.

- [ ] **Step 4: Implement `benchmarks/_common.py` and mark spec `Status: Approved`**

Implement all functions in the Interfaces block matching Section 5.1 of the spec:
- Stream directly to JSONL (and batched Arrow IPC, batch size `16_384`, schema `pa.schema([("text", pa.string())])`) without holding the full dataset in memory when `repeat == 1`. When `repeat > 1`, collect the capped base docs into a list and iterate `for _ in range(repeat)`.
- For `load_arrow_column`, use `with pa.OSFile(str(path), "rb") as src, pa.ipc.open_file(src) as reader: return reader.read_all()["text"]` (eagerly read into RAM, no lazy mmap faults).
- Keep `pyarrow` and `datasets` imports **lazy** (inside functions only) so `python3 benchmarks/_common.py render-svg` runs with bare stdlib Python 3.10+ (no venv required).
- For `render_markdown`, support both `report["results"]` (single table) and `report["operations"]` (`op_name -> {doc_count, total_bytes, results}`). Render `### Skipped / Not applicable / Failed` listing `not_applicable`, `skipped`, `parity_mismatch`, and `error` rows prefixed with `[status]`.
- For `render_markdown` and `render_svg`, treat `metadata.python_version` as optional/`None` (so Rust-generated reports without a Python runtime render cleanly) and display `metadata.rust_version` when present.
- For `render_svg`, render one horizontal-bar panel for single-table reports or vertically stacked panels for multi-operation reports (one panel per op with `ok` rows), `margin_left = 200`, `margin_right = 180`, `width = 900`. In `main()` `render-svg`, derive default title/subtitle from `report["metadata"]` and `report["corpus"]` when omitted.
- Update `docs/superpowers/specs/2026-12-25-fair-benchmarks-design.md` line 4 to `Status: Approved`.

- [ ] **Step 5: Run tests and ruff**

Run: `uv run pytest python/tests/test_bench_common.py -v && uv run ruff check . && uv run ruff format --check .`
Expected: PASS (0 failures, 0 lint/format errors).

- [ ] **Step 6: Commit**

```bash
git add docs/superpowers/specs/2026-12-25-fair-benchmarks-design.md docs/superpowers/plans/2026-12-25-fair-benchmarks.md benchmarks/_common.py python/tests/test_bench_common.py
git commit -m "perf(bench): add shared benchmark helpers and design docs"
```

---

### Task 2: Harden `benchmarks/bench_train.py` for Fairness (PR 1)

**Files:**
- Modify: `benchmarks/bench_train.py`
- Modify: `python/tests/test_bench_train.py`

**Interfaces:**
- Consumes: `benchmarks/_common.py` (all helpers from Task 1 via `sys.path` guard + `import _common  # noqa: E402`).
- Produces: CLI `benchmarks/bench_train.py` preserving all existing flags plus `--warmup` (default `1`, `non_negative_int`) and `--threads` (default `None`, `positive_int`), emitting the canonical single-table JSON schema (Section 5.1) + Markdown + SVG.
- Exit code contract: exits `1` (after still writing requested output files) if any requested `fast-bpe-rs*` library finishes with `status in {"error", "parity_mismatch"}`; exits `0` when optional peers are `skipped`.

- [ ] **Step 1: Add failing tests to `python/tests/test_bench_train.py`**

Keep all three existing tests intact and append:
```python
def test_bench_train_warmup_threads_and_fairness_metadata(tmp_path: Path) -> None:
    json_path = tmp_path / "results.json"
    md_path = tmp_path / "results.md"
    subprocess.run(
        [
            sys.executable,
            str(BENCH_SCRIPT),
            "--dataset",
            "synthetic",
            "--vocab-size",
            "270",
            "--warmup",
            "1",
            "--runs",
            "2",
            "--threads",
            "2",
            "--max-docs",
            "40",
            "--libraries",
            "fast-bpe-rs-arrow,fast-bpe-rs",
            "--output-json",
            str(json_path),
            "--output-markdown",
            str(md_path),
        ],
        check=True,
    )
    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["metadata"]["warmup"] == 1
    assert report["metadata"]["interleaved"] is True
    assert report["metadata"]["threads_requested"] == 2
    assert report["metadata"]["rayon_num_threads"] == "2"

    by_lib = {row["library"]: row for row in report["results"]}
    assert by_lib["fast-bpe-rs-arrow"]["input_format"] == "arrow-ipc (Utf8)"
    assert by_lib["fast-bpe-rs"]["input_format"] == "python list[str]"
    assert by_lib["fast-bpe-rs"]["actual_vocab_size"] == 270
    assert by_lib["fast-bpe-rs-arrow"]["actual_vocab_size"] == 270

    na_libs = {row["library"] for row in report["not_applicable"]}
    assert {"tiktoken", "rust-gems-bpe"} <= na_libs
    md = md_path.read_text(encoding="utf-8")
    assert "tiktoken" in md
    assert "rust-gems-bpe" in md


def test_bench_train_warmup_zero_and_missing_peer_exits_zero(tmp_path: Path) -> None:
    json_path = tmp_path / "results.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(BENCH_SCRIPT),
            "--dataset",
            "synthetic",
            "--vocab-size",
            "260",
            "--warmup",
            "0",
            "--runs",
            "2",
            "--max-docs",
            "20",
            "--libraries",
            "fast-bpe-rs,minbpe",
            "--output-json",
            str(json_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(json_path.read_text(encoding="utf-8"))
    by_lib = {row["library"]: row for row in report["results"]}
    assert by_lib["fast-bpe-rs"]["status"] == "ok"
    assert len(by_lib["fast-bpe-rs"]["runs_s"]) == 2
    assert by_lib["minbpe"]["status"] in {"skipped", "ok"}


def test_bench_train_fast_bpe_import_failure_exits_nonzero(tmp_path: Path) -> None:
    # Run via a wrapper script that blocks importing fast_bpe_rs in child processes
    # using sitecustomize.py on PYTHONPATH.
    blocker = tmp_path / "block"
    blocker.mkdir()
    (blocker / "sitecustomize.py").write_text(
        "import sys; sys.modules['fast_bpe_rs'] = None\n", encoding="utf-8"
    )
    json_path = tmp_path / "results.json"
    env = {**os.environ, "PYTHONPATH": str(blocker)}
    proc = subprocess.run(
        [
            sys.executable,
            str(BENCH_SCRIPT),
            "--dataset",
            "synthetic",
            "--vocab-size",
            "260",
            "--warmup",
            "0",
            "--runs",
            "1",
            "--max-docs",
            "10",
            "--libraries",
            "fast-bpe-rs",
            "--output-json",
            str(json_path),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode != 0
    assert json_path.is_file()
    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["results"][0]["status"] == "error"
```

- [ ] **Step 2: Run new tests to verify they fail**

Run: `uv run pytest python/tests/test_bench_train.py -v`
Expected: FAIL (unrecognized `--warmup` / `--threads` flags).

- [ ] **Step 3: Refactor `benchmarks/bench_train.py` per Section 5.2 of the spec**

- Replace duplicated helpers with `_common.*`.
- Add `--warmup` (default `1`) and `--threads` (default `None`), plus hidden `--arrow-file` for worker subprocesses.
- Stage `corpus.jsonl` always, and `corpus.arrow` when `"fast-bpe-rs-arrow"` is requested and `importlib.util.find_spec("pyarrow") is not None`.
- In `_run_worker`:
  - `fast-bpe-rs`: `ImportError` -> `status="error"`. Load JSONL before timer. Inside timer: `bpe = BPE(DEFAULT_SPLIT_PATTERN); bpe.train(vocab_size, docs)`. Return `actual_vocab_size=bpe.vocab_size()`, `input_format="python list[str]"`, `notes` with `fancy-regex; default wheel allocator (mimalloc v3); vocab=<n>`.
  - `fast-bpe-rs-arrow`: missing `pyarrow` -> `status="skipped"`; missing `fast_bpe_rs` -> `status="error"`. Load Arrow via `_common.load_arrow_column(arrow_path)` before timer. Inside timer: `bpe = BPE(DEFAULT_SPLIT_PATTERN); bpe.train_arrow(vocab_size, arrow_docs)`. Return `actual_vocab_size=bpe.vocab_size()`, `input_format="arrow-ipc (Utf8)"`, `notes` with `fancy-regex; default wheel allocator (mimalloc v3); Arrow-native; vocab=<n>`.
  - `rustbpe`: `ImportError` -> `status="skipped"`. Load JSONL before timer. Inside timer: `tok = rustbpe.Tokenizer(); tok.train_from_iterator(iter(docs), vocab_size, pattern=DEFAULT_SPLIT_PATTERN)`. `actual_vocab_size = len(tok.get_mergeable_ranks())`.
  - `tokenizers`: `ImportError` -> `status="skipped"`. Check `train_from_iterator` and `BpeTrainer`. Load JSONL before timer. Inside timer: construct `Tokenizer(models.BPE())`, `Split(Regex(DEFAULT_SPLIT_PATTERN), behavior="isolated", invert=False)` + `ByteLevel(add_prefix_space=False, use_regex=False)`, `BpeTrainer(vocab_size=vocab_size, min_frequency=1, show_progress=False, initial_alphabet=pre_tokenizers.ByteLevel.alphabet())`, then `tok.train_from_iterator(docs, trainer=trainer, length=len(docs))`. `actual_vocab_size = tok.get_vocab_size()`.
  - `minbpe`: `ImportError` -> `status="skipped"`. Load JSONL and `text = "\n".join(docs)` before timer (record `sep_bytes = max(len(docs) - 1, 0)`). Inside timer: `tok = RegexTokenizer(pattern=DEFAULT_SPLIT_PATTERN); tok.train(text, vocab_size, verbose=False)`. `actual_vocab_size = len(tok.vocab)`.
  - Append ` (!= target {vocab_size})` to `notes` when `actual_vocab_size != vocab_size`.
- Interleaved scheduling:
  - Warmup rounds `0..args.warmup`: spawn each library in `active` in order; on non-`ok` (or non-zero exit code -> `status="error"`), finalize and drop from `active`.
  - Timed rounds `r` in `0..args.runs`: rotate `order = active[r % len(active):] + active[:r % len(active)]`; spawn each; on non-`ok`, finalize and drop from `active`.
- Include `not_applicable` list (`tiktoken`, `rust-gems-bpe`).
- Always write requested JSON/Markdown/SVG before returning `1` if any `fast-bpe-rs*` row has `status in {"error", "parity_mismatch"}`.

- [ ] **Step 4: Run tests and lint**

Run: `uv run pytest python/tests/test_bench_train.py python/tests/test_bench_common.py -v && uv run ruff check . && uv run ruff format --check .`
Expected: PASS.

- [ ] **Step 5: Commit and verify PR 1 is clean**

```bash
git add benchmarks/bench_train.py python/tests/test_bench_train.py
git commit -m "perf(bench): harden training benchmark fairness and interleaving"
git status -sb
```

---

## PR 2 Tasks

### Task 3: Provision `.bench-venv` (Python 3.12), Inspect Peer APIs, and Build `benchmarks/bench_encode.py`

**Files:**
- Create: `benchmarks/bench_encode.py`
- Test: `python/tests/test_bench_encode.py`

**Interfaces:**
- Consumes: `benchmarks/_common.py`, `fast_bpe_rs.BPE`.
- Produces: CLI `benchmarks/bench_encode.py` with flags `--dataset`, `--vocab-size` (default `32768`), `--train-max-docs`, `--eval-max-docs`, `--eval-repeat` (default `1`), `--model-dir`, `--save-model-dir`, `--prepare-only`, `--runs` (default `5`), `--warmup` (default `1`), `--threads`, `--parity-docs` (default `64`), `--libraries` (default `fast-bpe-rs,tiktoken,tokenizers,rustbpe`), `--operations` (default `encode,encode_long,encode_batch,decode`), `--label`, `--output-json`, `--output-markdown`, `--output-svg`.
- Saved model directory layout (`--save-model-dir`): `model.json`, `model.tiktoken`, `eval.jsonl`, `reference_tokens.json`, `metadata.json` (never writes `train.jsonl` into `--save-model-dir` so CI artifacts stay small).
- Emits the canonical multi-operation JSON schema (Section 5.1) + Markdown + SVG. Exits `1` (after writing outputs) if `fast-bpe-rs` finishes with `status in {"error", "parity_mismatch"}`.

- [ ] **Step 1: Branch PR 2 from PR 1, set up `.bench-venv` (Python 3.12), and inspect exact peer library APIs**

Run (follow `managing-python-dependencies`: use `uv`, never global pip):
```bash
git checkout -b feat/bench-encode-and-rust-compare feat/bench-train-fairness
export PATH="$HOME/.cargo/bin:$PATH"
uv venv --python 3.12 .bench-venv
uv pip install --python .bench-venv/bin/python "maturin>=1.12,<2.0" "pyarrow>=14.0" "datasets>=2.0" "tiktoken>=0.12" "tokenizers>=0.20,<1.0"
uv pip install --python .bench-venv/bin/python rustbpe || uv pip install --python .bench-venv/bin/python "git+https://github.com/karpathy/rustbpe.git"
uv pip install --python .bench-venv/bin/python "git+https://github.com/karpathy/minbpe.git"
uv run --python .bench-venv/bin/python maturin build --release --strip --out dist
uv pip install --python .bench-venv/bin/python --force-reinstall dist/*.whl
.bench-venv/bin/python -c "
import inspect, importlib.metadata, tokenizers, tiktoken
print('versions:', {k: importlib.metadata.version(k) for k in ('fast-bpe-rs','tiktoken','tokenizers','rustbpe','minbpe')})
import rustbpe, minbpe
print('rustbpe.Tokenizer:', [m for m in dir(rustbpe.Tokenizer) if not m.startswith('_')])
print('decoders.ByteLevel:', inspect.signature(tokenizers.decoders.ByteLevel))
print('minbpe.RegexTokenizer:', [m for m in dir(minbpe.RegexTokenizer) if not m.startswith('_')])
"
```
Expected: Prints exact installed versions and method signatures (confirming `rustbpe` encode/decode/load capability and `tokenizers.decoders.ByteLevel` signature before writing adapters).

- [ ] **Step 2: Write failing tests in `python/tests/test_bench_encode.py`**

Include:
1. `test_bench_encode_synthetic_parity_with_tiktoken_and_model_reuse(tmp_path)`:
   - Runs `--prepare-only --save-model-dir <model_dir> --dataset synthetic --vocab-size 300 --train-max-docs 80 --eval-max-docs 24`.
   - Asserts `model.json`, `model.tiktoken`, `eval.jsonl`, `reference_tokens.json`, `metadata.json` exist and `train.jsonl` does NOT exist in `model_dir`.
   - Runs `--model-dir <model_dir> --warmup 1 --runs 2 --threads 2 --libraries fast-bpe-rs,tiktoken --output-json ... --output-markdown ... --output-svg ...`.
   - Asserts all 4 operations (`encode`, `encode_long`, `encode_batch`, `decode`) exist, both `fast-bpe-rs` and `tiktoken` have `status == "ok"`, `encode_long["total_bytes"] == encode["total_bytes"] + 23`, `not_applicable` contains `rust-gems-bpe`, and SVG parses as XML.
2. `test_bench_encode_parity_mismatch_excluded_from_ranking(tmp_path)`:
   - Imports `bench_encode` and tests the parity check helper (or tampers with `reference_tokens.json` by flipping 1 token ID in doc 0 before calling `--worker-library tiktoken` against `model_dir`), asserting `status == "parity_mismatch"`, `"doc 0"` in `reason`, and that `_common.render_markdown` excludes `tiktoken` from the ranked table.
3. `test_bench_encode_rustbpe_missing_train_jsonl_skips_when_self_trained(tmp_path)` (runs with `sitecustomize.py` stubbing a fake `rustbpe.Tokenizer` having `train_from_iterator` + `encode` + `decode` and no `load`/`from_merges`, passing `--model-dir` without `train.jsonl`, asserting `status == "skipped"` and `"train.jsonl"` in `reason`).
4. `test_bench_encode_warmup_zero_and_fast_bpe_import_failure(tmp_path)`:
   - Blocks `fast_bpe_rs` via `sitecustomize.py` with `--model-dir` pre-created and `--warmup 0 --runs 1 --libraries fast-bpe-rs,tiktoken`, asserting exit code `!= 0`, JSON written, `fast-bpe-rs` `status == "error"`.

- [ ] **Step 3: Run tests to verify they fail**

Run: `uv run pytest python/tests/test_bench_encode.py -v`
Expected: FAIL (`bench_encode.py` does not exist).

- [ ] **Step 4: Implement `benchmarks/bench_encode.py` per Section 5.3 of the spec**

- Wire adapters matching Step 1's verified APIs (`fast-bpe-rs`, `tiktoken` with explicit `num_threads = threads or os.cpu_count() or 1`, `tokenizers` via `_common.bytes_to_unicode()` + `models.BPE(vocab=..., merges=..., byte_fallback=False)` + `Split(Regex(pattern), behavior="isolated", invert=False)` + `ByteLevel(add_prefix_space=False, use_regex=False)` + verified `decoders.ByteLevel(...)`, `rustbpe` using verified load/self-train/skip behavior, `minbpe` populating `merges` and `vocab` dicts).
- Enforce `--parity-docs` exact token-ID check (for shared-vocab libs) and exact UTF-8 decode round-trip (for all libs) before timing each worker.
- Time each requested operation in order (`encode`, `encode_long`, `encode_batch`, `decode`) with a checksum reduction (`sum(len(x) for x in out)`), recording `peak_rss_mb = _common.peak_rss_mb()`.
- Run interleaved rotated isolated subprocesses after `--warmup` discarded rounds.
- Emit canonical multi-operation JSON, Markdown, and SVG; exit `1` if `fast-bpe-rs` has `status in {"error", "parity_mismatch"}`.

- [ ] **Step 5: Run tests in `.venv` and `.bench-venv` (to also exercise `tokenizers`, `rustbpe`, `minbpe`)**

Run:
```bash
uv run pytest python/tests/test_bench_encode.py -v
.bench-venv/bin/python benchmarks/bench_encode.py --dataset synthetic --vocab-size 300 --train-max-docs 120 --eval-max-docs 30 --warmup 0 --runs 1 --libraries fast-bpe-rs,tiktoken,tokenizers,rustbpe,minbpe
uv run ruff check . && uv run ruff format --check .
```
Expected: All tests pass, all 5 libraries in `.bench-venv` report exact parity (or honest documented `skipped`/`self-trained` for `rustbpe`), and `ruff` is clean.

- [ ] **Step 6: Commit**

```bash
git add benchmarks/bench_encode.py python/tests/test_bench_encode.py
git commit -m "perf(bench): add Python inference benchmark harness with parity checks"
```

---

### Task 4: Build Standalone Rust Inference Crate `benchmarks/rust-compare/` (PR 2)

**Files:**
- Create: `benchmarks/rust-compare/Cargo.toml`
- Create: `benchmarks/rust-compare/Cargo.lock`
- Create: `benchmarks/rust-compare/build.rs`
- Create: `benchmarks/rust-compare/src/main.rs`
- Modify: `.gitignore`

**Interfaces:**
- Consumes: `fast-bpe-rs = { path = "../.." }` (`BPE::load_tiktoken`, `BPE::DEFAULT_SPLIT_PATTERN`, `encode_ordinary`, `encode_ordinary_batch`, `decode`), `bpe` crate from crates.io, `fancy-regex = "0.21.0"`, `rayon = "1.12.0"`, `base64 = "0.22"`, `serde`, `serde_json`.
- Produces: CLI `rust-compare` with flags `--tiktoken`, `--corpus-jsonl`, `--pattern`, `--runs` (default `5`), `--warmup` (default `1`), `--threads`, `--parity-docs` (default `64`), `--dataset`, `--label`, `--output-json`, `--output-markdown`, and internal `--measure-rss <fast-bpe-rs|rust-gems-bpe>`.
- Emits the exact canonical multi-operation JSON schema (Section 5.1) with operations `encode_raw`, `encode_split`, `encode_split_batch`, `decode_split`, plus matching Markdown.

- [ ] **Step 1: Add `benchmarks/rust-compare/target/` to `.gitignore` and scaffold `Cargo.toml`**

Check the latest `bpe` crate version via `cargo search bpe --limit 5` (with `PATH="$HOME/.cargo/bin:$PATH"`), then write `benchmarks/rust-compare/Cargo.toml` with:
- `[workspace]` (empty table — prevents workspace bleed)
- `[package]` (`name = "rust-compare"`, `version = "0.1.0"`, `edition = "2024"`, `publish = false`)
- `[dependencies]`: `fast-bpe-rs = { path = "../.." }`, `bpe = "<latest>"`, `fancy-regex = "0.21.0"`, `rayon = "1.12.0"`, `base64 = "0.22"`, `serde = { version = "1", features = ["derive"] }`, `serde_json = "1"`
- `[profile.release]`: `lto = "fat"`, `codegen-units = 1`

Also verify `bpe`'s exact public API (`from_dictionary`, `encode_via_backtracking` vs `encode_via_table`, `decode_tokens`) from the downloaded crate source in `~/.cargo/registry/src/.../bpe-*/src/lib.rs` (via `cargo fetch --manifest-path benchmarks/rust-compare/Cargo.toml` + `read_file`).

- [ ] **Step 2: Implement `benchmarks/rust-compare/src/main.rs` with unit tests**

Include unit tests (`#[cfg(test)] mod tests`) covering:
1. `tiktoken_loader_orders_ranks_and_rejects_gaps`
2. `parity_between_fast_bpe_and_rust_gems_raw_split_and_decode` (trains `BPE` on ASCII + whitespace + CJK + emoji + `"aaaaa"`, saves `.tiktoken` to temp file, checks exact `Vec<u32>` equality for `encode_raw` and `encode_split` and exact `Vec<u8>` equality for `decode_split`)
3. `parity_gate_reports_first_mismatch_doc`
4. `json_report_matches_canonical_multi_op_schema` (verifies `operations`, `doc_count`, `total_bytes`, `results`, `not_applicable`, and `status` values)

Implementation details per Section 5.4:
- Hand-rolled arg parser (~50 lines).
- `--threads N` sets `rayon::ThreadPoolBuilder::new().num_threads(n).build_global()`.
- Read `peak_rss_mb()` on Linux from `/proc/self/status` `VmHWM:` (KiB -> MiB, zero `unsafe`); `None` on other OSes.
- Parent runs `--measure-rss fast-bpe-rs` and `--measure-rss rust-gems-bpe` once via `std::process::Command::new(std::env::current_exe()?)` to collect isolated `peak_rss_mb_median` (single value) per implementation.
- Timed rounds run in-process, interleaved with `r % 2` rotation after `--warmup` discarded rounds, using `std::hint::black_box` on inputs and outputs plus accumulating token/byte checksums.
- Record `fast-bpe-rs` version via `env!` or parsed/known metadata (actually emit `fast_bpe_rs` / `bpe` crate versions via a tiny `build.rs` or hardcoded/Cargo-lock version — easiest zero-dep way: `option_env!` from a 10-line `build.rs` reading `Cargo.lock` or `CARGO_PKG_VERSION`? Wait: `bpe` version is in `Cargo.lock`; a 15-line `build.rs` reading `Cargo.lock` for `fast-bpe-rs` and `bpe` versions avoids stale hardcoded strings!).
- Include `not_applicable` rows for `tiktoken`, `tokenizers`, `rustbpe`, `minbpe` noting `"benchmarked in Python harnesses"`.
- Exit non-zero if `fast-bpe-rs` fails decode round-trip or any requested file write fails.

- [ ] **Step 3: Run Rust checks on `rust-compare` and confirm root crate is untouched**

Run:
```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo fmt --manifest-path benchmarks/rust-compare/Cargo.toml --check
cargo clippy --manifest-path benchmarks/rust-compare/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path benchmarks/rust-compare/Cargo.toml
cargo fmt --all --check
cargo check --no-default-features --all-targets
cargo test --no-default-features
```
Expected: All exit `0`, and `git diff Cargo.toml Cargo.lock` is empty.

- [ ] **Step 4: Commit**

```bash
git add .gitignore benchmarks/rust-compare/Cargo.toml benchmarks/rust-compare/Cargo.lock benchmarks/rust-compare/build.rs benchmarks/rust-compare/src/main.rs
git commit -m "perf(bench): add standalone Rust inference comparison crate"
```

---

### Task 5: Update `.github/workflows/benchmark.yml` and `benchmarks/README.md` (PR 2)

**Files:**
- Modify: `.github/workflows/benchmark.yml`
- Modify: `benchmarks/README.md`

**Interfaces:**
- Consumes: `benchmarks/bench_train.py`, `benchmarks/bench_encode.py`, `benchmarks/_common.py`, `benchmarks/rust-compare/`.
- Produces: Manual `workflow_dispatch` workflow with inputs `suite`, `dataset`, `vocab_size`, `runs`, `warmup`, `threads`, `libraries`, `max_docs`, `small_max_docs`, `small_vocab_size` and jobs `train`, `train-small`, `encode-python`, `encode-rust`.

- [ ] **Step 1: Update `.github/workflows/benchmark.yml` per Section 5.5**

Key points:
- `timeout-minutes: 45` on every job; `runs-on: ubuntu-latest`; `permissions: contents: read`.
- `encode-rust` uses `needs: [encode-python]` and `if: ${{ !cancelled() && (inputs.suite == 'encode-rust' || (inputs.suite == 'all' && needs.encode-python.result == 'success')) }}`.
- Install `rustbpe` with `uv pip install ... rustbpe || uv pip install ... "git+https://github.com/karpathy/rustbpe.git" || echo "rustbpe unavailable"`.
- In `encode-python`, upload `bench-model` (`retention-days: 1`) containing `model.json`, `model.tiktoken`, `eval.jsonl`, `reference_tokens.json`, `metadata.json`. Run the second small `minbpe` pass reusing `--model-dir bench-model --eval-max-docs ${{ inputs.small_max_docs }}`.
- In `encode-rust`, download `bench-model` when `inputs.suite == 'all'`, else build the wheel and run `.bench-venv/bin/python benchmarks/bench_encode.py --prepare-only --save-model-dir bench-model ...`. Run `cargo test --manifest-path benchmarks/rust-compare/Cargo.toml`, then `cargo run --manifest-path benchmarks/rust-compare/Cargo.toml --release -- ...`, then render SVG with `python3 benchmarks/_common.py render-svg --input-json bench-results/rust-results.json --output-svg bench-results/rust-results.svg`.
- Append all Markdown tables to `$GITHUB_STEP_SUMMARY` and upload `benchmark-results-<job>-*` artifacts.

- [ ] **Step 2: Update `benchmarks/README.md`**

Document:
- Published Results Policy (preserved).
- GitHub Actions usage (`suite`, inputs, artifacts).
- Local commands for `bench_train.py`, `bench_encode.py`, `benchmarks/rust-compare/`, and `_common.py render-svg`.
- Fairness methodology & explicit disclosures (interleaved rotated rounds, warmup, isolated subprocesses, Arrow IPC eager read vs `list[str]`, symmetric init+train timing, `mimalloc` v3 in Python wheel vs default system allocator in `rust-compare`, `tiktoken` `num_threads` & whole-piece lookup, `tokenizers` `cache_capacity=10000` & `onig` & `.ids`, `fast-bpe-rs` uncached merge loop, `minbpe` `"\n"` join & single-threaded, `rustbpe` vocab source, `rust-compare` shared `fancy-regex`).

- [ ] **Step 3: Validate YAML and run full local lint/test suite**

Run:
```bash
uv run python -c "import yaml; yaml.safe_load(open('.github/workflows/benchmark.yml'))"
uv run ruff check . && uv run ruff format --check .
uv run pytest
```
Expected: All exit `0`.

- [ ] **Step 4: Commit**

```bash
git add .github/workflows/benchmark.yml benchmarks/README.md
git commit -m "ci(bench): expand benchmark workflow and docs for train and inference"
```

---

### Task 6: Local End-to-End Dry Run, Open Stacked PRs, and Trigger GitHub Actions

**Files:**
- Potentially modify (only if dry run reveals a sizing/API quirk): `benchmarks/bench_train.py`, `benchmarks/bench_encode.py`, `benchmarks/rust-compare/src/main.rs`, `.github/workflows/benchmark.yml`.

- [ ] **Step 1: Run realistic local dry run across all suites (outputs to gitignored `bench-results/`)**

Run:
```bash
export PATH="$HOME/.cargo/bin:$PATH"
# 1. Small train (with minbpe) — confirm runtime stays <60s
time .bench-venv/bin/python benchmarks/bench_train.py \
  --dataset wikitext-2-raw-v1 --max-docs 200 --vocab-size 1024 \
  --warmup 1 --runs 2 --threads 4 \
  --libraries fast-bpe-rs-arrow,fast-bpe-rs,rustbpe,tokenizers,minbpe \
  --label local-dry-run \
  --output-json bench-results/train-small.json \
  --output-markdown bench-results/train-small.md \
  --output-svg bench-results/train-small.svg

# 2. Medium train (Rust peers, full wikitext-2-raw-v1)
.bench-venv/bin/python benchmarks/bench_train.py \
  --dataset wikitext-2-raw-v1 --vocab-size 8192 \
  --warmup 1 --runs 2 --threads 4 \
  --libraries fast-bpe-rs-arrow,fast-bpe-rs,rustbpe,tokenizers \
  --label local-dry-run \
  --output-json bench-results/train-wt2.json \
  --output-markdown bench-results/train-wt2.md \
  --output-svg bench-results/train-wt2.svg

# 3. Python encode (shared vocab on wikitext-2) + save model for rust-compare
.bench-venv/bin/python benchmarks/bench_encode.py \
  --dataset wikitext-2-raw-v1 --vocab-size 8192 \
  --warmup 1 --runs 2 --threads 4 \
  --libraries fast-bpe-rs,tiktoken,tokenizers,rustbpe \
  --save-model-dir bench-results/model \
  --label local-dry-run \
  --output-json bench-results/encode-py.json \
  --output-markdown bench-results/encode-py.md \
  --output-svg bench-results/encode-py.svg

# 4. Python encode small (with minbpe)
time .bench-venv/bin/python benchmarks/bench_encode.py \
  --model-dir bench-results/model --eval-max-docs 200 \
  --warmup 1 --runs 2 --threads 4 \
  --libraries fast-bpe-rs,tiktoken,tokenizers,minbpe \
  --label local-dry-run \
  --output-json bench-results/encode-py-small.json \
  --output-markdown bench-results/encode-py-small.md \
  --output-svg bench-results/encode-py-small.svg

# 5. Rust encode comparison + SVG
cargo run --manifest-path benchmarks/rust-compare/Cargo.toml --release -- \
  --tiktoken bench-results/model/model.tiktoken \
  --corpus-jsonl bench-results/model/eval.jsonl \
  --dataset wikitext-2-raw-v1 --warmup 1 --runs 2 --threads 4 \
  --label local-dry-run \
  --output-json bench-results/encode-rust.json \
  --output-markdown bench-results/encode-rust.md
.bench-venv/bin/python benchmarks/_common.py render-svg \
  --input-json bench-results/encode-rust.json \
  --output-svg bench-results/encode-rust.svg
```
Expected: All commands exit `0`, exact parity holds across shared-vocab encoders, `minbpe` finishes well under 60s, and `encode_raw` finishes promptly. If `minbpe` exceeds ~60s or `tokenizers`/`rustbpe` exposes a real quirk, tune/fix and re-verify (plus commit with a conventional message).

- [ ] **Step 2: Run root CI-equivalent checks before pushing**

Run:
```bash
export PATH="$HOME/.cargo/bin:$PATH"
git status -sb
git diff origin/main -- Cargo.toml Cargo.lock src/
cargo fmt --all --check
cargo clippy --no-default-features --all-targets -- -D warnings
cargo clippy --all-targets --all-features -- -D warnings
cargo test --no-default-features
uv run ruff check . && uv run ruff format --check .
uv run pytest
```
Expected: `Cargo.toml`, `Cargo.lock`, `src/` diff is empty; all checks exit `0`.

- [ ] **Step 3: Push both branches and open stacked PRs**

```bash
git push -u origin feat/bench-train-fairness
gh pr create --base main --head feat/bench-train-fairness \
  --title "perf(bench): harden training benchmark fairness and extract shared helper" \
  --body "<concise description; no +N/-M, no SHA ranges, no test pass counts>"

git push -u origin feat/bench-encode-and-rust-compare
gh pr create --base feat/bench-train-fairness --head feat/bench-encode-and-rust-compare \
  --title "perf(bench): add Python and Rust inference benchmarks and update workflow" \
  --body "<concise description noting stacked on PR 1; no +N/-M, no SHA ranges, no test pass counts>"
```

- [ ] **Step 4: Trigger GitHub Actions `benchmark.yml` on `feat/bench-encode-and-rust-compare` and report results**

```bash
gh workflow run benchmark.yml --ref feat/bench-encode-and-rust-compare -f suite=all
```
Wait for the run to complete (`gh run watch <run-id>`), download the artifacts to a scratch directory (e.g., `/usr/local/google/home/zhixiangli/.gemini/jetski/brain/80b996fc-6a68-41f4-8578-e5d3cfda6bb6/scratch/gh-bench-results`), and present the official `ubuntu-latest` Markdown tables, PR links, and workflow run URL honestly to the user (leaving `README.md` untouched until they review).
