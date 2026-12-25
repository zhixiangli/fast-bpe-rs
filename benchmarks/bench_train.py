"""Reproducible comparative BPE training benchmark harness.

Compares ``fast-bpe-rs`` (``train_arrow`` and ``train``) against optional peer
libraries (``rustbpe``, Hugging Face ``tokenizers`` ``<1.0``, and ``minbpe``)
on identical pre-filtered UTF-8 corpora using interleaved, isolated per-run
subprocesses so peak RSS and allocator state do not leak across runs.

Official published numbers should be generated on public GitHub Actions runners
via ``.github/workflows/benchmark.yml`` rather than developer workstations.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_BENCH_DIR = str(Path(__file__).resolve().parent)
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

import _common  # noqa: E402

DEFAULT_SPLIT_PATTERN = _common.DEFAULT_SPLIT_PATTERN

ALL_LIBRARIES = (
    "fast-bpe-rs-arrow",
    "fast-bpe-rs",
    "rustbpe",
    "tokenizers",
    "minbpe",
)
DEFAULT_LIBRARIES = ("fast-bpe-rs-arrow", "fast-bpe-rs", "rustbpe", "tokenizers")

NOT_APPLICABLE: list[dict[str, str]] = [
    {
        "library": "tiktoken",
        "status": "not_applicable",
        "reason": "inference-only public API",
    },
    {
        "library": "rust-gems-bpe",
        "status": "not_applicable",
        "reason": "inference-only pure-Rust crate",
    },
]


@dataclass(frozen=True)
class LibraryResult:
    library: str
    status: str
    version: str | None = None
    reason: str | None = None
    input_format: str | None = None
    actual_vocab_size: int | None = None
    notes: str | None = None
    runs_s: list[float] | None = None
    median_s: float | None = None
    min_s: float | None = None
    max_s: float | None = None
    throughput_mb_s: float | None = None
    peak_rss_mb_median: float | None = None


def _format_vocab_note(base: str, actual: int, target: int) -> str:
    suffix = f"vocab={actual}"
    if actual != target:
        suffix += f" (!= target {target})"
    return f"{base}; {suffix}"


def _run_worker(
    library: str,
    corpus_path: Path,
    vocab_size: int,
    arrow_path: Path | None = None,
) -> dict[str, Any]:
    if library == "fast-bpe-rs":
        try:
            from fast_bpe_rs import BPE
        except ImportError as exc:
            return {"status": "error", "reason": f"failed to import fast_bpe_rs: {exc}"}
        version = _common.pkg_version("fast-bpe-rs")
        docs = _common.load_jsonl(corpus_path)
        start = time.perf_counter_ns()
        bpe = BPE(DEFAULT_SPLIT_PATTERN)
        bpe.train(vocab_size, docs)
        elapsed_s = (time.perf_counter_ns() - start) / 1e9
        actual = int(bpe.vocab_size())
        return {
            "status": "ok",
            "version": version,
            "elapsed_s": elapsed_s,
            "peak_rss_mb": _common.peak_rss_mb(),
            "input_format": "python list[str]",
            "actual_vocab_size": actual,
            "notes": _format_vocab_note(
                "fancy-regex; default wheel allocator (mimalloc v3)",
                actual,
                vocab_size,
            ),
        }

    if library == "fast-bpe-rs-arrow":
        try:
            import pyarrow as _pa  # noqa: F401
        except ImportError as exc:
            return {"status": "skipped", "reason": str(exc)}
        try:
            from fast_bpe_rs import BPE
        except ImportError as exc:
            return {"status": "error", "reason": f"failed to import fast_bpe_rs: {exc}"}
        if arrow_path is None or not arrow_path.is_file():
            return {"status": "error", "reason": "missing staged Arrow IPC file"}
        version = _common.pkg_version("fast-bpe-rs")
        arrow_docs = _common.load_arrow_column(arrow_path)
        start = time.perf_counter_ns()
        bpe = BPE(DEFAULT_SPLIT_PATTERN)
        bpe.train_arrow(vocab_size, arrow_docs)
        elapsed_s = (time.perf_counter_ns() - start) / 1e9
        actual = int(bpe.vocab_size())
        return {
            "status": "ok",
            "version": version,
            "elapsed_s": elapsed_s,
            "peak_rss_mb": _common.peak_rss_mb(),
            "input_format": "arrow-ipc (Utf8)",
            "actual_vocab_size": actual,
            "notes": _format_vocab_note(
                "fancy-regex; default wheel allocator (mimalloc v3); Arrow-native",
                actual,
                vocab_size,
            ),
        }

    if library == "rustbpe":
        try:
            import rustbpe  # type: ignore[import-not-found]
        except ImportError as exc:
            return {"status": "skipped", "reason": str(exc)}
        version = _common.pkg_version("rustbpe")
        docs = _common.load_jsonl(corpus_path)
        start = time.perf_counter_ns()
        tokenizer = rustbpe.Tokenizer()
        tokenizer.train_from_iterator(
            iter(docs), vocab_size, pattern=DEFAULT_SPLIT_PATTERN
        )
        elapsed_s = (time.perf_counter_ns() - start) / 1e9
        actual = len(tokenizer.get_mergeable_ranks())
        return {
            "status": "ok",
            "version": version,
            "elapsed_s": elapsed_s,
            "peak_rss_mb": _common.peak_rss_mb(),
            "input_format": "python list[str]",
            "actual_vocab_size": actual,
            "notes": _format_vocab_note("fancy-regex", actual, vocab_size),
        }

    if library == "tokenizers":
        try:
            from tokenizers import (  # type: ignore[import-not-found]
                Regex,
                Tokenizer,
                models,
                pre_tokenizers,
                trainers,
            )
        except ImportError as exc:
            return {"status": "skipped", "reason": str(exc)}
        version = _common.pkg_version("tokenizers")
        if not hasattr(Tokenizer, "train_from_iterator") or not hasattr(
            trainers, "BpeTrainer"
        ):
            return {
                "status": "skipped",
                "version": version,
                "reason": "installed tokenizers version lacks Python BPE training",
            }
        docs = _common.load_jsonl(corpus_path)
        onig_pattern = _common.onig_compatible_pattern(DEFAULT_SPLIT_PATTERN)
        onig_note = (
            "onig ({1,3}+->{1,3})" if onig_pattern != DEFAULT_SPLIT_PATTERN else "onig"
        )
        try:
            start = time.perf_counter_ns()
            tokenizer = Tokenizer(models.BPE())
            tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
                [
                    pre_tokenizers.Split(
                        Regex(onig_pattern), behavior="isolated", invert=False
                    ),
                    pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
                ]
            )
            trainer = trainers.BpeTrainer(
                vocab_size=vocab_size,
                min_frequency=1,
                show_progress=False,
                initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            )
            tokenizer.train_from_iterator(docs, trainer=trainer, length=len(docs))
            elapsed_s = (time.perf_counter_ns() - start) / 1e9
        except Exception as exc:  # noqa: BLE001
            return {
                "status": "error",
                "version": version,
                "reason": f"{type(exc).__name__}: {exc}",
            }
        actual = int(tokenizer.get_vocab_size())
        return {
            "status": "ok",
            "version": version,
            "elapsed_s": elapsed_s,
            "peak_rss_mb": _common.peak_rss_mb(),
            "input_format": "python list[str]",
            "actual_vocab_size": actual,
            "notes": _format_vocab_note(
                f"{onig_note}; min_frequency=1", actual, vocab_size
            ),
        }

    if library == "minbpe":
        try:
            import minbpe  # type: ignore[import-not-found]
            from minbpe import RegexTokenizer  # type: ignore[import-not-found]
        except ImportError as exc:
            return {"status": "skipped", "reason": str(exc)}
        version = _common.pkg_version_or_git("minbpe", minbpe)
        docs = _common.load_jsonl(corpus_path)
        sep_bytes = max(len(docs) - 1, 0)
        text = "\n".join(docs)
        del docs
        start = time.perf_counter_ns()
        tokenizer = RegexTokenizer(pattern=DEFAULT_SPLIT_PATTERN)
        tokenizer.train(text, vocab_size, verbose=False)
        elapsed_s = (time.perf_counter_ns() - start) / 1e9
        actual = len(tokenizer.vocab)
        return {
            "status": "ok",
            "version": version,
            "elapsed_s": elapsed_s,
            "peak_rss_mb": _common.peak_rss_mb(),
            "input_format": "python str (\\n-joined)",
            "actual_vocab_size": actual,
            "notes": _format_vocab_note(
                f"python regex; single-threaded; +{sep_bytes} sep bytes",
                actual,
                vocab_size,
            ),
        }

    return {"status": "skipped", "reason": f"unknown library: {library}"}


def _invoke_worker(
    library: str,
    corpus_path: Path,
    arrow_path: Path | None,
    vocab_size: int,
    env: dict[str, str],
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-library",
        library,
        "--corpus-file",
        str(corpus_path),
        "--vocab-size",
        str(vocab_size),
    ]
    if arrow_path is not None:
        cmd.extend(["--arrow-file", str(arrow_path)])
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip().splitlines()
        tail = err[-1] if err else f"exit code {proc.returncode}"
        return {"status": "error", "reason": tail}
    lines = proc.stdout.strip().splitlines()
    if not lines:
        return {"status": "error", "reason": "worker emitted empty stdout"}
    try:
        return json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        return {"status": "error", "reason": f"invalid worker JSON: {exc}"}


def run_interleaved(
    libraries: list[str],
    corpus_path: Path,
    arrow_path: Path | None,
    vocab_size: int,
    warmup: int,
    runs: int,
    total_bytes: int,
    threads: int | None,
) -> list[LibraryResult]:
    env = _common.worker_env(threads)
    active = list(libraries)
    finished: dict[str, LibraryResult] = {}
    samples: dict[str, tuple[list[float], list[float], dict[str, Any]]] = {
        lib: ([], [], {}) for lib in libraries
    }

    def _drop_with(lib: str, payload: dict[str, Any]) -> None:
        finished[lib] = LibraryResult(
            library=lib,
            status=str(payload.get("status", "error")),
            version=payload.get("version"),
            reason=str(payload.get("reason") or "unavailable"),
        )
        active.remove(lib)

    for _ in range(warmup):
        for lib in list(active):
            payload = _invoke_worker(lib, corpus_path, arrow_path, vocab_size, env)
            if payload.get("status") != "ok":
                _drop_with(lib, payload)

    for round_idx in range(runs):
        if not active:
            break
        shift = round_idx % len(active)
        order = active[shift:] + active[:shift]
        for lib in order:
            if lib not in active:
                continue
            payload = _invoke_worker(lib, corpus_path, arrow_path, vocab_size, env)
            if payload.get("status") != "ok":
                _drop_with(lib, payload)
                continue
            durations, rss_values, meta = samples[lib]
            durations.append(float(payload["elapsed_s"]))
            rss_values.append(float(payload["peak_rss_mb"]))
            meta.update(
                {
                    "version": payload.get("version"),
                    "input_format": payload.get("input_format"),
                    "actual_vocab_size": payload.get("actual_vocab_size"),
                    "notes": payload.get("notes"),
                }
            )

    results: list[LibraryResult] = []
    for lib in libraries:
        if lib in finished:
            results.append(finished[lib])
            continue
        durations, rss_values, meta = samples[lib]
        summary = _common.summarize_runs(durations, rss_values, total_bytes)
        results.append(
            LibraryResult(
                library=lib,
                status="ok",
                version=meta.get("version"),
                input_format=meta.get("input_format"),
                actual_vocab_size=meta.get("actual_vocab_size"),
                notes=meta.get("notes"),
                **summary,
            )
        )
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark BPE training throughput across fast-bpe-rs and peer libraries."
        )
    )
    parser.add_argument(
        "--dataset",
        choices=_common.SUPPORTED_DATASETS,
        default="wikitext-103-raw-v1",
        help="Dataset to benchmark (default: wikitext-103-raw-v1).",
    )
    parser.add_argument(
        "--vocab-size",
        type=_common.positive_int,
        default=32768,
        help="Target vocabulary size (default: 32768).",
    )
    parser.add_argument(
        "--runs",
        type=_common.positive_int,
        default=3,
        help="Number of isolated timed runs per library (default: 3).",
    )
    parser.add_argument(
        "--warmup",
        type=_common.non_negative_int,
        default=1,
        help="Number of discarded warmup rounds per library (default: 1).",
    )
    parser.add_argument(
        "--threads",
        type=_common.positive_int,
        default=None,
        help="Optional Rayon thread count (sets RAYON_NUM_THREADS in workers).",
    )
    parser.add_argument(
        "--max-docs",
        type=_common.positive_int,
        default=None,
        help="Optional cap on non-empty documents loaded.",
    )
    parser.add_argument(
        "--libraries",
        default=",".join(DEFAULT_LIBRARIES),
        help=(
            "Comma-separated libraries to benchmark "
            f"(available: {', '.join(ALL_LIBRARIES)})."
        ),
    )
    parser.add_argument(
        "--label",
        default=None,
        help="Optional label included in the report metadata.",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-markdown", type=Path, default=None)
    parser.add_argument("--output-svg", type=Path, default=None)
    parser.add_argument("--worker-library", default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--corpus-file", type=Path, default=None, help=argparse.SUPPRESS
    )
    parser.add_argument("--arrow-file", type=Path, default=None, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.worker_library is not None:
        if args.corpus_file is None:
            raise SystemExit("--corpus-file is required with --worker-library")
        payload = _run_worker(
            args.worker_library, args.corpus_file, args.vocab_size, args.arrow_file
        )
        print(json.dumps(payload))
        return 0

    raw_libraries = [item.strip() for item in args.libraries.split(",") if item.strip()]
    libraries = list(dict.fromkeys(raw_libraries))
    unknown = [lib for lib in libraries if lib not in ALL_LIBRARIES]
    if unknown:
        raise SystemExit(
            f"Unknown library names: {', '.join(unknown)}. "
            f"Choose from: {', '.join(ALL_LIBRARIES)}."
        )

    metadata = _common.collect_metadata(
        suite="train",
        dataset=args.dataset,
        vocab_size=args.vocab_size,
        runs=args.runs,
        warmup=args.warmup,
        max_docs=args.max_docs,
        threads=args.threads,
        label=args.label,
    )
    want_arrow = (
        "fast-bpe-rs-arrow" in libraries
        and importlib.util.find_spec("pyarrow") is not None
    )
    with tempfile.TemporaryDirectory(prefix="fast_bpe_rs_bench_") as tmp_dir:
        tmp = Path(tmp_dir)
        corpus_path = tmp / "corpus.jsonl"
        arrow_path = tmp / "corpus.arrow" if want_arrow else None
        doc_count, total_bytes = _common.materialize_corpus(
            args.dataset, args.max_docs, corpus_path, arrow_path=arrow_path
        )
        results = run_interleaved(
            libraries,
            corpus_path,
            arrow_path,
            args.vocab_size,
            args.warmup,
            args.runs,
            total_bytes,
            args.threads,
        )

    report = {
        "metadata": metadata,
        "corpus": {"doc_count": doc_count, "total_bytes": total_bytes},
        "results": [asdict(r) for r in results],
        "not_applicable": list(NOT_APPLICABLE),
    }
    title = f"BPE Training Benchmark (`{args.dataset}`, vocab `{args.vocab_size}`)"
    subtitle_lines = [
        "- **Timing window:** model/regex construction + training "
        "(isolated subprocess per run; Arrow IPC read eagerly into RAM before timer).",
    ]
    markdown = _common.render_markdown(
        report, title=title, subtitle_lines=subtitle_lines
    )
    print(markdown, end="")

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
    if args.output_markdown is not None:
        args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
        args.output_markdown.write_text(markdown, encoding="utf-8")
    if args.output_svg is not None:
        args.output_svg.parent.mkdir(parents=True, exist_ok=True)
        svg_title, svg_subtitle = _common.default_svg_labels(report)
        args.output_svg.write_text(
            _common.render_svg(report, title=svg_title, subtitle=svg_subtitle),
            encoding="utf-8",
        )

    has_fast_bpe_failure = any(
        r.library.startswith("fast-bpe-rs") and r.status in {"error", "parity_mismatch"}
        for r in results
    )
    return 1 if has_fast_bpe_failure else 0


if __name__ == "__main__":
    raise SystemExit(main())
