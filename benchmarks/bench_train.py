"""Reproducible comparative BPE training benchmark harness.

Compares ``fast-bpe-rs`` (``train_arrow`` and ``train``) against optional peer
libraries (``rustbpe``, Hugging Face ``tokenizers`` ``<1.0``, and ``minbpe``)
on identical pre-filtered UTF-8 corpora using isolated per-run subprocesses so
peak RSS and allocator state do not leak across runs.

Official published numbers should be generated on public GitHub Actions runners
via ``.github/workflows/benchmark.yml`` rather than developer workstations.
"""

from __future__ import annotations

import argparse
import html
import importlib.metadata
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_SPLIT_PATTERN = (
    r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+"
    r"| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"
)

ALL_LIBRARIES = (
    "fast-bpe-rs-arrow",
    "fast-bpe-rs",
    "rustbpe",
    "tokenizers",
    "minbpe",
)
DEFAULT_LIBRARIES = ("fast-bpe-rs-arrow", "fast-bpe-rs", "rustbpe", "tokenizers")

DATASET_SPECS: dict[str, tuple[str, str | None, str]] = {
    "wikitext-103-raw-v1": ("Salesforce/wikitext", "wikitext-103-raw-v1", "train"),
    "wikitext-2-raw-v1": ("Salesforce/wikitext", "wikitext-2-raw-v1", "train"),
    "tinystories": ("roneneldan/TinyStories", None, "train"),
}
SUPPORTED_DATASETS = (*DATASET_SPECS.keys(), "synthetic")

DEFAULT_SYNTHETIC_DOCS = 2000


@dataclass(frozen=True)
class LibraryResult:
    library: str
    status: str
    version: str | None = None
    reason: str | None = None
    runs_s: list[float] | None = None
    median_s: float | None = None
    min_s: float | None = None
    max_s: float | None = None
    throughput_mb_s: float | None = None
    peak_rss_mb_median: float | None = None


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def _pkg_version(dist_name: str) -> str | None:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB.
    if sys.platform == "darwin":
        return rss / (1024 * 1024)
    return rss / 1024


def _read_cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(errors="replace").splitlines():
            if line.lower().startswith("model name") and ":" in line:
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def _read_total_ram_gb() -> float | None:
    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return round((pages * page_size) / (1024**3), 2)
        except (OSError, ValueError):
            return None
    return None


def _git_sha() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _github_run_url() -> str | None:
    server = os.environ.get("GITHUB_SERVER_URL")
    repo = os.environ.get("GITHUB_REPOSITORY")
    run_id = os.environ.get("GITHUB_RUN_ID")
    if server and repo and run_id:
        return f"{server.rstrip('/')}/{repo}/actions/runs/{run_id}"
    return None


def collect_metadata(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": args.dataset,
        "vocab_size": args.vocab_size,
        "runs": args.runs,
        "max_docs": args.max_docs,
        "label": args.label,
        "split_pattern": DEFAULT_SPLIT_PATTERN,
        "os": platform.platform(),
        "arch": platform.machine(),
        "cpu_model": _read_cpu_model(),
        "cpu_count": os.cpu_count(),
        "ram_gb": _read_total_ram_gb(),
        "python_version": platform.python_version(),
        "git_sha": _git_sha(),
        "run_url": _github_run_url(),
    }


def generate_synthetic_docs(count: int) -> list[str]:
    templates = (
        "The quick brown fox jumps over the lazy dog in benchmark round {i}.",
        "Fast byte-level BPE tokenizer training in Rust and Python (item {i}).",
        "Don't skip deterministic overlapping runs: aaa aaaa aaaaa aaab{mod:02d}.",
        "def train_tokenizer(docs, vocab_size=32768): return len(docs) + {i}",
        "Unicode sample: café naïve résumé 東京 日本語 — entry {i} / {count}.",
        "Numbers and whitespace:   {i} {sq} 2026\t  repeated phrase for merges.",
    )
    return [
        templates[i % len(templates)].format(i=i, mod=i % 64, count=count, sq=i * i)
        for i in range(count)
    ]


def materialize_corpus(
    dataset: str,
    max_docs: int | None,
    corpus_path: Path,
) -> tuple[int, int]:
    """Write filtered non-empty UTF-8 documents to JSONL and return (count, bytes)."""
    if dataset == "synthetic":
        docs = generate_synthetic_docs(max_docs or DEFAULT_SYNTHETIC_DOCS)
        doc_count = 0
        total_bytes = 0
        with corpus_path.open("w", encoding="utf-8") as handle:
            for doc in docs:
                if not doc.strip():
                    continue
                handle.write(json.dumps(doc, ensure_ascii=False) + "\n")
                doc_count += 1
                total_bytes += len(doc.encode("utf-8"))
        return doc_count, total_bytes

    from datasets import load_dataset  # type: ignore[import-not-found]

    repo, config, split = DATASET_SPECS[dataset]
    split_data = load_dataset(repo, config, split=split)
    text_column = split_data.data.column("text")

    doc_count = 0
    total_bytes = 0
    with corpus_path.open("w", encoding="utf-8") as handle:
        for chunk in text_column.iterchunks():
            for value in chunk.to_pylist():
                if not value or not value.strip():
                    continue
                handle.write(json.dumps(value, ensure_ascii=False) + "\n")
                doc_count += 1
                total_bytes += len(value.encode("utf-8"))
                if max_docs is not None and doc_count >= max_docs:
                    return doc_count, total_bytes
    return doc_count, total_bytes


def _load_jsonl(corpus_path: Path) -> list[str]:
    with corpus_path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _run_worker(library: str, corpus_path: Path, vocab_size: int) -> dict[str, Any]:
    if library == "fast-bpe-rs":
        try:
            from fast_bpe_rs import BPE
        except ImportError as exc:
            return {"status": "skipped", "reason": str(exc)}
        version = _pkg_version("fast-bpe-rs")
        docs = _load_jsonl(corpus_path)
        bpe = BPE(DEFAULT_SPLIT_PATTERN)
        start = time.perf_counter_ns()
        bpe.train(vocab_size, docs)
        elapsed_s = (time.perf_counter_ns() - start) / 1e9
        return {
            "status": "ok",
            "version": version,
            "elapsed_s": elapsed_s,
            "peak_rss_mb": _peak_rss_mb(),
        }

    if library == "fast-bpe-rs-arrow":
        try:
            import pyarrow as pa
            from fast_bpe_rs import BPE
        except ImportError as exc:
            return {"status": "skipped", "reason": str(exc)}
        version = _pkg_version("fast-bpe-rs")
        docs = _load_jsonl(corpus_path)
        arrow_docs = pa.array(docs, type=pa.string())
        del docs
        bpe = BPE(DEFAULT_SPLIT_PATTERN)
        start = time.perf_counter_ns()
        bpe.train_arrow(vocab_size, arrow_docs)
        elapsed_s = (time.perf_counter_ns() - start) / 1e9
        return {
            "status": "ok",
            "version": version,
            "elapsed_s": elapsed_s,
            "peak_rss_mb": _peak_rss_mb(),
        }

    if library == "rustbpe":
        try:
            import rustbpe  # type: ignore[import-not-found]
        except ImportError as exc:
            return {"status": "skipped", "reason": str(exc)}
        version = _pkg_version("rustbpe")
        docs = _load_jsonl(corpus_path)
        tokenizer = rustbpe.Tokenizer()
        start = time.perf_counter_ns()
        tokenizer.train_from_iterator(
            iter(docs), vocab_size, pattern=DEFAULT_SPLIT_PATTERN
        )
        elapsed_s = (time.perf_counter_ns() - start) / 1e9
        return {
            "status": "ok",
            "version": version,
            "elapsed_s": elapsed_s,
            "peak_rss_mb": _peak_rss_mb(),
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
        version = _pkg_version("tokenizers")
        if not hasattr(Tokenizer, "train_from_iterator") or not hasattr(
            trainers, "BpeTrainer"
        ):
            return {
                "status": "skipped",
                "version": version,
                "reason": "installed tokenizers version lacks Python BPE training",
            }
        docs = _load_jsonl(corpus_path)
        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(
                    Regex(DEFAULT_SPLIT_PATTERN), behavior="isolated", invert=False
                ),
                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
            ]
        )
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            show_progress=False,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        start = time.perf_counter_ns()
        tokenizer.train_from_iterator(docs, trainer=trainer)
        elapsed_s = (time.perf_counter_ns() - start) / 1e9
        return {
            "status": "ok",
            "version": version,
            "elapsed_s": elapsed_s,
            "peak_rss_mb": _peak_rss_mb(),
        }

    if library == "minbpe":
        try:
            from minbpe import RegexTokenizer  # type: ignore[import-not-found]
        except ImportError as exc:
            return {"status": "skipped", "reason": str(exc)}
        version = _pkg_version("minbpe")
        text = "\n".join(_load_jsonl(corpus_path))
        tokenizer = RegexTokenizer(pattern=DEFAULT_SPLIT_PATTERN)
        start = time.perf_counter_ns()
        tokenizer.train(text, vocab_size, verbose=False)
        elapsed_s = (time.perf_counter_ns() - start) / 1e9
        return {
            "status": "ok",
            "version": version,
            "elapsed_s": elapsed_s,
            "peak_rss_mb": _peak_rss_mb(),
        }

    return {"status": "skipped", "reason": f"unknown library: {library}"}


def benchmark_library(
    library: str,
    corpus_path: Path,
    vocab_size: int,
    runs: int,
    total_bytes: int,
) -> LibraryResult:
    script = str(Path(__file__).resolve())
    durations: list[float] = []
    rss_values: list[float] = []
    version: str | None = None

    for _ in range(runs):
        proc = subprocess.run(
            [
                sys.executable,
                script,
                "--worker-library",
                library,
                "--corpus-file",
                str(corpus_path),
                "--vocab-size",
                str(vocab_size),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip().splitlines()
            tail = err[-1] if err else f"exit code {proc.returncode}"
            return LibraryResult(library=library, status="skipped", reason=tail)
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        version = payload.get("version")
        if payload.get("status") != "ok":
            return LibraryResult(
                library=library,
                status="skipped",
                version=version,
                reason=payload.get("reason", "skipped"),
            )
        durations.append(float(payload["elapsed_s"]))
        rss_values.append(float(payload["peak_rss_mb"]))

    median_s = statistics.median(durations)
    min_s = min(durations)
    max_s = max(durations)
    throughput = (total_bytes / 1_000_000.0) / median_s if median_s > 0 else 0.0
    return LibraryResult(
        library=library,
        status="ok",
        version=version,
        runs_s=durations,
        median_s=median_s,
        min_s=min_s,
        max_s=max_s,
        throughput_mb_s=throughput,
        peak_rss_mb_median=statistics.median(rss_values),
    )


def render_markdown(report: dict[str, Any]) -> str:
    meta = report["metadata"]
    corpus = report["corpus"]
    results: list[dict[str, Any]] = report["results"]

    ok_results = sorted(
        (r for r in results if r["status"] == "ok"),
        key=lambda r: r["median_s"],
    )
    skipped = [r for r in results if r["status"] != "ok"]
    fastest = ok_results[0]["median_s"] if ok_results else None

    lines = [
        (
            f"## BPE Training Benchmark (`{meta['dataset']}`, "
            f"vocab `{meta['vocab_size']}`)"
        ),
        "",
        (
            f"- **Corpus:** {corpus['doc_count']:,} docs, "
            f"{corpus['total_bytes'] / 1_000_000:.2f} MB UTF-8"
        ),
        (
            f"- **Runs:** {meta['runs']} "
            "(isolated subprocess per run; timer covers training only)"
        ),
        (
            f"- **Environment:** {meta['os']} | {meta['cpu_model']} "
            f"({meta['cpu_count']} CPUs) | RAM: {meta['ram_gb'] or 'unknown'} GiB | "
            f"Python {meta['python_version']}"
        ),
        f"- **Commit:** `{meta['git_sha'] or 'unknown'}`",
        f"- **Timestamp (UTC):** `{meta['timestamp_utc']}`",
    ]
    if meta.get("label"):
        lines.append(f"- **Label:** {meta['label']}")
    if meta.get("run_url"):
        lines.append(f"- **Workflow run:** {meta['run_url']}")

    lines.extend(
        [
            "",
            "| Library | Version | Median (s) | Min (s) | Max (s) | "
            "Throughput (MB/s) | Peak RSS (MiB) | Relative |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in ok_results:
        rel = f"{row['median_s'] / fastest:.2f}x" if fastest and fastest > 0 else "-"
        lines.append(
            f"| `{row['library']}` | `{row['version'] or 'unknown'}` | "
            f"{row['median_s']:.4f} | {row['min_s']:.4f} | {row['max_s']:.4f} | "
            f"{row['throughput_mb_s']:.2f} | {row['peak_rss_mb_median']:.1f} | {rel} |"
        )

    if skipped:
        lines.extend(["", "### Skipped libraries", ""])
        for row in skipped:
            lines.append(f"- `{row['library']}`: {row.get('reason', 'unavailable')}")

    lines.append("")
    return "\n".join(lines)


def render_svg(report: dict[str, Any]) -> str:
    meta = report["metadata"]
    corpus = report["corpus"]
    ok_results = sorted(
        (r for r in report["results"] if r["status"] == "ok"),
        key=lambda r: r["median_s"],
    )

    width = 820
    margin_left = 180
    margin_right = 150
    margin_top = 74
    margin_bottom = 36
    row_height = 42
    bar_height = 22
    chart_width = width - margin_left - margin_right
    height = margin_top + max(len(ok_results), 1) * row_height + margin_bottom
    max_val = max((r["max_s"] for r in ok_results), default=1.0) or 1.0

    title = html.escape(
        "BPE Training Time (lower is better) — "
        f"{meta['dataset']}, vocab {meta['vocab_size']}"
    )
    subtitle = html.escape(
        f"{corpus['doc_count']:,} docs ({corpus['total_bytes'] / 1_000_000:.2f} MB) | "
        f"{meta['runs']} runs | median with min–max range"
    )

    colors = {
        "fast-bpe-rs-arrow": "#0f766e",
        "fast-bpe-rs": "#14b8a6",
        "rustbpe": "#3b82f6",
        "tokenizers": "#f59e0b",
        "minbpe": "#6b7280",
    }

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{title}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        "<style>"
        "text{font-family:-apple-system,BlinkMacSystemFont,"
        '"Segoe UI",Roboto,sans-serif;}'
        "</style>",
        (
            f'<text x="24" y="32" font-size="16" font-weight="600" '
            f'fill="#111827">{title}</text>'
        ),
        f'<text x="24" y="52" font-size="12" fill="#4b5563">{subtitle}</text>',
    ]

    if not ok_results:
        parts.append(
            f'<text x="{margin_left}" y="{margin_top + 20}" '
            'font-size="13" fill="#6b7280">'
            "No libraries produced results.</text>"
        )
    else:
        for idx, row in enumerate(ok_results):
            y_center = margin_top + idx * row_height + row_height / 2
            y_bar = y_center - bar_height / 2
            med_w = max(2.0, (row["median_s"] / max_val) * chart_width)
            min_x = margin_left + (row["min_s"] / max_val) * chart_width
            max_x = margin_left + (row["max_s"] / max_val) * chart_width
            color = colors.get(row["library"], "#6366f1")
            label = html.escape(row["library"])
            val_text = html.escape(
                f"{row['median_s']:.3f}s ({row['throughput_mb_s']:.1f} MB/s)"
            )
            parts.extend(
                [
                    f'<text x="{margin_left - 12}" y="{y_center + 4:.1f}" '
                    f'text-anchor="end" font-size="13" fill="#1f2937">{label}</text>',
                    f'<rect x="{margin_left}" y="{y_bar:.1f}" width="{med_w:.1f}" '
                    f'height="{bar_height}" rx="4" fill="{color}"/>',
                    f'<line x1="{min_x:.1f}" y1="{y_center:.1f}" '
                    f'x2="{max_x:.1f}" y2="{y_center:.1f}" '
                    'stroke="#111827" stroke-width="1.5"/>',
                    f'<line x1="{min_x:.1f}" y1="{y_center - 5:.1f}" '
                    f'x2="{min_x:.1f}" y2="{y_center + 5:.1f}" '
                    'stroke="#111827" stroke-width="1.5"/>',
                    f'<line x1="{max_x:.1f}" y1="{y_center - 5:.1f}" '
                    f'x2="{max_x:.1f}" y2="{y_center + 5:.1f}" '
                    'stroke="#111827" stroke-width="1.5"/>',
                    f'<text x="{max(margin_left + med_w, max_x) + 8:.1f}" '
                    f'y="{y_center + 4:.1f}" font-size="12" '
                    f'fill="#374151">{val_text}</text>',
                ]
            )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark BPE training throughput across fast-bpe-rs and peer libraries."
        )
    )
    parser.add_argument(
        "--dataset",
        choices=SUPPORTED_DATASETS,
        default="wikitext-103-raw-v1",
        help="Dataset to benchmark (default: wikitext-103-raw-v1).",
    )
    parser.add_argument(
        "--vocab-size",
        type=_positive_int,
        default=32768,
        help="Target vocabulary size (default: 32768).",
    )
    parser.add_argument(
        "--runs",
        type=_positive_int,
        default=3,
        help="Number of isolated runs per library (default: 3).",
    )
    parser.add_argument(
        "--max-docs",
        type=_positive_int,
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
    # Internal flags used for isolated per-run subprocess execution.
    parser.add_argument("--worker-library", default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--corpus-file", type=Path, default=None, help=argparse.SUPPRESS
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.worker_library is not None:
        if args.corpus_file is None:
            raise SystemExit("--corpus-file is required with --worker-library")
        payload = _run_worker(args.worker_library, args.corpus_file, args.vocab_size)
        print(json.dumps(payload))
        return 0

    libraries = [item.strip() for item in args.libraries.split(",") if item.strip()]
    unknown = [lib for lib in libraries if lib not in ALL_LIBRARIES]
    if unknown:
        raise SystemExit(
            f"Unknown library names: {', '.join(unknown)}. "
            f"Choose from: {', '.join(ALL_LIBRARIES)}."
        )

    metadata = collect_metadata(args)
    with tempfile.TemporaryDirectory(prefix="fast_bpe_rs_bench_") as tmp_dir:
        corpus_path = Path(tmp_dir) / "corpus.jsonl"
        doc_count, total_bytes = materialize_corpus(
            args.dataset, args.max_docs, corpus_path
        )
        results = [
            benchmark_library(lib, corpus_path, args.vocab_size, args.runs, total_bytes)
            for lib in libraries
        ]

    report = {
        "metadata": metadata,
        "corpus": {"doc_count": doc_count, "total_bytes": total_bytes},
        "results": [asdict(r) for r in results],
    }
    markdown = render_markdown(report)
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
        args.output_svg.write_text(render_svg(report), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
