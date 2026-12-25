"""Shared helpers for fast-bpe-rs comparative benchmark harnesses.

Uses only the Python standard library at import time so ``render-svg`` works
with bare Python 3.10+ (for example in the standalone Rust benchmark job).
``pyarrow`` and ``datasets`` are imported lazily only when requested.
"""

from __future__ import annotations

import argparse
import html
import importlib.metadata
import json
import os
import platform
import re
import resource
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

DEFAULT_SPLIT_PATTERN = (
    r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+"
    r"| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"
)

# Maps dataset name -> (hf_repo, hf_config, train_split, eval_split).
DATASET_SPECS: dict[str, tuple[str, str | None, str, str]] = {
    "wikitext-103-raw-v1": (
        "Salesforce/wikitext",
        "wikitext-103-raw-v1",
        "train",
        "test",
    ),
    "wikitext-2-raw-v1": ("Salesforce/wikitext", "wikitext-2-raw-v1", "train", "test"),
    "tinystories": ("roneneldan/TinyStories", None, "train", "validation"),
}
SUPPORTED_DATASETS: tuple[str, ...] = (*DATASET_SPECS.keys(), "synthetic")

DEFAULT_SYNTHETIC_DOCS = 2000
_ARROW_BATCH_SIZE = 16_384

LIBRARY_COLORS: dict[str, str] = {
    "fast-bpe-rs-arrow": "#0f766e",
    "fast-bpe-rs": "#14b8a6",
    "rustbpe": "#3b82f6",
    "tiktoken": "#8b5cf6",
    "tokenizers": "#f59e0b",
    "rust-gems-bpe": "#ec4899",
    "minbpe": "#6b7280",
}

_NON_OK_SECTION = "### Skipped / Not applicable / Failed"


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be a non-negative integer")
    return parsed


def pkg_version(dist_name: str) -> str | None:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def pkg_version_or_git(dist_name: str, module: Any) -> str | None:
    """Return installed dist version, falling back to git SHA for source clones."""
    version = pkg_version(dist_name)
    if version is not None:
        return version
    mod_file = getattr(module, "__file__", None)
    if not mod_file:
        return None
    repo_dir = Path(mod_file).resolve().parent.parent
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--short=12", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return f"git-{sha}" if sha else None
    except (OSError, subprocess.CalledProcessError):
        return None


def peak_rss_mb() -> float:
    """Return process peak RSS in MiB without inheriting pre-exec parent RSS.

    On Linux, ``ru_maxrss`` can retain a forked parent's high-water mark across
    ``execve``; reading ``max(VmHWM, VmRSS)`` from ``/proc/self/status`` reflects
    only the current address space.
    """
    if sys.platform.startswith("linux"):
        status_path = Path("/proc/self/status")
        if status_path.is_file():
            best_kib = 0.0
            for line in status_path.read_text(errors="replace").splitlines():
                if line.startswith(("VmHWM:", "VmRSS:")):
                    parts = line.split()
                    if len(parts) >= 2:
                        try:
                            best_kib = max(best_kib, float(parts[1]))
                        except ValueError:
                            pass
            if best_kib > 0.0:
                return best_kib / 1024.0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB.
    if sys.platform == "darwin":
        return rss / (1024 * 1024)
    return rss / 1024


def onig_compatible_pattern(pattern: str) -> str:
    """Rewrite possessive ``{m,n}+`` quantifiers to ``{m,n}`` for Oniguruma.

    Oniguruma (used by Hugging Face ``tokenizers``) parses ``{1,3}+`` as
    ``({1,3})+`` (matching arbitrarily long digit runs) rather than possessive
    ``{1,3}``. Stripping the trailing ``+`` yields identical splits to
    ``fancy-regex`` and Python ``regex``.
    """
    return re.sub(r"(\{\d+(?:,\d*)?\})\+", r"\1", pattern)


def bytes_to_unicode() -> dict[int, str]:
    """Return the standard GPT-2 byte-to-unicode mapping used by HF ByteLevel."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs), strict=True))


def generate_synthetic_docs(count: int, seed_offset: int = 0) -> list[str]:
    templates = (
        "The quick brown fox jumps over the lazy dog in benchmark round {i}.",
        "Fast byte-level BPE tokenizer training in Rust and Python (item {i}).",
        "Don't skip deterministic overlapping runs: aaa aaaa aaaaa aaab{mod:02d}.",
        "def train_tokenizer(docs, vocab_size=32768): return len(docs) + {i}",
        "Unicode sample: café naïve résumé 東京 日本語 — entry {i} / {count}.",
        "Numbers and whitespace:   {i} {sq} 2026\t  repeated phrase for merges.",
    )
    docs: list[str] = []
    for offset in range(count):
        i = offset + seed_offset
        docs.append(
            templates[i % len(templates)].format(i=i, mod=i % 64, count=count, sq=i * i)
        )
    return docs


def _iter_source_docs(
    dataset: str,
    max_docs: int | None,
    *,
    split: str,
    seed_offset: int,
) -> Iterator[str]:
    if dataset == "synthetic":
        target = max_docs if max_docs is not None else DEFAULT_SYNTHETIC_DOCS
        for doc in generate_synthetic_docs(target, seed_offset=seed_offset):
            if doc.strip():
                yield doc
        return

    from datasets import load_dataset  # type: ignore[import-not-found]

    repo, config, train_split, eval_split = DATASET_SPECS[dataset]
    hf_split = train_split if split == "train" else eval_split
    split_data = load_dataset(repo, config, split=hf_split)
    text_column = split_data.data.column("text")

    emitted = 0
    for chunk in text_column.iterchunks():
        for value in chunk.to_pylist():
            if not value or not value.strip():
                continue
            yield value
            emitted += 1
            if max_docs is not None and emitted >= max_docs:
                return


def materialize_corpus(
    dataset: str,
    max_docs: int | None,
    jsonl_path: Path,
    arrow_path: Path | None = None,
    *,
    split: str = "train",
    seed_offset: int = 0,
    repeat: int = 1,
) -> tuple[int, int]:
    """Write filtered non-empty UTF-8 docs to JSONL (and optional Arrow IPC).

    Streams without buffering the full dataset when ``repeat == 1``. When
    ``repeat > 1``, repeats the capped base documents in order. Returns
    ``(doc_count, total_utf8_bytes)``.
    """
    if repeat <= 0:
        raise ValueError("repeat must be a positive integer")

    source: Iterator[str]
    if repeat == 1:
        source = _iter_source_docs(
            dataset, max_docs, split=split, seed_offset=seed_offset
        )
    else:
        base_docs = list(
            _iter_source_docs(dataset, max_docs, split=split, seed_offset=seed_offset)
        )

        def _repeated() -> Iterator[str]:
            for _ in range(repeat):
                yield from base_docs

        source = _repeated()

    pa = None
    arrow_sink = None
    arrow_writer = None
    arrow_schema = None
    arrow_batch: list[str] = []

    if arrow_path is not None:
        import pyarrow as pa_mod  # type: ignore[import-not-found]

        pa = pa_mod
        arrow_schema = pa.schema([("text", pa.string())])
        arrow_path.parent.mkdir(parents=True, exist_ok=True)
        arrow_sink = pa.OSFile(str(arrow_path), "wb")
        arrow_writer = pa.ipc.new_file(arrow_sink, arrow_schema)

    doc_count = 0
    total_bytes = 0
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with jsonl_path.open("w", encoding="utf-8") as handle:
            for doc in source:
                handle.write(json.dumps(doc, ensure_ascii=False) + "\n")
                doc_count += 1
                total_bytes += len(doc.encode("utf-8"))
                if arrow_writer is not None:
                    arrow_batch.append(doc)
                    if len(arrow_batch) >= _ARROW_BATCH_SIZE:
                        assert pa is not None and arrow_schema is not None
                        batch = pa.RecordBatch.from_arrays(
                            [pa.array(arrow_batch, type=pa.string())],
                            schema=arrow_schema,
                        )
                        arrow_writer.write_batch(batch)
                        arrow_batch.clear()
        if arrow_writer is not None and arrow_batch:
            assert pa is not None and arrow_schema is not None
            batch = pa.RecordBatch.from_arrays(
                [pa.array(arrow_batch, type=pa.string())],
                schema=arrow_schema,
            )
            arrow_writer.write_batch(batch)
            arrow_batch.clear()
    finally:
        if arrow_writer is not None:
            arrow_writer.close()
        if arrow_sink is not None:
            arrow_sink.close()

    return doc_count, total_bytes


def load_jsonl(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def load_arrow_column(path: Path) -> Any:
    """Eagerly read the ``text`` Arrow string column into RAM (no lazy mmap)."""
    import pyarrow as pa  # type: ignore[import-not-found]

    with pa.OSFile(str(path), "rb") as src, pa.ipc.open_file(src) as reader:
        return reader.read_all()["text"]


def worker_env(threads: int | None) -> dict[str, str]:
    env = os.environ.copy()
    if threads is not None:
        env["RAYON_NUM_THREADS"] = str(threads)
        env["TOKENIZERS_PARALLELISM"] = "false" if threads == 1 else "true"
    elif "TOKENIZERS_PARALLELISM" not in env:
        env["TOKENIZERS_PARALLELISM"] = "true"
    return env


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


def collect_metadata(
    *,
    suite: str,
    dataset: str,
    vocab_size: int,
    runs: int,
    warmup: int,
    max_docs: int | None,
    threads: int | None,
    label: str | None,
    split_pattern: str = DEFAULT_SPLIT_PATTERN,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    env = worker_env(threads)
    meta: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "suite": suite,
        "dataset": dataset,
        "vocab_size": vocab_size,
        "runs": runs,
        "warmup": warmup,
        "interleaved": True,
        "max_docs": max_docs,
        "threads_requested": threads,
        "rayon_num_threads": env.get("RAYON_NUM_THREADS"),
        "tokenizers_parallelism": env.get("TOKENIZERS_PARALLELISM"),
        "label": label,
        "split_pattern": split_pattern,
        "os": platform.platform(),
        "arch": platform.machine(),
        "cpu_model": _read_cpu_model(),
        "cpu_count": os.cpu_count(),
        "ram_gb": _read_total_ram_gb(),
        "python_version": platform.python_version(),
        "git_sha": _git_sha(),
        "run_url": _github_run_url(),
    }
    if extra:
        meta.update(extra)
    return meta


def summarize_runs(
    durations: list[float],
    rss_values: list[float] | None,
    total_bytes: int,
) -> dict[str, Any]:
    median_s = statistics.median(durations)
    min_s = min(durations)
    max_s = max(durations)
    throughput = (total_bytes / 1_000_000.0) / median_s if median_s > 0 else 0.0
    rss_median = statistics.median(rss_values) if rss_values else None
    return {
        "runs_s": durations,
        "median_s": median_s,
        "min_s": min_s,
        "max_s": max_s,
        "throughput_mb_s": throughput,
        "peak_rss_mb_median": rss_median,
    }


def _escape_cell(value: str | None) -> str:
    if not value:
        return "-"
    return value.replace("|", "\\|").replace("\n", " ")


def _render_result_table(rows: list[dict[str, Any]]) -> list[str]:
    ok_rows = sorted(
        (r for r in rows if r.get("status") == "ok"),
        key=lambda r: float(r["median_s"]),
    )
    fastest = float(ok_rows[0]["median_s"]) if ok_rows else None
    lines = [
        "| Library | Version | Input / Mode | Median (s) | Min (s) | Max (s) | "
        "Throughput (MB/s) | Peak RSS (MiB) | Relative | Notes |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in ok_rows:
        med = float(row["median_s"])
        rel = f"{med / fastest:.2f}x" if fastest and fastest > 0 else "-"
        rss = row.get("peak_rss_mb_median")
        rss_str = f"{float(rss):.1f}" if rss is not None else "-"
        input_fmt = _escape_cell(row.get("input_format"))
        notes = _escape_cell(row.get("notes"))
        lines.append(
            f"| `{row['library']}` | `{row.get('version') or 'unknown'}` | "
            f"{input_fmt} | {med:.4f} | {float(row['min_s']):.4f} | "
            f"{float(row['max_s']):.4f} | {float(row['throughput_mb_s']):.2f} | "
            f"{rss_str} | {rel} | {notes} |"
        )
    return lines


def render_markdown(
    report: dict[str, Any],
    *,
    title: str,
    subtitle_lines: list[str] | None = None,
) -> str:
    meta = report["metadata"]
    corpus = report["corpus"]

    runtime_parts: list[str] = []
    if meta.get("python_version"):
        runtime_parts.append(f"Python {meta['python_version']}")
    if meta.get("rust_version"):
        runtime_parts.append(str(meta["rust_version"]))
    runtime_suffix = f" | {' / '.join(runtime_parts)}" if runtime_parts else ""

    threads_req = meta.get("threads_requested")
    threads_desc = str(threads_req) if threads_req is not None else "default"
    rayon_desc = meta.get("rayon_num_threads") or "default"

    lines = [
        f"## {title}",
        "",
        (
            f"- **Corpus:** {corpus['doc_count']:,} docs, "
            f"{corpus['total_bytes'] / 1_000_000:.2f} MB UTF-8"
        ),
        (
            f"- **Runs:** {meta['runs']} "
            f"(warmup: {meta.get('warmup', 0)}; interleaved: "
            f"{'yes' if meta.get('interleaved') else 'no'}; "
            f"threads: {threads_desc}, `RAYON_NUM_THREADS={rayon_desc}`)"
        ),
        (
            f"- **Environment:** {meta.get('os', 'unknown')} | "
            f"{meta.get('cpu_model', 'unknown')} ({meta.get('cpu_count')} CPUs) | "
            f"RAM: {meta.get('ram_gb') or 'unknown'} GiB{runtime_suffix}"
        ),
        f"- **Commit:** `{meta.get('git_sha') or 'unknown'}`",
        f"- **Timestamp (UTC):** `{meta.get('timestamp_utc', 'unknown')}`",
    ]
    if meta.get("label"):
        lines.append(f"- **Label:** {meta['label']}")
    if meta.get("run_url"):
        lines.append(f"- **Workflow run:** {meta['run_url']}")
    if subtitle_lines:
        lines.extend(subtitle_lines)

    non_ok: list[tuple[str | None, dict[str, Any]]] = []
    if "operations" in report:
        for op_name, op_data in report["operations"].items():
            op_bytes = op_data["total_bytes"] / 1_000_000
            lines.extend(
                [
                    "",
                    (
                        f"### Operation: `{op_name}` "
                        f"({op_data['doc_count']:,} docs, {op_bytes:.2f} MB)"
                    ),
                    "",
                ]
            )
            lines.extend(_render_result_table(op_data["results"]))
            for row in op_data["results"]:
                if row.get("status") != "ok":
                    non_ok.append((op_name, row))
    else:
        lines.append("")
        lines.extend(_render_result_table(report.get("results", [])))
        for row in report.get("results", []):
            if row.get("status") != "ok":
                non_ok.append((None, row))

    for row in report.get("not_applicable", []):
        non_ok.append((None, row))

    if non_ok:
        lines.extend(["", _NON_OK_SECTION, ""])
        seen: set[tuple[str | None, str, str, str]] = set()
        for op_name, row in non_ok:
            status = str(row.get("status", "skipped"))
            lib = str(row.get("library", "unknown"))
            reason = str(row.get("reason") or "unavailable")
            key = (op_name if status != "not_applicable" else None, lib, status, reason)
            if key in seen:
                continue
            seen.add(key)
            scope = f" ({op_name})" if op_name else ""
            lines.append(f"- `[{status}]` `{lib}`{scope}: {reason}")

    lines.append("")
    return "\n".join(lines)


def _render_svg_panel(
    ok_results: list[dict[str, Any]],
    *,
    y_offset: float,
    panel_title: str | None,
    margin_left: int,
    chart_width: int,
    row_height: int,
    bar_height: int,
) -> tuple[list[str], float]:
    parts: list[str] = []
    y = y_offset
    if panel_title is not None:
        parts.append(
            f'<text x="24" y="{y + 16:.1f}" font-size="13" font-weight="600" '
            f'fill="#111827">{html.escape(panel_title)}</text>'
        )
        y += 24

    max_val = max((float(r["max_s"]) for r in ok_results), default=1.0) or 1.0
    for idx, row in enumerate(ok_results):
        y_center = y + idx * row_height + row_height / 2
        y_bar = y_center - bar_height / 2
        med_s = float(row["median_s"])
        min_s = float(row["min_s"])
        max_s = float(row["max_s"])
        med_w = max(2.0, (med_s / max_val) * chart_width)
        min_x = margin_left + (min_s / max_val) * chart_width
        max_x = margin_left + (max_s / max_val) * chart_width
        color = LIBRARY_COLORS.get(str(row["library"]), "#6366f1")
        label = html.escape(str(row["library"]))
        val_text = html.escape(
            f"{med_s:.3f}s ({float(row['throughput_mb_s']):.1f} MB/s)"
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

    return parts, y + len(ok_results) * row_height + 16


def render_svg(report: dict[str, Any], *, title: str, subtitle: str) -> str:
    width = 900
    margin_left = 200
    margin_right = 180
    margin_top = 74
    margin_bottom = 24
    row_height = 40
    bar_height = 22
    chart_width = width - margin_left - margin_right

    panels: list[tuple[str | None, list[dict[str, Any]]]] = []
    if "operations" in report:
        for op_name, op_data in report["operations"].items():
            ok = sorted(
                (r for r in op_data["results"] if r.get("status") == "ok"),
                key=lambda r: float(r["median_s"]),
            )
            if ok:
                panels.append((op_name, ok))
    else:
        ok = sorted(
            (r for r in report.get("results", []) if r.get("status") == "ok"),
            key=lambda r: float(r["median_s"]),
        )
        if ok:
            panels.append((None, ok))

    body_parts: list[str] = []
    cursor_y = float(margin_top)
    if not panels:
        body_parts.append(
            f'<text x="{margin_left}" y="{cursor_y + 20:.1f}" '
            'font-size="13" fill="#6b7280">'
            "No libraries produced results.</text>"
        )
        cursor_y += 40
    else:
        for panel_title, ok in panels:
            panel_parts, cursor_y = _render_svg_panel(
                ok,
                y_offset=cursor_y,
                panel_title=panel_title,
                margin_left=margin_left,
                chart_width=chart_width,
                row_height=row_height,
                bar_height=bar_height,
            )
            body_parts.extend(panel_parts)

    height = int(cursor_y + margin_bottom)
    esc_title = html.escape(title)
    esc_subtitle = html.escape(subtitle)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{esc_title}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        "<style>"
        "text{font-family:-apple-system,BlinkMacSystemFont,"
        '"Segoe UI",Roboto,sans-serif;}'
        "</style>",
        (
            f'<text x="24" y="32" font-size="16" font-weight="600" '
            f'fill="#111827">{esc_title}</text>'
        ),
        f'<text x="24" y="52" font-size="12" fill="#4b5563">{esc_subtitle}</text>',
        *body_parts,
        "</svg>",
    ]
    return "\n".join(parts) + "\n"


def default_svg_labels(report: dict[str, Any]) -> tuple[str, str]:
    meta = report["metadata"]
    corpus = report["corpus"]
    suite = meta.get("suite", "benchmark")
    dataset = meta.get("dataset", "unknown")
    vocab_size = meta.get("vocab_size", "unknown")
    title = f"BPE Benchmark ({suite}, lower is better) — {dataset}, vocab {vocab_size}"
    subtitle = (
        f"{corpus['doc_count']:,} docs ({corpus['total_bytes'] / 1_000_000:.2f} MB) | "
        f"{meta.get('runs', 0)} runs (warmup {meta.get('warmup', 0)}) | "
        "median with min–max range"
    )
    return title, subtitle


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Shared benchmark helper CLI.")
    sub = parser.add_subparsers(dest="command", required=True)
    svg_cmd = sub.add_parser("render-svg", help="Render an SVG chart from report JSON.")
    svg_cmd.add_argument("--input-json", type=Path, required=True)
    svg_cmd.add_argument("--output-svg", type=Path, required=True)
    svg_cmd.add_argument("--title", default=None)
    svg_cmd.add_argument("--subtitle", default=None)

    args = parser.parse_args(argv)
    if args.command == "render-svg":
        report = json.loads(args.input_json.read_text(encoding="utf-8"))
        default_title, default_subtitle = default_svg_labels(report)
        svg = render_svg(
            report,
            title=args.title or default_title,
            subtitle=args.subtitle or default_subtitle,
        )
        args.output_svg.parent.mkdir(parents=True, exist_ok=True)
        args.output_svg.write_text(svg, encoding="utf-8")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
