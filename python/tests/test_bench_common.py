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


def test_onig_compatible_pattern_rewrites_braced_possessive() -> None:
    rewritten = _common.onig_compatible_pattern(_common.DEFAULT_SPLIT_PATTERN)
    assert r"\p{N}{1,3}+" not in rewritten
    assert r"\p{N}{1,3}" in rewritten
    assert r"\p{L}++" in rewritten


def test_peak_rss_mb_ignores_parent_allocation_on_linux() -> None:
    if not sys.platform.startswith("linux"):
        return
    child_code = (
        f"import sys; sys.path.insert(0, {str(BENCH_DIR)!r}); "
        "import _common; print(_common.peak_rss_mb())"
    )
    parent_code = (
        "import subprocess, sys; "
        "buf = bytearray(96 * 1024 * 1024); buf[:] = b'x' * len(buf); "
        f"out = subprocess.check_output([sys.executable, '-c', {child_code!r}], "
        "text=True); print(out.strip())"
    )
    out = subprocess.check_output(
        [sys.executable, "-c", parent_code], text=True
    ).strip()
    assert float(out) < 64.0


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


def test_materialize_corpus_streams_when_repeat_is_one(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "stream.jsonl"
    arrow_path = tmp_path / "stream.arrow"
    count, total_bytes = _common.materialize_corpus(
        "synthetic", 12, jsonl_path, arrow_path=arrow_path, repeat=1
    )
    docs = _common.load_jsonl(jsonl_path)
    assert count == 12
    assert len(docs) == 12
    assert total_bytes == sum(len(d.encode("utf-8")) for d in docs)
    assert _common.load_arrow_column(arrow_path).to_pylist() == docs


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
            "python_version": None,
            "rust_version": "rustc 1.100.0",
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
            {
                "library": "tiktoken",
                "status": "not_applicable",
                "reason": "Python only",
            }
        ],
    }
    md = _common.render_markdown(report, title="Rust Encode")
    assert "`fast-bpe-rs`" in md
    assert "| - |" in md
    assert "rustc 1.100.0" in md
    assert "Python None" not in md
    assert "parity_mismatch" in md
    assert "doc 0 differs" in md
    assert "tiktoken" in md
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
