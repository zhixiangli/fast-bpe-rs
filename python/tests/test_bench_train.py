import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

BENCH_SCRIPT = Path(__file__).resolve().parents[2] / "benchmarks" / "bench_train.py"


def test_bench_train_synthetic_smoke_writes_json_markdown_and_svg(
    tmp_path: Path,
) -> None:
    json_path = tmp_path / "results.json"
    md_path = tmp_path / "results.md"
    svg_path = tmp_path / "results.svg"

    proc = subprocess.run(
        [
            sys.executable,
            str(BENCH_SCRIPT),
            "--dataset",
            "synthetic",
            "--vocab-size",
            "264",
            "--runs",
            "2",
            "--max-docs",
            "48",
            "--libraries",
            "fast-bpe-rs-arrow,fast-bpe-rs",
            "--label",
            "pytest-smoke",
            "--output-json",
            str(json_path),
            "--output-markdown",
            str(md_path),
            "--output-svg",
            str(svg_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    assert "BPE Training Benchmark" in proc.stdout
    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["metadata"]["dataset"] == "synthetic"
    assert report["metadata"]["vocab_size"] == 264
    assert report["metadata"]["runs"] == 2
    assert report["metadata"]["label"] == "pytest-smoke"
    assert report["corpus"]["doc_count"] == 48
    assert report["corpus"]["total_bytes"] > 0

    by_lib = {row["library"]: row for row in report["results"]}
    assert set(by_lib) == {"fast-bpe-rs-arrow", "fast-bpe-rs"}
    for row in by_lib.values():
        assert row["status"] == "ok"
        assert len(row["runs_s"]) == 2
        assert row["min_s"] <= row["median_s"] <= row["max_s"]
        assert row["throughput_mb_s"] > 0
        assert row["peak_rss_mb_median"] > 0

    markdown = md_path.read_text(encoding="utf-8")
    assert "`fast-bpe-rs-arrow`" in markdown
    assert "`fast-bpe-rs`" in markdown
    assert "Peak RSS (MiB)" in markdown

    svg_root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
    assert svg_root.tag.endswith("svg")


def test_bench_train_rejects_unknown_library() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(BENCH_SCRIPT),
            "--dataset",
            "synthetic",
            "--libraries",
            "not-a-real-lib",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "Unknown library" in proc.stderr


def test_bench_train_records_missing_peer_as_skipped(tmp_path: Path) -> None:
    json_path = tmp_path / "results.json"
    subprocess.run(
        [
            sys.executable,
            str(BENCH_SCRIPT),
            "--dataset",
            "synthetic",
            "--vocab-size",
            "260",
            "--runs",
            "1",
            "--max-docs",
            "10",
            "--libraries",
            "minbpe",
            "--output-json",
            str(json_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(json_path.read_text(encoding="utf-8"))
    row = report["results"][0]
    assert row["library"] == "minbpe"
    assert row["status"] in {"skipped", "ok"}
