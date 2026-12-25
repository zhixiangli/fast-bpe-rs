import json
import os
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
