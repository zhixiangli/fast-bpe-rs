from __future__ import annotations

import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parents[2] / "benchmarks"
BENCH_SCRIPT = BENCH_DIR / "bench_encode.py"


def _prepare_model(model_dir: Path) -> None:
    subprocess.run(
        [
            sys.executable,
            str(BENCH_SCRIPT),
            "--prepare-only",
            "--save-model-dir",
            str(model_dir),
            "--dataset",
            "synthetic",
            "--vocab-size",
            "300",
            "--train-max-docs",
            "80",
            "--eval-max-docs",
            "24",
            "--parity-docs",
            "16",
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def test_bench_encode_synthetic_parity_with_tiktoken_and_model_reuse(
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "model"
    _prepare_model(model_dir)
    for name in (
        "model.json",
        "model.tiktoken",
        "eval.jsonl",
        "reference_tokens.json",
        "metadata.json",
    ):
        assert (model_dir / name).is_file(), f"missing {name}"
    assert not (model_dir / "train.jsonl").exists()

    json_path = tmp_path / "results.json"
    md_path = tmp_path / "results.md"
    svg_path = tmp_path / "results.svg"
    proc = subprocess.run(
        [
            sys.executable,
            str(BENCH_SCRIPT),
            "--model-dir",
            str(model_dir),
            "--warmup",
            "1",
            "--runs",
            "2",
            "--threads",
            "2",
            "--libraries",
            "fast-bpe-rs,tiktoken",
            "--output-json",
            str(json_path),
            "--output-markdown",
            str(md_path),
            "--output-svg",
            str(svg_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "BPE Inference Benchmark" in proc.stdout

    report = json.loads(json_path.read_text(encoding="utf-8"))
    ops = report["operations"]
    assert set(ops.keys()) == {"encode", "encode_long", "encode_batch", "decode"}
    assert ops["encode_long"]["total_bytes"] == ops["encode"]["total_bytes"] + 23
    for op_name, op_data in ops.items():
        by_lib = {r["library"]: r for r in op_data["results"]}
        assert set(by_lib.keys()) == {"fast-bpe-rs", "tiktoken"}, op_name
        for row in by_lib.values():
            assert row["status"] == "ok", (op_name, row)
            assert len(row["runs_s"]) == 2
            assert row["throughput_mb_s"] > 0

    na_libs = {r["library"] for r in report["not_applicable"]}
    assert "rust-gems-bpe" in na_libs
    svg_root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
    assert svg_root.tag.endswith("svg")


def test_bench_encode_parity_mismatch_excluded_from_ranking(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    _prepare_model(model_dir)
    ref_path = model_dir / "reference_tokens.json"
    refs = json.loads(ref_path.read_text(encoding="utf-8"))
    refs[0][0] = (refs[0][0] + 1) % 300
    ref_path.write_text(json.dumps(refs), encoding="utf-8")

    json_path = tmp_path / "results.json"
    md_path = tmp_path / "results.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(BENCH_SCRIPT),
            "--model-dir",
            str(model_dir),
            "--warmup",
            "0",
            "--runs",
            "1",
            "--libraries",
            "tiktoken",
            "--output-json",
            str(json_path),
            "--output-markdown",
            str(md_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(json_path.read_text(encoding="utf-8"))
    row = report["operations"]["encode"]["results"][0]
    assert row["status"] == "parity_mismatch"
    assert "doc 0" in (row["reason"] or "")

    md = md_path.read_text(encoding="utf-8")
    ranked = md.split("### Skipped / Not applicable / Failed")[0]
    assert "`tiktoken`" not in ranked
    assert "parity_mismatch" in md


def test_bench_encode_rustbpe_missing_train_jsonl_skips_when_self_trained(
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "model"
    _prepare_model(model_dir)

    stub_dir = tmp_path / "stub"
    stub_dir.mkdir()
    (stub_dir / "sitecustomize.py").write_text(
        "import sys, types\n"
        "mod = types.ModuleType('rustbpe')\n"
        "class Tokenizer:\n"
        "    def train_from_iterator(self, it, vocab_size, pattern=None): pass\n"
        "    def encode(self, text): return []\n"
        "    def decode(self, ids): return ''\n"
        "mod.Tokenizer = Tokenizer\n"
        "sys.modules['rustbpe'] = mod\n",
        encoding="utf-8",
    )
    json_path = tmp_path / "results.json"
    env = {**os.environ, "PYTHONPATH": str(stub_dir)}
    proc = subprocess.run(
        [
            sys.executable,
            str(BENCH_SCRIPT),
            "--model-dir",
            str(model_dir),
            "--warmup",
            "0",
            "--runs",
            "1",
            "--libraries",
            "rustbpe",
            "--output-json",
            str(json_path),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(json_path.read_text(encoding="utf-8"))
    row = report["operations"]["encode"]["results"][0]
    assert row["status"] == "skipped"
    assert "train.jsonl" in (row["reason"] or "")


def test_bench_encode_warmup_zero_and_fast_bpe_import_failure(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    _prepare_model(model_dir)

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
            "--model-dir",
            str(model_dir),
            "--warmup",
            "0",
            "--runs",
            "1",
            "--libraries",
            "fast-bpe-rs,tiktoken",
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
    by_lib = {r["library"]: r for r in report["operations"]["encode"]["results"]}
    assert by_lib["fast-bpe-rs"]["status"] == "error"


def test_bench_encode_rustbpe_notes_disclose_rss_includes_setup_train(
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "model"
    _prepare_model(model_dir)
    (model_dir / "train.jsonl").write_text('"hello world"\n', encoding="utf-8")

    stub_dir = tmp_path / "stub_rss"
    stub_dir.mkdir()
    (stub_dir / "sitecustomize.py").write_text(
        "import sys, types\n"
        "mod = types.ModuleType('rustbpe')\n"
        "class Tokenizer:\n"
        "    def train_from_iterator(self, it, vocab_size, pattern=None): list(it)\n"
        "    def encode(self, text): return list(text.encode('utf-8'))\n"
        "    def batch_encode(self, texts): return [self.encode(t) for t in texts]\n"
        "    def decode(self, ids): return bytes(ids).decode('utf-8')\n"
        "mod.Tokenizer = Tokenizer\n"
        "sys.modules['rustbpe'] = mod\n",
        encoding="utf-8",
    )
    json_path = tmp_path / "results.json"
    env = {**os.environ, "PYTHONPATH": str(stub_dir)}
    proc = subprocess.run(
        [
            sys.executable,
            str(BENCH_SCRIPT),
            "--model-dir",
            str(model_dir),
            "--warmup",
            "0",
            "--runs",
            "1",
            "--eval-max-docs",
            "4",
            "--libraries",
            "rustbpe",
            "--output-json",
            str(json_path),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(json_path.read_text(encoding="utf-8"))
    row = report["operations"]["encode"]["results"][0]
    assert row["status"] == "ok", row
    assert "RSS includes setup train" in (row["notes"] or "")
