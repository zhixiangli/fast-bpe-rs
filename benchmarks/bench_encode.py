"""Reproducible comparative BPE inference benchmark harness (Python).

Compares ``fast-bpe-rs`` against ``tiktoken``, Hugging Face ``tokenizers``,
``rustbpe``, and ``minbpe`` on identical held-out UTF-8 corpora using a single
shared exported vocabulary (with an exact token-ID parity gate before timing)
and interleaved, isolated per-round subprocesses.

Official published numbers should be generated on public GitHub Actions runners
via ``.github/workflows/benchmark.yml`` rather than developer workstations.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

_BENCH_DIR = str(Path(__file__).resolve().parent)
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

import _common  # noqa: E402

ALL_LIBRARIES = ("fast-bpe-rs", "tiktoken", "tokenizers", "rustbpe", "minbpe")
DEFAULT_LIBRARIES = ("fast-bpe-rs", "tiktoken", "tokenizers", "rustbpe")
ALL_OPERATIONS = ("encode", "encode_long", "encode_batch", "decode")

NOT_APPLICABLE: list[dict[str, str]] = [
    {
        "library": "rust-gems-bpe",
        "status": "not_applicable",
        "reason": "pure-Rust crate (benchmarked in benchmarks/rust-compare/)",
    }
]


@dataclass(frozen=True)
class OperationRow:
    library: str
    status: str
    version: str | None = None
    reason: str | None = None
    input_format: str | None = None
    notes: str | None = None
    runs_s: list[float] | None = None
    median_s: float | None = None
    min_s: float | None = None
    max_s: float | None = None
    throughput_mb_s: float | None = None
    peak_rss_mb_median: float | None = None


@dataclass(frozen=True)
class _Adapter:
    version: str | None
    input_format: str
    notes: str
    shared_vocab: bool
    encode_one: Callable[[str], list[int]]
    encode_batch: Callable[[list[str]], list[list[int]]]
    decode_one: Callable[[list[int]], str]


def _load_model_spec(model_json: Path) -> tuple[str, list[tuple[tuple[int, int], int]]]:
    data = json.loads(model_json.read_text(encoding="utf-8"))
    pattern = str(data["split_pattern"])
    merges: list[tuple[tuple[int, int], int]] = [
        ((int(pair[0]), int(pair[1])), int(merged_id))
        for pair, merged_id in data["merges"]
    ]
    merges.sort(key=lambda item: item[1])
    return pattern, merges


def _reconstruct_vocab_bytes(
    merges: list[tuple[tuple[int, int], int]],
) -> dict[int, bytes]:
    vocab: dict[int, bytes] = {b: bytes([b]) for b in range(256)}
    for (left, right), merged_id in merges:
        vocab[merged_id] = vocab[left] + vocab[right]
    return vocab


def _build_adapter(
    library: str,
    model_json: Path,
    train_jsonl: Path | None,
    vocab_size: int,
    threads: int | None,
) -> tuple[_Adapter | None, dict[str, Any] | None]:
    effective_threads = threads if threads is not None else (os.cpu_count() or 1)
    pattern, merges = _load_model_spec(model_json)

    if library == "fast-bpe-rs":
        try:
            from fast_bpe_rs import BPE
        except ImportError as exc:
            return None, {
                "status": "error",
                "reason": f"failed to import fast_bpe_rs: {exc}",
            }
        bpe = BPE.load(model_json)
        return (
            _Adapter(
                version=_common.pkg_version("fast-bpe-rs"),
                input_format="shared vocab",
                notes=(
                    "whole-piece lookup + DAT backtracking; "
                    "default wheel allocator (mimalloc v3)"
                ),
                shared_vocab=True,
                encode_one=bpe.encode_ordinary,
                encode_batch=bpe.encode_ordinary_batch,
                decode_one=bpe.decode_to_string,
            ),
            None,
        )

    if library == "tiktoken":
        try:
            import tiktoken  # type: ignore[import-not-found]
        except ImportError as exc:
            return None, {"status": "skipped", "reason": str(exc)}
        vocab_bytes = _reconstruct_vocab_bytes(merges)
        ranks = {tok_bytes: rank for rank, tok_bytes in sorted(vocab_bytes.items())}
        enc = tiktoken.Encoding(
            name="fast-bpe-rs-bench",
            pat_str=pattern,
            mergeable_ranks=ranks,
            special_tokens={},
        )
        return (
            _Adapter(
                version=_common.pkg_version("tiktoken"),
                input_format="shared vocab",
                notes=f"whole-piece vocab lookup; num_threads={effective_threads}",
                shared_vocab=True,
                encode_one=enc.encode_ordinary,
                encode_batch=lambda docs: enc.encode_ordinary_batch(
                    docs, num_threads=effective_threads
                ),
                decode_one=enc.decode,
            ),
            None,
        )

    if library == "tokenizers":
        try:
            from tokenizers import (  # type: ignore[import-not-found]
                Regex,
                Tokenizer,
                decoders,
                models,
                pre_tokenizers,
            )
        except ImportError as exc:
            return None, {"status": "skipped", "reason": str(exc)}
        version = _common.pkg_version("tokenizers")
        try:
            b2u = _common.bytes_to_unicode()
            vocab_bytes = _reconstruct_vocab_bytes(merges)

            def _encode_bytes(raw: bytes) -> str:
                return "".join(b2u[b] for b in raw)

            hf_vocab = {
                _encode_bytes(raw): rank for rank, raw in sorted(vocab_bytes.items())
            }
            hf_merges = [
                (_encode_bytes(vocab_bytes[left]), _encode_bytes(vocab_bytes[right]))
                for (left, right), _merged in merges
            ]
            onig_pattern = _common.onig_compatible_pattern(pattern)
            tok = Tokenizer(
                models.BPE(vocab=hf_vocab, merges=hf_merges, byte_fallback=False)
            )
            tok.pre_tokenizer = pre_tokenizers.Sequence(
                [
                    pre_tokenizers.Split(
                        Regex(onig_pattern), behavior="isolated", invert=False
                    ),
                    pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
                ]
            )
            tok.decoder = decoders.ByteLevel()
            if hasattr(tok, "no_padding"):
                tok.no_padding()
            if hasattr(tok, "no_truncation"):
                tok.no_truncation()
        except Exception as exc:  # noqa: BLE001
            return None, {
                "status": "error",
                "version": version,
                "reason": f"{type(exc).__name__}: {exc}",
            }
        onig_note = "onig ({1,3}+->{1,3})" if onig_pattern != pattern else "onig"
        return (
            _Adapter(
                version=version,
                input_format="shared vocab",
                notes=f"cache_capacity=10000 (default); {onig_note}; includes .ids",
                shared_vocab=True,
                encode_one=lambda doc: tok.encode(doc, add_special_tokens=False).ids,
                encode_batch=lambda docs: [
                    enc.ids for enc in tok.encode_batch(docs, add_special_tokens=False)
                ],
                decode_one=lambda ids: tok.decode(ids, skip_special_tokens=False),
            ),
            None,
        )

    if library == "rustbpe":
        try:
            import rustbpe  # type: ignore[import-not-found]
        except ImportError as exc:
            return None, {"status": "skipped", "reason": str(exc)}
        version = _common.pkg_version("rustbpe")
        tok_cls = getattr(rustbpe, "Tokenizer", None)
        if tok_cls is None or not (
            hasattr(tok_cls, "encode") and hasattr(tok_cls, "decode")
        ):
            return None, {
                "status": "skipped",
                "version": version,
                "reason": "no encode/decode API",
            }
        if train_jsonl is None or not train_jsonl.is_file():
            return None, {
                "status": "skipped",
                "version": version,
                "reason": "rustbpe requires train.jsonl (cannot load external vocab)",
            }
        train_docs = _common.load_jsonl(train_jsonl)
        tok = tok_cls()
        tok.train_from_iterator(iter(train_docs), vocab_size, pattern=pattern)
        del train_docs
        has_batch = hasattr(tok, "batch_encode")
        batch_fn = (
            tok.batch_encode
            if has_batch
            else lambda docs: [tok.encode(d) for d in docs]
        )
        batch_note = "native batch_encode" if has_batch else "sequential loop"
        return (
            _Adapter(
                version=version,
                input_format="self-trained",
                notes=(
                    f"self-trained (cannot load external vocab); {batch_note}; "
                    "RSS includes setup train"
                ),
                shared_vocab=False,
                encode_one=tok.encode,
                encode_batch=batch_fn,
                decode_one=tok.decode,
            ),
            None,
        )

    if library == "minbpe":
        try:
            import minbpe  # type: ignore[import-not-found]
            from minbpe import RegexTokenizer  # type: ignore[import-not-found]
        except ImportError as exc:
            return None, {"status": "skipped", "reason": str(exc)}
        version = _common.pkg_version_or_git("minbpe", minbpe)
        vocab_bytes = _reconstruct_vocab_bytes(merges)
        tok = RegexTokenizer(pattern=pattern)
        tok.merges = {pair: merged_id for pair, merged_id in merges}
        tok.vocab = vocab_bytes
        return (
            _Adapter(
                version=version,
                input_format="shared vocab",
                notes="python regex; single-threaded; no native batch API",
                shared_vocab=True,
                encode_one=tok.encode_ordinary,
                encode_batch=lambda docs: [tok.encode_ordinary(d) for d in docs],
                decode_one=tok.decode,
            ),
            None,
        )

    return None, {"status": "skipped", "reason": f"unknown library: {library}"}


def check_parity(
    adapter: _Adapter,
    eval_docs: list[str],
    reference_tokens: list[list[int]],
    parity_docs: int,
) -> tuple[str | None, str]:
    """Verify exact token-ID parity (shared vocab) and UTF-8 decode round-trip.

    Returns ``(failure_reason_or_None, parity_tag)``.
    """
    limit = min(parity_docs, len(eval_docs))
    ids_match = True
    for idx in range(limit):
        doc = eval_docs[idx]
        got_ids = adapter.encode_one(doc)
        if idx < len(reference_tokens) and got_ids != reference_tokens[idx]:
            if adapter.shared_vocab:
                exp = reference_tokens[idx]
                return (
                    f"doc {idx} token IDs differ "
                    f"(expected len {len(exp)} {exp[:6]}, "
                    f"got len {len(got_ids)} {got_ids[:6]})",
                    "diff",
                )
            ids_match = False
        decoded = adapter.decode_one(got_ids)
        if decoded != doc:
            return (
                f"doc {idx} decode round-trip failed "
                f"(expected len {len(doc)}, got len {len(decoded)})",
                "decode_diff",
            )
    if limit > 0:
        batch_ids = adapter.encode_batch(eval_docs[:limit])
        for idx in range(limit):
            single = adapter.encode_one(eval_docs[idx])
            if batch_ids[idx] != single:
                return (
                    f"doc {idx} encode_batch differs from encode",
                    "batch_diff",
                )
    return None, ("match" if ids_match else "self-trained-diff")


def _run_worker(
    library: str,
    model_json: Path,
    eval_jsonl: Path,
    ref_tokens_path: Path,
    train_jsonl: Path | None,
    vocab_size: int,
    threads: int | None,
    parity_docs: int,
    operations: list[str],
) -> dict[str, Any]:
    adapter, early = _build_adapter(
        library, model_json, train_jsonl, vocab_size, threads
    )
    if early is not None:
        return early
    assert adapter is not None

    eval_docs = _common.load_jsonl(eval_jsonl)
    ref_tokens: list[list[int]] = json.loads(
        ref_tokens_path.read_text(encoding="utf-8")
    )
    failure, parity_tag = check_parity(adapter, eval_docs, ref_tokens, parity_docs)
    if failure is not None:
        return {
            "status": "parity_mismatch",
            "version": adapter.version,
            "reason": failure,
        }

    notes = adapter.notes
    if not adapter.shared_vocab:
        tag = "match" if parity_tag == "match" else "diff"
        notes = f"{notes}; ID parity: {tag}"

    timings: dict[str, float] = {}
    checksum = 0

    if "encode" in operations:
        start = time.perf_counter_ns()
        encoded_loop = [adapter.encode_one(doc) for doc in eval_docs]
        timings["encode"] = (time.perf_counter_ns() - start) / 1e9
        checksum += sum(len(x) for x in encoded_loop)
    else:
        encoded_loop = None

    if "encode_long" in operations:
        long_doc = "\n".join(eval_docs)
        start = time.perf_counter_ns()
        encoded_long = adapter.encode_one(long_doc)
        timings["encode_long"] = (time.perf_counter_ns() - start) / 1e9
        checksum += len(encoded_long)
        del long_doc, encoded_long

    if "encode_batch" in operations:
        start = time.perf_counter_ns()
        encoded_batch = adapter.encode_batch(eval_docs)
        timings["encode_batch"] = (time.perf_counter_ns() - start) / 1e9
        checksum += sum(len(x) for x in encoded_batch)
    else:
        encoded_batch = None

    if "decode" in operations:
        encoded_for_decode = (
            encoded_loop
            if encoded_loop is not None
            else (
                encoded_batch
                if encoded_batch is not None
                else [adapter.encode_one(doc) for doc in eval_docs]
            )
        )
        start = time.perf_counter_ns()
        decoded_docs = [adapter.decode_one(ids) for ids in encoded_for_decode]
        timings["decode"] = (time.perf_counter_ns() - start) / 1e9
        checksum += sum(len(s) for s in decoded_docs)

    return {
        "status": "ok",
        "version": adapter.version,
        "input_format": adapter.input_format,
        "notes": notes,
        "timings_s": timings,
        "peak_rss_mb": _common.peak_rss_mb(),
        "checksum": checksum,
    }


def _invoke_worker(
    library: str,
    model_json: Path,
    eval_jsonl: Path,
    ref_tokens_path: Path,
    train_jsonl: Path | None,
    vocab_size: int,
    threads: int | None,
    parity_docs: int,
    operations: list[str],
    env: dict[str, str],
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-library",
        library,
        "--model-json",
        str(model_json),
        "--eval-file",
        str(eval_jsonl),
        "--ref-tokens-file",
        str(ref_tokens_path),
        "--vocab-size",
        str(vocab_size),
        "--parity-docs",
        str(parity_docs),
        "--operations",
        ",".join(operations),
    ]
    if threads is not None:
        cmd.extend(["--threads", str(threads)])
    if train_jsonl is not None:
        cmd.extend(["--train-file", str(train_jsonl)])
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


def _prepare_assets(
    args: argparse.Namespace,
    work_dir: Path,
    need_train_jsonl: bool,
) -> tuple[Path, Path, Path, Path | None, int, int, int]:
    """Stage model and eval files and return paths plus corpus/vocab counts."""
    model_json = work_dir / "model.json"
    model_tiktoken = work_dir / "model.tiktoken"
    eval_jsonl = work_dir / "eval.jsonl"
    ref_tokens_path = work_dir / "reference_tokens.json"
    train_jsonl: Path | None = None

    if args.model_dir is not None:
        src = args.model_dir
        src_model = src / "model.json"
        src_tiktoken = src / "model.tiktoken"
        if not src_model.is_file() or not src_tiktoken.is_file():
            raise SystemExit(
                f"--model-dir {src} must contain model.json and model.tiktoken"
            )
        shutil.copy2(src_model, model_json)
        shutil.copy2(src_tiktoken, model_tiktoken)
        src_train = src / "train.jsonl"
        if src_train.is_file():
            train_jsonl = src_train

        src_eval = src / "eval.jsonl"
        if src_eval.is_file():
            docs = _common.load_jsonl(src_eval)
            if args.eval_max_docs is not None:
                docs = docs[: args.eval_max_docs]
            if args.eval_repeat > 1:
                docs = docs * args.eval_repeat
            with eval_jsonl.open("w", encoding="utf-8") as handle:
                for doc in docs:
                    handle.write(json.dumps(doc, ensure_ascii=False) + "\n")
            doc_count = len(docs)
            total_bytes = sum(len(d.encode("utf-8")) for d in docs)
            src_ref = src / "reference_tokens.json"
            if src_ref.is_file():
                refs = json.loads(src_ref.read_text(encoding="utf-8"))
                ref_tokens_path.write_text(
                    json.dumps(refs[: min(len(refs), doc_count)]), encoding="utf-8"
                )
            else:
                from fast_bpe_rs import BPE

                bpe = BPE.load(model_json)
                refs = [bpe.encode_ordinary(d) for d in docs[: args.parity_docs]]
                ref_tokens_path.write_text(json.dumps(refs), encoding="utf-8")
        else:
            doc_count, total_bytes = _common.materialize_corpus(
                args.dataset,
                args.eval_max_docs,
                eval_jsonl,
                split="eval",
                seed_offset=1_000_000,
                repeat=args.eval_repeat,
            )
            from fast_bpe_rs import BPE

            bpe = BPE.load(model_json)
            docs = _common.load_jsonl(eval_jsonl)
            refs = [bpe.encode_ordinary(d) for d in docs[: args.parity_docs]]
            ref_tokens_path.write_text(json.dumps(refs), encoding="utf-8")

        _pattern, merges = _load_model_spec(model_json)
        vocab_actual = 256 + len(merges)
    else:
        from fast_bpe_rs import BPE

        train_path = work_dir / "train.jsonl"
        _common.materialize_corpus(
            args.dataset,
            args.train_max_docs,
            train_path,
            split="train",
            seed_offset=0,
        )
        train_docs = _common.load_jsonl(train_path)
        bpe = BPE(_common.DEFAULT_SPLIT_PATTERN)
        bpe.train(args.vocab_size, train_docs)
        del train_docs
        bpe.save(model_json)
        bpe.save_tiktoken(model_tiktoken)
        vocab_actual = int(bpe.vocab_size())
        if need_train_jsonl:
            train_jsonl = train_path
        else:
            train_path.unlink(missing_ok=True)

        doc_count, total_bytes = _common.materialize_corpus(
            args.dataset,
            args.eval_max_docs,
            eval_jsonl,
            split="eval",
            seed_offset=1_000_000,
            repeat=args.eval_repeat,
        )
        eval_docs = _common.load_jsonl(eval_jsonl)
        refs = [bpe.encode_ordinary(d) for d in eval_docs[: args.parity_docs]]
        ref_tokens_path.write_text(json.dumps(refs), encoding="utf-8")

    if args.save_model_dir is not None:
        out = args.save_model_dir
        out.mkdir(parents=True, exist_ok=True)
        for src_file in (model_json, model_tiktoken, eval_jsonl, ref_tokens_path):
            shutil.copy2(src_file, out / src_file.name)
        (out / "metadata.json").write_text(
            json.dumps(
                {
                    "dataset": args.dataset,
                    "doc_count": doc_count,
                    "total_bytes": total_bytes,
                    "vocab_size_actual": vocab_actual,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    return (
        model_json,
        eval_jsonl,
        ref_tokens_path,
        train_jsonl,
        doc_count,
        total_bytes,
        vocab_actual,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark BPE inference (encode/decode) across fast-bpe-rs and peers."
        )
    )
    parser.add_argument(
        "--dataset",
        choices=_common.SUPPORTED_DATASETS,
        default="wikitext-103-raw-v1",
        help="Dataset for training shared vocab and held-out eval split.",
    )
    parser.add_argument(
        "--vocab-size",
        type=_common.positive_int,
        default=32768,
        help="Target vocabulary size when training shared vocab (default: 32768).",
    )
    parser.add_argument("--train-max-docs", type=_common.positive_int, default=None)
    parser.add_argument("--eval-max-docs", type=_common.positive_int, default=None)
    parser.add_argument("--eval-repeat", type=_common.positive_int, default=1)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--save-model-dir", type=Path, default=None)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--runs", type=_common.positive_int, default=5)
    parser.add_argument("--warmup", type=_common.non_negative_int, default=1)
    parser.add_argument("--threads", type=_common.positive_int, default=None)
    parser.add_argument("--parity-docs", type=_common.non_negative_int, default=64)
    parser.add_argument("--libraries", default=",".join(DEFAULT_LIBRARIES))
    parser.add_argument("--operations", default=",".join(ALL_OPERATIONS))
    parser.add_argument("--label", default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-markdown", type=Path, default=None)
    parser.add_argument("--output-svg", type=Path, default=None)
    # Internal worker flags.
    parser.add_argument("--worker-library", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--model-json", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--eval-file", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--ref-tokens-file", type=Path, default=None, help=argparse.SUPPRESS
    )
    parser.add_argument("--train-file", type=Path, default=None, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.worker_library is not None:
        if (
            args.model_json is None
            or args.eval_file is None
            or args.ref_tokens_file is None
        ):
            raise SystemExit("missing internal worker paths")
        ops = [x.strip() for x in args.operations.split(",") if x.strip()]
        payload = _run_worker(
            args.worker_library,
            args.model_json,
            args.eval_file,
            args.ref_tokens_file,
            args.train_file,
            args.vocab_size,
            args.threads,
            args.parity_docs,
            ops,
        )
        print(json.dumps(payload))
        return 0

    if args.prepare_only and args.save_model_dir is None:
        raise SystemExit("--prepare-only requires --save-model-dir")

    libraries = list(
        dict.fromkeys(x.strip() for x in args.libraries.split(",") if x.strip())
    )
    unknown_libs = [lib for lib in libraries if lib not in ALL_LIBRARIES]
    if unknown_libs:
        raise SystemExit(
            f"Unknown library names: {', '.join(unknown_libs)}. "
            f"Choose from: {', '.join(ALL_LIBRARIES)}."
        )
    operations = list(
        dict.fromkeys(x.strip() for x in args.operations.split(",") if x.strip())
    )
    unknown_ops = [op for op in operations if op not in ALL_OPERATIONS]
    if unknown_ops:
        raise SystemExit(
            f"Unknown operations: {', '.join(unknown_ops)}. "
            f"Choose from: {', '.join(ALL_OPERATIONS)}."
        )

    need_train_jsonl = "rustbpe" in libraries and not args.prepare_only
    with tempfile.TemporaryDirectory(prefix="fast_bpe_rs_encode_") as tmp_dir:
        tmp = Path(tmp_dir)
        (
            model_json,
            eval_jsonl,
            ref_tokens_path,
            train_jsonl,
            doc_count,
            total_bytes,
            vocab_actual,
        ) = _prepare_assets(args, tmp, need_train_jsonl=need_train_jsonl)

        if args.prepare_only:
            print(
                f"Prepared model (vocab={vocab_actual}) and {doc_count} eval docs "
                f"in {args.save_model_dir}"
            )
            return 0

        env = _common.worker_env(args.threads)
        active = list(libraries)
        failed: dict[str, dict[str, Any]] = {}
        op_durations: dict[str, dict[str, list[float]]] = {
            lib: {op: [] for op in operations} for lib in libraries
        }
        lib_rss: dict[str, list[float]] = {lib: [] for lib in libraries}
        lib_meta: dict[str, dict[str, Any]] = {lib: {} for lib in libraries}

        def _drop(lib: str, payload: dict[str, Any]) -> None:
            failed[lib] = payload
            active.remove(lib)

        for _ in range(args.warmup):
            for lib in list(active):
                payload = _invoke_worker(
                    lib,
                    model_json,
                    eval_jsonl,
                    ref_tokens_path,
                    train_jsonl,
                    vocab_actual,
                    args.threads,
                    args.parity_docs,
                    operations,
                    env,
                )
                if payload.get("status") != "ok":
                    _drop(lib, payload)

        for round_idx in range(args.runs):
            if not active:
                break
            shift = round_idx % len(active)
            order = active[shift:] + active[:shift]
            for lib in order:
                if lib not in active:
                    continue
                payload = _invoke_worker(
                    lib,
                    model_json,
                    eval_jsonl,
                    ref_tokens_path,
                    train_jsonl,
                    vocab_actual,
                    args.threads,
                    args.parity_docs,
                    operations,
                    env,
                )
                if payload.get("status") != "ok":
                    _drop(lib, payload)
                    continue
                for op in operations:
                    op_durations[lib][op].append(float(payload["timings_s"][op]))
                lib_rss[lib].append(float(payload["peak_rss_mb"]))
                lib_meta[lib] = {
                    "version": payload.get("version"),
                    "input_format": payload.get("input_format"),
                    "notes": payload.get("notes"),
                }

    long_bytes = total_bytes + max(doc_count - 1, 0)
    ops_report: dict[str, dict[str, Any]] = {}
    for op in operations:
        op_doc_count = 1 if op == "encode_long" else doc_count
        op_bytes = long_bytes if op == "encode_long" else total_bytes
        rows: list[dict[str, Any]] = []
        for lib in libraries:
            if lib in failed:
                info = failed[lib]
                rows.append(
                    asdict(
                        OperationRow(
                            library=lib,
                            status=str(info.get("status", "error")),
                            version=info.get("version"),
                            reason=str(info.get("reason") or "unavailable"),
                        )
                    )
                )
            else:
                summary = _common.summarize_runs(
                    op_durations[lib][op], lib_rss[lib], op_bytes
                )
                meta = lib_meta[lib]
                rows.append(
                    asdict(
                        OperationRow(
                            library=lib,
                            status="ok",
                            version=meta.get("version"),
                            input_format=meta.get("input_format"),
                            notes=meta.get("notes"),
                            **summary,
                        )
                    )
                )
        ops_report[op] = {
            "doc_count": op_doc_count,
            "total_bytes": op_bytes,
            "results": rows,
        }

    metadata = _common.collect_metadata(
        suite="encode-python",
        dataset=args.dataset,
        vocab_size=vocab_actual,
        runs=args.runs,
        warmup=args.warmup,
        max_docs=args.eval_max_docs,
        threads=args.threads,
        label=args.label,
        extra={
            "parity_docs": args.parity_docs,
            "eval_repeat": args.eval_repeat,
            "model_reused": args.model_dir is not None,
        },
    )
    report = {
        "metadata": metadata,
        "corpus": {"doc_count": doc_count, "total_bytes": total_bytes},
        "operations": ops_report,
        "not_applicable": list(NOT_APPLICABLE),
    }
    title = (
        f"BPE Inference Benchmark — Python (`{args.dataset}`, vocab `{vocab_actual}`)"
    )
    subtitle_lines = [
        f"- **Parity gate:** exact token-ID match (shared vocab) + UTF-8 decode "
        f"round-trip on first {min(args.parity_docs, doc_count)} docs before timing.",
        "- **Return types:** `encode`/`encode_long` return `list[int]`, `encode_batch` "
        "returns `list[list[int]]`, `decode` returns `str`.",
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

    fast_bpe_failed = "fast-bpe-rs" in failed and failed["fast-bpe-rs"].get(
        "status"
    ) in {"error", "parity_mismatch"}
    return 1 if fast_bpe_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
