# Benchmarks

This directory holds the reproducible training benchmark harness for `fast-bpe-rs` (`train_arrow` and `train`) against peer BPE trainers (`rustbpe`, Hugging Face `tokenizers` `<1.0`, and `minbpe`).

## Published Results Policy

Official comparative benchmark numbers are generated **only** on public GitHub Actions runners via the manual [`Benchmark`](../.github/workflows/benchmark.yml) workflow (`workflow_dispatch`), reporting median, min, max wall-clock time, throughput (MB/s), peak RSS (MiB), installed library versions, runner hardware specs, and the workflow run URL. Developer workstation measurements are not committed as official results.

## Running in GitHub Actions

1. Open the repository's **Actions** tab and select **Benchmark**.
2. Click **Run workflow** and choose `dataset` (`wikitext-103-raw-v1`, `wikitext-2-raw-v1`, `tinystories`, or `synthetic`), `vocab_size` (default `32768`), `runs` (default `3`), and `libraries`.
3. Inspect the Markdown summary in the workflow run and download the `benchmark-results` artifact containing `results.json`, `results.md`, and `results.svg`.

## Running Locally

Build `fast-bpe-rs` in release mode and run the harness (each timed run executes in a fresh Python subprocess so peak RSS and allocator state stay isolated):

```bash
uv run maturin develop --release
uv run python benchmarks/bench_train.py \
  --dataset wikitext-103-raw-v1 \
  --vocab-size 32768 \
  --runs 3 \
  --output-json bench-results/results.json \
  --output-markdown bench-results/results.md \
  --output-svg bench-results/results.svg
```

For a fast offline smoke check:

```bash
uv run python benchmarks/bench_train.py \
  --dataset synthetic \
  --vocab-size 512 \
  --runs 2 \
  --libraries fast-bpe-rs-arrow,fast-bpe-rs
```

Any requested peer library that is not installed (or a `tokenizers` `v1.0+` install without Python BPE training) is cleanly listed as skipped in the output. `minbpe` is single-threaded pure Python and is omitted from the default `--libraries` list; pass `--libraries ...,minbpe` on small datasets when comparing against it.

## Rust Microbenchmarks (Criterion)

Run the pure-Rust Criterion suite in [`benches/bpe_bench.rs`](../benches/bpe_bench.rs):

```bash
cargo bench --no-default-features
```
