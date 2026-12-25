# Contributing to fast-bpe-rs

Contributions are welcome. This guide covers local setup, checks, and pull request conventions.

## Prerequisites

- Rust `>= 1.85`
- Python `>= 3.10`
- [`uv`](https://docs.astral.sh/uv/)

## Setup

Install Python development dependencies and build the local Rust extension:

```bash
uv sync --extra dev
uv run maturin develop --release
```

Re-run `uv run maturin develop --release` after editing Rust code before running Python tests.

## Running Checks

Run the Rust and Python checks before opening a pull request:

```bash
cargo fmt --all --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --all-features
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

## Pre-commit Hooks

Hooks are configured in [`.pre-commit-config.yaml`](.pre-commit-config.yaml):

- Fast formatting and lint hooks (`ruff`, `cargo fmt`) run on commit, and `conventional-pre-commit` validates `commit-msg`.
- Full checks (`cargo check`, `cargo build`, `cargo clippy`, `cargo test`, `pytest`) run on `pre-push`.
- `udeps` (`cargo +nightly udeps`) is on the `manual` stage (requires nightly Rust and `cargo-udeps`).

Install them with `uv run pre-commit install --hook-type pre-commit --hook-type commit-msg --hook-type pre-push`.

## Pull Requests

- Keep pull requests small and focused on a single change.
- Use a [Conventional Commits](https://www.conventionalcommits.org/) PR title (for example, `feat:`, `fix:`, `docs:`, `chore:`, or `ci:`).
