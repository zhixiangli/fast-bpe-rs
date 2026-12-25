from collections import Counter
from contextlib import redirect_stdout
from io import StringIO

import pytest
import regex
import tiktoken
from fast_bpe_rs import BPE, DEFAULT_SPLIT_PATTERN
from tiktoken._educational import SimpleBytePairEncoding


def _train_tiktoken_encoding(
    training_doc: str,
    split_pattern: str,
    vocab_size: int,
    special_tokens: dict[str, int] | None = None,
) -> tiktoken.Encoding:
    with redirect_stdout(StringIO()):
        educational_bpe = SimpleBytePairEncoding.train(
            training_doc,
            vocab_size=vocab_size,
            pat_str=split_pattern,
        )

    return tiktoken.Encoding(
        name="fast-bpe-rs-test",
        pat_str=split_pattern,
        mergeable_ranks=educational_bpe.mergeable_ranks,
        special_tokens=special_tokens or {},
    )


def _reference_bpe_merges(
    docs: list[str],
    split_pattern: str,
    vocab_size: int,
) -> list[tuple[tuple[int, int], int]]:
    """Naive deterministic BPE trainer matching fast-bpe-rs lexical tie-breaking."""
    compiled = regex.compile(split_pattern)
    words: Counter[bytes] = Counter()
    for doc in docs:
        for match in compiled.finditer(doc):
            words[match.group(0).encode("utf-8")] += 1

    seqs = [list(chunk) for chunk in words]
    freqs = list(words.values())
    merges: list[tuple[tuple[int, int], int]] = []

    for merged_id in range(256, vocab_size):
        stats: Counter[tuple[int, int]] = Counter()
        for seq, freq in zip(seqs, freqs, strict=True):
            for i in range(len(seq) - 1):
                stats[(seq[i], seq[i + 1])] += freq
        if not stats:
            break
        best_pair = min(stats, key=lambda pair: (-stats[pair], pair))
        merges.append((best_pair, merged_id))
        new_seqs: list[list[int]] = []
        for seq in seqs:
            out: list[int] = []
            i = 0
            n = len(seq)
            while i < n:
                if i + 1 < n and seq[i] == best_pair[0] and seq[i + 1] == best_pair[1]:
                    out.append(merged_id)
                    i += 2
                else:
                    out.append(seq[i])
                    i += 1
            new_seqs.append(out)
        seqs = new_seqs

    return merges


def _assert_fast_bpe_matches_tiktoken(
    training_doc: str,
    sample: str,
    split_pattern: str,
    vocab_size: int,
    special_tokens: dict[str, int] | None = None,
) -> None:
    fast_bpe = BPE(split_pattern, special_tokens)
    fast_bpe.train(vocab_size, [training_doc])

    tiktoken_bpe = _train_tiktoken_encoding(
        training_doc,
        split_pattern,
        vocab_size,
        special_tokens,
    )

    encode_kwargs = {"allowed_special": "all"} if special_tokens else {}
    fast_encoded = fast_bpe.encode(sample)
    tiktoken_encoded = tiktoken_bpe.encode(sample, **encode_kwargs)

    assert fast_encoded == tiktoken_encoded
    assert fast_bpe.decode(fast_encoded) == tiktoken_bpe.decode_bytes(tiktoken_encoded)
    assert fast_bpe.decode_to_string(fast_encoded) == tiktoken_bpe.decode(
        tiktoken_encoded
    )


@pytest.mark.parametrize(
    ("training_doc", "sample"),
    [
        ("abababa", "abababa"),
        ("abababa", "ababa"),
        ("banana banana", "banana banana"),
        ("banana banana", "banana"),
        ("go go stop", "go go stop"),
        ("go go stop", "go stop"),
        ("mississippi river", "mississippi river"),
        ("mississippi river", "river"),
        ("aaaaa", "aaa"),
        ("aaaaa", "aaaaa"),
        ("aaaaaaa", "aaaaaa"),
    ],
)
def test_fast_bpe_rs_matches_tiktoken_for_encoding_and_decoding(
    training_doc: str,
    sample: str,
) -> None:
    _assert_fast_bpe_matches_tiktoken(
        training_doc=training_doc,
        sample=sample,
        split_pattern=r"(?s).+",
        vocab_size=257,
    )


@pytest.mark.parametrize(
    ("training_doc", "sample", "special_tokens"),
    [
        (
            "banana banana",
            "banana<pad><eos> banana",
            {"<pad>": 900, "<eos>": 901},
        ),
        (
            "go go stop",
            "<pad>go<end?>stop<pad>",
            {"<pad>": 800, "<end?>": 801},
        ),
    ],
)
def test_fast_bpe_rs_matches_tiktoken_with_special_tokens(
    training_doc: str,
    sample: str,
    special_tokens: dict[str, int],
) -> None:
    _assert_fast_bpe_matches_tiktoken(
        training_doc=training_doc,
        sample=sample,
        split_pattern=r"(?s).+",
        vocab_size=257,
        special_tokens=special_tokens,
    )


MULTI_MERGE_CORPUS = [
    "The quick brown fox jumps over the lazy dog. Don't stop believing, it's 2026!",
    "We'll train a fast byte-level BPE tokenizer in Rust and export ranks to tiktoken.",
    "Overlapping runs: aaa aaaa aaaaa aaaaaa aaaaaaa bbb cccc aaab aaaaab.",
    "Numbers and whitespace:   123 4567 89012\t\n\n  indented   line\r\n",
    "Unicode text: café naïve résumé 東京 日本語 🚀✨ — symbols != >= <= :: ->",
    (
        "def encode_batch(docs: list[str]) -> list[list[int]]: "
        "return [encode(d) for d in docs]"
    ),
    "fn train(vocab_size: u32, docs: &[&str]) { /* fast incremental pair buckets */ }",
    (
        "The tokenizer's vocabulary merges frequent pairs deterministically "
        "from left to right."
    ),
    (
        "Zero-copy PyArrow arrays (Utf8, LargeUtf8, Utf8View) avoid duplicating "
        "UTF-8 buffers."
    ),
    "In computer science, byte-pair encoding compresses repeated adjacent byte pairs.",
] * 8 + [
    f"aaab{i:02d} aaaaab{i:02d} item_{i:03d} "
    f"alpha{chr(97 + (i % 26))}{chr(122 - (i % 26))} "
    f"beta_{i * 13:04d} gamma_{i:02x} delta_{i * 3 + 1}"
    for i in range(180)
]


MULTI_MERGE_SAMPLES = [
    "",
    "aaa",
    "aaaa",
    "aaaaa",
    "aaaaaa",
    "The quick brown fox jumps over the lazy dog.",
    "Don't stop, we'll be there at 12:34:56!\n\n  café 東京 🚀",
    "   \t\r\n   ",
    "aaab17 aaaaab42 unknown_token_xyz_987654",
    "def encode_batch(docs): return docs  # <>[]{}()",
]


@pytest.mark.parametrize("vocab_size", [300, 500, 1000])
def test_multi_merge_exported_ranks_match_tiktoken_encoding(vocab_size: int) -> None:
    specials = {"<|bos|>": 2000, "<|eos|>": 2001}
    bpe = BPE(DEFAULT_SPLIT_PATTERN, specials)
    bpe.train(vocab_size, MULTI_MERGE_CORPUS)
    assert len(bpe.merges()) == vocab_size - 256

    enc = tiktoken.Encoding(
        name=f"fast-bpe-rs-{vocab_size}",
        pat_str=bpe.pattern(),
        mergeable_ranks=bpe.get_mergeable_ranks(),
        special_tokens=bpe.special_tokens(),
    )

    for sample in MULTI_MERGE_SAMPLES:
        assert bpe.encode(sample) == enc.encode(sample)
        assert bpe.encode_ordinary(sample) == enc.encode_ordinary(sample)
        with_special = f"<|bos|>{sample}<|eos|>"
        assert bpe.encode(with_special) == enc.encode(
            with_special, allowed_special="all"
        )
        assert bpe.encode_ordinary(with_special) == enc.encode_ordinary(with_special)

    assert bpe.encode_batch(MULTI_MERGE_SAMPLES) == [
        enc.encode(s) for s in MULTI_MERGE_SAMPLES
    ]


def test_multi_merge_training_matches_deterministic_reference_and_repeats() -> None:
    vocab_size = 320
    docs = MULTI_MERGE_CORPUS[:10] + [f"aaab{i:02d}" for i in range(16)]
    expected_merges = _reference_bpe_merges(docs, DEFAULT_SPLIT_PATTERN, vocab_size)

    first = BPE(DEFAULT_SPLIT_PATTERN)
    first.train(vocab_size, docs)
    second = BPE(DEFAULT_SPLIT_PATTERN)
    second.train(vocab_size, list(reversed(docs)))

    assert first.merges() == expected_merges
    assert second.merges() == expected_merges
    assert first.get_mergeable_ranks() == second.get_mergeable_ranks()
