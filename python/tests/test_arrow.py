import pyarrow as pa
import pytest
from fast_bpe_rs import BPE

SAMPLE_DOCS: list[str | None] = [
    "the quick brown fox jumps over the lazy dog",
    None,
    "",
    "   \t\n  ",
    "the quick fox enjoys the sunny meadow",
    "aaa aaaaa banana bandana banana",
    None,
    "   ",
    "fox and dog run across the meadow",
]


@pytest.mark.parametrize(
    "arrow_type",
    [pa.string(), pa.large_string(), pa.string_view()],
    ids=["Utf8", "LargeUtf8", "Utf8View"],
)
def test_train_arrow_string_array_types_match_train(arrow_type: pa.DataType) -> None:
    filtered = [doc for doc in SAMPLE_DOCS if doc is not None and doc.strip()]
    expected = BPE()
    expected.train(300, filtered)

    actual = BPE()
    actual.train_arrow(300, pa.array(SAMPLE_DOCS, type=arrow_type))

    assert actual.get_mergeable_ranks() == expected.get_mergeable_ranks()
    assert actual.merges() == expected.merges()
    assert actual.encode("the quick fox aaaaa") == expected.encode(
        "the quick fox aaaaa"
    )


@pytest.mark.parametrize(
    "arrow_type",
    [pa.string(), pa.large_string(), pa.string_view()],
    ids=["ChunkedUtf8", "ChunkedLargeUtf8", "ChunkedUtf8View"],
)
def test_train_arrow_chunked_array_matches_train(arrow_type: pa.DataType) -> None:
    filtered = [doc for doc in SAMPLE_DOCS if doc is not None and doc.strip()]
    expected = BPE()
    expected.train(300, filtered)

    chunked = pa.chunked_array(
        [
            pa.array(SAMPLE_DOCS[:3], type=arrow_type),
            pa.array([], type=arrow_type),
            pa.array(SAMPLE_DOCS[3:7], type=arrow_type),
            pa.array(SAMPLE_DOCS[7:], type=arrow_type),
        ]
    )
    actual = BPE()
    actual.train_arrow(300, chunked)

    assert actual.get_mergeable_ranks() == expected.get_mergeable_ranks()
    assert actual.encode("the quick fox aaaaa") == expected.encode(
        "the quick fox aaaaa"
    )


@pytest.mark.parametrize(
    "data",
    [
        pa.array([], type=pa.string()),
        pa.array([None, None], type=pa.string()),
        pa.array(["", "   ", "\n\t\r"], type=pa.large_string()),
        pa.chunked_array([pa.array([None, "  "], type=pa.string_view())]),
    ],
)
def test_train_arrow_empty_null_and_whitespace_only_leaves_base_vocab(
    data: pa.Array | pa.ChunkedArray,
) -> None:
    bpe = BPE()
    bpe.train_arrow(300, data)

    assert bpe.vocab_size() == 256
    assert bpe.merges() == []


@pytest.mark.parametrize(
    "bad_data",
    [
        pa.array([1, 2, 3], type=pa.int64()),
        pa.array([b"abc", b"def"], type=pa.binary()),
        pa.chunked_array([pa.array([1, 2], type=pa.int32())]),
    ],
)
def test_train_arrow_rejects_non_string_arrays(
    bad_data: pa.Array | pa.ChunkedArray,
) -> None:
    bpe = BPE()
    with pytest.raises(ValueError, match="expected a string array"):
        bpe.train_arrow(300, bad_data)
