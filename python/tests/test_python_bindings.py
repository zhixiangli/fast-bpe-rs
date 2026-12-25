from collections.abc import Iterator
from collections.abc import Set as AbstractSet
from importlib import resources
from pathlib import Path

import pytest
import tiktoken
import tiktoken.load
from fast_bpe_rs import BPE, DEFAULT_SPLIT_PATTERN


class _CustomSet(AbstractSet[str]):
    def __init__(self, items: set[str]) -> None:
        self._items = items

    def __contains__(self, value: object) -> bool:
        return value in self._items

    def __iter__(self) -> Iterator[str]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)


def test_python_can_train_encode_and_decode_roundtrip() -> None:
    bpe = BPE(r"(?s).+")
    bpe.train(258, ["banana banana"])

    encoded = bpe.encode("banana banana")

    assert encoded
    assert any(token > 255 for token in encoded)
    assert bpe.decode(encoded) == b"banana banana"
    assert bpe.decode_to_string(encoded) == "banana banana"


def test_python_default_split_pattern_when_omitted_or_none() -> None:
    assert BPE.DEFAULT_SPLIT_PATTERN == DEFAULT_SPLIT_PATTERN
    bpe_default = BPE()
    bpe_none = BPE(None)
    assert bpe_default.pattern() == DEFAULT_SPLIT_PATTERN
    assert bpe_none.pattern() == DEFAULT_SPLIT_PATTERN

    bpe_default.train(260, ["hello   world\nhello world"])
    sample = "hello   world\n"
    assert bpe_default.decode_to_string(bpe_default.encode(sample)) == sample


def test_python_split_pattern_scopes_merges() -> None:
    bpe = BPE(r"\S+")
    bpe.train(257, ["go go", "go stop"])

    assert bpe.encode("go stop go") == [
        256,
        ord("s"),
        ord("t"),
        ord("o"),
        ord("p"),
        256,
    ]


def test_python_special_tokens_keep_custom_ids_without_merging() -> None:
    bpe = BPE(r"(?s).+", {"<pad>": 900, "<eos>": 901})
    bpe.train(905, ["a<pad>a", "<pad><eos><pad>"])

    assert bpe.encode("a<pad><eos>a") == [ord("a"), 900, 901, ord("a")]
    assert bpe.decode([900, 901]) == b"<pad><eos>"


def test_python_encode_ordinary_allowed_special_and_batch() -> None:
    bpe = BPE(r"(?s).+", {"<pad>": 900, "<eos>": 901})
    bpe.train(260, ["banana banana", "bandana"])
    text = "banana<pad><eos>bandana"

    assert bpe.encode(text) == bpe.encode(text, allowed_special="all")
    ordinary = bpe.encode_ordinary(text)
    assert 900 not in ordinary
    assert 901 not in ordinary
    assert bpe.decode_to_string(ordinary) == text
    assert bpe.encode(text, allowed_special="none") == ordinary

    only_pad = bpe.encode(text, allowed_special={"<pad>"})
    assert 900 in only_pad
    assert 901 not in only_pad
    assert bpe.encode(text, allowed_special=frozenset({"<pad>"})) == only_pad
    assert bpe.encode(text, allowed_special=_CustomSet({"<pad>"})) == only_pad
    assert bpe.encode(text, allowed_special=set()) == ordinary

    docs = ["banana", text, "", "<eos><pad>"]
    assert bpe.encode_batch(docs) == [bpe.encode(d) for d in docs]
    assert bpe.encode_batch(docs, allowed_special={"<eos>"}) == [
        bpe.encode(d, allowed_special={"<eos>"}) for d in docs
    ]
    assert bpe.encode_ordinary_batch(docs) == [bpe.encode_ordinary(d) for d in docs]

    with pytest.raises(ValueError, match="allowed_special"):
        bpe.encode(text, allowed_special="invalid")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="allowed_special"):
        bpe.encode(text, allowed_special=["<pad>"])  # type: ignore[arg-type]


def test_python_inspection_and_json_persistence(tmp_path: Path) -> None:
    specials = {"<pad>": 256, "<eos>": 900}
    bpe = BPE(r"(?s).+", specials)
    bpe.train(265, ["banana bandana banana", "aaa aaaaa"])

    assert bpe.pattern() == r"(?s).+"
    assert bpe.special_tokens() == specials
    merges = bpe.merges()
    assert len(merges) > 0
    assert [mid for _, mid in merges] == sorted(mid for _, mid in merges)

    ranks = bpe.get_mergeable_ranks()
    assert isinstance(ranks, dict)
    assert len(ranks) == 256 + len(merges)
    assert bpe.vocab_size() == len(ranks) + len(specials)
    assert 256 not in ranks.values()
    assert 900 not in ranks.values()
    assert list(ranks.values()) == sorted(ranks.values())

    json_path = tmp_path / "tokenizer.json"
    bpe.save(json_path)
    loaded = BPE.load(json_path)
    loaded_from_str = BPE.load(str(json_path))

    for candidate in (loaded, loaded_from_str):
        assert candidate.pattern() == bpe.pattern()
        assert candidate.special_tokens() == bpe.special_tokens()
        assert candidate.merges() == bpe.merges()
        assert candidate.get_mergeable_ranks() == ranks
        sample = "<pad>banana bandana aaaaa<eos>"
        assert candidate.encode(sample) == bpe.encode(sample)

    with pytest.raises(FileNotFoundError):
        BPE.load(tmp_path / "does_not_exist.json")

    bad_path = tmp_path / "bad.json"
    bad_path.write_text(
        '{"version": 42, "split_pattern": ".", "special_tokens": {}, "merges": []}'
    )
    with pytest.raises(ValueError, match="unsupported format version"):
        BPE.load(bad_path)


def test_python_tiktoken_save_load_and_export(tmp_path: Path) -> None:
    specials = {"<pad>": 256, "<eos>": 500}
    bpe = BPE(None, specials)
    bpe.train(280, ["the quick brown fox jumps over the lazy dog " * 4])

    tiktoken_path = tmp_path / "tokenizer.tiktoken"
    bpe.save_tiktoken(tiktoken_path)

    loaded_by_tiktoken = tiktoken.load.load_tiktoken_bpe(str(tiktoken_path))
    assert loaded_by_tiktoken == bpe.get_mergeable_ranks()

    enc = tiktoken.Encoding(
        name="exported",
        pat_str=bpe.pattern(),
        mergeable_ranks=loaded_by_tiktoken,
        special_tokens=bpe.special_tokens(),
    )
    reloaded = BPE.load_tiktoken(tiktoken_path, special_tokens=specials)
    sample = "<pad>the quick brown fox jumps<eos>"
    assert reloaded.encode(sample) == bpe.encode(sample)
    assert enc.encode(sample, allowed_special="all") == bpe.encode(sample)

    with pytest.raises(ValueError, match="collides"):
        BPE.load_tiktoken(tiktoken_path, special_tokens={"<clash>": 257})


def test_python_invalid_regex_raises_value_error() -> None:
    with pytest.raises(ValueError, match="invalid split regex"):
        BPE(r"(")


def test_python_decode_to_string_invalid_utf8_raises_unicode_decode_error() -> None:
    bpe = BPE(r"(?s).")

    with pytest.raises(UnicodeDecodeError) as exc_info:
        bpe.decode_to_string([0xFF])

    err = exc_info.value
    assert err.encoding == "utf-8"
    assert err.object == b"\xff"
    assert err.start == 0
    assert err.end == 1
    assert err.reason == "invalid utf-8"


def test_python_package_includes_typing_markers() -> None:
    pkg = resources.files("fast_bpe_rs")
    assert pkg.joinpath("py.typed").is_file()
    assert pkg.joinpath("fast_bpe_rs.pyi").is_file()
    assert pkg.joinpath("__init__.pyi").is_file()
