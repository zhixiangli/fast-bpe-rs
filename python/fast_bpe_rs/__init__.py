"""Fast byte-level BPE tokenizer trainer and encoder."""

from .fast_bpe_rs import BPE, DEFAULT_SPLIT_PATTERN

__all__ = ["BPE", "DEFAULT_SPLIT_PATTERN"]
