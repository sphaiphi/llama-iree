"""vocab.gguf writer / reader round-trip and vocab padding."""

from __future__ import annotations

import numpy as np
import pytest

from llama_iree_export.vocab import (
    TokenizerData,
    read_vocab_gguf,
    tiny_tokenizer,
    write_vocab_gguf,
)


def test_round_trip(tmp_path) -> None:
    tokens = TokenizerData(tokens=["<unk>", "hello", " world", "!"])
    path = tmp_path / "vocab.gguf"
    n_vocab = write_vocab_gguf(path, tokens, n_vocab=10)

    assert n_vocab == 10
    back = read_vocab_gguf(path)
    assert back.tokens[:4] == tokens.tokens
    assert back.n_vocab == 10


def test_padding_uses_pad_tokens(tmp_path) -> None:
    """n_vocab may exceed the tokenizer size; pad as [PADn] (AGENTS.md 6)."""
    path = tmp_path / "vocab.gguf"
    n_vocab = write_vocab_gguf(path, tiny_tokenizer(3), n_vocab=8)
    back = read_vocab_gguf(path)
    tokens = back.tokens
    assert len(tokens) == 8
    assert tokens[3] == "[PAD0]"
    assert tokens[7] == "[PAD4]"


def test_missing_file(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        read_vocab_gguf(tmp_path / "nope.gguf")


def test_bad_magic(tmp_path) -> None:
    path = tmp_path / "bad.gguf"
    path.write_bytes(b"not a gguf file at all")
    with pytest.raises(ValueError):
        read_vocab_gguf(path)


def test_write_is_deterministic(tmp_path) -> None:
    tokens = tiny_tokenizer(6)
    a = write_vocab_gguf(path_a := tmp_path / "a.gguf", tokens, n_vocab=6)
    b = write_vocab_gguf(tmp_path / "b.gguf", tokens, n_vocab=6)
    assert a == b
    assert path_a.read_bytes() == (tmp_path / "b.gguf").read_bytes()