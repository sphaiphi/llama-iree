"""vocab.gguf: tokenizer-only GGUF written by hand (no ggml C dependency).

Layout: magic, version, alignment, token_count, then a key-value block with
`tokenizer.gguf.tokens` (array of string) and `tokenizer.gguf.token_to_id`
(map<string, int>). read_vocab_gguf below parses the same layout back (tests
round-trip it); llama.cpp's own reader is the authority at runtime.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

GGUF_MAGIC = 0x46554747  # "GGUF" little-endian
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGN = 32

# GGUF type ids.
TYPE_UINT32 = 4
TYPE_ARRAY = 9
TYPE_STRING = 8


@dataclass
class TokenizerData:
    tokens: list[str]
    add_bos: bool = False
    add_eos: bool = False

    @property
    def n_vocab(self) -> int:
        return len(self.tokens)

    @classmethod
    def load(cls, hf_dir: Path) -> "TokenizerData":
        """Loads a HF tokenizer.json. Raises if it is missing."""
        path = Path(hf_dir) / "tokenizer.json"
        if not path.is_file():
            raise FileNotFoundError(f"no tokenizer.json in {hf_dir}")
        data = json.loads(path.read_text())
        model = data.get("model", {})
        vocab = model.get("vocab")
        if not isinstance(vocab, dict):
            raise ValueError("tokenizer.json has no model.vocab")
        # Sort by id so the token array index equals the id.
        ordered = [t for t, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
        return cls(tokens=ordered)


def tiny_tokenizer(n_vocab: int) -> "TokenizerData":
    """Deterministic filler for tests/fixtures (AGENTS.md 6).

    A short real-looking prefix, then [PADn] filler: n_vocab (logit width) can
    exceed the tokenizer size, and the padding style is what the tests check.
    """
    tokens = ["<unk>", "<s>", "</s>"]
    real = min(n_vocab, 3)
    tokens = tokens[:real]
    for i in range(n_vocab - len(tokens)):
        tokens.append(f"[PAD{i}]")
    return TokenizerData(tokens=tokens)


def _pad(aligned: int) -> bytes:
    return b"\x00" * ((GGUF_DEFAULT_ALIGN - aligned % GGUF_DEFAULT_ALIGN)
                      % GGUF_DEFAULT_ALIGN)


def _gguf_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _align(offset: int) -> int:
    return (offset + GGUF_DEFAULT_ALIGN - 1) // GGUF_DEFAULT_ALIGN * GGUF_DEFAULT_ALIGN


def write_vocab_gguf(path: Path, tokenizer: TokenizerData,
                     n_vocab: int | None = None) -> int:
    """Writes vocab.gguf. Returns the vocabulary size written."""
    tokens = tokenizer.tokens
    if n_vocab is None:
        n_vocab = len(tokens)
    if len(tokens) < n_vocab:
        # Pad as [PADn] (AGENTS.md 6): n_vocab may exceed the tokenizer.
        tokens = tokens + [f"[PAD{i}]" for i in range(n_vocab - len(tokens))]
    if len(tokens) > n_vocab:
        raise ValueError(
            f"tokenizer has {len(tokens)} tokens, expected {n_vocab}")

    kv = bytearray()
    # tokenizer.gguf.tokens : array<string>
    kv += _gguf_string("tokenizer.gguf.tokens")
    kv += struct.pack("<I", TYPE_ARRAY)
    kv += struct.pack("<I", TYPE_STRING)
    kv += struct.pack("<Q", n_vocab)
    for tok in tokens:
        kv += _gguf_string(tok)
    # tokenizer.gguf.token_to_id : map<string, uint32>
    kv += _gguf_string("tokenizer.gguf.token_to_id")
    kv += struct.pack("<I", TYPE_ARRAY)
    kv += struct.pack("<I", TYPE_STRING)
    kv += struct.pack("<I", TYPE_UINT32)
    kv += struct.pack("<Q", n_vocab)
    for i, tok in enumerate(tokens):
        kv += _gguf_string(tok)
        kv += struct.pack("<I", i)
    kv += _gguf_string("tokenizer.gguf.model")
    kv += struct.pack("<I", TYPE_STRING)
    kv += _gguf_string("llama-iree")

    out = bytearray()
    out += struct.pack("<I", GGUF_MAGIC)
    out += struct.pack("<I", GGUF_VERSION)
    out += struct.pack("<Q", GGUF_DEFAULT_ALIGN)
    out += struct.pack("<Q", n_vocab)
    out += _pad(len(out))
    out += kv
    out += struct.pack("<Q", 0)  # no tensor info

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(bytes(out))
    return n_vocab


def read_vocab_gguf(path: Path) -> TokenizerData:
    """Parses what write_vocab_gguf wrote.

    Raises ValueError on a bad file, FileNotFoundError when missing.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no such file: {path}")
    data = path.read_bytes()
    if len(data) < 24 or struct.unpack_from("<I", data, 0)[0] != GGUF_MAGIC:
        raise ValueError(f"{path}: not a GGUF file")
    version = struct.unpack_from("<I", data, 4)[0]
    if version != GGUF_VERSION:
        raise ValueError(f"{path}: unsupported GGUF version {version}")
    n_vocab = struct.unpack_from("<Q", data, 16)[0]

    off = _align(24)  # header is 4+4+8+8 = 24 bytes, then alignment padding
    tokens: list[str] = []
    # Walk the kv block far enough to find tokenizer.gguf.tokens.
    while off + 8 <= len(data):
        (name_len,) = struct.unpack_from("<Q", data, off)
        off += 8
        if off + name_len > len(data):
            break
        name = data[off:off + name_len].decode("utf-8")
        off += name_len
        (type_id,) = struct.unpack_from("<I", data, off)
        off += 4
        if name == "tokenizer.gguf.tokens" and type_id == TYPE_ARRAY:
            (elem_type,) = struct.unpack_from("<I", data, off)
            off += 4
            if elem_type != TYPE_STRING:
                raise ValueError(f"{path}: unexpected token array element type")
            (count,) = struct.unpack_from("<Q", data, off)
            off += 8
            for _ in range(count):
                (s_len,) = struct.unpack_from("<Q", data, off)
                off += 8
                tokens.append(data[off:off + s_len].decode("utf-8"))
                off += s_len
            break
        raise ValueError(f"{path}: unexpected kv layout at {name!r}")

    if len(tokens) != n_vocab:
        raise ValueError(f"{path}: {len(tokens)} tokens but header says {n_vocab}")
    return TokenizerData(tokens=tokens)