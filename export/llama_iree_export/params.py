"""safetensors <-> model.irpa (one IREE parameter archive).

Two hard rules (AGENTS.md 6):
  * IREE loads raw bytes, so the graph dtype must equal the file dtype. Never
    reinterpret (this is why FP8 FNUZ vs OCP has to be re-encoded, not cast).
  * Tied embeddings: `lm_head.weight` may be absent from the file; serve it
    from the embedding instead (rename_tied_lm_head).

The IRPA container is the real IREE Parameter Archive (v0), as defined by
third_party/iree/runtime/src/iree/schemas/parameter_archive.h and parsed by
iree_io_parse_irpa_index (runtime/src/params.cpp delegates to it). The dtype
is carried as opaque entry metadata (a "safetensors-style" string such as
"F32"); the runtime reads raw bytes, so only the byte layout matters there.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

# safetensors dtype string -> numpy dtype. Must match the graph dtype exactly.
ST_DTYPE_TO_NUMPY = {
    "F64": np.float64,
    "F32": np.float32,
    "F16": np.float16,
    "BF16": None,  # handled specially
    "I64": np.int64,
    "I32": np.int32,
    "I16": np.int16,
    "I8": np.int8,
    "U8": np.uint8,
    "BOOL": np.bool_,
}

# IREE Parameter Archive v0 constants
# (third_party/iree/runtime/src/iree/schemas/parameter_archive.h).
IRPA_MAGIC = 0x41505249            # "IRPA" little-endian
IRPA_VERSION_MAJOR = 0
IRPA_VERSION_MINOR = 0
IRPA_HEADER_PREFIX_SIZE = 32       # magic..flags (packed)
IRPA_HEADER_V0_SIZE = 88           # sizeof(header_v0_t), must match exactly
IRPA_ENTRY_HEADER_SIZE = 60        # sizeof(entry_header_t), packed
IRPA_DATA_ENTRY_SIZE = 76          # sizeof(data_entry_t), packed
IRPA_ENTRY_ALIGNMENT = 16
IRPA_DATA_ALIGNMENT = 64
IRPA_METADATA_SEGMENT_SIZE = 1 << 20  # generous; names + dtype strings


@dataclass(frozen=True)
class ParamSpec:
    name: str
    dtype: str            # safetensors-style: F32, BF16, U8, ...
    shape: list[int]


# Backwards-compatible alias.
TensorSpec = ParamSpec


def read_safetensors_dir(model_dir: Path) -> dict[str, np.ndarray]:
    """Loads every *.safetensors in |model_dir| into one dict."""
    from safetensors import safe_open

    tensors: dict[str, np.ndarray] = {}
    for path in sorted(Path(model_dir).glob("*.safetensors")):
        with safe_open(str(path), framework="np") as f:
            for name in f.keys():
                tensors[name] = np.asarray(f.get_tensor(name))
    if not tensors:
        raise FileNotFoundError(f"no safetensors tensors in {model_dir}")
    return tensors


def read_bf16(raw: np.ndarray) -> np.ndarray:
    """Widens a bf16 array (uint16-backed) to float32."""
    u16 = raw.view(np.uint16) if raw.dtype == np.uint16 else raw.astype(np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def specs_from(tensors: dict[str, np.ndarray]) -> list[ParamSpec]:
    out: list[ParamSpec] = []
    for name, arr in tensors.items():
        out.append(ParamSpec(name=name, dtype=np_dtype_to_st(arr.dtype),
                             shape=[int(d) for d in arr.shape]))
    return out


def np_dtype_to_st(dtype: np.dtype) -> str:
    for st_name, np_dtype in ST_DTYPE_TO_NUMPY.items():
        if np_dtype is not None and dtype == np_dtype:
            return st_name
    raise NotImplementedError(f"unsupported dtype {dtype}")


def st_to_np(name: str) -> np.dtype:
    dt = ST_DTYPE_TO_NUMPY.get(name)
    if dt is None:
        raise NotImplementedError(f"dtype {name!r} needs special handling")
    return dt


def _align(offset: int, alignment: int) -> int:
    return (offset + alignment - 1) // alignment * alignment


def write_irpa(path: Path,
               entries: Iterable[tuple[ParamSpec, np.ndarray]]) -> int:
    """Writes tensors to |path| as a real IREE Parameter Archive (v0).

    Layout follows third_party/iree/runtime/src/iree/schemas/parameter_archive.h:
    header prefix (32 B) + v0 header (88 B) | entry table (16-B-aligned
    data entries) | metadata segment (names, dtype strings) | storage segment
    (tensor bytes, 64-B aligned). The dtype rides along as the entry's opaque
    metadata so read_irpa can reconstruct arrays with the right dtype.
    """
    entries = list(entries)

    # --- metadata segment: names + "dtype:shape" blobs ----------------------
    # The archive format carries opaque metadata per entry; we pack the
    # safetensors-style dtype and the shape there (the C parser only needs
    # the bytes; read_irpa and the runtime's name check use them).
    meta = bytearray()
    name_refs: list[tuple[int, int]] = []    # (offset, length) per entry
    dtype_refs: list[tuple[int, int]] = []
    for spec, _ in entries:
        nb = spec.name.encode("utf-8")
        name_refs.append((len(meta), len(nb)))
        meta += nb
        db = f"{spec.dtype}:{','.join(str(d) for d in spec.shape)}".encode("utf-8")
        dtype_refs.append((len(meta), len(db)))
        meta += db

    # --- entry table --------------------------------------------------------
    table = bytearray()
    for i, (spec, arr) in enumerate(entries):
        noff, nlen = name_refs[i]
        doff, dlen = dtype_refs[i]
        # Packed layout (no alignment padding): Q I Q Q Q Q Q Q Q Q = 76 B.
        hdr = struct.pack(
            "<QIQQQQQQQQ",
            IRPA_DATA_ENTRY_SIZE,   # entry_size
            2,                      # type = DATA
            0,                      # flags
            noff, nlen,             # name -> metadata segment
            doff, dlen,             # metadata (dtype string)
            IRPA_DATA_ALIGNMENT,    # minimum_alignment
            0, 0,                   # storage ref: patched below
        )
        assert len(hdr) == IRPA_DATA_ENTRY_SIZE
        # IRPA_DATA_ENTRY_SIZE (76) is not a multiple of the 16-byte entry
        # alignment, but the C parser advances by align(entry_size) and the
        # table is walked with entry_size, so pad each entry up to the
        # alignment itself (zero-filled, as the format requires).
        table += hdr
        table += b"\x00" * (-len(table) % IRPA_ENTRY_ALIGNMENT)
        assert len(table) % IRPA_ENTRY_ALIGNMENT == 0

    header_size = IRPA_HEADER_V0_SIZE
    entry_segment = (header_size, len(table))
    metadata_segment = (_align(header_size + len(table), 16), len(meta))
    storage_start = _align(metadata_segment[0] + metadata_segment[1],
                           IRPA_DATA_ALIGNMENT)

    # Storage: each blob aligned to IRPA_DATA_ALIGNMENT; record refs.
    blobs = bytearray()
    storage_refs: list[tuple[int, int]] = []
    for spec, arr in entries:
        buf = np.ascontiguousarray(arr).tobytes()
        pad = _align(len(blobs), IRPA_DATA_ALIGNMENT) - len(blobs)
        blobs += b"\x00" * pad
        storage_refs.append((len(blobs), len(buf)))
        blobs += buf

    # Patch the storage refs into the entry table. Each packed entry is
    # IRPA_DATA_ENTRY_SIZE (76) bytes, padded up to the 16-byte entry
    # alignment (80), so entry i starts at i * 80; the storage ref is the
    # last 16 bytes of the packed entry. The C parser resolves a data
    # entry's storage ref relative to the storage segment start, so store
    # segment-relative offsets here.
    entry_stride = _align(IRPA_DATA_ENTRY_SIZE, IRPA_ENTRY_ALIGNMENT)
    for i, (soff, slen) in enumerate(storage_refs):
        pos = i * entry_stride + IRPA_DATA_ENTRY_SIZE - 16
        struct.pack_into("<QQ", table, pos, soff, slen)

    out = bytearray()
    out += struct.pack("<IHHQQQ", IRPA_MAGIC, IRPA_VERSION_MAJOR,
                       IRPA_VERSION_MINOR, header_size, 0, 0)
    assert len(out) == IRPA_HEADER_PREFIX_SIZE
    out += struct.pack("<QQQQQQQ", len(entries),
                       entry_segment[0], entry_segment[1],
                       metadata_segment[0], metadata_segment[1],
                       storage_start, len(blobs))
    assert len(out) == IRPA_HEADER_V0_SIZE
    out += table
    out += b"\x00" * (-len(out) % 16)
    out += meta
    out += b"\x00" * (_align(len(out), IRPA_DATA_ALIGNMENT) - len(out))
    out += blobs

    with Path(path).open("wb") as fh:
        fh.write(bytes(out))
    return len(out)


def read_irpa(path: Path) -> dict[str, np.ndarray]:
    """Inverse of write_irpa. Raises ValueError on a bad magic/version."""
    data = Path(path).read_bytes()
    if len(data) < IRPA_HEADER_V0_SIZE or struct.unpack_from("<I", data, 0)[0] != IRPA_MAGIC:
        raise ValueError(f"{path}: not an IRPA archive")
    (version_major, version_minor, header_size, _next, _flags) = \
        struct.unpack_from("<HHQQQ", data, 4)
    if version_major != IRPA_VERSION_MAJOR or version_minor != IRPA_VERSION_MINOR:
        raise ValueError(f"{path}: unsupported IRPA version "
                         f"{version_major}.{version_minor}")
    if header_size != IRPA_HEADER_V0_SIZE:
        raise ValueError(f"{path}: bad IRPA header size {header_size}")

    (entry_count, entry_off, entry_len,
     meta_off, meta_len, storage_off, storage_len) = \
        struct.unpack_from("<QQQQQQQ", data, IRPA_HEADER_PREFIX_SIZE)
    if entry_off + entry_len > len(data) or meta_off + meta_len > len(data):
        raise ValueError(f"{path}: truncated IRPA segments")

    out: dict[str, np.ndarray] = {}
    pos = entry_off
    for _ in range(entry_count):
        (entry_size, entry_type, _flags,
         name_off, name_len, meta_ref_off, meta_ref_len,
         _min_align, storage_ref_off, storage_ref_len) = \
            struct.unpack_from("<QIQQQQQQQQ", data, pos)
        pos += _align(entry_size, IRPA_ENTRY_ALIGNMENT)  # table is 16-aligned
        if entry_type != 2:  # DATA
            raise ValueError(f"{path}: unsupported entry type {entry_type}")
        name = data[meta_off + name_off: meta_off + name_off + name_len].decode()
        blob = data[meta_off + meta_ref_off:
                    meta_off + meta_ref_off + meta_ref_len].decode()
        dtype, _, shape_s = blob.partition(":")
        shape = tuple(int(d) for d in shape_s.split(",")) if shape_s else ()
        dt = st_to_np(dtype) if dtype != "BF16" else np.uint16
        arr = np.frombuffer(data, dtype=dt, count=storage_ref_len // dt().itemsize,
                            offset=storage_off + storage_ref_off)  # ref is segment-relative
        out[name] = arr.reshape(shape).copy() if shape else arr.copy()
    return out


def rename_tied_lm_head(
        entries: list[tuple[ParamSpec, np.ndarray]]) -> list[tuple[ParamSpec, np.ndarray]]:
    """Serves lm_head.weight from model.embed_tokens.weight when tied.

    The bytes are shared (a view of the same buffer), not copied. If
    lm_head.weight is already present this is a no-op.
    """
    names = {spec.name for spec, _ in entries}
    if "lm_head.weight" in names:
        return entries
    emb = next(((spec, arr) for spec, arr in entries
                if spec.name == "model.embed_tokens.weight"), None)
    if emb is None:
        return entries
    spec, arr = emb
    linked = ParamSpec("lm_head.weight", spec.dtype, list(spec.shape))
    return entries + [(linked, arr)]


def read_config(model_dir: Path) -> dict:
    path = Path(model_dir) / "config.json"
    if not path.is_file():
        raise FileNotFoundError(f"no config.json in {model_dir}")
    return json.loads(path.read_text())