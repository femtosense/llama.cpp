"""PTQ1_0 (PrismML ternary, group 128): numpy pack/unpack helpers vs the C reference.

The C checks need libggml-base from a CPU build; set GGML_BASE_LIB to its path, or build
into build-cpu/ or build/ at the repo root. They are skipped when no library is found.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np
import pytest

from gguf import GGMLQuantizationType, GGUFReader, GGUFWriter
from gguf.constants import GGML_QUANT_SIZES
from gguf.quants import (
    dequantize,
    pack_ptq1_0,
    ptq1_0_pack_blocks,
    quantize,
    unpack_ptq1_0,
)

QT = GGMLQuantizationType.PTQ1_0
REPO = Path(__file__).resolve().parents[2]


def _random_inputs(rng: np.random.Generator, shape: tuple[int, ...], positive: bool = False):
    codes = rng.integers(-1, 2, size=shape, dtype=np.int8)
    nb = shape[-1] // 128
    # random finite fp16 bit patterns (all exponents, incl. subnormals), not just "nice" values
    bits = rng.integers(0, 0x7C00, size=(*shape[:-1], nb), dtype=np.uint16)
    if not positive:
        sign = rng.integers(0, 2, size=bits.shape, dtype=np.uint16) * np.uint16(0x8000)
        bits = bits | sign
    return codes, bits.view(np.float16)


class _GgufInitParams(ctypes.Structure):
    # struct gguf_init_params { bool no_alloc; struct ggml_context ** ctx; }, passed by value
    _fields_ = [("no_alloc", ctypes.c_bool), ("ctx", ctypes.c_void_p)]


def _find_lib() -> Path | None:
    env = os.environ.get("GGML_BASE_LIB")
    if env:
        return Path(env)
    for d in ("build-cpu", "build"):
        for name in ("libggml-base.so", "libggml-base.dylib", "ggml-base.dll"):
            p = REPO / d / "bin" / name
            if p.exists():
                return p
    return None


@pytest.fixture(scope="module")
def lib():
    path = _find_lib()
    if path is None or not path.exists():
        pytest.skip("libggml-base not built")  # ty: ignore[too-many-positional-arguments]
    lib = ctypes.CDLL(str(path))
    lib.dequantize_row_ptq1_0.restype = None
    lib.dequantize_row_ptq1_0.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)
    lib.quantize_row_ptq1_0_ref.restype = None
    lib.quantize_row_ptq1_0_ref.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)
    lib.ggml_type_size.restype = ctypes.c_size_t
    lib.ggml_type_size.argtypes = (ctypes.c_int,)
    lib.ggml_blck_size.restype = ctypes.c_int64
    lib.ggml_blck_size.argtypes = (ctypes.c_int,)
    lib.ggml_type_name.restype = ctypes.c_char_p
    lib.ggml_type_name.argtypes = (ctypes.c_int,)
    lib.gguf_init_from_file.restype = ctypes.c_void_p
    lib.gguf_init_from_file.argtypes = (ctypes.c_char_p, _GgufInitParams)
    lib.gguf_free.argtypes = (ctypes.c_void_p,)
    lib.gguf_find_tensor.restype = ctypes.c_int64
    lib.gguf_find_tensor.argtypes = (ctypes.c_void_p, ctypes.c_char_p)
    lib.gguf_get_tensor_type.restype = ctypes.c_int
    lib.gguf_get_tensor_type.argtypes = (ctypes.c_void_p, ctypes.c_int64)
    lib.gguf_get_tensor_offset.restype = ctypes.c_size_t
    lib.gguf_get_tensor_offset.argtypes = (ctypes.c_void_p, ctypes.c_int64)
    lib.gguf_get_tensor_size.restype = ctypes.c_size_t
    lib.gguf_get_tensor_size.argtypes = (ctypes.c_void_p, ctypes.c_int64)
    lib.gguf_get_data_offset.restype = ctypes.c_size_t
    lib.gguf_get_data_offset.argtypes = (ctypes.c_void_p,)
    lib.gguf_get_tensor_ne.restype = ctypes.POINTER(ctypes.c_int64)
    lib.gguf_get_tensor_ne.argtypes = (ctypes.c_void_p, ctypes.c_int64)
    return lib


def _c_dequant(lib, data: np.ndarray, n: int) -> np.ndarray:
    data = np.ascontiguousarray(data, dtype=np.uint8)
    out = np.empty(n, dtype=np.float32)
    lib.dequantize_row_ptq1_0(data.ctypes.data, out.ctypes.data, n)
    return out


# ---------------------------------------------------------------- pure numpy


def test_constants():
    assert int(QT) == 143
    assert GGML_QUANT_SIZES[QT] == (128, 28)


@pytest.mark.parametrize("shape", [(128,), (3, 256), (2, 5, 1024)])
def test_pack_unpack_roundtrip(shape):
    rng = np.random.default_rng(sum(shape))
    codes, scales = _random_inputs(rng, shape)
    blob = pack_ptq1_0(codes, scales)
    assert isinstance(blob, bytes)
    assert len(blob) == codes.size // 128 * 28
    c2, s2 = unpack_ptq1_0(blob, shape)
    assert c2.dtype == np.int8 and s2.dtype == np.float16
    np.testing.assert_array_equal(c2, codes)
    np.testing.assert_array_equal(s2.view(np.uint16), scales.view(np.uint16))
    # array form infers the shape
    arr = ptq1_0_pack_blocks(codes, scales)
    assert arr.dtype == np.uint8 and arr.shape == (*shape[:-1], shape[-1] // 128 * 28)
    assert arr.tobytes() == blob
    c3, s3 = unpack_ptq1_0(arr)
    np.testing.assert_array_equal(c3, codes)
    np.testing.assert_array_equal(s3.view(np.uint16), scales.view(np.uint16))


def test_numpy_dequant_is_codes_times_scales():
    rng = np.random.default_rng(1)
    shape = (7, 640)
    codes, scales = _random_inputs(rng, shape)
    arr = ptq1_0_pack_blocks(codes, scales)
    got = dequantize(arr, QT)
    want = codes.astype(np.float32) * np.repeat(scales.astype(np.float32), 128, axis=-1)
    assert got.shape == shape and got.dtype == np.float32
    np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))


def test_quantize_matches_pack_for_exact_inputs():
    # quantize(codes * s) recovers the packing when s > 0 and each block has a nonzero code
    rng = np.random.default_rng(2)
    codes, scales = _random_inputs(rng, (4, 512), positive=True)
    codes[..., ::128] = 1
    x = codes.astype(np.float32) * np.repeat(scales.astype(np.float32), 128, axis=-1)
    assert quantize(x, QT).tobytes() == pack_ptq1_0(codes, scales)


def test_float_scales_accepted_when_exact():
    codes = np.ones((1, 128), dtype=np.int64)
    blob = pack_ptq1_0(codes, np.array([[0.5]], dtype=np.float32))
    assert unpack_ptq1_0(blob, (1, 128))[1][0, 0] == np.float16(0.5)


@pytest.mark.parametrize("bad", ["codes_range", "codes_float", "k", "scale_shape", "scale_inexact"])
def test_pack_rejects_bad_input(bad):
    codes = np.zeros((2, 256), dtype=np.int8)
    scales = np.ones((2, 2), dtype=np.float16)
    if bad == "codes_range":
        codes[0, 0] = 2
    elif bad == "codes_float":
        codes = codes.astype(np.float32)
    elif bad == "k":
        codes = codes[:, :200]
    elif bad == "scale_shape":
        scales = scales[:, :1]
    elif bad == "scale_inexact":
        scales = np.full((2, 2), 0.1, dtype=np.float32)
    with pytest.raises((ValueError, TypeError)):
        pack_ptq1_0(codes, scales)


# ---------------------------------------------------------------- vs C (libggml-base)


def test_c_type_traits(lib):
    assert lib.ggml_type_name(143) == b"ptq1_0"
    assert lib.ggml_blck_size(143) == 128
    assert lib.ggml_type_size(143) == 28


def test_c_dequant_matches_pack(lib):
    rng = np.random.default_rng(3)
    codes, scales = _random_inputs(rng, (16 * 128,))
    arr = ptq1_0_pack_blocks(codes, scales)
    got = _c_dequant(lib, arr, codes.size)
    want = codes.astype(np.float32) * np.repeat(scales.astype(np.float32), 128)
    np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))
    np.testing.assert_array_equal(got.view(np.uint32), dequantize(arr, QT).view(np.uint32))


def test_c_quantize_matches_pack(lib):
    rng = np.random.default_rng(4)
    codes, scales = _random_inputs(rng, (16 * 128,), positive=True)
    codes[::128] = -1
    x = codes.astype(np.float32) * np.repeat(scales.astype(np.float32), 128)
    out = np.zeros(codes.size // 128 * 28, dtype=np.uint8)
    lib.quantize_row_ptq1_0_ref(x.ctypes.data, out.ctypes.data, x.size)
    assert out.tobytes() == pack_ptq1_0(codes, scales)


def test_c_reads_gguf_written_from_pack(lib, tmp_path):
    rng = np.random.default_rng(5)
    shape = (3, 384)  # (rows, K): ggml ne = [384, 3]
    codes, scales = _random_inputs(rng, shape)
    arr = ptq1_0_pack_blocks(codes, scales)

    path = tmp_path / "ptq1_0.gguf"
    w = GGUFWriter(path, "test")
    w.add_tensor("w", arr, raw_dtype=QT)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    # gguf-py reader
    t = GGUFReader(path).tensors[0]
    assert t.tensor_type == QT
    assert [int(x) for x in t.shape] == [384, 3]
    np.testing.assert_array_equal(np.asarray(t.data).reshape(-1), arr.reshape(-1))

    # C reader
    ctx = lib.gguf_init_from_file(str(path).encode(), _GgufInitParams(True, None))
    assert ctx, "gguf_init_from_file failed"
    try:
        tid = lib.gguf_find_tensor(ctx, b"w")
        assert tid >= 0
        assert lib.gguf_get_tensor_type(ctx, tid) == 143
        ne = lib.gguf_get_tensor_ne(ctx, tid)
        assert (ne[0], ne[1]) == (384, 3)
        size = lib.gguf_get_tensor_size(ctx, tid)
        assert size == arr.size
        off = lib.gguf_get_data_offset(ctx) + lib.gguf_get_tensor_offset(ctx, tid)
    finally:
        lib.gguf_free(ctx)

    raw = np.fromfile(path, dtype=np.uint8, count=size, offset=off)
    got = _c_dequant(lib, raw, codes.size).reshape(shape)
    want = codes.astype(np.float32) * np.repeat(scales.astype(np.float32), 128, axis=-1)
    np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))
