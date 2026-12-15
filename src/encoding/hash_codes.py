"""Packed forest codes with distances in one-hot Hamming units."""
from __future__ import annotations
import ctypes
from functools import lru_cache
from pathlib import Path
import numpy as np

HASH_ENCODINGS = ('leaf_one_hot', 'leaf_id3')
LEAF_IDS_PER_WORD = 21
LEAF_ID3_MASK = np.uint64(0x1249249249249249)
BYTE_POPCOUNT = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)

@lru_cache(maxsize=1)
def _native_hamming():
    """Optional locally compiled XOR/popcount; NumPy remains the fallback."""
    path = Path(__file__).resolve().parents[2] / 'build/libpacked_hamming.so'
    try:
        lib = ctypes.CDLL(str(path))
    except OSError:
        return None
    fn = lib.packed_hamming
    byte_array = np.ctypeslib.ndpointer(dtype=np.uint8, ndim=2, flags='C_CONTIGUOUS')
    result_array = np.ctypeslib.ndpointer(dtype=np.int32, ndim=2, flags='C_CONTIGUOUS')
    fn.argtypes = [byte_array, byte_array, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, result_array]
    fn.restype = None
    return fn

class PackedForestCodes(np.ndarray):
    """Preserve code widths across the row slices used in blocked matching."""

    def __new__(cls, data, n_bits, tree_count, *, one_hot_bits=None):
        obj = np.asarray(data, dtype=cls.storage_dtype).view(cls)
        obj.n_bits, obj.tree_count = int(n_bits), int(tree_count)
        obj.one_hot_bits = int(n_bits if one_hot_bits is None else one_hot_bits)
        return obj

    def __array_finalize__(self, source):
        if source is not None:
            self.n_bits = getattr(source, 'n_bits', None)
            self.tree_count = getattr(source, 'tree_count', None)
            self.one_hot_bits = getattr(source, 'one_hot_bits', None)


class PackedOneHotCodes(PackedForestCodes):
    """MSB-first packed bytes, with one set bit per tree's leaf block."""

    storage_dtype = np.uint8

    def to_bits(self):
        return np.unpackbits(np.asarray(self), axis=-1, count=self.n_bits, bitorder='big')


class PackedLeafID3Codes(PackedForestCodes):
    """Three-bit leaf IDs, packed low to high in groups of 21 per word."""

    storage_dtype = np.uint64


def pack_leaf_id3(leaf_positions, block_sizes):
    positions = np.asarray(leaf_positions)
    sizes = np.asarray(block_sizes)
    if (positions.ndim != 2 or sizes.shape != (positions.shape[1],)
            or not np.issubdtype(positions.dtype, np.integer)
            or not np.issubdtype(sizes.dtype, np.integer)):
        raise ValueError('Expected integer [flows, trees] leaf positions and one width per tree')
    trees = len(sizes)
    if not trees or np.any((sizes < 1) | (sizes > 8)):
        raise ValueError('leaf_id3 requires every tree to have at most 8 leaves')
    if np.any(positions < 0) or np.any(positions >= sizes):
        raise ValueError('Leaf position outside its tree block')
    words = (trees + LEAF_IDS_PER_WORD - 1) // LEAF_IDS_PER_WORD
    padded = np.zeros((len(positions), words * LEAF_IDS_PER_WORD), dtype=np.uint64)
    padded[:, :trees] = positions
    shifts = np.arange(LEAF_IDS_PER_WORD, dtype=np.uint64) * 3
    grouped = padded.reshape(len(positions), words, LEAF_IDS_PER_WORD)
    packed = np.bitwise_or.reduce(grouped << shifts, axis=-1)
    return PackedLeafID3Codes(packed, 3 * trees, trees, one_hot_bits=sizes.sum())


def validate_packed_pair(a, b):
    if not isinstance(a, PackedForestCodes) or type(a) is not type(b):
        raise ValueError('Both inputs must use the same packed forest encoding')
    if (a.ndim != 2 or b.ndim != 2 or a.n_bits != b.n_bits or a.tree_count != b.tree_count
            or a.one_hot_bits != b.one_hot_bits or a.shape[1] != b.shape[1]):
        raise ValueError('Incompatible binary hash layouts')


def pack_leaf_one_hot(leaf_positions, block_sizes):
    positions = np.asarray(leaf_positions, dtype=np.int64)
    sizes = np.asarray(block_sizes, dtype=np.int64)
    if positions.ndim != 2 or sizes.ndim != 1 or positions.shape[1] != len(sizes) or np.any(sizes < 1):
        raise ValueError('Expected [flows, trees] leaf positions and positive block widths')
    if np.any(positions < 0) or np.any(positions >= sizes):
        raise ValueError('Leaf position outside its tree block')
    offsets = np.r_[0, np.cumsum(sizes)]
    n_bits = int(offsets[-1])
    packed = np.zeros((len(positions), (n_bits + 7) // 8), dtype=np.uint8)
    absolute = positions + offsets[:-1]
    rows = np.broadcast_to(np.arange(len(positions))[:, None], positions.shape)
    masks = (128 >> absolute % 8).astype(np.uint8)
    np.bitwise_or.at(packed, (rows, absolute // 8), masks)
    return PackedOneHotCodes(packed, n_bits, len(sizes))

def packed_hamming_matrix(a, b):
    validate_packed_pair(a, b)
    raw_a, raw_b = (np.asarray(a), np.asarray(b))
    distance = np.zeros((len(a), len(b)), dtype=np.int32)
    if isinstance(a, PackedLeafID3Codes):
        for word in range(a.shape[1]):
            xor = raw_a[:, None, word] ^ raw_b[None, :, word]
            mismatches = (xor | (xor >> 1) | (xor >> 2)) & LEAF_ID3_MASK
            if hasattr(np, 'bitwise_count'):
                count = np.bitwise_count(mismatches)
            else:
                count = BYTE_POPCOUNT[mismatches.view(np.uint8)].reshape(*xor.shape, 8).sum(axis=-1, dtype=np.int32)
            distance += 2 * count
        return distance
    native = _native_hamming()
    if native is not None:
        native(np.ascontiguousarray(raw_a), np.ascontiguousarray(raw_b), len(a), len(b), a.shape[1], distance)
        return distance
    for start in range(0, a.shape[1], 32):
        xor = raw_a[:, None, start:start + 32] ^ raw_b[None, :, start:start + 32]
        counts = np.bitwise_count(xor) if hasattr(np, 'bitwise_count') else BYTE_POPCOUNT[xor]
        distance += counts.sum(axis=-1, dtype=np.int32)
    return distance
