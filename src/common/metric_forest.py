"""Shared paths, categorical training distances and packed forest Hamming."""
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
WRITE_ROOT=ROOT.parent

def output_path(path):
    path = Path(path).resolve()
    if not path.is_relative_to(WRITE_ROOT):
        raise ValueError(f'Outputs must be inside {WRITE_ROOT}: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    return path

def hamming_matrix(in_words, out_words):
    from encoding.hash_codes import PackedForestCodes, packed_hamming_matrix
    if isinstance(in_words, PackedForestCodes) or isinstance(out_words, PackedForestCodes):
        return packed_hamming_matrix(in_words, out_words)
    in_words, out_words = (np.asarray(in_words), np.asarray(out_words))
    if in_words.ndim == 2 or out_words.ndim == 2:
        if in_words.ndim != 2 or out_words.ndim != 2 or in_words.shape[1] != out_words.shape[1]:
            raise ValueError('Leaf codes must have the same number of trees')
        distances = np.zeros((len(in_words), len(out_words)), dtype=np.int32)
        for tree in range(in_words.shape[1]):
            distances += in_words[:, tree, None] != out_words[None, :, tree]
        return distances
    raise ValueError('Expected packed forest codes or 2D leaf IDs')

def make_batches(count, batch_size, rng):
    if count < 2 or batch_size < 2:
        raise ValueError('At least two pairs and batch_size >= 2 are required')
    order = rng.permutation(count)
    batches = [order[i:i + batch_size] for i in range(0, count, batch_size)]
    if len(batches) > 1 and len(batches[-1]) == 1:
        tail = batches.pop()
        batches[-1] = np.concatenate((batches[-1], tail))
    return batches
