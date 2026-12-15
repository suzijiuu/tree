"""Two-stage leaf_id3 screening with block-local HIP suffix compaction."""
from __future__ import annotations

import ctypes as C
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time
from typing import TYPE_CHECKING

import numpy as np

from encoding.hash_codes import pack_leaf_id3
from evaluation.deephashing_matching import NATIVE, _HipRtcKernel, _torch
from evaluation.matching_rules import histogram_metrics

if TYPE_CHECKING:
    from torch import Tensor

REJECTED = -1


@dataclass(frozen=True)
class PrefixGate:
    first_trees: tuple[int, ...]
    next_trees: tuple[int, ...]
    minimum_matches: tuple[int, int]

    def __post_init__(self):
        prefix = self.first_trees + self.next_trees
        if (len(self.first_trees) != 10 or len(self.next_trees) != 10 or len(set(prefix)) != 20
                or any(type(tree) is not int or tree < 0 for tree in prefix)):
            raise ValueError('Prefix gate requires two blocks of 10 distinct nonnegative tree indices')
        if (len(self.minimum_matches) != 2
                or any(type(k) is not int or not 0 <= k <= size
                       for k, size in zip(self.minimum_matches, (10, 20)))):
            raise ValueError('Prefix gate minimum matches must be integers in [0, 10] and [0, 20]')

    @classmethod
    def load(cls, path, checkpoint):
        data = json.loads(Path(path).read_text())
        digest = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
        if data.get('split') != 'val' or data.get('checkpoint_sha256') != digest:
            raise ValueError('Prefix gate must be calibrated on validation data for this checkpoint')
        stages = data.get('stages', [])
        if [stage.get('prefix_trees') for stage in stages] != [10, 20]:
            raise ValueError('Prefix gate stages must cover 10 and 20 trees')
        try:
            return cls(tuple(data['first_10']), tuple(data['next_10']),
                       tuple(stage['minimum_matches'] for stage in stages))
        except (KeyError, TypeError) as exc:
            raise ValueError('Invalid prefix gate calibration') from exc

    def validate_tree_count(self, count):
        if count <= 20 or max(self.first_trees + self.next_trees) >= count:
            raise ValueError('Prefix gate needs more than 20 trees and indices within the checkpoint')

    def encode(self, model, values, side):
        return self.pack(model.encode_leaf_ids(values, side), model.metadata['leaf_block_sizes'])

    def pack(self, leaves, widths):
        widths = np.asarray(widths)
        self.validate_tree_count(len(widths))
        first, second = (np.asarray(indices) for indices in (self.first_trees, self.next_trees))
        remaining = np.setdiff1d(np.arange(len(widths)), np.r_[first, second])
        words = [np.asarray(pack_leaf_id3(leaves[:, block], widths[block])) for block in (first, second)]
        # Each ten-tree block occupies the low 30 bits of its own uint32.
        prefix = words[0] | (words[1] << np.uint64(32))
        suffix = np.asarray(pack_leaf_id3(leaves[:, remaining], widths[remaining]))
        width = int(widths.sum())
        floor = width - 2 * int(np.count_nonzero(widths > 1))
        return PrefixCodes(prefix, suffix, len(widths), width, floor, self)


@dataclass(frozen=True)
class PrefixCodes:
    prefix: np.ndarray | Tensor
    suffix: np.ndarray | Tensor
    tree_count: int
    one_hot_bits: int
    minimum_similarity: int
    gate: PrefixGate

    @property
    def n_bits(self):
        return 3 * self.tree_count

    @property
    def code_bytes_per_flow(self):
        return 8 * (1 + self.suffix.shape[1])


def hip_device(device):
    torch = _torch()
    target = torch.device(device)
    if target.type != 'cuda' or not torch.version.hip or not torch.cuda.is_available():
        raise ValueError('Prefix gate requires a GPU with the ROCm/HIP backend')
    return torch.device('cuda', torch.cuda.current_device()) if target.index is None else target


@lru_cache(maxsize=None)
def _kernel(device, suffix_words, streaming=False):
    source = (NATIVE / 'leaf_id3_prefix_gate.hip').read_text()
    source = source.replace('PREFIX_GATE_SUFFIX_WORDS', str(suffix_words))
    source = source.replace('PREFIX_GATE_TOP2', str(int(streaming)))
    with _torch().cuda.device(device):
        return _HipRtcKernel(source, device, kernel_name='leaf_id3_prefix_gate')


def _matching_inputs(a, b, device, streaming=False):
    if ((a.gate, a.tree_count, a.one_hot_bits, a.minimum_similarity, a.suffix.shape[1])
            != (b.gate, b.tree_count, b.one_hot_bits, b.minimum_similarity, b.suffix.shape[1])):
        raise ValueError('Incompatible prefix-gate code layouts')
    torch = _torch()
    target = hip_device(device)
    kernel = _kernel(target, a.suffix.shape[1], streaming)
    start = time.perf_counter()
    buffers = [(x.contiguous() if torch.is_tensor(x) else torch.from_numpy(np.ascontiguousarray(x))).to(target)
               for x in (a.prefix, b.prefix, a.suffix, b.suffix)]
    torch.cuda.synchronize(target)
    return torch, target, kernel, buffers, time.perf_counter()-start


def _launch_gate(kernel, target, buffers, sim, shape, codes, top2=None):
    rows, cols = shape
    values = [C.c_void_p(x.data_ptr()) for x in buffers]
    values.append(C.c_void_p(sim.data_ptr() if sim is not None else None))
    values += [C.c_int64(v) for v in (rows, cols, codes.one_hot_bits, *codes.gate.minimum_matches)]
    if top2 is not None:
        row_top, col_top, row_offset, col_offset = top2
        values += [C.c_void_p(x.data_ptr()) for x in (row_top, col_top)]
        values += [C.c_int64(v) for v in (row_offset, col_offset)]
    kernel.launch(values, ((cols+255)//256, (rows+7)//8, 1), (256, 1, 1), target)


def gated_similarity(a, b, device='cuda'):
    """Return full similarities for survivors and the reject sentinel elsewhere."""
    torch, target, kernel, buffers, upload = _matching_inputs(a, b, device)
    rows, cols = len(a.prefix), len(b.prefix)
    transferred = time.perf_counter()
    sim = torch.empty((rows, cols), device=target, dtype=torch.float32)
    _launch_gate(kernel, target, buffers, sim, (rows, cols), a)
    torch.cuda.synchronize(target)
    return sim, dict(kernel_backend='leaf_id3_prefix_gate_hiprtc',
                     word_padding_transfer_seconds=upload,
                     similarity_seconds=time.perf_counter()-transferred)


def associate_prefix_codes(a, b, threshold, device='cuda', *, streaming=True, block_size=32768):
    """Return [matched pairs, 2] indices on the GPU for a positive margin threshold."""
    if threshold <= 0:
        raise ValueError('Sparse prefix association requires a positive top2margin threshold')
    rows, cols = len(a.prefix), len(b.prefix)
    if (min(rows, cols) < 2 or max(rows, cols) >= 2**32 or rows*cols >= 2**63
            or block_size < 1 or a.one_hot_bits >= 2**22):
        raise ValueError('Invalid flow counts, block size or leaf-code width for prefix association')
    torch = _torch()
    if streaming:
        torch, target, kernel, buffers, upload = _matching_inputs(a, b, device, streaming=True)
        started = time.perf_counter()
        row_keys = torch.zeros((rows, 2), dtype=torch.int64, device=target)
        col_keys = torch.zeros((cols, 2), dtype=torch.int64, device=target)
        for i in range(0, rows, block_size):
            for j in range(0, cols, block_size):
                shape = min(rows-i, block_size), min(cols-j, block_size)
                _launch_gate(kernel, target, buffers, None, shape, a, (row_keys, col_keys, i, j))
        torch.cuda.synchronize(target)
        timing = dict(kernel_backend='leaf_id3_prefix_top2_hiprtc',
                      word_padding_transfer_seconds=upload,
                      similarity_seconds=time.perf_counter()-started)
        start = time.perf_counter()
        row_v, row_i = (row_keys >> 32)-1, row_keys & 0xffffffff
        col_v, col_i = (col_keys >> 32)-1, col_keys & 0xffffffff
    else:
        sim, timing = gated_similarity(a, b, device)
        target = sim.device
        start = time.perf_counter()
        row_v, row_i = sim.topk(2, dim=1)
        col_v, col_i = sim.T.topk(2, dim=1)
    i = torch.arange(rows, device=target)
    j = torch.arange(cols, device=target)
    # A positive sum margin requires the best candidate from at least one side.
    edges = torch.unique(torch.cat(((i*cols+row_i[:, 0])[row_v[:, 0] != REJECTED],
                                   (col_i[:, 0]*cols+j)[col_v[:, 0] != REJECTED])))
    r, c = edges//cols, edges%cols
    row_best = row_i[r, 0] == c
    col_best = col_i[c, 0] == r
    u = torch.where(row_best, row_v[r, 1], row_v[r, 0]).clamp_min(a.minimum_similarity)
    v = torch.where(col_best, col_v[c, 1], col_v[c, 0]).clamp_min(a.minimum_similarity)
    score = torch.where(row_best, row_v[r, 0], col_v[c, 0])
    keep = 2*score-u-v >= threshold
    matched = edges[keep]
    pairs = torch.stack((matched//cols, matched%cols), dim=1)
    torch.cuda.synchronize(target)
    timing['association_seconds'] = time.perf_counter() - start
    return pairs, timing


def evaluate_prefix_codes(a, b, threshold=None, target_fpr=1e-5, block_rows=128, device='cuda'):
    """Evaluate eligible scores while counting rejected positives/negatives in the test population."""
    n = len(a.prefix)
    if n < 2 or len(b.prefix) != n or block_rows < 1:
        raise ValueError('Prefix evaluation requires aligned flows and positive block rows')
    torch = _torch()
    sim, timing = gated_similarity(a, b, device)
    start = time.perf_counter()
    ids = torch.arange(n, device=sim.device)
    row, col = sim.topk(2, dim=1), sim.topk(2, dim=0)
    offset = 4 * a.tree_count
    positive = np.zeros(2*offset+1, dtype=np.int64)
    negative = np.zeros_like(positive)
    correct, fractional = 0, 0.0
    for lo in range(0, n, block_rows):
        hi = min(lo + block_rows, n)
        block, own = sim[lo:hi], ids[lo:hi]
        row_other = torch.where(row.indices[lo:hi, :1] == ids[None, :],
                                row.values[lo:hi, 1:], row.values[lo:hi, :1]).clamp_min(a.minimum_similarity)
        col_other = torch.where(col.indices[:1] == own[:, None],
                                col.values[1:], col.values[:1]).clamp_min(a.minimum_similarity)
        score = (2*block-row_other-col_other).to(torch.int32)
        code = torch.where(block != REJECTED, score+offset+1, 0).cpu().numpy()
        all_counts = np.bincount(code.ravel(), minlength=len(positive)+1)[1:]
        true_counts = np.bincount(code[np.arange(hi-lo), np.arange(lo, hi)], minlength=len(positive)+1)[1:]
        positive += true_counts
        negative += all_counts-true_counts
        true_scores = block[ids[:hi-lo], own]
        valid = true_scores != REJECTED
        correct += int(((block.argmax(dim=1) == own) & valid).sum())
        best = row.values[lo:hi, :1]
        fractional += float((((true_scores == best[:, 0]) & valid).double()
                             / (block == best).sum(dim=1)).sum())
    timing['top2margin_and_histogram_seconds'] = time.perf_counter() - start
    result = histogram_metrics(positive, negative, 'top2margin', threshold, target_fpr, pairs=n)
    retained = int(positive.sum()+negative.sum())
    result.update(recall_at_1=correct/n, tie_adjusted_recall_at_1=fractional/n,
                  matching_backend='deephashing', matching_timing=timing,
                  prefix_gate=dict(prefix_trees=[10, 20], minimum_matches=list(a.gate.minimum_matches),
                                   candidates_retained=retained, candidates_rejected=n*n-retained,
                                   true_pairs_retained=int(positive.sum())))
    return result
