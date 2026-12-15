"""GPU distance kernels for packed forest codes with Deephashing top2margin.

Both encodings produce exact one-hot Hamming distances with window_count=1.
"""
from __future__ import annotations
import ctypes as C
from pathlib import Path
import time
import numpy as np
from encoding.hash_codes import PackedLeafID3Codes, PackedOneHotCodes, validate_packed_pair
NATIVE = Path(__file__).resolve().parents[1] / 'encoding/native'
ONE_HOT_KERNEL_PATH = NATIVE / 'hamming_ext_kernel.cu'
_KERNELS = {}

def _torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError('Deephashing matching requires PyTorch. Use the torch310 Python environment, or explicitly select matching_backend=cpu.') from exc
    return torch

def packed_uint64(codes):
    if isinstance(codes, PackedLeafID3Codes) and codes.ndim == 2:
        return np.ascontiguousarray(codes)
    if not isinstance(codes, PackedOneHotCodes) or codes.ndim != 2:
        raise ValueError('Expected packed forest bit codes')
    values = np.asarray(codes, dtype=np.uint8)
    byte_width = (values.shape[1] + 7) // 8 * 8
    padded = np.zeros((len(values), byte_width), dtype=np.uint8)
    padded[:, :values.shape[1]] = values
    return padded.view(np.uint64)

def _margin_functions():
    from evaluation.top2margin import _max_excluding_self, top2margin_association_from_avg_scores
    return {'_max_excluding_self': _max_excluding_self,
            'top2margin_association_from_avg_scores': top2margin_association_from_avg_scores}

class _HipRtcKernel:
    """Compile a packed similarity kernel using PyTorch's bundled HIPRTC."""

    def __init__(self, source, device, kernel_name='pairwise_hamming_similarity_kernel'):
        torch = _torch()
        libdir = Path(torch.__file__).parent / 'lib'
        self.rtc = C.CDLL(str(libdir / 'libhiprtc.so'))
        self.hip = C.CDLL(str(libdir / 'libamdhip64.so'))
        for name, args in {'hiprtcCreateProgram': [C.POINTER(C.c_void_p), C.c_char_p, C.c_char_p, C.c_int, C.c_void_p, C.c_void_p], 'hiprtcCompileProgram': [C.c_void_p, C.c_int, C.POINTER(C.c_char_p)], 'hiprtcGetProgramLogSize': [C.c_void_p, C.POINTER(C.c_size_t)], 'hiprtcGetProgramLog': [C.c_void_p, C.c_void_p], 'hiprtcGetCodeSize': [C.c_void_p, C.POINTER(C.c_size_t)], 'hiprtcGetCode': [C.c_void_p, C.c_void_p], 'hiprtcDestroyProgram': [C.POINTER(C.c_void_p)]}.items():
            fn = getattr(self.rtc, name)
            fn.argtypes = args
            fn.restype = C.c_int
        self.hip.hipModuleLoadData.argtypes = [C.POINTER(C.c_void_p), C.c_void_p]
        self.hip.hipModuleLoadData.restype = C.c_int
        self.hip.hipModuleGetFunction.argtypes = [C.POINTER(C.c_void_p), C.c_void_p, C.c_char_p]
        self.hip.hipModuleGetFunction.restype = C.c_int
        self.hip.hipModuleLaunchKernel.argtypes = [C.c_void_p] + [C.c_uint] * 7 + [C.c_void_p, C.POINTER(C.c_void_p), C.c_void_p]
        self.hip.hipModuleLaunchKernel.restype = C.c_int
        start = source.index(f'__global__ void {kernel_name}(')
        end = source.index('\n}', start) + 2
        kernel = source[start:end]
        code = 'typedef unsigned long long uint64_t;\ntypedef long long int64_t;\nextern "C" {\n' + kernel + '\n}\n'
        program = C.c_void_p()
        self._check(self.rtc.hiprtcCreateProgram(C.byref(program), code.encode(), b'original_deephashing_hamming.hip', 0, None, None), 'hiprtcCreateProgram')
        try:
            arch = torch.cuda.get_device_properties(device).gcnArchName.split(':')[0]
            options = (C.c_char_p * 2)(f'--gpu-architecture={arch}'.encode(), b'-std=c++17')
            result = self.rtc.hiprtcCompileProgram(program, len(options), options)
            if result:
                size = C.c_size_t()
                self.rtc.hiprtcGetProgramLogSize(program, C.byref(size))
                log = C.create_string_buffer(size.value)
                self.rtc.hiprtcGetProgramLog(program, log)
                raise RuntimeError('Original Deephashing GPU kernel compilation failed: ' + log.value.decode())
            size = C.c_size_t()
            self._check(self.rtc.hiprtcGetCodeSize(program, C.byref(size)), 'hiprtcGetCodeSize')
            self.code = C.create_string_buffer(size.value)
            self._check(self.rtc.hiprtcGetCode(program, self.code), 'hiprtcGetCode')
        finally:
            self.rtc.hiprtcDestroyProgram(C.byref(program))
        self.module = C.c_void_p()
        self.function = C.c_void_p()
        self._check(self.hip.hipModuleLoadData(C.byref(self.module), self.code), 'hipModuleLoadData')
        self._check(self.hip.hipModuleGetFunction(C.byref(self.function), self.module, kernel_name.encode()), 'hipModuleGetFunction')
        self.backend = 'deephashing_original_kernel_hiprtc'

    @staticmethod
    def _check(result, name):
        if result:
            raise RuntimeError(f'{name} failed with HIP status {result}')

    def launch(self, values, grid, block, device):
        torch = _torch()
        with torch.cuda.device(device):
            params = (C.c_void_p * len(values))(*[C.cast(C.byref(v), C.c_void_p) for v in values])
            stream = C.c_void_p(torch.cuda.current_stream(device).cuda_stream)
            self._check(self.hip.hipModuleLaunchKernel(self.function, *grid, *block, 0, stream, params, None), 'hipModuleLaunchKernel')

    def __call__(self, a, b, feature_dim, window_count):
        torch = _torch()
        out = torch.empty((len(a), len(b)), dtype=torch.float32, device=a.device)
        values = [C.c_void_p(t.data_ptr()) for t in (a, b, out)]
        values += [C.c_int64(v) for v in (len(a), len(b), a.shape[1], feature_dim, window_count)]
        self.launch(values, ((len(b)+15)//16, (len(a)+15)//16, 1), (16, 16, 1), a.device)
        return out

def _kernel(device, *, compact=False):
    torch = _torch()
    key = (str(device), torch.cuda.current_device(), compact)
    if key not in _KERNELS:
        if compact:
            path = NATIVE / 'packed_leaf_id3.cu'
            if torch.version.hip:
                with torch.cuda.device(device):
                    kernel = _HipRtcKernel(path.read_text(), device)
                kernel.backend = 'leaf_id3_hiprtc'
            else:
                from torch.utils.cpp_extension import load
                extension = load(name='metric_random_leaf_id3', sources=[str(path)],
                                 extra_cuda_cflags=['-O3'])

                def kernel(a, b, feature_dim, window_count):
                    return extension.similarity(a, b, feature_dim, window_count)
                kernel.backend = 'leaf_id3_cuda_extension'
            _KERNELS[key] = kernel
        elif torch.version.hip:
            with torch.cuda.device(device):
                _KERNELS[key] = _HipRtcKernel(ONE_HOT_KERNEL_PATH.read_text(), device)
        else:
            from torch.utils.cpp_extension import load
            extension = load(name='metric_random_hamming_ext',
                             sources=[str(NATIVE / 'hamming_ext.cpp'), str(ONE_HOT_KERNEL_PATH)],
                             extra_cflags=['-O3', '-std=c++17'],
                             extra_cuda_cflags=['-O3', '--use_fast_math'])

            def call(a, b, feature_dim, window_count):
                return extension.pairwise_hamming_similarity(a, b, feature_dim, window_count)
            call.backend = 'deephashing_cpp_cuda_extension'
            _KERNELS[key] = call
    return _KERNELS[key]

def similarity_matrix(a, b, device='cuda', row_block=4096, col_block=4096):
    """GPU similarity in Deephashing units, original one-hot width minus Hamming distance."""
    torch = _torch()
    if not torch.cuda.is_available():
        raise RuntimeError('Deephashing matching needs a usable CUDA/HIP GPU; select matching_backend=cpu explicitly for the old CPU path.')
    validate_packed_pair(a, b)
    feature_dim = a.one_hot_bits
    if min(row_block, col_block) < 1 or min(len(a), len(b)) < 1 or feature_dim >= 2 ** 22:
        raise ValueError('Invalid blocks, empty inputs or code too wide for exact float32 margin arithmetic')
    device = torch.device(device)
    if device.type != 'cuda':
        raise ValueError('Select a CUDA/HIP device for Deephashing matching')
    kernel = _kernel(device, compact=isinstance(a, PackedLeafID3Codes))
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    pa = torch.from_numpy(packed_uint64(a)).to(device)
    pb = torch.from_numpy(packed_uint64(b)).to(device)
    torch.cuda.synchronize(device)
    t1 = time.perf_counter()
    scores = torch.empty((len(a), len(b)), dtype=torch.float32, device=device)
    for s in range(0, len(a), row_block):
        for t in range(0, len(b), col_block):
            block = kernel(pa[s:s + row_block].contiguous(), pb[t:t + col_block].contiguous(), feature_dim, 1)
            scores[s:s + row_block, t:t + col_block].copy_(block)
    torch.cuda.synchronize(device)
    t2 = time.perf_counter()
    return (scores, dict(word_padding_transfer_seconds=t1 - t0, similarity_seconds=t2 - t1, kernel_backend=kernel.backend, device=str(device), window_count=1, feature_dim=feature_dim, padded_bytes_per_flow=int(pa.shape[1] * 8)))

def score_counts(a, b, rule='top2margin', block_rows=128, device='cuda', row_block=4096, col_block=4096):
    """One Hamming pass, original GPU top2margin, then exact evaluation histograms."""
    if rule not in ('distance', 'top2margin') or len(a) != len(b) or len(a) < 2 or (block_rows < 1):
        raise ValueError('Expected aligned pairs and a valid association rule')
    torch = _torch()
    sim, timing = similarity_matrix(a, b, device, row_block, col_block)
    dev = sim.device
    n = len(a)
    t0 = time.perf_counter()
    correct = 0
    fractional = 0.0
    for s in range(0, n, block_rows):
        e = min(s + block_rows, n)
        v = sim[s:e]
        best = v.argmax(dim=1)
        minimum = v.max(dim=1).values
        own = torch.arange(s, e, device=dev)
        positive = v[torch.arange(e - s, device=dev), own]
        correct += int((best == own).sum().item())
        fractional += float(((positive == minimum).to(torch.float64) / (v == minimum[:, None]).sum(dim=1)).sum().item())
    torch.cuda.synchronize(dev)
    t1 = time.perf_counter()
    if rule == 'top2margin':
        association, scores = _margin_functions()['top2margin_association_from_avg_scores'](sim, float(2 * a.one_hot_bits + 1))
        del association
    else:
        scores = float(a.one_hot_bits) - sim
    torch.cuda.synchronize(dev)
    t2 = time.perf_counter()
    width = int(2 * a.tree_count)
    offset = 2 * width
    positive_hist = np.zeros(width + 1 if rule == 'distance' else 4 * width + 1, np.int64)
    negative_hist = np.zeros_like(positive_hist)
    for s in range(0, n, block_rows):
        e = min(s + block_rows, n)
        raw = scores[s:e].detach().cpu().numpy()
        rounded = np.rint(raw)
        if not np.array_equal(raw, rounded):
            raise AssertionError('Unexpected non-integer GPU score')
        values = rounded.astype(np.int32)
        own = values[np.arange(e - s), np.arange(s, e)]
        if rule == 'top2margin':
            values = values + offset
            own = own + offset
        all_hist = np.bincount(values.ravel(), minlength=len(positive_hist))
        pos = np.bincount(own, minlength=len(positive_hist))
        positive_hist += pos
        negative_hist += all_hist - pos
    torch.cuda.synchronize(dev)
    t3 = time.perf_counter()
    timing.update(recall_at_1_seconds=t1-t0, top2margin_seconds=t2-t1 if rule=='top2margin' else 0.0,
                  distance_conversion_seconds=t2-t1 if rule=='distance' else 0.0,
                  histogram_seconds=t3-t2, association_rule=rule)
    assert int(positive_hist.sum()) == n and int(negative_hist.sum()) == n * (n - 1)
    result = dict(positive=positive_hist, negative=negative_hist, correct=correct, fractional=fractional, rankings=dict(recall_at_1=correct / n, tie_adjusted_recall_at_1=fractional / n), timing=timing)
    del sim, scores
    return result

def associate_codes(a, b, threshold, rule='top2margin', device='cuda', row_block=4096, col_block=4096):
    """Original Deephashing fixed-threshold matching, without evaluation metrics."""
    if rule not in ('distance', 'top2margin'):
        raise ValueError('Unknown association rule')
    torch = _torch()
    sim, timing = similarity_matrix(a, b, device, row_block, col_block)
    start = time.perf_counter()
    if rule == 'top2margin':
        association, margin = _margin_functions()['top2margin_association_from_avg_scores'](sim, float(threshold))
        del margin
    else:
        association = sim >= float(a.one_hot_bits) - float(threshold)
    torch.cuda.synchronize(sim.device)
    timing['association_seconds'] = time.perf_counter() - start
    del sim
    return (association, timing)
