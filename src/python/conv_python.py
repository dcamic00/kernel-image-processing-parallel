import math
import multiprocessing as mp
import numpy as np
from PIL import Image
from joblib import Parallel, delayed
from numba import njit, prange, set_num_threads, config as numba_config
import atexit
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import shared_memory

def make_gaussian_1d(size: int, sigma: float) -> np.ndarray:
    w = np.empty(size, dtype=np.float32)
    r = size // 2
    inv_2s2 = 1.0 / (2.0 * float(sigma) * float(sigma))
    total = 0.0
    for i in range(-r, r + 1):
        val = math.exp(-float(i * i) * inv_2s2)
        w[i + r] = np.float32(val)
        total += val
    for i in range(size):
        w[i] = np.float32(float(w[i]) / total)
    return w


def get_kernel(name: str) -> dict:
    if name == "sharpen":
        w2d = np.array(
            [[0.0, -1.0, 0.0],
             [-1.0, 5.0, -1.0],
             [0.0, -1.0, 0.0]],
            dtype=np.float32,
        )
        return {"name": name, "size": 3, "radius": 1, "separable": False, "w2d": w2d, "w1d": None}
    if name == "box3":
        w1d = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float32)
        return {"name": name, "size": 3, "radius": 1, "separable": True,
                "w2d": np.outer(w1d, w1d).astype(np.float32), "w1d": w1d}
    if name == "gauss3":
        w1d = np.array([0.25, 0.50, 0.25], dtype=np.float32)
        return {"name": name, "size": 3, "radius": 1, "separable": True,
                "w2d": np.outer(w1d, w1d).astype(np.float32), "w1d": w1d}
    if name == "gauss9":
        w1d = make_gaussian_1d(9, 2.0)
        return {"name": name, "size": 9, "radius": 4, "separable": True,
                "w2d": np.outer(w1d, w1d).astype(np.float32), "w1d": w1d}
    if name == "gauss15":
        w1d = make_gaussian_1d(15, 3.0)
        return {"name": name, "size": 15, "radius": 7, "separable": True,
                "w2d": np.outer(w1d, w1d).astype(np.float32), "w1d": w1d}
    raise ValueError(f"Unsupported filter: {name} (use: sharpen, box3, gauss3, gauss9, gauss15)")


def load_image_soa(path: str) -> np.ndarray:
    """Load an RGB image as a contiguous planar (3, H, W) float32 array."""
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32)
    return np.ascontiguousarray(np.transpose(arr, (2, 0, 1)))


def soa_to_u8(soa: np.ndarray) -> np.ndarray:
    clamped = np.clip(soa, 0.0, 255.0)
    u8 = np.floor(clamped + 0.5).astype(np.uint8)
    return np.ascontiguousarray(np.transpose(u8, (1, 2, 0)))


def save_image_soa(path: str, soa: np.ndarray) -> None:
    Image.fromarray(soa_to_u8(soa)).save(path, format="PNG")


def compute_diff(a: np.ndarray, b: np.ndarray) -> tuple[float, float, int]:
    diff_f32 = np.abs(a - b)
    max_f32 = float(diff_f32.max())
    rmse_f32 = float(np.sqrt(np.mean(diff_f32.astype(np.float64) ** 2)))
    ua = np.floor(np.clip(a, 0.0, 255.0) + 0.5).astype(np.int32)
    ub = np.floor(np.clip(b, 0.0, 255.0) + 0.5).astype(np.int32)
    max_u8 = int(np.abs(ua - ub).max())
    return max_f32, rmse_f32, max_u8


# --- 1) Vectorized NumPy (sequential baseline) ---

def conv2d_numpy(src: np.ndarray, kernel: dict) -> np.ndarray:
    _, h, w = src.shape
    K = kernel["size"]
    r = kernel["radius"]
    kw = kernel["w2d"]
    padded = np.pad(src, ((0, 0), (r, r), (r, r)), mode="edge")
    out = np.zeros_like(src, dtype=np.float32)
    for ky in range(K):
        for kx in range(K):
            out += kw[ky, kx] * padded[:, ky:ky + h, kx:kx + w]
    return out


def conv2d_numpy_sep(src: np.ndarray, kernel: dict) -> np.ndarray:
    if not kernel["separable"]:
        raise ValueError(f"Filter '{kernel['name']}' is not separable.")
    _, h, w = src.shape
    K = kernel["size"]
    r = kernel["radius"]
    w1d = kernel["w1d"]

    pad_h = np.pad(src, ((0, 0), (0, 0), (r, r)), mode="edge")
    tmp = np.zeros_like(src, dtype=np.float32)
    for kx in range(K):
        tmp += w1d[kx] * pad_h[:, :, kx:kx + w]

    pad_v = np.pad(tmp, ((0, 0), (r, r), (0, 0)), mode="edge")
    out = np.zeros_like(src, dtype=np.float32)
    for ky in range(K):
        out += w1d[ky] * pad_v[:, ky:ky + h, :]
    return out


# --- 2) Multiprocessing / Joblib: horizontal strips plus a halo of r rows ---

def _make_strips(src: np.ndarray, n_chunks: int, r: int) -> list[tuple]:
    _, h, _ = src.shape
    chunks = max(1, min(n_chunks, h))
    edges = np.linspace(0, h, chunks + 1, dtype=int)
    tasks = []
    for i in range(chunks):
        y0 = int(edges[i])
        y1 = int(edges[i + 1])
        strip_h = y1 - y0
        y_start = max(0, y0 - r)
        y_end = min(h, y1 + r)
        pad_top = r - (y0 - y_start)
        pad_bot = r - (y_end - y1)
        strip = np.ascontiguousarray(src[:, y_start:y_end, :])
        tasks.append((strip, r, pad_top, pad_bot, strip_h))
    return tasks


def _worker_conv2d(strip: np.ndarray, r: int, pad_top: int, pad_bot: int,
                   strip_h: int, kw: np.ndarray) -> np.ndarray:
    K = kw.shape[0]
    w = strip.shape[2]
    padded = np.pad(strip, ((0, 0), (pad_top, pad_bot), (r, r)), mode="edge")
    out = np.zeros((3, strip_h, w), dtype=np.float32)
    for ky in range(K):
        for kx in range(K):
            out += kw[ky, kx] * padded[:, ky:ky + strip_h, kx:kx + w]
    return out


def _worker_conv2d_packed(args: tuple) -> np.ndarray:
    strip, r, pad_top, pad_bot, strip_h, kw = args
    return _worker_conv2d(strip, r, pad_top, pad_bot, strip_h, kw)


def _worker_conv_sep(strip: np.ndarray, r: int, pad_top: int, pad_bot: int,
                     strip_h: int, w1d: np.ndarray) -> np.ndarray:
    K = w1d.shape[0]
    w = strip.shape[2]
    tmp_h = strip_h + 2 * r
    padded = np.pad(strip, ((0, 0), (pad_top, pad_bot), (r, r)), mode="edge")
    tmp = np.zeros((3, tmp_h, w), dtype=np.float32)
    for kx in range(K):
        tmp += w1d[kx] * padded[:, :, kx:kx + w]
    out = np.zeros((3, strip_h, w), dtype=np.float32)
    for ky in range(K):
        out += w1d[ky] * tmp[:, ky:ky + strip_h, :]
    return out


def _worker_conv_sep_packed(args: tuple) -> np.ndarray:
    strip, r, pad_top, pad_bot, strip_h, w1d = args
    return _worker_conv_sep(strip, r, pad_top, pad_bot, strip_h, w1d)


def conv2d_mp(src: np.ndarray, kernel: dict, threads: int, pool: mp.pool.Pool) -> np.ndarray:
    r = kernel["radius"]
    kw = kernel["w2d"]
    tasks = [t + (kw,) for t in _make_strips(src, threads, r)]
    parts = pool.map(_worker_conv2d_packed, tasks)
    return np.concatenate(parts, axis=1)


def conv2d_mp_sep(src: np.ndarray, kernel: dict, threads: int, pool: mp.pool.Pool) -> np.ndarray:
    if not kernel["separable"]:
        raise ValueError(f"Filter '{kernel['name']}' is not separable.")
    r = kernel["radius"]
    w1d = kernel["w1d"]
    tasks = [t + (w1d,) for t in _make_strips(src, threads, r)]
    parts = pool.map(_worker_conv_sep_packed, tasks)
    return np.concatenate(parts, axis=1)


def conv2d_joblib(src: np.ndarray, kernel: dict, threads: int, parallel: Parallel) -> np.ndarray:
    r = kernel["radius"]
    kw = kernel["w2d"]
    tasks = _make_strips(src, threads, r)
    parts = parallel(delayed(_worker_conv2d)(s, r_, pt, pb, sh, kw) for (s, r_, pt, pb, sh) in tasks)
    return np.concatenate(parts, axis=1)


def conv2d_joblib_sep(src: np.ndarray, kernel: dict, threads: int, parallel: Parallel) -> np.ndarray:
    if not kernel["separable"]:
        raise ValueError(f"Filter '{kernel['name']}' is not separable.")
    r = kernel["radius"]
    w1d = kernel["w1d"]
    tasks = _make_strips(src, threads, r)
    parts = parallel(delayed(_worker_conv_sep)(s, r_, pt, pb, sh, w1d) for (s, r_, pt, pb, sh) in tasks)
    return np.concatenate(parts, axis=1)


# --- 2b) Shared memory multiprocessing and ThreadPoolExecutor (separable) ---

def _strip_ranges(h: int, n_chunks: int, r: int) -> list[tuple[int, int, int, int, int, int]]:
    chunks = max(1, min(n_chunks, h))
    edges = np.linspace(0, h, chunks + 1, dtype=int)
    ranges = []
    for i in range(chunks):
        y0 = int(edges[i])
        y1 = int(edges[i + 1])
        y_start = max(0, y0 - r)
        y_end = min(h, y1 + r)
        pad_top = r - (y0 - y_start)
        pad_bot = r - (y_end - y1)
        ranges.append((y0, y1, y_start, y_end, pad_top, pad_bot))
    return ranges


def _conv_sep_strip_into(src: np.ndarray, dst: np.ndarray,
                         y0: int, y1: int, y_start: int, y_end: int,
                         pad_top: int, pad_bot: int, r: int, w1d: np.ndarray) -> None:
    K = w1d.shape[0]
    w = src.shape[2]
    strip_h = y1 - y0
    tmp_h = strip_h + 2 * r
    padded = np.pad(src[:, y_start:y_end, :], ((0, 0), (pad_top, pad_bot), (r, r)), mode="edge")
    tmp = np.zeros((3, tmp_h, w), dtype=np.float32)
    for kx in range(K):
        tmp += w1d[kx] * padded[:, :, kx:kx + w]
    dst_strip = dst[:, y0:y1, :]
    dst_strip.fill(0.0)
    for ky in range(K):
        dst_strip += w1d[ky] * tmp[:, ky:ky + strip_h, :]


_SHM_STATE: dict = {}


def _cleanup_shm_worker() -> None:
    _SHM_STATE.pop("src", None)
    _SHM_STATE.pop("dst", None)
    for key in ("src_shm", "dst_shm"):
        shm = _SHM_STATE.pop(key, None)
        if shm is not None:
            shm.close()


def _init_shm_worker(src_name: str, dst_name: str, shape: tuple[int, int, int]) -> None:
    src_shm = shared_memory.SharedMemory(name=src_name)
    dst_shm = shared_memory.SharedMemory(name=dst_name)
    _SHM_STATE["src_shm"] = src_shm
    _SHM_STATE["dst_shm"] = dst_shm
    _SHM_STATE["src"] = np.ndarray(shape, dtype=np.float32, buffer=src_shm.buf)
    _SHM_STATE["dst"] = np.ndarray(shape, dtype=np.float32, buffer=dst_shm.buf)
    atexit.register(_cleanup_shm_worker)


def _worker_shm_sep(args: tuple) -> None:
    y0, y1, y_start, y_end, pad_top, pad_bot, r, w1d = args
    _conv_sep_strip_into(
        _SHM_STATE["src"], _SHM_STATE["dst"],
        y0, y1, y_start, y_end, pad_top, pad_bot, r, w1d,
    )


def conv2d_shm_sep(dst_view: np.ndarray, kernel: dict, threads: int,
                   pool: mp.pool.Pool) -> np.ndarray:
    if not kernel["separable"]:
        raise ValueError(f"Filter '{kernel['name']}' is not separable.")
    _, h, _ = dst_view.shape
    r = kernel["radius"]
    w1d = kernel["w1d"]
    tasks = [(*rng, r, w1d) for rng in _strip_ranges(h, threads, r)]
    pool.map(_worker_shm_sep, tasks)
    return dst_view


def conv2d_threads_sep(src: np.ndarray, dst: np.ndarray, kernel: dict,
                       threads: int, executor: ThreadPoolExecutor) -> np.ndarray:
    if not kernel["separable"]:
        raise ValueError(f"Filter '{kernel['name']}' is not separable.")
    _, h, _ = src.shape
    r = kernel["radius"]
    w1d = kernel["w1d"]
    futures = [
        executor.submit(_conv_sep_strip_into, src, dst, y0, y1, ys, ye, pt, pb, r, w1d)
        for (y0, y1, ys, ye, pt, pb) in _strip_ranges(h, threads, r)
    ]
    for fut in futures:
        fut.result()
    return dst


# --- 3) Parallel Numba JIT (shared memory, GIL released) ---

@njit(inline="always")
def _clamp_idx(idx: int, limit: int) -> int:
    if idx < 0:
        return 0
    if idx >= limit:
        return limit - 1
    return idx


@njit(parallel=True, fastmath=False, cache=True)
def _numba_conv2d_kernel(src: np.ndarray, dst: np.ndarray, kw: np.ndarray, K: int, r: int) -> None:
    h = src.shape[1]
    w = src.shape[2]
    zero = np.float32(0.0)
    n = w - 2 * r

    for y in prange(h):
        for c in range(3):
            dst_row = dst[c, y]
            if w <= 2 * r:
                for x in range(w):
                    acc = zero
                    for ky in range(K):
                        src_row = src[c, _clamp_idx(y + ky - r, h)]
                        for kx in range(K):
                            sx = _clamp_idx(x + kx - r, w)
                            acc += kw[ky, kx] * src_row[sx]
                    dst_row[x] = acc
            else:
                for x in range(r):
                    acc = zero
                    for ky in range(K):
                        src_row = src[c, _clamp_idx(y + ky - r, h)]
                        for kx in range(K):
                            sx = _clamp_idx(x + kx - r, w)
                            acc += kw[ky, kx] * src_row[sx]
                    dst_row[x] = acc

                dst_in = dst_row[r:w - r]
                for x in range(n):
                    dst_in[x] = zero
                for ky in range(K):
                    sy = _clamp_idx(y + ky - r, h)
                    src_row = src[c, sy]
                    for kx in range(K):
                        wval = kw[ky, kx]
                        src_in = src_row[kx:kx + n]
                        for x in range(n):
                            dst_in[x] += wval * src_in[x]

                for x in range(w - r, w):
                    acc = zero
                    for ky in range(K):
                        src_row = src[c, _clamp_idx(y + ky - r, h)]
                        for kx in range(K):
                            sx = _clamp_idx(x + kx - r, w)
                            acc += kw[ky, kx] * src_row[sx]
                    dst_row[x] = acc


@njit(parallel=True, fastmath=False, cache=True)
def _numba_conv_sep_kernel(src: np.ndarray, tmp: np.ndarray, dst: np.ndarray,
                           w1d: np.ndarray, K: int, r: int) -> None:
    h = src.shape[1]
    w = src.shape[2]
    zero = np.float32(0.0)
    n = w - 2 * r

    # Pass 1: horizontal 1D (src -> tmp)
    for y in prange(h):
        for c in range(3):
            src_row = src[c, y]
            tmp_row = tmp[c, y]
            if w <= 2 * r:
                for x in range(w):
                    acc = zero
                    for kx in range(K):
                        sx = _clamp_idx(x + kx - r, w)
                        acc += w1d[kx] * src_row[sx]
                    tmp_row[x] = acc
            else:
                for x in range(r):
                    acc = zero
                    for kx in range(K):
                        sx = _clamp_idx(x + kx - r, w)
                        acc += w1d[kx] * src_row[sx]
                    tmp_row[x] = acc

                tmp_in = tmp_row[r:w - r]
                for x in range(n):
                    tmp_in[x] = zero
                for kx in range(K):
                    wval = w1d[kx]
                    src_in = src_row[kx:kx + n]
                    for x in range(n):
                        tmp_in[x] += wval * src_in[x]

                for x in range(w - r, w):
                    acc = zero
                    for kx in range(K):
                        sx = _clamp_idx(x + kx - r, w)
                        acc += w1d[kx] * src_row[sx]
                    tmp_row[x] = acc

    # Pass 2: vertical 1D (tmp -> dst)
    for y in prange(h):
        for c in range(3):
            dst_row = dst[c, y]
            for x in range(w):
                dst_row[x] = zero
            for ky in range(K):
                sy = _clamp_idx(y + ky - r, h)
                tmp_row = tmp[c, sy]
                wval = w1d[ky]
                for x in range(w):
                    dst_row[x] += wval * tmp_row[x]


def set_numba_threads_safe(threads: int) -> int:
    max_t = int(numba_config.NUMBA_NUM_THREADS)
    eff = max(1, min(int(threads), max_t))
    set_num_threads(eff)
    return eff


def conv2d_numba(src: np.ndarray, dst: np.ndarray, kernel: dict) -> np.ndarray:
    _numba_conv2d_kernel(src, dst, kernel["w2d"], kernel["size"], kernel["radius"])
    return dst


def conv2d_numba_sep(src: np.ndarray, tmp: np.ndarray, dst: np.ndarray, kernel: dict) -> np.ndarray:
    if not kernel["separable"]:
        raise ValueError(f"Filter '{kernel['name']}' is not separable.")
    _numba_conv_sep_kernel(src, tmp, dst, kernel["w1d"], kernel["size"], kernel["radius"])
    return dst
