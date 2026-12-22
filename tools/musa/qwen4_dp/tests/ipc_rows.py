"""Exercise the production MTLink row kernel via two one-GPU processes.
Set IPC_SRC_GPU, IPC_DST_GPU and IPC_TEST_LIB explicitly on an idle host.
Only the local child receives the IPC handle. No files store its value.
"""
import ctypes as c
import os
import random
import statistics
import subprocess as sp
import sys
import time

source = os.environ["IPC_SRC_GPU"]
dest = os.environ["IPC_DST_GPU"]
if not source.isdigit() or not dest.isdigit() or source == dest:
    raise ValueError("Use two distinct GPU indices")
gpu = source if len(sys.argv) == 1 else dest
os.environ["MUSA_VISIBLE_DEVICES"] = os.environ["MTHREADS_VISIBLE_DEVICES"] = gpu
r = c.CDLL("libmusart.so")


def ck(x):
    if x:
        raise RuntimeError(x)


N = 8192
stride = 81920
size = N * stride
p = c.c_void_p()
ck(r.musaSetDevice(0))
if len(sys.argv) == 1:
    ck(r.musaMalloc(c.byref(p), size))

    def data(i):
        return bytes([i % 251]) * stride

    for i in range(0, N, 256):
        h = b"".join(data(k) for k in range(i, i + 256))
        ck(r.musaMemcpy(c.c_void_p(p.value + i * stride), h, len(h), 1))
    handle = c.create_string_buffer(128)
    ck(r.musaIpcGetMemHandle(handle, p))
    sp.run([sys.executable, "-B", __file__, "child"], input=handle.raw, check=True)
    ck(r.musaFree(p))
else:

    class Handle(c.Structure):
        _fields_ = [("blob", c.c_byte * 64)]

    ck(
        r.musaIpcOpenMemHandle(
            c.byref(p), Handle.from_buffer_copy(sys.stdin.buffer.read()), 1
        )
    )
    q = c.c_void_p()
    ck(r.musaMalloc(c.byref(q), size))
    stream = c.c_void_p()
    ck(r.musaStreamCreateWithFlags(c.byref(stream), 1))
    ix = list(range(N))
    random.Random(5203).shuffle(ix)

    def align(i):
        return [0, 1, 8, 16][i % 4] if i < 128 else 0

    def end(i):
        return i % 17 if i < 128 else 0

    ck(r.musaMemset(q, 253, size))
    src = (c.c_void_p * N)(*[p.value + i * stride + align(i) for i in range(N)])
    dst = (c.c_void_p * N)(*[q.value + j * stride + align(i) for i, j in enumerate(ix)])
    sizes = (c.c_size_t * N)(*[stride - align(i) - end(i) for i in range(N)])
    lib = c.CDLL(os.environ["IPC_TEST_LIB"])
    times = []
    for i in range(11):
        t = time.perf_counter()
        ck(lib.xllm_musa_pull_rows(src, dst, sizes, c.c_size_t(N), stream))
        ck(r.musaStreamSynchronize(stream))
        times.append((time.perf_counter() - t) * 1e3)
    print(
        "ms",
        [round(x, 3) for x in times],
        "GB/s",
        round(sum(sizes) / 1e6 / statistics.median(times), 2),
        flush=True,
    )
    inv = [0] * N
    for i, j in enumerate(ix):
        inv[j] = i
    v = c.create_string_buffer(256 * stride)
    for i in range(0, N, 256):
        ck(r.musaMemcpy(v, c.c_void_p(q.value + i * stride), len(v), 2))
        if v.raw != b"".join(
            bytes([253]) * align(k)
            + bytes([k % 251]) * sizes[k]
            + bytes([253]) * end(k)
            for k in inv[i : i + 256]
        ):
            raise ValueError(f"Mismatch in 256-row group starting at {i}")
    print("verified bytes", size)
    ck(r.musaStreamDestroy(stream))
    ck(r.musaFree(q))
    ck(r.musaIpcCloseMemHandle(p))
