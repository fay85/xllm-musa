import ctypes as c, subprocess as sp, os, sys

r = c.CDLL("libmusart.so")
d = c.CDLL("libmusa.so.1")


def ck(err):
    if err:
        raise RuntimeError(err)


if len(sys.argv) == 1:
    if not all(
        os.getenv(x) == "0"
        for x in ["MUSA_VISIBLE_DEVICES", "MTHREADS_VISIBLE_DEVICES"]
    ):
        raise SystemExit(
            "Run on idle cards 0 and 3 with both visibility masks set to 0."
        )
ck(r.musaSetDevice(0))
p = c.c_void_p()
delta = 2 * 1024 * 1024
if len(sys.argv) == 1:
    ck(r.musaMalloc(c.byref(p), 8 * 1024 * 1024))
    ck(r.musaMemset(p, 0x11, delta))
    q = c.c_void_p(p.value + delta)
    ck(r.musaMemset(q, 0x55, delta))
    ck(r.musaDeviceSynchronize())
    for addr in (p, q):
        base = c.c_void_p()
        size = c.c_size_t()
        ck(d.muMemGetAddressRange_v2(c.byref(base), c.byref(size), addr))
        h = c.create_string_buffer(128)
        ck(r.musaIpcGetMemHandle(h, addr))
        assert addr.value - base.value == (0 if addr == p else delta)
        print(
            "export offset",
            addr.value - base.value,
            "length",
            size.value,
            "expected",
            17 if addr == p else 85,
            flush=True,
        )
        sp.run(
            [sys.executable, "-B", __file__, h.raw.hex()],
            env={
                **os.environ,
                "MUSA_VISIBLE_DEVICES": "3",
                "MTHREADS_VISIBLE_DEVICES": "3",
            },
            check=True,
        )
    ck(r.musaFree(p))
else:

    class Handle(c.Structure):
        _fields_ = [("blob", c.c_byte * 64)]

    h = Handle.from_buffer_copy(bytes.fromhex(sys.argv[1]))
    ck(r.musaIpcOpenMemHandle(c.byref(p), h, 1))
    for addr, expect in [(p, 17), (c.c_void_p(p.value + delta), 85)]:
        v = c.create_string_buffer(delta)
        ck(r.musaMemcpy(v, addr, delta, 2))
        if v.raw != bytes([expect]) * delta:
            raise RuntimeError("IPC offset/data mismatch")
        print("verified", addr.value - p.value, delta, expect)
    ck(r.musaIpcCloseMemHandle(p))
