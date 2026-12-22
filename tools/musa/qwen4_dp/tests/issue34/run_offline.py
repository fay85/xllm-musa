"""Run only the issue 3/4 in-process tests. Disallow network I/O in the child."""
import ctypes as c
import errno
import os
import resource
import sys

lib = c.CDLL("libseccomp.so.2")
lib.seccomp_init.argtypes = [c.c_uint32]
lib.seccomp_init.restype = c.c_void_p
lib.seccomp_syscall_resolve_name.argtypes = [c.c_char_p]
lib.seccomp_rule_add.argtypes = [c.c_void_p, c.c_uint32, c.c_int, c.c_uint]
lib.seccomp_load.argtypes = [c.c_void_p]
lib.seccomp_release.argtypes = [c.c_void_p]
ctx = lib.seccomp_init(0x7fff0000)  # SCMP_ACT_ALLOW
if not ctx:
    sys.exit("seccomp_init failed")
for name in [b"connect", b"bind", b"listen", b"sendto", b"sendmsg", b"sendmmsg"]:
    nr = lib.seccomp_syscall_resolve_name(name)
    if nr < 0 or lib.seccomp_rule_add(ctx, 0x50000 | errno.EPERM, nr, 0) != 0:
        sys.exit("seccomp rule failed")
if lib.seccomp_load(ctx) != 0:
    sys.exit("Could not install offline filter")
lib.seccomp_release(ctx)
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
exe = "./out/tests/check_service"
tests = "Qwen4OfflineIngressTest.*:Qwen4OfflineNonStreamTest.*"
repeat = int(sys.argv[1]) if len(sys.argv) == 2 else 1
if not 1 <= repeat <= 1000:
    sys.exit("Choose 1 to 1000 repetitions.")
os.execv(exe, [exe, "--gtest_filter=" + tests, f"--gtest_repeat={repeat}"])
