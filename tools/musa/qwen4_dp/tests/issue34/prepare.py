"""Re-use the exact service build graph with only two offline fixture suites."""
from pathlib import Path
import hashlib
import sys

script = Path(sys.argv[1]).resolve() / "build_service.py"
expected = "f7eb41519a03b7ac438ae05376266bea58c55c04bff0476837b902980f11685d"
source = script.read_bytes()
if hashlib.sha256(source).hexdigest() != expected:
    raise SystemExit("Unexpected service graph builder. Check the bundle version.")
source = source.decode()
start = source.index("test_inputs = [")
end = source.index("test_objs = []", start)
source = source[:start] + """test_inputs = [
    src / 'tests/xllm_service/http_service/heartbeat_ingress_test.cpp',
    src / 'tests/xllm_service/scheduler/scheduler_media_lifecycle_test.cpp',
    Path(__file__).resolve().parent / 'offline_main.cpp']
""" + source[end:]
exec(compile(source, str(script), "exec"), {"__file__": __file__})
