import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from setuptools import Distribution

from scripts.build_support import testing


def _load_python_test_runner():
    import sys

    runner_path = Path(__file__).resolve().parents[2] / "scripts" / "build_support" / "run_python_executor_tests.py"
    spec = importlib.util.spec_from_file_location("xllm_run_python_executor_tests", runner_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


py_runner = _load_python_test_runner()


class TestEnvironmentTest(unittest.TestCase):
    def test_runs_get_separate_caches_without_mutating_parent(self) -> None:
        parent = {"PATH": "/bin", "ASCEND_RT_VISIBLE_DEVICES": "0"}
        with tempfile.TemporaryDirectory() as build_dir:
            first = testing.prepare_test_environment(parent, build_dir)
            lock = Path(first["TORCH_EXTENSIONS_DIR"]) / "quant_flash_attn" / "lock"
            lock.parent.mkdir()
            lock.touch()
            second = testing.prepare_test_environment(parent, build_dir)
            self.assertNotEqual(first["TORCH_EXTENSIONS_DIR"], second["TORCH_EXTENSIONS_DIR"])
            self.assertTrue(Path(second["TORCH_EXTENSIONS_DIR"]).is_dir())
            self.assertTrue(lock.exists())
            self.assertEqual(second["ASCEND_RT_VISIBLE_DEVICES"], "0")
        self.assertNotIn("TORCH_EXTENSIONS_DIR", parent)

    def test_explicit_cache_is_preserved(self) -> None:
        parent = {"TORCH_EXTENSIONS_DIR": "/explicit/cache"}
        with tempfile.TemporaryDirectory() as build_dir:
            result = testing.prepare_test_environment(parent, build_dir)
            self.assertEqual(result, parent)
            self.assertEqual(list(Path(build_dir).iterdir()), [])

    def test_empty_cache_setting_gets_isolated_directory(self) -> None:
        with tempfile.TemporaryDirectory() as build_dir:
            result = testing.prepare_test_environment({"TORCH_EXTENSIONS_DIR": ""}, build_dir)
            self.assertTrue(Path(result["TORCH_EXTENSIONS_DIR"]).is_dir())


class TestRunnerIntegrationTest(unittest.TestCase):
    def setUp(self) -> None:
        setup_path = Path(__file__).resolve().parents[2] / "setup.py"
        spec = importlib.util.spec_from_file_location("xllm_setup_test_runtime", setup_path)
        self.setup_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.setup_module)

    def test_ctest_phases_share_one_isolated_cache(self) -> None:
        command = self.setup_module.TestUT(Distribution())
        process = mock.Mock()
        process.stdout.readline.return_value = ""
        process.wait.return_value = 0
        with (
            tempfile.TemporaryDirectory() as build_dir,
            mock.patch.dict(os.environ, {"CTEST_PARALLEL": "4"}, clear=True),
            mock.patch.object(self.setup_module.subprocess, "Popen", return_value=process) as popen,
        ):
            self.assertEqual(command.run_ctest(build_dir), 0)
            self.assertEqual(popen.call_count, 1 + len(command.SEQUENTIAL_TESTS))
            environments = [call.kwargs["env"] for call in popen.call_args_list]
            self.assertEqual(len({env["TORCH_EXTENSIONS_DIR"] for env in environments}), 1)
            self.assertTrue(Path(environments[0]["TORCH_EXTENSIONS_DIR"]).is_dir())
            self.assertIn("4", popen.call_args_list[0].args[0])
            self.assertIn("-V", popen.call_args_list[1].args[0])
            self.assertNotIn("-V", popen.call_args_list[2].args[0])

    def test_ctest_failure_preserves_failure_status_and_cache(self) -> None:
        command = self.setup_module.TestUT(Distribution())
        process = mock.Mock()
        process.stdout.readline.return_value = ""
        process.wait.return_value = 1
        with (
            tempfile.TemporaryDirectory() as build_dir,
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(self.setup_module.subprocess, "Popen", return_value=process) as popen,
        ):
            with self.assertRaises(SystemExit) as failure:
                command.run_ctest(build_dir)
            self.assertEqual(failure.exception.code, 1)
            self.assertEqual(popen.call_count, 1)
            self.assertTrue(Path(popen.call_args.kwargs["env"]["TORCH_EXTENSIONS_DIR"]).is_dir())

    def test_single_target_uses_isolated_cache(self) -> None:
        for has_executable in (False, True):
            command = self.setup_module.ExtBuildSingleTest(Distribution())
            command.test_name = "example_test"
            with (
                self.subTest(has_executable=has_executable),
                tempfile.TemporaryDirectory() as build_dir,
                mock.patch.object(self.setup_module, "get_cmake_dir", return_value=build_dir),
                mock.patch.object(self.setup_module.subprocess, "check_call") as check_call,
            ):
                if has_executable:
                    (Path(build_dir) / command.test_name).touch(mode=0o755)
                command.build_cmake_targets(None, [], [], {"PATH": "/bin"}, build_dir, "unused")
                invocation = check_call.call_args
                self.assertEqual(
                    invocation.args[0],
                    ["ctest", "-L", "^target:example_test$", "--no-tests=error", "--verbose"],
                )
                self.assertTrue(Path(invocation.kwargs["env"]["TORCH_EXTENSIONS_DIR"]).is_dir())

    def test_single_target_ctest_failure_is_propagated(self) -> None:
        command = self.setup_module.ExtBuildSingleTest(Distribution())
        command.test_name = "example_test"
        failure = self.setup_module.subprocess.CalledProcessError(8, "ctest")
        with (
            tempfile.TemporaryDirectory() as build_dir,
            mock.patch.object(self.setup_module, "get_cmake_dir", return_value=build_dir),
            mock.patch.object(self.setup_module.subprocess, "check_call", side_effect=[None, None, failure]),
        ):
            with self.assertRaises(self.setup_module.subprocess.CalledProcessError) as raised:
                command.build_cmake_targets(None, [], [], {"PATH": "/bin"}, build_dir, "unused")
            self.assertEqual(raised.exception.returncode, 8)

    def test_run_ctest_passes_resource_spec_file_when_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cmake_dir = Path(tmp)
            spec_path = cmake_dir / "ctest_resource_spec.json"

            def _capture_cmds() -> tuple[list[str], list[str], list[str]]:
                process = mock.Mock()
                process.stdout.readline.return_value = ""
                process.wait.return_value = 0
                cmd_obj = self.setup_module.TestUT(Distribution())
                with (
                    mock.patch.object(self.setup_module.TestUT, "SEQUENTIAL_TESTS", ["SeqSuite"]),
                    mock.patch.object(self.setup_module.subprocess, "Popen", return_value=process) as popen,
                ):
                    cmd_obj.run_ctest(str(cmake_dir))
                single = self.setup_module.ExtBuildSingleTest(Distribution())
                single.test_name = "example_test"
                with (
                    mock.patch.object(self.setup_module, "get_cmake_dir", return_value=str(cmake_dir)),
                    mock.patch.object(self.setup_module.subprocess, "check_call") as check_call,
                ):
                    single.build_cmake_targets(None, [], [], {"PATH": "/bin"}, str(cmake_dir), "unused")
                return (
                    list(popen.call_args_list[0].args[0]),
                    list(popen.call_args_list[1].args[0]),
                    list(check_call.call_args.args[0]),
                )

            for cmd in _capture_cmds():
                self.assertNotIn("--resource-spec-file", cmd)

            spec_path.write_text('{"version":{"major":1,"minor":0},"local":[]}\n', encoding="utf-8")
            for cmd in _capture_cmds():
                idx = cmd.index("--resource-spec-file")
                self.assertEqual(cmd[idx + 1], str(spec_path))


class RunPythonExecutorTestsTest(unittest.TestCase):
    def test_classification_sharding_and_die_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cpu_a, cpu_b = root / "test_cpu_a.py", root / "test_cpu_b.py"
            npu_a, npu_b, npu_multi = root / "test_foo_npu.py", root / "test_bar.py", root / "test_multi_npu.py"
            ignored = root / "__pycache__" / "test_ignored.py"
            ignored.parent.mkdir()
            cpu_a.write_text("def test_ok(): assert True\n", encoding="utf-8")
            cpu_b.write_text("def test_ok(): assert True\n" + "# pad\n" * 200, encoding="utf-8")
            npu_a.write_text("def test_npu(world_size=2): assert world_size == 2\n", encoding="utf-8")
            npu_b.write_text("import torch\nif torch.npu.is_available(): pass\n", encoding="utf-8")
            npu_multi.write_text("import torch.multiprocessing as mp\nmp.spawn\n", encoding="utf-8")
            ignored.write_text("def test_bad(): assert False\n", encoding="utf-8")

            discovered = py_runner.discover_python_test_files(root)
            self.assertNotIn(ignored, discovered)
            cpu, npu = py_runner.classify_python_test_files(discovered)
            self.assertEqual((cpu, npu), ([cpu_a, cpu_b], [npu_b, npu_a, npu_multi]))
            self.assertEqual(py_runner.split_multi_device_files(npu), ([npu_b, npu_a], [npu_multi]))
            shards = py_runner.partition_balanced_shards([cpu_a, cpu_b], 2)
            self.assertEqual({p for s in shards for p in s}, {cpu_a, cpu_b})

        # Idle-die parser filters out Alarm, busy-process (even blank name), high-HBM, and unmounted dies.
        smi_info = (
            "| 0     Ascend910 | OK    | 166.6 43 0 / 0 |\n"
            "| 0     0         | 00:00 | 0 0 / 0 3208 / 65536 |\n"
            "| 0     Ascend910 | Alarm | -     40 0 / 0 |\n"
            "| 1     1         | 00:01 | 0 0 / 0 2900 / 65536 |\n"
            "| 1     Ascend910 | OK    | 170.0 41 0 / 0 |\n"
            "| 0     2         | 00:02 | 0 0 / 0 3100 / 65536 |\n"
            "| 1     Ascend910 | OK    | -     41 0 / 0 |\n"
            "| 1     3         | 00:03 | 0 0 / 0 35000 / 65536 |\n"
            "| 2     Ascend910 | OK    | 165.0 40 0 / 0 |\n"
            "| 0     4         | 00:04 | 0 0 / 0 3100 / 65536 |\n"
            "| NPU Chip | Process id | Process name | Process memory(MB) |\n"
            "| 1   0    | 270180     |              | 91                 |\n"
        )
        smi_map = "0 0 0 0 Ascend910\n0 1 1 1 Ascend910\n1 0 2 2 Ascend910\n1 1 3 3 Ascend910\n2 0 4 4 Ascend910\n"
        self.assertEqual(py_runner._parse_npu_smi_idle_dies(smi_info, smi_map, [0, 1, 2, 3, 4]), ["0", "4"])
        self.assertEqual(py_runner._parse_npu_smi_idle_dies(smi_info, smi_map, [0, 1, 2, 3]), ["0"])

        with mock.patch.object(py_runner, "_discover_idle_npu_dies", return_value=["0", "4", "8"]):
            for env_case, expected in (
                ({"ASCEND_RT_VISIBLE_DEVICES": ""}, (True, [])),
                ({"ASCEND_RT_VISIBLE_DEVICES": "3"}, (False, [])),
                ({"ASCEND_RT_VISIBLE_DEVICES": "0, 1, 2"}, (False, ["0", "1", "2"])),
                ({"ASCEND_RT_VISIBLE_DEVICES": "0,1,2", "XLLM_PYTHON_TEST_NPU_WORKERS": "2"}, (False, ["0", "1"])),
                ({"ASCEND_RT_VISIBLE_DEVICES": "0,1,2", "XLLM_PYTHON_TEST_NPU_WORKERS": "1"}, (False, [])),
                ({}, (False, ["0", "4", "8"])),
                ({"XLLM_PYTHON_TEST_NPU_WORKERS": "2"}, (False, ["0", "4"])),
                ({"XLLM_PYTHON_TEST_NPU_WORKERS": "1"}, (False, [])),
            ):
                with self.subTest(env=env_case):
                    self.assertEqual(py_runner._resolve_npu_dies(env_case), expected)

    def test_parse_junit_xml_promotions_and_stem_collision(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clean_file, skip_file, missing_file = (
                root / "test_clean.py",
                root / "test_skip.py",
                root / "test_missing.py",
            )
            xml_path = root / "shard.xml"
            xml_path.write_text(
                '<?xml version="1.0" encoding="utf-8"?>'
                '<testsuites><testsuite name="pytest" tests="3" failures="0" errors="0" skipped="1">'
                '<testcase classname="tests.python.test_clean" name="test_one" />'
                '<testcase classname="tests.python.test_clean" name="test_two" />'
                '<testcase classname="tests.python.test_skip" name="test_gpu"><skipped message="no npu" /></testcase>'
                "</testsuite></testsuites>",
                encoding="utf-8",
            )
            total, clean, failures, errors, skipped, promoted = py_runner._parse_junit_xml(
                xml_path, [clean_file, skip_file, missing_file]
            )
            self.assertEqual((total, clean, failures, errors, skipped), (3, 2, 0, 0, 1))
            self.assertEqual(promoted, [missing_file, skip_file])

            # Duplicate stems across nested directories must fail-closed to promoting all files.
            sub_a, sub_b = root / "a" / "test_dup.py", root / "b" / "test_dup.py"
            total_dup, clean_dup, _, _, _, promoted_dup = py_runner._parse_junit_xml(xml_path, [sub_a, sub_b])
            self.assertEqual((total_dup, clean_dup), (3, 0))
            self.assertEqual(promoted_dup, [sub_a, sub_b])

    def test_parallel_run_promotion_failure_and_serial_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            marker_file = root / "promoted_ran.txt"
            (root / "test_pure_cpu.py").write_text(
                "import os\ndef test_cpu_env():\n    assert os.environ.get('TORCH_DEVICE_BACKEND_AUTOLOAD') == '0'\n",
                encoding="utf-8",
            )
            (root / "test_needs_promotion.py").write_text(
                "import os, pytest\nfrom pathlib import Path\n"
                "def test_promoted():\n"
                "    if os.environ.get('TORCH_DEVICE_BACKEND_AUTOLOAD') == '0':\n"
                "        pytest.skip('needs NPU lane')\n"
                f"    Path({str(marker_file)!r}).write_text('OK', encoding='utf-8')\n",
                encoding="utf-8",
            )
            (root / "test_mod_skip_npu.py").write_text(
                "import pytest\npytest.skip('simulated platform skip', allow_module_level=True)\n",
                encoding="utf-8",
            )
            env = dict(
                os.environ,
                TORCH_DEVICE_BACKEND_AUTOLOAD="1",
                XLLM_PYTHON_TEST_CPU_WORKERS="2",
                XLLM_PYTHON_TEST_NPU_WORKERS="1",
            )
            env.pop("ASCEND_RT_VISIBLE_DEVICES", None)

            with self.subTest("parallel_promote"):
                self.assertEqual(py_runner.run_python_executor_tests(root, env=env), 0)
                self.assertEqual(marker_file.read_text(encoding="utf-8"), "OK")

            with self.subTest("serial_escape_hatch"):
                serial_env = dict(env, XLLM_PYTHON_TEST_SERIAL="1")
                (root / "test_pure_cpu.py").write_text("def test_ok(): assert True\n", encoding="utf-8")
                self.assertEqual(py_runner.run_python_executor_tests(root, env=serial_env), 0)

            with self.subTest("real_failure_propagates"):
                (root / "test_real_failure.py").write_text("def test_broken():\n    assert 1 == 2\n", encoding="utf-8")
                self.assertNotEqual(py_runner.run_python_executor_tests(root, env=env), 0)

    def test_npu_worker_slots_hbm_budget_and_triton_cache_isolation(self) -> None:
        die_64g = {"0": py_runner._NpuDieInfo("0", True, 62_000)}
        die_32g = {"0": py_runner._NpuDieInfo("0", True, 30_000)}
        die_low = {"0": py_runner._NpuDieInfo("0", True, 18_000)}
        two_64g = {
            "0": py_runner._NpuDieInfo("0", True, 62_000),
            "1": py_runner._NpuDieInfo("1", True, 62_000),
        }
        with mock.patch.object(py_runner.os, "cpu_count", return_value=64):
            # Single 64 GB die shares up to 6 workers; 32 GB shares 3; low/unknown falls back to serial.
            self.assertEqual(
                py_runner._resolve_npu_worker_slots({}, ["0"], 10, probed_dies=die_64g),
                ["0"] * 6,
            )
            self.assertEqual(
                py_runner._resolve_npu_worker_slots({"ASCEND_RT_VISIBLE_DEVICES": "0"}, [], 10, probed_dies=die_64g),
                ["0"] * 6,
            )
            self.assertEqual(
                py_runner._resolve_npu_worker_slots({}, ["0"], 10, probed_dies=die_32g),
                ["0", "0", "0"],
            )
            self.assertEqual(py_runner._resolve_npu_worker_slots({}, ["0"], 10, probed_dies=die_low), [])
            self.assertEqual(py_runner._resolve_npu_worker_slots({}, ["0"], 10, probed_dies={}), [])
            self.assertEqual(py_runner._resolve_npu_worker_slots({}, [], 10, probed_dies=die_64g), [])
            self.assertEqual(
                py_runner._resolve_npu_worker_slots(
                    {"XLLM_PYTHON_TEST_NPU_WORKERS": "1"}, ["0"], 10, probed_dies=die_64g
                ),
                [],
            )
            self.assertEqual(
                py_runner._resolve_npu_worker_slots(
                    {"XLLM_PYTHON_TEST_NPU_WORKERS_PER_DIE": "1"}, ["0"], 10, probed_dies=die_64g
                ),
                [],
            )
            self.assertEqual(
                py_runner._resolve_npu_worker_slots(
                    {"ASCEND_RT_VISIBLE_DEVICES": "0", "XLLM_PYTHON_TEST_NPU_WORKERS_PER_DIE": "3"},
                    [],
                    10,
                    probed_dies={},
                ),
                ["0", "0", "0"],
            )
            # Two dies spread round-robin up to 6 total workers; 6+ dies keep 1 worker per die.
            self.assertEqual(
                py_runner._resolve_npu_worker_slots({}, ["0", "1"], 10, probed_dies=two_64g),
                ["0", "1", "0", "1", "0", "1"],
            )
            self.assertEqual(
                py_runner._resolve_npu_worker_slots({}, ["0", "1", "2", "3", "4", "5", "6"], 10, probed_dies={}),
                ["0", "1", "2", "3", "4", "5", "6"],
            )

        # Container-virtualized 1-chip npu-smi info (Phy-ID 0 while host mounted /dev/davinci4) still resolves die "0".
        virt_info = "| 0     Ascend910 | OK    | 165.0 40 0 / 0 |\n| 0     0         | 00:00 | 0 0 / 0 3200 / 65536 |\n"
        virt_dies = py_runner._parse_npu_smi_dies(virt_info, "", [4])
        self.assertEqual(list(virt_dies.keys()), ["0"])
        self.assertTrue(virt_dies["0"].is_idle)
        self.assertEqual(virt_dies["0"].free_hbm_mb, 62336)

        # Shared single-die workers receive isolated TRITON_CACHE_DIR paths.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for idx in range(2):
                (root / f"test_shared_{idx}_npu.py").write_text(
                    "import os\nfrom pathlib import Path\n"
                    f"def test_cache():\n    Path({str(root / f'cache_{idx}.txt')!r}).write_text(os.environ['TRITON_CACHE_DIR'])\n",
                    encoding="utf-8",
                )
            env = dict(
                os.environ,
                ASCEND_RT_VISIBLE_DEVICES="0",
                XLLM_PYTHON_TEST_NPU_WORKERS_PER_DIE="2",
            )
            env.pop("TRITON_CACHE_DIR", None)
            self.assertEqual(py_runner.run_python_executor_tests(root, env=env), 0)
            c0 = (root / "cache_0.txt").read_text(encoding="utf-8")
            c1 = (root / "cache_1.txt").read_text(encoding="utf-8")
            self.assertNotEqual(c0, c1)

    def test_persistent_triton_cache_per_slot_invalidation_and_lru(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ci_root = root / "ci_cache"
            explicit = root / "custom_triton"
            cann = root / "cann"
            (cann / "compiler").mkdir(parents=True)
            (cann / "compiler/version.info").write_text("Version=9.1.0\n", encoding="utf-8")

            # Resolution priority & disable flags.
            self.assertIsNone(py_runner._resolve_persistent_triton_cache_base({}))
            self.assertIsNone(
                py_runner._resolve_persistent_triton_cache_base(
                    {"XLLM_CACHE_ROOT": str(ci_root), "TRITON_CACHE_DIR": str(root / "user")}
                )
            )
            self.assertEqual(
                py_runner._resolve_persistent_triton_cache_base({"XLLM_CACHE_ROOT": str(ci_root)}),
                (ci_root / "python_test_triton").resolve(),
            )
            self.assertEqual(
                py_runner._resolve_persistent_triton_cache_base(
                    {"XLLM_CACHE_ROOT": str(ci_root), "XLLM_PYTHON_TEST_TRITON_CACHE_DIR": str(explicit)}
                ),
                explicit.resolve(),
            )
            for off in ("0", "off", "false", ""):
                self.assertIsNone(
                    py_runner._resolve_persistent_triton_cache_base(
                        {"XLLM_CACHE_ROOT": str(ci_root), "XLLM_PYTHON_TEST_TRITON_CACHE_DIR": off}
                    )
                )

            # Toolchain signature invalidates on CANN version change.
            sig1 = py_runner._python_triton_toolchain_sig({"ASCEND_HOME_PATH": str(cann)})
            (cann / "compiler/version.info").write_text("Version=9.2.0\n", encoding="utf-8")
            sig2 = py_runner._python_triton_toolchain_sig({"ASCEND_HOME_PATH": str(cann)})
            self.assertNotEqual(sig1, sig2)

            # LRU pruning removes oldest marked toolchain dirs while preserving unmarked dirs.
            cache_base = (ci_root / "python_test_triton").resolve()
            unmarked = cache_base / "unrelated_dir"
            unmarked.mkdir(parents=True)
            for idx, name in enumerate(("old_a", "old_b")):
                d = cache_base / name
                d.mkdir(parents=True)
                (d / py_runner._TRITON_CACHE_MARKER).write_text(name + "\n", encoding="utf-8")
                os.utime(d, (1000 + idx, 1000 + idx))
            active = py_runner._prepare_persistent_triton_cache_root(
                {
                    "XLLM_CACHE_ROOT": str(ci_root),
                    "ASCEND_HOME_PATH": str(cann),
                    "XLLM_PYTHON_TEST_TRITON_MAX_ENTRIES": "2",
                }
            )
            self.assertIsNotNone(active)
            assert active is not None
            self.assertTrue(unmarked.is_dir())
            self.assertFalse((cache_base / "old_a").exists())
            self.assertTrue((cache_base / "old_b").is_dir())
            self.assertTrue(active.is_dir())

            # Two consecutive runs reuse identical persistent per-slot dirs (slot_0 != slot_1).
            tests_dir = root / "tests"
            tests_dir.mkdir()
            for idx in range(2):
                (tests_dir / f"test_slot_{idx}_npu.py").write_text(
                    "import os\nfrom pathlib import Path\n"
                    f"def test_slot():\n    Path({str(root / f'slot_{idx}.txt')!r}).write_text(os.environ['TRITON_CACHE_DIR'])\n",
                    encoding="utf-8",
                )
            env = dict(
                os.environ,
                ASCEND_RT_VISIBLE_DEVICES="0",
                XLLM_PYTHON_TEST_NPU_WORKERS_PER_DIE="2",
                XLLM_CACHE_ROOT=str(ci_root),
                ASCEND_HOME_PATH=str(cann),
            )
            env.pop("TRITON_CACHE_DIR", None)
            env.pop("XLLM_PYTHON_TEST_TRITON_CACHE_DIR", None)
            self.assertEqual(py_runner.run_python_executor_tests(tests_dir, env=env), 0)
            run1 = (
                (root / "slot_0.txt").read_text(encoding="utf-8"),
                (root / "slot_1.txt").read_text(encoding="utf-8"),
            )
            self.assertNotEqual(run1[0], run1[1])
            self.assertTrue(Path(run1[0]).is_relative_to(active))
            self.assertTrue(Path(run1[1]).is_relative_to(active))

            self.assertEqual(py_runner.run_python_executor_tests(tests_dir, env=env), 0)
            run2 = (
                (root / "slot_0.txt").read_text(encoding="utf-8"),
                (root / "slot_1.txt").read_text(encoding="utf-8"),
            )
            self.assertEqual(run1, run2)

    def test_item_sharding_non_npu_skips_and_resilient_probe(self) -> None:
        # 1. Conservative non-NPU skip filter avoids promoting CUDA/env skips while keeping NPU/unknown skips promoted.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cuda_f, env_f, npu_f, unk_f = (
                root / "test_cuda.py",
                root / "test_env.py",
                root / "test_npu_reason.py",
                root / "test_unknown.py",
            )
            xml = root / "cpu.xml"
            xml.write_text(
                '<?xml version="1.0" encoding="utf-8"?>'
                '<testsuites><testsuite name="pytest" tests="4" failures="0" errors="0" skipped="4">'
                '<testcase classname="" name="tests.python.test_cuda">'
                '<skipped message="collection skipped">CUDA Triton tests require CUDA</skipped></testcase>'
                '<testcase classname="tests.python.test_env" name="test_a">'
                '<skipped message="set XLLM_CP_TEST_OP_LIBRARY to run" /></testcase>'
                '<testcase classname="tests.python.test_npu_reason" name="test_b">'
                '<skipped message="CUDA or NPU required" /></testcase>'
                '<testcase classname="tests.python.test_unknown" name="test_c">'
                '<skipped message="generic skip" /></testcase>'
                "</testsuite></testsuites>",
                encoding="utf-8",
            )
            _, _, _, _, skipped, promoted = py_runner._parse_junit_xml(xml, [cuda_f, env_f, npu_f, unk_f])
            self.assertEqual(skipped, 4)
            self.assertEqual(promoted, [npu_f, unk_f])

        # 2. Retry probe recovers transiently busy die; single healthy busy die with ample HBM enables sharing;
        # multi-die all-busy host or unhealthy/low-HBM die stays conservative.
        busy_ok = {"0": py_runner._NpuDieInfo("0", False, 60_000, True)}
        idle_ok = {"0": py_runner._NpuDieInfo("0", True, 60_000, True)}
        busy_low = {"0": py_runner._NpuDieInfo("0", False, 15_000, True)}
        busy_alarm = {"0": py_runner._NpuDieInfo("0", False, 60_000, False)}
        multi_busy = {
            "0": py_runner._NpuDieInfo("0", False, 60_000, True),
            "1": py_runner._NpuDieInfo("1", False, 60_000, True),
        }
        attempts = iter([busy_ok, idle_ok])
        self.assertEqual(
            py_runner._probe_npu_dies_with_retry(lambda: next(attempts), retries=2, delay_sec=0.0),
            idle_ok,
        )
        self.assertEqual(py_runner._resolve_npu_dies({}, probed_dies=busy_ok), (False, ["0"]))
        self.assertEqual(py_runner._resolve_npu_dies({}, probed_dies=busy_low), (False, []))
        self.assertEqual(py_runner._resolve_npu_dies({}, probed_dies=busy_alarm), (False, []))
        self.assertEqual(py_runner._resolve_npu_dies({}, probed_dies=multi_busy), (False, []))

        # 3. End-to-end item-level snake sharding executes every parametrized item exactly once across workers.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "ran"
            out_dir.mkdir()
            heavy = root / "test_deepseek_v41_chunked_prefill.py"
            heavy.write_text(
                "# torch.npu.is_available\n"
                "import os, pytest\nfrom pathlib import Path\n"
                "@pytest.mark.parametrize('idx', list(range(10)))\n"
                "def test_case(idx):\n"
                f"    p = Path({str(out_dir)!r}) / f'item_{{idx}}.txt'\n"
                "    assert not p.exists(), f'duplicate {{idx}}'\n"
                "    p.write_text(os.environ['TRITON_CACHE_DIR'], encoding='utf-8')\n",
                encoding="utf-8",
            )
            for p_idx in range(2):
                (root / f"test_peer_{p_idx}_npu.py").write_text("def test_peer(): assert True\n", encoding="utf-8")
            env = dict(
                os.environ,
                ASCEND_RT_VISIBLE_DEVICES="0",
                XLLM_PYTHON_TEST_NPU_WORKERS_PER_DIE="3",
            )
            env.pop("TRITON_CACHE_DIR", None)
            self.assertEqual(py_runner.run_python_executor_tests(root, env=env), 0)
            ran = {p.name: p.read_text(encoding="utf-8") for p in out_dir.glob("item_*.txt")}
            self.assertEqual(len(ran), 10)
            self.assertEqual(len(set(ran.values())), 3)


if __name__ == "__main__":
    unittest.main()
