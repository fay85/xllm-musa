# Copyright 2026 The xLLM Authors.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Wheel distribution metadata tests."""

import importlib.util
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import ModuleType
from unittest import mock

from setuptools import Distribution

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _load_setup_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("xllm_setup", os.path.join(_REPO_ROOT, "setup.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class WheelMetadataTest(unittest.TestCase):
    def test_wheel_name_refreshes_cached_metadata(self) -> None:
        setup_module = _load_setup_module()
        with (
            tempfile.TemporaryDirectory() as temp_dir,
            mock.patch.object(setup_module, "get_torch_version", return_value="2.10.0"),
        ):
            distribution = Distribution(
                {
                    "name": "xllm",
                    "version": "0.11.0",
                    "packages": [],
                    "cmdclass": {"bdist_wheel": setup_module.BuildDistWheel},
                }
            )
            distribution.script_name = os.path.join(_REPO_ROOT, "setup.py")
            distribution.command_options = {
                "egg_info": {"egg_base": ("test", temp_dir)},
                "bdist_wheel": {"device": ("test", "mlu")},
            }

            distribution.get_command_obj("egg_info").ensure_finalized()
            distribution.run_command("egg_info")
            distribution.get_command_obj("bdist_wheel").ensure_finalized()
            distribution.run_command("egg_info")

            egg_info = distribution.get_command_obj("egg_info")
            with open(os.path.join(egg_info.egg_info, "PKG-INFO"), encoding="utf-8") as metadata:
                self.assertIn("Name: xllm_mlu_torch2.10.0\n", metadata.read())

    def test_python_v2_stages_only_selected_platform_and_cleans_stale_output(self) -> None:
        setup_module = _load_setup_module()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source" / "xllm" / "python_v2"
            platforms = source / "platforms"
            (platforms / "npu").mkdir(parents=True)
            (platforms / "musa").mkdir()
            (platforms / "__init__.py").write_text("")
            (platforms / "npu" / "runtime.py").write_text("# npu")
            (platforms / "musa" / "runtime.py").write_text("# musa")
            (source / "runtime.py").write_text("# shared contract")
            (source / "bridge.py").write_text("# cpp bridge")
            (source / "__pycache__").mkdir()
            (source / "__pycache__" / "stale.pyc").write_bytes(b"stale")
            destination = root / "wheel"
            setup_module._stage_python_v2_package(str(root / "source"), str(destination), "npu")
            package = destination / "python_v2"
            self.assertTrue((package / "runtime.py").is_file())
            self.assertTrue((package / "bridge.py").is_file())
            self.assertTrue((package / "platforms" / "npu" / "runtime.py").is_file())
            self.assertFalse((package / "platforms" / "musa").exists())
            self.assertFalse((package / "__pycache__").exists())
            setup_module._stage_python_v2_package(str(root / "source"), str(destination), "musa")
            self.assertFalse((package / "platforms" / "npu").exists())
            self.assertTrue((package / "platforms" / "musa" / "runtime.py").is_file())
            setup_module._stage_python_v2_package(str(root / "source"), str(destination), "cuda")
            self.assertFalse(package.exists())

    def test_install_does_not_request_the_release_pack(self) -> None:
        setup_module = _load_setup_module()
        distribution = Distribution({"name": "xllm", "version": "0.11.0"})

        distribution.commands = ["install"]
        self.assertFalse(setup_module._release_pack_requested(distribution))

        distribution.commands = ["bdist_wheel"]
        self.assertTrue(setup_module._release_pack_requested(distribution))

        distribution.commands = ["install", "bdist_wheel"]
        self.assertTrue(setup_module._release_pack_requested(distribution))

    def test_wheel_zip_compresslevel_and_unified_cmake_targets(self) -> None:
        setup_module = _load_setup_module()
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(setup_module._resolve_wheel_zip_compresslevel(), 3)
            self.assertEqual(setup_module._resolve_link_jobs(64), 8)
            self.assertEqual(setup_module._resolve_link_jobs(16), 4)
        with mock.patch.dict(os.environ, {"XLLM_WHEEL_ZIP_COMPRESSLEVEL": "4", "XLLM_LINK_JOBS": "12"}):
            self.assertEqual(setup_module._resolve_wheel_zip_compresslevel(), 4)
            self.assertEqual(setup_module._resolve_link_jobs(64), 12)
        with mock.patch.dict(os.environ, {"XLLM_WHEEL_ZIP_COMPRESSLEVEL": "nope", "XLLM_LINK_JOBS": "bad"}):
            self.assertEqual(setup_module._resolve_wheel_zip_compresslevel(), 3)
            self.assertEqual(setup_module._resolve_link_jobs(16), 4)

        import sys

        bdist_mod = sys.modules[setup_module.bdist_wheel.__module__]
        orig_wheel_file = bdist_mod.WheelFile
        orig_init = orig_wheel_file.__init__
        with tempfile.TemporaryDirectory() as td:
            payload = os.path.join(td, "payload.bin")
            Path(payload).write_bytes(b"ABCD1234" * 8192)
            sizes: dict[int, int] = {}
            for lvl in (0, 6):
                whl_path = os.path.join(td, f"demo_{lvl}-0.1-py3-none-any.whl")
                with (
                    setup_module._wheel_zip_compresslevel(lvl),
                    bdist_mod.WheelFile(whl_path, "w", zipfile.ZIP_DEFLATED) as wf,
                ):
                    self.assertEqual(wf.compresslevel, lvl)
                    wf.write(payload, "demo/payload.bin")
                with zipfile.ZipFile(whl_path, "r") as zf:
                    sizes[lvl] = zf.getinfo("demo/payload.bin").compress_size
            self.assertGreater(sizes[0], sizes[6] * 10)
            self.assertIs(bdist_mod.WheelFile, orig_wheel_file)
            self.assertIs(orig_wheel_file.__init__, orig_init)

        # Unified build_cmake_targets invokes cmake --build once and still saves Triton cache on failure.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cmake_dir = root / "build" / "cmake"
            extdir = root / "build" / "lib" / "xllm"
            cmake_dir.mkdir(parents=True)
            extdir.mkdir(parents=True)
            (extdir / "xllm").write_bytes(b"bin")
            (extdir / "libetcd_wrapper.so").write_bytes(b"so")
            cmd = setup_module.ExtBuild(Distribution())
            cmd.device = "npu"
            cmd.base_dir = str(root)
            ext = mock.Mock()
            ext.name = "xllm"
            calls: list[list[str]] = []

            def fake_check_call(argv, **kwargs):
                calls.append(list(argv))

            with (
                mock.patch.object(setup_module, "get_cmake_dir", return_value=str(cmake_dir)),
                mock.patch.object(setup_module, "try_restore_triton_npu_cache", return_value=(False, "k1")),
                mock.patch.object(setup_module, "save_triton_npu_cache") as save_cache,
                mock.patch.object(setup_module, "_stage_triton_npu_runtime_binaries"),
                mock.patch.object(setup_module, "_stage_mooncake_runtime_binaries"),
                mock.patch.object(setup_module, "_stage_triton_jit_scripts"),
                mock.patch.object(setup_module, "_stage_auto_tuning_config"),
                mock.patch.object(setup_module, "BUILD_EXPORT", True),
                mock.patch.object(setup_module, "BUILD_TEST_FILE", True),
                mock.patch.object(setup_module.subprocess, "check_call", side_effect=fake_check_call),
            ):
                cmd.build_cmake_targets(
                    ext, ["-DUSE_NPU=ON"], ["--config", "Release", "-j8"], {"K": "V"}, str(extdir), "xllm"
                )
            self.assertEqual(len(calls), 2)
            self.assertIn("export_module", calls[1])
            self.assertIn("all_tests", calls[1])
            save_cache.assert_called_once_with(str(cmake_dir), "k1", {"K": "V"})

            with (
                mock.patch.object(setup_module, "get_cmake_dir", return_value=str(cmake_dir)),
                mock.patch.object(setup_module, "try_restore_triton_npu_cache", return_value=(False, "k2")),
                mock.patch.object(setup_module, "save_triton_npu_cache") as save_on_fail,
                mock.patch.object(
                    setup_module.subprocess,
                    "check_call",
                    side_effect=[None, setup_module.subprocess.CalledProcessError(1, ["cmake"])],
                ),
                self.assertRaises(setup_module.subprocess.CalledProcessError),
            ):
                cmd.build_cmake_targets(
                    ext, ["-DUSE_NPU=ON"], ["--config", "Release", "-j8"], {"K": "V"}, str(extdir), "xllm"
                )
            save_on_fail.assert_called_once_with(str(cmake_dir), "k2", {"K": "V"})

    def test_fast_egg_info_skips_manifest_template_for_wheel_only(self) -> None:
        setup_module = _load_setup_module()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "setup.py").write_text("", encoding="utf-8")
            (root / "MANIFEST.in").write_text(
                "recursive-include scripts *.*\nrecursive-include third_party *\nglobal-exclude *.pyc\n",
                encoding="utf-8",
            )
            (root / "scripts" / "kvcache_store").mkdir(parents=True)
            (root / "scripts" / "logger.py").write_text("x = 1\n", encoding="utf-8")
            (root / "scripts" / "kvcache_store" / "start.sh").write_text("#!/bin/sh\n", encoding="utf-8")
            (root / "scripts" / "ignored.pyc").write_bytes(b"pyc")
            (root / "third_party" / "dep").mkdir(parents=True)
            (root / "third_party" / "dep" / "huge.txt").write_text("huge\n", encoding="utf-8")

            def _run_sources(commands: list[str], egg_dir: Path, stale_manifest: bool = False) -> set[str]:
                egg_info_dir = egg_dir / "xllm.egg-info"
                egg_info_dir.mkdir(parents=True, exist_ok=True)
                if stale_manifest:
                    (egg_info_dir / "SOURCES.txt").write_text("third_party/dep/huge.txt\n", encoding="utf-8")
                dist = Distribution(
                    {
                        "name": "xllm",
                        "version": "0.1.0",
                        "packages": ["scripts", "scripts.kvcache_store"],
                    }
                )
                dist.script_name = "setup.py"
                dist.commands = list(commands)
                cmd = setup_module.FastEggInfo(dist)
                cmd.egg_base = str(egg_dir)
                cmd.ensure_finalized()
                old_cwd = os.getcwd()
                os.chdir(root)
                try:
                    cmd.find_sources()
                finally:
                    os.chdir(old_cwd)
                return set(cmd.filelist.files)

            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("XLLM_FAST_EGG_INFO", None)
                wheel_files = _run_sources(["bdist_wheel"], root / "out_wheel", stale_manifest=True)
                sdist_files = _run_sources(["sdist"], root / "out_sdist")
                both_files = _run_sources(["sdist", "bdist_wheel"], root / "out_both")
            with mock.patch.dict(os.environ, {"XLLM_FAST_EGG_INFO": "0"}):
                optout_files = _run_sources(["bdist_wheel"], root / "out_optout")

            self.assertIn("scripts/logger.py", wheel_files)
            self.assertIn("scripts/kvcache_store/start.sh", wheel_files)
            self.assertNotIn("scripts/ignored.pyc", wheel_files)
            self.assertNotIn("third_party/dep/huge.txt", wheel_files)
            for full_files in (sdist_files, both_files, optout_files):
                self.assertIn("scripts/kvcache_store/start.sh", full_files)
                self.assertIn("third_party/dep/huge.txt", full_files)


if __name__ == "__main__":
    unittest.main()
