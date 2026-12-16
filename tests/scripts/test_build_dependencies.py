# Copyright 2026 The xLLM Authors. All Rights Reserved.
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

import contextlib
import io
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.build_support import triton_npu_cache, utils


class BuildDependenciesTest(unittest.TestCase):
    def test_ubuntu_paths_are_supported(self) -> None:
        with mock.patch.object(utils.sysconfig, "get_config_var", return_value="x86_64-linux-gnu"):
            dependencies = utils._get_required_dependency_files()

        self.assertIn("/usr/include/xxhash.h", dependencies["xxhash-header"])
        self.assertIn(
            "/usr/lib/x86_64-linux-gnu/libxxhash.so",
            dependencies["xxhash-library"],
        )
        self.assertIn("/usr/include/zstd.h", dependencies["zstd-header"])
        self.assertIn(
            "/usr/lib/x86_64-linux-gnu/libzstd.so",
            dependencies["zstd-library"],
        )
        self.assertIn("/usr/include/liburing.h", dependencies["liburing-header"])
        self.assertIn(
            "/usr/lib/x86_64-linux-gnu/liburing.so",
            dependencies["liburing-library"],
        )

    def test_dependency_requires_header_and_library(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            header = os.path.join(temp_dir, "include", "xxhash.h")
            library = os.path.join(temp_dir, "lib", "libxxhash.so")
            os.makedirs(os.path.dirname(header))
            os.makedirs(os.path.dirname(library))
            open(header, "w", encoding="utf-8").close()

            dependencies = {
                "xxhash-header": [header],
                "xxhash-library": [library],
            }
            missing = utils._collect_missing_dependencies(dependencies)

        self.assertNotIn("xxhash-header", missing)
        self.assertIn("xxhash-library", missing)

    def test_yalantinglibs_uses_mooncake_install_prefix(self) -> None:
        dependencies = utils._get_required_dependency_files()

        self.assertEqual(
            dependencies["yalantinglibs"],
            ["/usr/local/lib/cmake/yalantinglibs/config.cmake"],
        )

    def test_missing_dependencies_run_mooncake_dependencies(self) -> None:
        with mock.patch.object(utils, "_run_shell_command", return_value=True) as run:
            utils._run_dependencies_script_or_exit("/repo")

        run.assert_called_once_with(
            "bash dependencies.sh -y",
            cwd="/repo/third_party/Mooncake",
            passthrough_output=True,
        )

    def test_dependency_failures_print_repository_override(self) -> None:
        for repo_url in (None, "", "https://mirror.example/msgpack-c.git?name=a b&tag='c'"):
            for script_succeeds in (False, True):
                environment = {} if repo_url is None else {"MSGPACK_CXX_REPO_URL": repo_url}
                with (
                    self.subTest(repo_url=repo_url, script_succeeds=script_succeeds),
                    mock.patch.dict(os.environ, environment, clear=True),
                    mock.patch.object(utils, "_run_shell_command", return_value=script_succeeds),
                    mock.patch.object(
                        utils, "_get_required_dependency_files", return_value={"fmt": ["/missing/fmt.h"]}
                    ),
                    mock.patch.object(utils, "_get_mooncake_go_version", return_value="1.26.10"),
                    mock.patch.object(utils, "ensure_go_toolchain") as ensure_go,
                    mock.patch.object(utils, "_print_manual_check_commands") as manual,
                ):
                    with self.assertRaises(SystemExit):
                        utils._ensure_prebuild_dependencies_installed("/repo with spaces")

                    ensure_go.assert_called_once_with("1.26.10")
                    effective_repo_url = repo_url or utils._MSGPACK_CXX_REPO_URL_DEFAULT
                    self.assertEqual(os.environ["MSGPACK_CXX_REPO_URL"], effective_repo_url)
                    manual.assert_called_once()
                    commands = manual.call_args.args[0]
                    self.assertEqual(shlex.split(commands[0]), ["cd", "/repo with spaces/third_party/Mooncake"])
                    self.assertEqual(
                        shlex.split(commands[1]),
                        [
                            "MSGPACK_CXX_REPO_URL=${MSGPACK_CXX_REPO_URL:-" + utils._MSGPACK_CXX_REPO_URL_DEFAULT + "}",
                            "bash",
                            "dependencies.sh",
                            "-y",
                        ],
                    )
                    if repo_url:
                        self.assertNotIn(repo_url, commands[1])
                    expected_checks = ["test -f /missing/fmt.h"] if script_succeeds else []
                    self.assertEqual(commands[2:], expected_checks)

    def test_manual_mooncake_commands_without_repository_override(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            commands = utils._mooncake_dependency_manual_commands("/repo with spaces")
        self.assertEqual(
            shlex.split(commands[1])[0],
            "MSGPACK_CXX_REPO_URL=${MSGPACK_CXX_REPO_URL:-" + utils._MSGPACK_CXX_REPO_URL_DEFAULT + "}",
        )

    def test_manual_mooncake_commands_do_not_log_credentialed_url(self) -> None:
        secret_url = "https://user:secret@mirror.example/msgpack-c.git"
        with mock.patch.dict(os.environ, {"MSGPACK_CXX_REPO_URL": secret_url}, clear=True):
            commands = utils._mooncake_dependency_manual_commands("/repo")
        self.assertNotIn("user", commands[1])
        self.assertNotIn("secret", commands[1])
        self.assertNotIn(secret_url, commands[1])

    def test_prebuild_skips_installed_mooncake_dependencies(self) -> None:
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(utils, "_run_command", return_value=(True, utils._GO_DEFAULT_PROXY, "")),
            mock.patch.object(utils, "_run_shell_command") as run,
            mock.patch.object(utils, "_get_required_dependency_files", return_value={}),
            mock.patch.object(utils, "_get_mooncake_go_version", return_value="1.26.10"),
            mock.patch.object(utils, "ensure_go_toolchain") as ensure_go,
            mock.patch.object(utils, "_export_cmake_prefix_paths"),
        ):
            utils._ensure_prebuild_dependencies_installed("/repo")
            self.assertEqual(os.environ["GOPROXY"], utils._MOONCAKE_GO_PROXY)
            ensure_go.assert_called_once_with("1.26.10")
        run.assert_not_called()

    def test_default_prebuild_does_not_install_optional_msgpack(self) -> None:
        def dependency_is_installed(candidate_files: list[str]) -> bool:
            return all(not path.endswith("/msgpack.hpp") for path in candidate_files)

        with (
            mock.patch.object(utils, "_is_dependency_installed", side_effect=dependency_is_installed),
            mock.patch.object(utils, "_get_mooncake_go_version", return_value="1.26.10"),
            mock.patch.object(utils, "ensure_go_toolchain"),
            mock.patch.object(utils, "_export_mooncake_go_proxy"),
            mock.patch.object(utils, "_export_cmake_prefix_paths"),
            mock.patch.object(utils, "_run_dependencies_script_or_exit") as install,
        ):
            utils._ensure_prebuild_dependencies_installed("/repo")

        install.assert_not_called()

    def test_openeuler_arm_linker_prerequisites_install_only_missing_packages(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            unwind = os.path.join(temp_dir, "libunwind.so")
            atomic = os.path.join(temp_dir, "libatomic.so")
            open(atomic, "w", encoding="utf-8").close()

            def run_command(args: list[str], **kwargs: object) -> tuple[bool, str, str]:
                if args == ["dnf", "install", "-y", "libunwind-devel"]:
                    open(unwind, "w", encoding="utf-8").close()
                    return True, "", ""
                return (
                    True,
                    {"-print-file-name=libunwind.so": unwind, "-print-file-name=libatomic.so": atomic}[args[-1]],
                    "",
                )

            with (
                mock.patch.dict(os.environ, {"CXX": "c++"}),
                mock.patch.object(utils.os, "geteuid", return_value=0),
                mock.patch.object(utils, "_run_command", side_effect=run_command) as run,
            ):
                utils._ensure_openeuler_arm_linker_dependencies()
                utils._ensure_openeuler_arm_linker_dependencies()

            self.assertEqual(
                [call.args[0] for call in run.call_args_list if call.args[0][0] == "dnf"],
                [["dnf", "install", "-y", "libunwind-devel"]],
            )

    def test_go_is_selected_before_dependencies_script(self) -> None:
        calls = mock.Mock()
        with (
            mock.patch.object(utils, "_get_required_dependency_files", return_value={}),
            mock.patch.object(utils, "_get_mooncake_go_version", return_value="1.26.10"),
            mock.patch.object(utils, "ensure_go_toolchain", calls.go),
            mock.patch.object(utils, "_run_dependencies_script_or_exit", calls.dependencies),
            mock.patch.object(utils, "_export_mooncake_go_proxy"),
            mock.patch.object(utils, "_export_cmake_prefix_paths"),
        ):
            utils._ensure_prebuild_dependencies_installed("/repo", force_install=True)
        self.assertEqual(calls.mock_calls, [mock.call.go("1.26.10"), mock.call.dependencies("/repo")])

    def test_go_preparation_failure_stops_before_dependencies_script(self) -> None:
        with (
            mock.patch.object(utils, "_get_required_dependency_files", return_value={}),
            mock.patch.object(utils, "_get_mooncake_go_version", return_value="1.26.10"),
            mock.patch.object(utils, "ensure_go_toolchain", side_effect=RuntimeError("broken toolchain")),
            mock.patch.object(utils, "_run_dependencies_script_or_exit") as dependencies,
        ):
            with self.assertRaises(SystemExit):
                utils._ensure_prebuild_dependencies_installed("/repo")
            dependencies.assert_not_called()

    def test_missing_go_pin_stops_before_dependencies_script(self) -> None:
        with (
            mock.patch.object(utils, "_get_required_dependency_files", return_value={}),
            mock.patch.object(utils, "_get_mooncake_go_version", return_value=None),
            mock.patch.object(utils, "ensure_go_toolchain") as ensure_go,
            mock.patch.object(utils, "_run_dependencies_script_or_exit") as dependencies,
        ):
            with self.assertRaises(SystemExit):
                utils._ensure_prebuild_dependencies_installed("/repo")
            ensure_go.assert_not_called()
            dependencies.assert_not_called()

    def test_export_mooncake_go_proxy_replaces_default_proxy(self) -> None:
        for environment in ({}, {"GOPROXY": ""}):
            with (
                self.subTest(environment=environment),
                mock.patch.dict(os.environ, environment, clear=True),
                mock.patch.object(
                    utils, "_run_command", return_value=(True, "https://proxy.golang.org,direct", "")
                ) as run,
            ):
                utils._export_mooncake_go_proxy()

                self.assertEqual(os.environ["GOPROXY"], "https://goproxy.cn|https://goproxy.io|direct")
                run.assert_called_once_with(["go", "env", "GOPROXY"], check=False)

    def test_export_mooncake_go_proxy_preserves_environment(self) -> None:
        for proxy in ("https://proxy.example.com", "https://proxy.golang.org,direct", "direct", "off"):
            with (
                self.subTest(proxy=proxy),
                mock.patch.dict(os.environ, {"GOPROXY": proxy}, clear=True),
                mock.patch.object(utils, "_run_command") as run,
            ):
                utils._export_mooncake_go_proxy()

                self.assertEqual(os.environ["GOPROXY"], proxy)
                run.assert_not_called()

    def test_export_mooncake_go_proxy_preserves_saved_configuration(self) -> None:
        for proxy in ("https://proxy.example.com", "direct", "off"):
            with (
                self.subTest(proxy=proxy),
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch.object(utils, "_run_command", return_value=(True, proxy, "")),
            ):
                utils._export_mooncake_go_proxy()

                self.assertNotIn("GOPROXY", os.environ)

    def test_export_mooncake_go_proxy_reports_configuration_errors(self) -> None:
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(utils, "_run_command", return_value=(False, "", "go env failed")),
            self.assertRaises(SystemExit) as error,
        ):
            utils._export_mooncake_go_proxy()

        self.assertEqual(error.exception.code, 1)

    def test_prebuild_force_installs_mooncake_dependencies(self) -> None:
        with (
            mock.patch.object(utils, "_run_shell_command", return_value=True) as run,
            mock.patch.object(utils, "_get_required_dependency_files", return_value={}),
            mock.patch.object(utils, "ensure_go_toolchain"),
            mock.patch.object(utils, "_get_mooncake_go_version", return_value="1.26.10"),
            mock.patch.object(utils, "_export_mooncake_go_proxy"),
            mock.patch.object(utils, "_export_cmake_prefix_paths"),
        ):
            utils._ensure_prebuild_dependencies_installed(
                "/repo",
                force_install=True,
            )

        run.assert_called_once_with(
            "bash dependencies.sh -y",
            cwd="/repo/third_party/Mooncake",
            passthrough_output=True,
        )

    def test_mooncake_safe_directory_is_added_once(self) -> None:
        with mock.patch.object(
            utils,
            "_run_command",
            side_effect=[(True, "/repo\n", ""), (True, "", "")],
        ) as run:
            utils._ensure_git_safe_directory_or_exit("/repo/third_party/Mooncake")

        add_call = mock.call(
            ["git", "config", "--global", "--add", "safe.directory", "/repo/third_party/Mooncake"],
            check=True,
        )
        run.assert_has_calls(
            [mock.call(["git", "config", "--global", "--get-all", "safe.directory"], check=False), add_call]
        )
        self.assertEqual(run.call_args_list.count(add_call), 1)

    def test_existing_mooncake_safe_directory_is_not_added_again(self) -> None:
        with mock.patch.object(
            utils,
            "_run_command",
            return_value=(True, "/repo/third_party/Mooncake\n", ""),
        ) as run:
            utils._ensure_git_safe_directory_or_exit("/repo/third_party/Mooncake")

        run.assert_called_once_with(
            ["git", "config", "--global", "--get-all", "safe.directory"],
            check=False,
        )

    def test_triton_npu_cache_resolution_and_key_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            ci_root = root / "ci_cache"
            xdg_root = root / "xdg"
            explicit = root / "custom"

            self.assertEqual(
                triton_npu_cache.resolve_triton_npu_cache_dir({"XLLM_CACHE_ROOT": str(ci_root)}),
                (ci_root / "triton_npu").resolve(),
            )
            self.assertEqual(
                triton_npu_cache.resolve_triton_npu_cache_dir(
                    {"XLLM_CACHE_ROOT": str(ci_root), "XDG_CACHE_HOME": str(xdg_root)}
                ),
                (xdg_root / "xllm" / "triton_npu").resolve(),
            )
            self.assertEqual(
                triton_npu_cache.resolve_triton_npu_cache_dir({"XLLM_TRITON_NPU_CACHE_DIR": str(explicit)}),
                explicit.resolve(),
            )
            for off in ("0", "off", "false", ""):
                self.assertIsNone(triton_npu_cache.resolve_triton_npu_cache_dir({"XLLM_TRITON_NPU_CACHE_DIR": off}))

            repo = root / "repo"
            triton_dir = repo / "third_party/torch_npu_ops/triton_npu"
            (triton_dir / "triton_src").mkdir(parents=True)
            (triton_dir / "setup.py").write_text("# setup v1\n", encoding="utf-8")
            (triton_dir / "test_fused_rmsnorm.py").write_text("# top-level test v1\n", encoding="utf-8")
            (triton_dir / "triton_src/kernel.py").write_text("# kernel v1\n", encoding="utf-8")
            ascend = root / "cann"
            (ascend / "compiler").mkdir(parents=True)
            (ascend / "compiler/version.info").write_text("Version=9.1.0\n", encoding="utf-8")

            env = {"ASCEND_HOME_PATH": str(ascend), "XLLM_CACHE_ROOT": str(ci_root)}
            k1 = triton_npu_cache.compute_triton_npu_cache_key(repo, env, ascend_platform="a3")
            self.assertIsNotNone(k1)

            # __pycache__ must not perturb the key.
            (triton_dir / "__pycache__").mkdir()
            (triton_dir / "__pycache__/junk.py").write_text("x=1\n", encoding="utf-8")
            self.assertEqual(triton_npu_cache.compute_triton_npu_cache_key(repo, env, ascend_platform="a3"), k1)

            # Top-level generator test, triton_src, platform, and CANN version all invalidate the key.
            (triton_dir / "test_fused_rmsnorm.py").write_text("# top-level test v2\n", encoding="utf-8")
            k2 = triton_npu_cache.compute_triton_npu_cache_key(repo, env, ascend_platform="a3")
            self.assertNotEqual(k1, k2)
            self.assertNotEqual(triton_npu_cache.compute_triton_npu_cache_key(repo, env, ascend_platform="a2"), k2)
            (ascend / "compiler/version.info").write_text("Version=9.2.0\n", encoding="utf-8")
            self.assertNotEqual(triton_npu_cache.compute_triton_npu_cache_key(repo, env, ascend_platform="a3"), k2)

            # Skipped on non-NPU builds or explicit TRITON_BINARY_PATH override.
            self.assertEqual(
                triton_npu_cache.try_restore_triton_npu_cache(repo, root / "b", "cuda", env), (False, None)
            )
            self.assertEqual(
                triton_npu_cache.try_restore_triton_npu_cache(
                    repo, root / "b", "npu", {**env, "TRITON_BINARY_PATH": str(root / "ext")}
                ),
                (False, None),
            )

    def test_triton_npu_cache_roundtrip_validation_and_lru(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            repo = root / "repo"
            triton_dir = repo / "third_party/torch_npu_ops/triton_npu"
            (triton_dir / "triton_src").mkdir(parents=True)
            (triton_dir / "setup.py").write_text("# setup\n", encoding="utf-8")
            (triton_dir / "triton_src/k.py").write_text("# k\n", encoding="utf-8")

            ci_root = root / "ci_cache"
            env = {"XLLM_CACHE_ROOT": str(ci_root), "XLLM_TRITON_NPU_MAX_ENTRIES": "2"}
            build1 = root / "build1"
            bin1 = build1 / "third_party/torch_npu_ops/triton_npu/binary"
            bin1.mkdir(parents=True)
            (bin1 / "kern.npubin").write_bytes(b"NPU_BIN_BYTES")
            (bin1 / "kern.json").write_text('{"name":"kern"}\n', encoding="utf-8")
            (bin1 / ".cache_fingerprint").write_text("fp123\n", encoding="utf-8")

            restored, key = triton_npu_cache.try_restore_triton_npu_cache(
                repo, build1, "npu", env, ascend_platform="a3"
            )
            self.assertFalse(restored)
            self.assertIsNotNone(key)
            assert key is not None
            self.assertTrue(triton_npu_cache.save_triton_npu_cache(build1, key, env))

            # Clean build restores binaries + fingerprint and prunes stale files.
            build2 = root / "build2"
            bin2 = build2 / "third_party/torch_npu_ops/triton_npu/binary"
            bin2.mkdir(parents=True)
            (bin2 / "stale.npubin").write_bytes(b"OLD")
            restored2, key2 = triton_npu_cache.try_restore_triton_npu_cache(
                repo, build2, "npu", env, ascend_platform="a3"
            )
            self.assertTrue(restored2)
            self.assertEqual(key2, key)
            self.assertEqual((bin2 / "kern.npubin").read_bytes(), b"NPU_BIN_BYTES")
            self.assertEqual((bin2 / ".cache_fingerprint").read_text(encoding="utf-8"), "fp123\n")
            self.assertFalse((bin2 / "stale.npubin").exists())

            # Corrupt cache entry is rejected and cleanly overwritten on next save.
            entry_dir = ci_root / "triton_npu" / key
            (entry_dir / "kern.npubin").write_bytes(b"X")
            build3 = root / "build3"
            restored3, _ = triton_npu_cache.try_restore_triton_npu_cache(repo, build3, "npu", env, ascend_platform="a3")
            self.assertFalse(restored3)
            self.assertTrue(triton_npu_cache.save_triton_npu_cache(build1, key, env))
            self.assertTrue(
                triton_npu_cache.try_restore_triton_npu_cache(repo, build3, "npu", env, ascend_platform="a3")[0]
            )

            # LRU pruning keeps at most XLLM_TRITON_NPU_MAX_ENTRIES=2 bundles.
            for idx, fake_key in enumerate(("a" * 64, "b" * 64)):
                self.assertTrue(triton_npu_cache.save_triton_npu_cache(build1, fake_key, env))
                os.utime(ci_root / "triton_npu" / fake_key, (1000 + idx, 1000 + idx))
            self.assertTrue(triton_npu_cache.save_triton_npu_cache(build1, "c" * 64, env))
            remaining = [
                p.name for p in (ci_root / "triton_npu").iterdir() if p.is_dir() and (p / "bundle_meta.json").is_file()
            ]
            self.assertLessEqual(len(remaining), 2)
            self.assertIn("c" * 64, remaining)
            meta = json.loads((ci_root / "triton_npu" / ("c" * 64) / "bundle_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["file_sizes"]["kern.npubin"], len(b"NPU_BIN_BYTES"))

    def test_cargo_library_persistent_target_dir_and_opt_out(self) -> None:
        cmake_bin = shutil.which("cmake")
        if cmake_bin is None:
            self.skipTest("cmake not available")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / "src"
            src_dir.mkdir()
            fake_cargo = root / "fake_cargo.sh"
            fake_cargo.write_text(
                "#!/bin/sh\n"
                'target=""\n'
                'while [ "$#" -gt 0 ]; do\n'
                '  if [ "$1" = "--target" ]; then shift; target="$1"; fi\n'
                "  shift\n"
                "done\n"
                'out="$CARGO_TARGET_DIR/$target/release"\n'
                'mkdir -p "$out"\n'
                'name="$(basename "$CARGO_TARGET_DIR")"\n'
                'printf "static-%s" "$name" > "$out/lib${name}.a"\n'
                'printf "shared-%s" "$name" > "$out/lib${name}.so"\n',
                encoding="utf-8",
            )
            fake_cargo.chmod(0o755)
            for sub, fn_line in (
                ("a", "include(cargo_library)\ncargo_library(NAME rust-demo)\n"),
                ("b", "include(cargo_shared_library)\ncargo_shared_library(NAME rust-shared)\n"),
            ):
                d = src_dir / sub
                d.mkdir()
                (d / "Cargo.toml").write_text(f'[package]\nname = "{sub}"\nversion = "0.1.0"\n', encoding="utf-8")
                (d / "lib.rs").write_text("pub fn f() {}\n", encoding="utf-8")
                (d / "CMakeLists.txt").write_text(fn_line, encoding="utf-8")
            (src_dir / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.18)\n"
                "project(cargo_cache_probe NONE)\n"
                "set(CMAKE_STATIC_LIBRARY_PREFIX lib)\n"
                "set(CMAKE_STATIC_LIBRARY_SUFFIX .a)\n"
                "set(CMAKE_SHARED_LIBRARY_PREFIX lib)\n"
                "set(CMAKE_SHARED_LIBRARY_SUFFIX .so)\n"
                f'list(APPEND CMAKE_MODULE_PATH "{(Path(__file__).resolve().parents[2] / "cmake").as_posix()}")\n'
                f'set(CARGO_EXECUTABLE "{fake_cargo.as_posix()}")\n'
                "add_subdirectory(a)\n"
                "add_subdirectory(b)\n",
                encoding="utf-8",
            )
            ci_cache = root / "ci_cache"

            def _configure(build_name: str, extra_env: dict[str, str]) -> str:
                bdir = root / build_name
                env = {k: v for k, v in os.environ.items() if k not in ("XLLM_CACHE_ROOT", "XLLM_CARGO_TARGET_DIR")}
                env.update(extra_env)
                proc = subprocess.run(
                    [cmake_bin, "-S", str(src_dir), "-B", str(bdir)],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                return proc.stdout + proc.stderr

            out_cached = _configure("b_cached", {"XLLM_CACHE_ROOT": str(ci_cache)})
            self.assertIn(f"CARGO_TARGET_DIR={(ci_cache / 'cargo_target' / 'rust_demo').as_posix()}", out_cached)
            self.assertIn(f"CARGO_TARGET_DIR={(ci_cache / 'cargo_target' / 'rust_shared').as_posix()}", out_cached)
            subprocess.run([cmake_bin, "--build", str(root / "b_cached")], check=True, capture_output=True)
            self.assertTrue(list((root / "b_cached").rglob("librust_demo.a")))
            self.assertTrue(list((root / "b_cached").rglob("librust_shared.so")))
            self.assertTrue((ci_cache / "cargo_target" / "rust_demo" / ".xllm_cargo_copy.lock").exists())

            out_rel = _configure("b_rel", {"XLLM_CACHE_ROOT": "rel_cache"})
            self.assertIn(
                f"CARGO_TARGET_DIR={(src_dir / 'rel_cache' / 'cargo_target' / 'rust_demo').as_posix()}", out_rel
            )

            out_opt_out = _configure("b_off", {"XLLM_CACHE_ROOT": str(ci_cache), "XLLM_CARGO_TARGET_DIR": "0"})
            self.assertIn(f"CARGO_TARGET_DIR={(root / 'b_off' / 'a').as_posix()}", out_opt_out)

    def test_submodule_policy_commands_and_cli(self) -> None:
        musa_top = tuple(p for p in utils._COMMON_SUBMODULES if p != "third_party/Mooncake")
        cases = (
            (
                "musa",
                False,
                [
                    ["git", "submodule", "update", "--init", "--force", "--", *musa_top],
                    ["git", "submodule", "update", "--init", "--recursive", "--force", "--", "third_party/Mooncake"],
                ],
            ),
            (
                "MUSA",
                False,
                [
                    ["git", "submodule", "update", "--init", "--force", "--", *musa_top],
                    ["git", "submodule", "update", "--init", "--recursive", "--force", "--", "third_party/Mooncake"],
                ],
            ),
            (
                "mlu",
                True,
                [["git", "submodule", "update", "--init", "--recursive", "--force", "--", *utils._COMMON_SUBMODULES]],
            ),
            ("npu", False, [["git", "submodule", "update", "--init", "--recursive", "--force"]]),
        )
        for device, expected_auto_update, expected_commands in cases:
            with self.subTest(device=device):
                policy = utils._get_submodule_policy(device)
                self.assertEqual(policy.auto_update, expected_auto_update)
                self.assertEqual(utils._get_submodule_update_commands(policy, force=True), expected_commands)

        stdout = io.StringIO()
        with (
            mock.patch.object(utils, "_run_command") as run,
            contextlib.redirect_stdout(stdout),
        ):
            self.assertEqual(utils._cli_main(["--sync-submodules", "--device", "MUSA", "--dry-run"]), 0)
        run.assert_not_called()
        printed = stdout.getvalue().splitlines()
        self.assertEqual(len(printed), 2)
        self.assertNotIn("--recursive", printed[0])
        self.assertNotIn("third_party/Mooncake", printed[0])
        self.assertIn("--recursive -- third_party/Mooncake", printed[1])

        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            utils._cli_main(["--sync-submodules"])
        self.assertEqual(error.exception.code, 2)

    def test_scoped_submodule_checks_and_failure_hints(self) -> None:
        musa_top = tuple(p for p in utils._COMMON_SUBMODULES if p != "third_party/Mooncake")
        with mock.patch.object(
            utils,
            "_run_git_command",
            side_effect=[(True, "-deadbeef third_party/brpc\n"), (True, " 1234abcd third_party/Mooncake\n")],
        ) as run_git:
            issues = utils._collect_policy_submodule_issues("/repo", utils._get_submodule_policy("musa"))
        self.assertEqual(issues, {"third_party/brpc": "uninitialized (expected commit starts with deadbeef)"})
        self.assertEqual(
            run_git.call_args_list,
            [
                mock.call("/repo", ["submodule", "status", "--", *musa_top]),
                mock.call("/repo", ["submodule", "status", "--recursive", "--", "third_party/Mooncake"]),
            ],
        )

        with (
            mock.patch.object(utils, "_run_git_command", return_value=(False, "")),
            mock.patch.object(utils, "_print_manual_check_commands") as manual,
            self.assertRaises(SystemExit),
        ):
            utils._collect_submodule_init_issues("/repo with spaces", musa_top, recursive=False)
        commands = manual.call_args.args[0]
        self.assertEqual(shlex.split(commands[0]), ["cd", "/repo with spaces"])
        self.assertEqual(shlex.split(commands[1]), ["git", "submodule", "status", "--", *musa_top])
        self.assertEqual(shlex.split(commands[2]), ["git", "submodule", "update", "--init", "--", *musa_top])

        with (
            mock.patch.object(utils, "_collect_policy_submodule_issues", return_value={"third_party/brpc": "missing"}),
            mock.patch.object(utils, "sync_submodules") as sync,
            mock.patch.object(utils.logger, "error") as log_error,
            self.assertRaises(SystemExit),
        ):
            utils._prepare_submodules_or_exit("/repo", "MUSA")
        sync.assert_not_called()
        logged = "\n".join(
            call.args[0] % call.args[1:] if len(call.args) > 1 else call.args[0] for call in log_error.call_args_list
        )
        self.assertIn("--sync-submodules --device musa [--force]", logged)

        with (
            mock.patch.object(
                utils,
                "_collect_policy_submodule_issues",
                side_effect=[{"third_party/brpc": "missing"}, {}],
            ),
            mock.patch.object(utils, "sync_submodules") as sync_mlu,
        ):
            utils._prepare_submodules_or_exit("/repo", "mlu")
        sync_mlu.assert_called_once_with("/repo", "mlu")


if __name__ == "__main__":
    unittest.main()
