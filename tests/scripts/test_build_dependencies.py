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

import os
import shlex
import tempfile
import unittest
from unittest import mock

from scripts.build_support import utils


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
                            "MSGPACK_CXX_REPO_URL=${MSGPACK_CXX_REPO_URL:-"
                            + utils._MSGPACK_CXX_REPO_URL_DEFAULT
                            + "}",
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
            "MSGPACK_CXX_REPO_URL=${MSGPACK_CXX_REPO_URL:-"
            + utils._MSGPACK_CXX_REPO_URL_DEFAULT
            + "}",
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


if __name__ == "__main__":
    unittest.main()
