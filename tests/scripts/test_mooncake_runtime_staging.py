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

"""Staging of Mooncake runtime libraries into the xLLM wheel."""

import importlib.util
import os
import shutil
import subprocess
import tempfile
import unittest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _load_setup_module():
    """Import ``setup.py`` as a module; its side effects sit under __main__."""
    spec = importlib.util.spec_from_file_location("xllm_setup", os.path.join(_REPO_ROOT, "setup.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MooncakeRuntimeStagingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.setup = _load_setup_module()

    def _make_elf_library(self, path: str, soname: str | None = "liburing.so.2") -> bytes:
        compiler = shutil.which("cc")
        if compiler is None or shutil.which("readelf") is None:
            self.skipTest("ELF staging regressions require a C compiler and readelf")
        command = [compiler, "-shared", "-fPIC", "-x", "c", "-", "-o", path]
        if soname is not None:
            command.append(f"-Wl,-soname,{soname}")
        subprocess.run(command, input="void staging_fixture(void) {}\n", text=True, check=True, capture_output=True)
        with open(path, "rb") as library:
            return library.read()

    def test_stages_asio_and_liburing_soname(self) -> None:
        with (
            tempfile.TemporaryDirectory() as cmake_dir,
            tempfile.TemporaryDirectory() as library_dir,
            tempfile.TemporaryDirectory() as extdir,
        ):
            asio_dir = os.path.join(cmake_dir, "mooncake-common")
            os.makedirs(asio_dir)
            with open(os.path.join(asio_dir, "libasio.so"), "w", encoding="utf-8") as library:
                library.write("asio")

            versioned_uring = os.path.join(library_dir, "liburing.so.2.5")
            expected_uring = self._make_elf_library(versioned_uring)
            uring_link = os.path.join(library_dir, "liburing.so")
            os.symlink(os.path.basename(versioned_uring), uring_link)
            with open(os.path.join(cmake_dir, "CMakeCache.txt"), "w", encoding="utf-8") as cache:
                cache.write(f"URING_LIB:FILEPATH={uring_link}\n")

            self.setup._stage_mooncake_runtime_binaries(cmake_dir, extdir)

            with open(os.path.join(extdir, "libasio.so"), encoding="utf-8") as library:
                self.assertEqual(library.read(), "asio")
            with open(os.path.join(extdir, "liburing.so.2"), "rb") as library:
                self.assertEqual(library.read(), expected_uring)

    def test_stages_current_liburing_cache_key(self) -> None:
        with tempfile.TemporaryDirectory() as cmake_dir, tempfile.TemporaryDirectory() as extdir:
            asio_dir = os.path.join(cmake_dir, "mooncake-common")
            os.makedirs(asio_dir)
            open(os.path.join(asio_dir, "libasio.so"), "w", encoding="utf-8").close()
            library = os.path.join(cmake_dir, "liburing.so.2")
            expected_uring = self._make_elf_library(library)
            with open(os.path.join(cmake_dir, "CMakeCache.txt"), "w", encoding="utf-8") as cache:
                cache.write(f"MOONCAKE_LIBURING_LIBRARY:FILEPATH={library}\n")
                cache.write("URING_LIB:FILEPATH=/stale/liburing.so.1\n")

            self.setup._stage_mooncake_runtime_binaries(cmake_dir, extdir)
            with open(os.path.join(extdir, "liburing.so.2"), "rb") as staged:
                self.assertEqual(staged.read(), expected_uring)

    def test_current_unresolved_library_does_not_use_legacy_key(self) -> None:
        with tempfile.TemporaryDirectory() as cmake_dir, tempfile.TemporaryDirectory() as extdir:
            with open(os.path.join(cmake_dir, "CMakeCache.txt"), "w", encoding="utf-8") as cache:
                cache.write("MOONCAKE_LIBURING_LIBRARY:FILEPATH=MOONCAKE_LIBURING_LIBRARY-NOTFOUND\n")
                cache.write("URING_LIB:FILEPATH=/stale/liburing.so.2\n")

            with self.assertRaisesRegex(RuntimeError, "CMake did not resolve MOONCAKE_LIBURING_LIBRARY"):
                self.setup._stage_mooncake_runtime_binaries(cmake_dir, extdir)

    def test_fails_when_cmake_did_not_resolve_liburing(self) -> None:
        with tempfile.TemporaryDirectory() as cmake_dir, tempfile.TemporaryDirectory() as extdir:
            with open(os.path.join(cmake_dir, "CMakeCache.txt"), "w", encoding="utf-8") as cache:
                cache.write("URING_LIB:FILEPATH=URING_LIB-NOTFOUND\n")

            with self.assertRaisesRegex(RuntimeError, "CMake did not resolve URING_LIB"):
                self.setup._stage_mooncake_runtime_binaries(cmake_dir, extdir)

    def test_fails_when_resolved_liburing_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as cmake_dir, tempfile.TemporaryDirectory() as extdir:
            asio_dir = os.path.join(cmake_dir, "mooncake-common")
            os.makedirs(asio_dir)
            open(os.path.join(asio_dir, "libasio.so"), "w", encoding="utf-8").close()
            missing_library = os.path.join(cmake_dir, "liburing.so.2")
            with open(os.path.join(cmake_dir, "CMakeCache.txt"), "w", encoding="utf-8") as cache:
                cache.write(f"URING_LIB:FILEPATH={missing_library}\n")

            with self.assertRaisesRegex(RuntimeError, missing_library):
                self.setup._stage_mooncake_runtime_binaries(cmake_dir, extdir)

    def test_rejects_incompatible_liburing_soname(self) -> None:
        for soname in ("liburing.so.1", "liburing.so.20"):
            with (
                self.subTest(soname=soname),
                tempfile.TemporaryDirectory() as cmake_dir,
                tempfile.TemporaryDirectory() as library_dir,
                tempfile.TemporaryDirectory() as extdir,
            ):
                asio_dir = os.path.join(cmake_dir, "mooncake-common")
                os.makedirs(asio_dir)
                open(os.path.join(asio_dir, "libasio.so"), "w", encoding="utf-8").close()
                incompatible_library = os.path.join(library_dir, soname)
                self._make_elf_library(incompatible_library, soname)
                with open(os.path.join(cmake_dir, "CMakeCache.txt"), "w", encoding="utf-8") as cache:
                    cache.write(f"URING_LIB:FILEPATH={incompatible_library}\n")

                with self.assertRaisesRegex(RuntimeError, "requires DT_SONAME liburing.so.2"):
                    self.setup._stage_mooncake_runtime_binaries(cmake_dir, extdir)

    def test_filename_cannot_mask_wrong_or_missing_elf_soname(self) -> None:
        for soname in ("liburing.so.1", None):
            with (
                self.subTest(soname=soname),
                tempfile.TemporaryDirectory() as cmake_dir,
                tempfile.TemporaryDirectory() as extdir,
            ):
                library = os.path.join(cmake_dir, "liburing.so.2.5")
                self._make_elf_library(library, soname)
                asio_dir = os.path.join(cmake_dir, "mooncake-common")
                os.makedirs(asio_dir)
                open(os.path.join(asio_dir, "libasio.so"), "w", encoding="utf-8").close()
                with open(os.path.join(cmake_dir, "CMakeCache.txt"), "w", encoding="utf-8") as cache:
                    cache.write(f"MOONCAKE_LIBURING_LIBRARY:FILEPATH={library}\n")
                with self.assertRaisesRegex(RuntimeError, "requires DT_SONAME liburing.so.2"):
                    self.setup._stage_mooncake_runtime_binaries(cmake_dir, extdir)
                self.assertFalse(os.path.exists(os.path.join(extdir, "liburing.so.2")))

    def test_rejects_non_elf_runtime_library(self) -> None:
        with tempfile.TemporaryDirectory() as cmake_dir, tempfile.TemporaryDirectory() as extdir:
            library = os.path.join(cmake_dir, "liburing.so.2")
            with open(library, "w", encoding="utf-8") as source:
                source.write("not an ELF")
            with open(os.path.join(cmake_dir, "CMakeCache.txt"), "w", encoding="utf-8") as cache:
                cache.write(f"MOONCAKE_LIBURING_LIBRARY:FILEPATH={library}\n")
            with self.assertRaisesRegex(RuntimeError, "Failed to inspect Mooncake runtime ELF"):
                self.setup._stage_mooncake_runtime_binaries(cmake_dir, extdir)


if __name__ == "__main__":
    unittest.main()
