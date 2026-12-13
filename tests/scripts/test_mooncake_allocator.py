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

"""CMake integration of Mooncake allocator headers with full Folly."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


class MooncakeAllocatorTest(unittest.TestCase):
    def _configure_mooncake_allocator(self, has_folly: bool) -> dict[str, list[str]]:
        cmake = shutil.which("cmake")
        if cmake is None:
            self.skipTest("Allocator integration requires CMake")
        module = Path(__file__).resolve().parents[2] / "cmake" / "mooncake_allocator.cmake"
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            allocator = root / "cachelib_memory_allocator"
            fallback = [allocator / "include", allocator / "fake_include"]
            for directory in [allocator, *fallback]:
                directory.mkdir(parents=True, exist_ok=True)
            (root / "dummy.cpp").write_text("void allocator_fixture() {}\n", encoding="utf-8")
            folly_target = "add_library(Folly::folly INTERFACE IMPORTED)" if has_folly else ""
            (root / "CMakeLists.txt").write_text(
                f"""cmake_minimum_required(VERSION 3.16)
project(allocator_fixture LANGUAGES CXX)
add_library(cachelib_memory_allocator STATIC dummy.cpp)
add_library(glog::glog INTERFACE IMPORTED)
{folly_target}
target_include_directories(cachelib_memory_allocator PUBLIC
  "{allocator}" "{fallback[0]}" "{fallback[1]}")
target_include_directories(cachelib_memory_allocator SYSTEM PUBLIC
  "{allocator}" "{fallback[1]}")
include("{module}")
xllm_configure_mooncake_allocator()
foreach(prop INCLUDE_DIRECTORIES INTERFACE_INCLUDE_DIRECTORIES
             INTERFACE_SYSTEM_INCLUDE_DIRECTORIES INTERFACE_LINK_LIBRARIES)
  get_target_property(value cachelib_memory_allocator ${{prop}})
  file(APPEND "{root}/properties.txt" "${{prop}}=${{value}}\n")
endforeach()
""",
                encoding="utf-8",
            )
            result = subprocess.run(
                [cmake, "-S", str(root), "-B", str(root / "build")],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            return {
                key: value.split(";")
                for key, value in (
                    line.split("=", 1) for line in (root / "properties.txt").read_text(encoding="utf-8").splitlines()
                )
            }

    def test_mooncake_allocator_isolates_fallback_with_real_folly(self) -> None:
        properties = self._configure_mooncake_allocator(has_folly=True)
        for prop in (
            "INCLUDE_DIRECTORIES",
            "INTERFACE_INCLUDE_DIRECTORIES",
            "INTERFACE_SYSTEM_INCLUDE_DIRECTORIES",
        ):
            directories = properties[prop]
            self.assertTrue(any(path.endswith("/cachelib_memory_allocator") for path in directories))
            self.assertFalse(any(path.endswith(("/include", "/fake_include")) for path in directories))
        self.assertIn("Folly::folly", properties["INTERFACE_LINK_LIBRARIES"])

    def test_mooncake_allocator_keeps_standalone_fallback(self) -> None:
        properties = self._configure_mooncake_allocator(has_folly=False)
        for prop in ("INCLUDE_DIRECTORIES", "INTERFACE_INCLUDE_DIRECTORIES"):
            self.assertTrue(any(path.endswith("/include") for path in properties[prop]))
            self.assertTrue(any(path.endswith("/fake_include") for path in properties[prop]))

    def test_mooncake_allocator_handles_missing_target(self) -> None:
        cmake = shutil.which("cmake")
        if cmake is None:
            self.skipTest("Allocator integration requires CMake")
        module = Path(__file__).resolve().parents[2] / "cmake" / "mooncake_allocator.cmake"
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "CMakeLists.txt").write_text(
                f"""cmake_minimum_required(VERSION 3.16)
project(allocator_missing NONE)
add_library(Folly::folly INTERFACE IMPORTED)
include("{module}")
xllm_configure_mooncake_allocator()
""",
                encoding="utf-8",
            )
            result = subprocess.run(
                [cmake, "-S", str(root), "-B", str(root / "build")],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
