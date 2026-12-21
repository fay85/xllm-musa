---
name: add-unit-test
description: Add or update xLLM C++/Python unit tests in the repository. Use when creating or updating tests under tests/, wiring CMake cc_test targets, choosing platform gates, or verifying test budget and conventions.
---

# Add Unit Test

Strictly apply [Test Scope](../../../AGENTS.md#test-scope). This skill overrides generic TDD or one-assertion-per-test habits in this repository.

## Step 0: Decide Whether Any New Test Is Needed

Before writing test code, verify that a new test is justified under [AGENTS.md#test-scope](../../../AGENTS.md#test-scope):

- **Stop at 0 new tests** if existing tests already cover the changed behavior, or if the change is documentation, formatting, logging, trivial config/flag plumbing, or a behavior-preserving refactor.
- **Bug fixes:** normally add **1** focused regression case that fails before the fix and passes after it (do not fabricate mock-heavy tests for hardware-only bugs).
- **Code-review iterations:** extend an existing test case in the current PR instead of appending a new `TEST`/`def test_` for each review finding.
- **Respect the routine budget** in [AGENTS.md#test-scope](../../../AGENTS.md#test-scope); justify any over-budget additions or new test files/targets in the PR description.

## Python Test Workflow

1. Put Python tests in `tests/python/` (or the matching `tests/python_v2/` / `tests/scripts/` subtree). Reuse an existing nearby `test_*.py` file before creating a new one.
2. Follow `.agents/skills/code-review/references/custom-code-style.md` (Python sections), `xllm/python/README.md`, and `ruff` formatting/lint rules.
3. Test real implementations through observable contracts. Avoid large `@pytest.mark.parametrize` Cartesian matrices and avoid `MagicMock`/`monkeypatch`-heavy tests that only assert internal call order or mirror production formulas.
4. Run the narrowest target: `python -m pytest tests/python/<file>.py` from the checkout root in the required build/container environment.

## C++ Test Workflow

1. Inspect the production code and the nearest existing tests before writing a new test.
   - Match the production path under `xllm/` to `tests/` where possible.
   - **Always prefer extending an existing nearby `*_test.cpp` and `cc_test` target** when the behavior belongs to the same domain. Every new `cc_test` target adds link and CTest overhead.
   - Create a new test file or `cc_test` target only for a new standalone component/model/kernel with no suitable suite or when process/platform isolation strictly requires it.

2. Read `.agents/skills/code-review/references/custom-code-style.md` before editing production files under `xllm/`, and apply the same C++ style discipline (including `clang-format` 20.1.6) to new test code.

3. Follow the current test layout and CMake conventions.
   - Read [xllm-test-patterns.md](references/xllm-test-patterns.md) when adding a new test file, new `cc_test`, platform-specific test, or test directory.
   - Use `*_test.cpp` for C++ test files and `*_test.cu` for CUDA source tests.
   - Do not create nested `test/` or `tests/` directories for new unit tests unless the surrounding tree already requires that structure.

4. Wire new C++ tests through CMake with `include(cc_test)` and `cc_test(...)` only when reusing an existing target is not viable.
   - Keep source names relative to the current test directory unless an existing target already uses an absolute source path for a production `.cpp`.
   - Use target names ending in `_test`.
   - Put platform-directory gates in the parent `CMakeLists.txt` when the whole child directory is platform-specific.
   - Use target-level `if(USE_NPU)`, `if(USE_MLU)`, `if(USE_CUDA)`, or generator expressions only when a mixed directory contains both generic and platform-specific tests.

5. Keep tests compact, consolidated, and high-signal.
   - Cover changed behavior missing from existing tests; consolidate related checks into focused cases (or a compact table with `SCOPED_TRACE`) instead of splitting every branch or error path into its own `TEST`.
   - Prefer deterministic inputs, fixed seeds, and small tensors/data structures.
   - Keep helpers file-local in an anonymous namespace unless shared by multiple test files.
   - Use `TEST`/`TEST_F` names that describe behavior clearly.

## Final Validation

Apply to both Python and C++ test changes before finishing:

- Run `git diff --check` for the changed test paths.
- Run `python3 .agents/skills/code-review/scripts/check_test_budget.py` to audit the branch + working-tree diff against `AGENTS.md#test-scope` (consolidate or justify before finishing).
- Search for stale filenames after moving or renaming tests.
- Run the narrowest build/test command available; if blocked, state the exact reason and what was checked instead.

## Common Commands

```bash
rg --files tests/<area>
rg "old_test_name|old_file_name" tests xllm CMakeLists.txt
git diff --check -- tests/<area>
python3 .agents/skills/code-review/scripts/check_test_budget.py
```

### Fast Parallel C++ Test Execution (Inside Build Container)

- Always run builds and C++ tests **inside the build container** with `MAX_JOBS=128 CTEST_PARALLEL=64`.
- Note: `python setup.py test --test-name <target> --device npu` re-runs CMake configure on every invocation and runs CTest **serially** (ignoring `CTEST_PARALLEL`), which is slow when targets spawn many `torch_npu`-loading shards (e.g., `scheduler_test` takes ~138s serial vs ~17s parallel).
- After the CMake build directory (`build/cmake.<arch>-cpython-<pyver>`) has been configured once by `setup.py`, iterate on one or multiple C++ targets in a single incremental build + parallel CTest invocation:

```bash
CMAKE_DIR="build/cmake.linux-aarch64-cpython-312"  # match active Python version
cmake --build "$CMAKE_DIR" -j 128 --target <target1> <target2>

python - << EOF
import os, subprocess, sys
from scripts.build_support.testing import prepare_test_environment

cmake_dir = os.path.abspath("build/cmake.linux-aarch64-cpython-312")
env = prepare_test_environment(os.environ.copy(), cmake_dir)
spec = os.path.join(cmake_dir, "ctest_resource_spec.json")
cmd = [
    "ctest",
    "-L", "^target:(<target1>|<target2>)$",
    "--parallel", os.environ.get("CTEST_PARALLEL", "16"),
    "--output-on-failure",
    "--no-tests=error",
]
if os.path.isfile(spec):
    cmd += ["--resource-spec-file", spec]
sys.exit(subprocess.call(cmd, cwd=cmake_dir, env=env))
EOF
```

- Never invoke raw `cmake`/`ninja` on the host outside the container (missing `TORCH_NPU_PATH` / `CMAKE_PREFIX_PATH` will corrupt `build.ninja`). If CMake cache was invalidated, run `setup.py` once inside the container to restore it.

For full remote validation on the development machine, use the repository AGENTS instructions for SSH, container, build, and test commands.
