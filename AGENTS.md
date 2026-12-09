# xLLM Coding Agent Instructions

## Directory Structure

```
├── xllm/
|   : main source folder
│   ├── api_service/               # code for api services
│   ├── c_api/                     # code for c api
│   ├── cc_api/                    # code for cc api 
│   ├── core/  
│   │   : xllm core features folder
│   │   ├── common/                
│   │   ├── distributed_runtime/   # code for distributed and pd serving
│   │   ├── framework/             # code for execution orchestration
│   │   ├── kernels/               # adaption for npu kernels adaption
│   │   ├── layers/                # model layers impl
│   │   ├── platform/              # adaption for various platform
│   │   ├── runtime/               # code for worker and executor
│   │   ├── scheduler/             # code for batch and pd scheduler
│   │   └── util/
│   ├── function_call              # code for tool call parser
│   ├── models/                    # models impl
│   ├── parser/                    # parser reasoning
│   ├── processors/                # code for vlm pre-processing
│   ├── proto/                     # communication protocol
│   ├── pybind/                    # code for python bind
|   └── server/                    # xLLM server
├── examples/                      # examples of calling xLLM
├── tools/                         # code for npu time generations
└── xllm.cpp                       # entrypoint of xLLM
```

## Code Style Guide

* Before editing, creating, refactoring, or reviewing any file under `xllm/`, you **MUST** read [custom-code-style.md](.agents/skills/code-review/references/custom-code-style.md).
* The file above is a **required instruction file**, not an optional reference. Do not skip reading it.
* After editing any C++ file, run clang-format 20.1.6 with the repo `.clang-format` on every touched file before finishing. Do not leave formatting for the user to remind you.
* Apply the rules in [custom-code-style.md](.agents/skills/code-review/references/custom-code-style.md) to **both code generation and code review**.
* Follow DDD (Domain Driven Design) principles, and keep the codebase clean and maintainable.
* If [custom-code-style.md](.agents/skills/code-review/references/custom-code-style.md) specifies a rule, that rule takes precedence over the Google C++/Python Style Guide.
* Use the Google C++/Python Style Guide only for cases not specified in [custom-code-style.md](.agents/skills/code-review/references/custom-code-style.md).

## Test Scope

* **Default to 0 new tests, 0 new test files, and 0 new `cc_test` targets.** Add or extend tests only for changed behavior missing from existing coverage. Documentation, formatting, logging, trivial config/flag plumbing, behavior-preserving refactors, and reversible low-impact changes should add **0 new unit tests**. A bug fix normally needs **1** focused regression case that fails before the fix and passes after it (do not fabricate mock-heavy unit tests when a fix can only be verified through hardware or integration runs).
* **Reuse existing test files and targets.** Extend an existing nearby `*_test.cpp` / `test_*.py` file and `cc_test` target whenever one covers the same domain; each new `cc_test` target adds link and CTest overhead. Create a new test file or target only for a new standalone component/model/kernel with no suitable suite or when strict process/platform isolation requires it, and state why in the PR.
* **Routine PR budget: 0-3 net new cases and <= 250 net added lines in `tests/`** (preferring the minimum effective set: 0 over 1, 1 over 3). Parameterized instances (`@pytest.mark.parametrize`, `INSTANTIATE_TEST_SUITE_P`) and table-driven rows count toward this budget. Touching concurrency, cache/resource lifecycle, scheduling, distributed/host transfer, or kernels does **not** automatically exempt a PR — cover those risks with a few targeted boundary cases rather than exhaustive shape/parameter matrices.
* **Consolidate related checks and avoid review-loop bloat.** Do not split one feature into many single-branch or single-assertion `TEST`/`def test_` cases, and do not append a new test case for every code-review comment — extend the PR's existing case or use a compact 2-3 entry table with isolated sub-scopes (`SCOPED_TRACE` / `self.subTest`) so failures remain clear.
* **Test real behavior, and justify any over-budget additions.** Exercise real implementations through observable contracts; avoid copying implementation logic into tests, testing trivial getters/plumbing, or writing mock/monkeypatch-heavy tests that assert internal call ordering. If a PR adds a new test file/`cc_test` target or exceeds the routine budget, list each distinct, non-consolidatable failure mode in the PR description. Do not remove or weaken existing tests merely to stay under budget.
* **Precedence and validation.** This section overrides generic TDD, coverage-maximizing, or one-assertion-per-test skills/habits in this repository. Run affected tests first; broaden validation only for concrete risks, subsequent edits, failures, or CI/user requirements. Apply this scope in both implementation and code review.

## Review Instructions

* For code review tasks, you **MUST** first read [code-review/SKILL.md](.agents/skills/code-review/SKILL.md).
* Then read [custom-code-style.md](.agents/skills/code-review/references/custom-code-style.md) and apply it during the review.
* Review code changes for quality, security, performance, correctness, and maintainability following the project-specific standards.
* Review code changes for DDD (Domain Driven Design) principles, and keep the codebase clean and maintainable.
* Use the review workflow, checklist, severity rules, and output format defined in [code-review/SKILL.md](.agents/skills/code-review/SKILL.md).
* Apply the Google C++/Python Style Guide only when the project-specific style guide does not define the rule.
* Focus the review on the requested diff or changed files. Do not comment on unrelated code.