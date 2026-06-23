#!/usr/bin/env bash
# Apply MUSA-specific build patches to third-party submodules.
#
# These patches live as uncommitted edits in the submodule worktrees
# of the original xllm-git-master tree. They are required for the
# MUSA build to succeed:
#   - etcd_cpp_apiv3: bump cmake_minimum_required from 3.3 to 3.5 so
#     modern CMake (>= 4.0) accepts the project.
#   - smhasher: bump cmake_minimum_required to 3.5 and add
#     "-Wno-register" for MCC (the MUSA C++ compiler emits warnings on
#     the deprecated "register" keyword used in this hash library).
#
# Run after `git submodule update --init --recursive`. The script is
# idempotent: it skips patches that are already applied.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PATCH_DIR="${SCRIPT_DIR}/patches"

apply_patch() {
  local submodule_path="$1"
  local patch_file="$2"
  local abs_submodule="${REPO_ROOT}/${submodule_path}"
  local abs_patch="${PATCH_DIR}/${patch_file}"

  if [[ ! -d "${abs_submodule}/.git" && ! -f "${abs_submodule}/.git" ]]; then
    echo "[skip] ${submodule_path}: submodule not initialised (run git submodule update --init --recursive)"
    return
  fi
  if [[ ! -f "${abs_patch}" ]]; then
    echo "[error] missing patch: ${abs_patch}" >&2
    return 1
  fi

  if ( cd "${abs_submodule}" && git apply --reverse --check "${abs_patch}" >/dev/null 2>&1 ); then
    echo "[ok]    ${submodule_path}: ${patch_file} already applied"
    return
  fi

  if ( cd "${abs_submodule}" && git apply --check "${abs_patch}" >/dev/null 2>&1 ); then
    ( cd "${abs_submodule}" && git apply "${abs_patch}" )
    echo "[apply] ${submodule_path}: ${patch_file}"
  else
    echo "[error] ${submodule_path}: ${patch_file} does not apply cleanly" >&2
    return 1
  fi
}

apply_patch "third_party/etcd_cpp_apiv3" "etcd_cpp_apiv3-cmake-min-3.5.patch"
apply_patch "third_party/smhasher"       "smhasher-musa-build.patch"

echo "All MUSA submodule patches applied."
