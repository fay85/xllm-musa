import argparse
import base64
import os
import platform
import shlex
import subprocess
import sys
import sysconfig
from dataclasses import dataclass
from pathlib import Path

from scripts.build_support.env import set_npu_envs
from scripts.build_support.go_toolchain import ensure_go_toolchain
from scripts.logger import logger

_MOONCAKE_DEPENDENCIES_COMMAND = "bash dependencies.sh -y"
_MSGPACK_CXX_REPO_URL_DEFAULT = "https://gitcode.com/msgpack/msgpack-c.git"
_GO_DEFAULT_PROXY = "https://proxy.golang.org,direct"
_MOONCAKE_GO_PROXY = "https://goproxy.cn|https://goproxy.io|direct"


@dataclass(frozen=True)
class _SubmodulePolicy:
    # Empty paths preserves the legacy full-repository submodule check.
    paths: tuple[str, ...] = ()
    # Whether `paths` are checked/updated recursively.
    recursive: bool = True
    # Submodules within `paths` that require recursive checkout when `recursive` is False.
    recursive_paths: tuple[str, ...] = ()
    # Whether `_prepare_submodules_or_exit` auto-runs `git submodule update` on issues.
    auto_update: bool = False


# Submodules built unconditionally across all backends (see third_party/CMakeLists.txt).
_COMMON_SUBMODULES = (
    "third_party/brpc",
    "third_party/cpprestsdk",
    "third_party/etcd_cpp_apiv3",
    "third_party/minja",
    "third_party/Mooncake",
    "third_party/sentencepiece",
    "third_party/smhasher",
    "third_party/spdlog",
    "third_party/xxHash",
)
# Preserved alias for backward compatibility with existing callers/tests.
_MLU_SUBMODULES = _COMMON_SUBMODULES
_DEFAULT_SUBMODULE_POLICY = _SubmodulePolicy()
_SUBMODULE_POLICIES: dict[str, _SubmodulePolicy] = {
    "mlu": _SubmodulePolicy(
        paths=_COMMON_SUBMODULES,
        recursive=True,
        auto_update=True,
    ),
    # MUSA only builds the common C++ third-party set; only Mooncake needs nested
    # submodules (avoiding unused cpprestsdk/{vcpkg,websocketpp} and NPU/CUDA repos).
    "musa": _SubmodulePolicy(
        paths=_COMMON_SUBMODULES,
        recursive=False,
        recursive_paths=("third_party/Mooncake",),
        auto_update=False,
    ),
}


def _b64(s: str) -> str:
    return base64.b64decode(s).decode()


def resolve_compression_level(env_name: str, default: int, *, minimum: int = 0, maximum: int = 9) -> int:
    """Parse an optional bounded integer compression level from the environment."""
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return default
    try:
        level = int(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; falling back to compresslevel=%d", env_name, raw, default)
        return default
    return max(minimum, min(maximum, level))


# get cpu architecture
def get_cpu_arch() -> str:
    arch = platform.machine()
    if "x86" in arch or "amd64" in arch:
        return "x86"
    elif "arm" in arch or "aarch64" in arch:
        return "arm"
    else:
        raise ValueError(f"❌ Unsupported architecture: {arch}")


def get_ascend_platform() -> str:
    if not hasattr(get_ascend_platform, "_cached_platform"):
        set_npu_envs()
        soc_env = os.environ.get("SOC_VERSION", "").strip().upper()
        if soc_env:
            soc_name = soc_env
        else:
            import acl

            acl.init()
            soc_name = acl.get_soc_name().upper()
        if _b64("OTEwQg==") in soc_name:
            platform = "a2"
        elif _b64("QVNDRU5EOTEwXzkz") in soc_name or _b64("OTEwQw==") in soc_name:
            platform = "a3"
        elif _b64("QVNDRU5EOTUw") in soc_name:
            platform = "a5"
        elif _b64("OTEw") in soc_name:
            platform = "a2"
        else:
            raise ValueError(f"Unsupported Ascend SoC for TileLang wheel: {soc_name}")
        if soc_env:
            logger.info("Detected Ascend platform %s from SOC_VERSION=%s", platform, soc_name)
        get_ascend_platform._cached_platform = platform
    return get_ascend_platform._cached_platform


# get device type
def get_device_type() -> str:
    import torch

    if torch.cuda.is_available():
        try:
            from torch.utils.cpp_extension import HIP_HOME

            if HIP_HOME and "dtk" in HIP_HOME.lower():
                return "dcu"
        except Exception:
            pass

    if torch.cuda.is_available():
        try:
            import ixformer

            return "ilu"
        except ImportError:
            return "cuda"

    try:
        import torch_musa

        if torch.musa.is_available():
            return "musa"
    except ImportError:
        pass

    try:
        import torch_mlu

        if torch.mlu.is_available():
            return "mlu"
    except ImportError:
        pass

    try:
        import torch_npu

        if torch.npu.is_available():
            return "npu"
    except ImportError:
        pass

    logger.error("❌ Unsupported device type, please check what device you are using.")
    exit(1)


def get_base_dir() -> str:
    helper_path = Path(__file__).resolve()
    for parent in helper_path.parents:
        if all((parent / marker).exists() for marker in ("setup.py", "version.txt", "CMakeLists.txt")):
            return str(parent)

    fallback_index = min(2, len(helper_path.parents) - 1)
    return str(helper_path.parents[fallback_index])


def _join_path(*paths: str) -> str:
    return os.path.join(get_base_dir(), *paths)


# return the python version as a string like "310" or "311" etc
def get_python_version() -> str:
    return sysconfig.get_python_version().replace(".", "")


def get_torch_version(device: str) -> str | None:
    try:
        import torch

        if device == "cuda":
            return torch.__version__
        return torch.__version__.split("+")[0]
    except ImportError:
        return None


def get_torch_cmake_prefix_path() -> str:
    import torch

    return torch.utils.cmake_prefix_path


def get_version() -> str:
    # first read from environment variable
    version: str | None = os.getenv("XLLM_VERSION")
    if not version:
        # then read from version file
        with open(_join_path("version.txt")) as f:
            version = f.read().strip()

    # strip the leading 'v' if present
    if version and version.startswith("v"):
        version = version[1:]

    if not version:
        raise RuntimeError("❌ Unable to find version string.")

    version_suffix = os.getenv("XLLM_VERSION_SUFFIX")
    if version_suffix:
        version += version_suffix
    return version


def read_readme() -> str:
    p = _join_path("README.md")
    if os.path.isfile(p):
        return open(p, encoding="utf-8").read()
    else:
        return ""


def get_cmake_dir() -> str:
    plat_name = sysconfig.get_platform()
    python_version = get_python_version()
    dir_name = f"cmake.{plat_name}-{sys.implementation.name}-{python_version}"
    cmake_dir = os.path.join(get_base_dir(), "build", dir_name)
    os.makedirs(cmake_dir, exist_ok=True)
    return cmake_dir


def check_and_install_pre_commit() -> None:
    # check if .git is a directory
    if not os.path.isdir(".git"):
        return

    if not os.path.exists(".git/hooks/pre-commit"):
        ok, _, _ = _run_command(["pre-commit", "install"], check=True)
        if not ok:
            logger.error("❌ Run 'pre-commit install' failed. Please install pre-commit: pip install pre-commit")
            exit(1)


def _run_command(
    args: list[str],
    cwd: str | None = None,
    check: bool = True,
    input_text: str | None = None,
    passthrough_output: bool = False,
) -> tuple[bool, str, str]:
    try:
        if passthrough_output:
            result = subprocess.run(
                args,
                cwd=cwd,
                check=False,
                input=input_text,
                text=True,
            )
        else:
            result = subprocess.run(
                args,
                cwd=cwd,
                check=False,
                input=input_text,
                capture_output=True,
                text=True,
            )
    except OSError as e:
        return False, "", str(e)

    if passthrough_output:
        if check and result.returncode != 0:
            return False, "", f"exit code {result.returncode}"
        return result.returncode == 0, "", ""

    if check and result.returncode != 0:
        return False, result.stdout.strip(), (result.stderr or result.stdout).strip()

    return result.returncode == 0, result.stdout.strip(), (result.stderr or "").strip()


def _print_manual_check_commands(commands: list[str]) -> None:
    logger.info("🔎 You can run these commands to inspect manually:")
    for cmd in commands:
        logger.info(f"   {cmd}")


def _run_shell_command(
    command: str,
    cwd: str | None = None,
    check: bool = True,
    passthrough_output: bool = False,
) -> bool:
    ok, _, err = _run_command(
        shlex.split(command),
        cwd=cwd,
        check=check,
        passthrough_output=passthrough_output,
    )
    if not ok:
        logger.error(f"❌ Run shell command '{command}' failed: {err}")
        return False
    return True


def _run_git_command(repo_root: str, args: list[str]) -> tuple[bool, str]:
    ok, output, err = _run_command(["git"] + args, cwd=repo_root, check=True)
    if not ok and "No such file or directory" in err:
        logger.error(f"❌ Failed to run git command in {repo_root}: git {' '.join(args)}")
        logger.error(f"   {err}")
        return False, ""
    if not ok:
        logger.error(f"❌ Git command failed in {repo_root}: git {' '.join(args)}")
        if err:
            logger.error(f"   {err}")
        return False, ""
    return True, output


def _normalize_device(device: str) -> str:
    return device.strip().lower()


def _get_submodule_policy(device: str) -> _SubmodulePolicy:
    return _SUBMODULE_POLICIES.get(_normalize_device(device), _DEFAULT_SUBMODULE_POLICY)


def _split_policy_paths(policy: _SubmodulePolicy) -> tuple[tuple[str, ...], tuple[str, ...]]:
    recursive_set = set(policy.recursive_paths)
    top_paths = tuple(path for path in policy.paths if path not in recursive_set)
    return top_paths, policy.recursive_paths


def _get_submodule_update_commands(policy: _SubmodulePolicy, *, force: bool = False) -> list[list[str]]:
    force_args = ["--force"] if force else []
    if policy.recursive:
        path_args = ["--", *policy.paths] if policy.paths else []
        return [["git", "submodule", "update", "--init", "--recursive", *force_args, *path_args]]

    top_paths, recursive_paths = _split_policy_paths(policy)
    if not top_paths and not recursive_paths:
        return [["git", "submodule", "update", "--init", *force_args]]

    commands: list[list[str]] = []
    if top_paths:
        commands.append(["git", "submodule", "update", "--init", *force_args, "--", *top_paths])
    if recursive_paths:
        commands.append(["git", "submodule", "update", "--init", "--recursive", *force_args, "--", *recursive_paths])
    return commands


def _collect_submodule_init_issues(
    repo_root: str,
    paths: tuple[str, ...],
    *,
    recursive: bool = True,
) -> dict[str, str]:
    path_args = ["--", *paths] if paths else []
    recursive_args = ["--recursive"] if recursive else []
    status = ["submodule", "status", *recursive_args, *path_args]
    ok, output = _run_git_command(repo_root, status)
    if not ok:
        logger.error("❌ Failed to inspect submodule status.")
        _print_manual_check_commands(
            [
                f"cd {shlex.quote(repo_root)}",
                shlex.join(["git", *status]),
                shlex.join(["git", "submodule", "update", "--init", *recursive_args, *path_args]),
            ]
        )
        exit(1)

    issues: dict[str, str] = {}
    for line in output.splitlines():
        if not line:
            continue
        state = line[0]
        content = line[1:].strip()
        parts = content.split()
        if len(parts) < 2:
            continue
        path = parts[1]
        commit = parts[0]

        # CMake initializes the pinned libzmq only for source builds. Offline
        # libraries and builds without ZMQ need no checkout.
        if state == "-" and path == "third_party/libzmq":
            continue
        if state == "-":
            issues[path] = f"uninitialized (expected commit starts with {commit})"
        elif state == "+":
            issues[path] = f"commit mismatch (checked-out commit starts with {commit})"
        elif state == "U":
            issues[path] = "merge conflict"

    return issues


def _collect_policy_submodule_issues(repo_root: str, policy: _SubmodulePolicy) -> dict[str, str]:
    if policy.recursive:
        return _collect_submodule_init_issues(repo_root, policy.paths, recursive=True)

    top_paths, recursive_paths = _split_policy_paths(policy)
    if not top_paths and not recursive_paths:
        return _collect_submodule_init_issues(repo_root, (), recursive=False)

    issues: dict[str, str] = {}
    if top_paths:
        issues.update(_collect_submodule_init_issues(repo_root, top_paths, recursive=False))
    if recursive_paths:
        issues.update(_collect_submodule_init_issues(repo_root, recursive_paths, recursive=True))
    return issues


def _is_dependency_installed(candidate_files: list[str]) -> bool:
    """Return whether any distribution-specific dependency marker exists."""
    normalized_candidates = [os.path.abspath(os.path.expanduser(file_path)) for file_path in candidate_files]
    return any(os.path.isfile(file_path) for file_path in normalized_candidates)


def _get_yalantinglibs_prefix() -> str:
    return "/usr/local"


def _get_mooncake_source_dir(script_path: str) -> str:
    return os.path.join(script_path, "third_party", "Mooncake")


def _get_mooncake_go_version(mooncake_source_dir: str) -> str | None:
    dependencies_script = os.path.join(mooncake_source_dir, "dependencies.sh")
    try:
        with open(dependencies_script, encoding="utf-8") as script_file:
            for line in script_file:
                key, separator, value = line.strip().partition("=")
                if separator and key == "GOVER":
                    return value.strip("\"'")
    except OSError as error:
        logger.error(f"❌ Failed to read Mooncake Go version from {dependencies_script}: {error}")
    return None


def _export_mooncake_go_proxy() -> None:
    if os.environ.get("GOPROXY"):
        return

    ok, go_proxy, error = _run_command(["go", "env", "GOPROXY"], check=False)
    if not ok:
        logger.error(f"Failed to read Mooncake Go proxy configuration: {error}")
        exit(1)
    if go_proxy and go_proxy != _GO_DEFAULT_PROXY:
        return

    os.environ["GOPROXY"] = _MOONCAKE_GO_PROXY
    logger.info(f"Export Mooncake GOPROXY to environment: {_MOONCAKE_GO_PROXY}")


def _ensure_git_safe_directory_or_exit(directory: str) -> None:
    safe_directory = os.path.realpath(directory)
    _, configured_directories, _ = _run_command(
        ["git", "config", "--global", "--get-all", "safe.directory"],
        check=False,
    )
    if safe_directory in configured_directories.splitlines():
        return

    ok, _, error = _run_command(
        ["git", "config", "--global", "--add", "safe.directory", safe_directory],
        check=True,
    )
    if not ok:
        logger.error(f"❌ Failed to add Git safe.directory for Mooncake: {safe_directory}")
        if error:
            logger.error(f"   {error}")
        exit(1)


def _get_required_dependency_files() -> dict[str, list[str]]:
    install_prefix = _get_yalantinglibs_prefix()
    library_dirs = [
        "/usr/lib",
        "/usr/lib64",
        "/usr/local/lib",
        "/usr/local/lib64",
    ]
    multiarch = sysconfig.get_config_var("MULTIARCH")
    if multiarch:
        library_dirs.extend(
            [
                os.path.join("/usr/lib", multiarch),
                os.path.join("/usr/local/lib", multiarch),
            ]
        )

    # msgpack-cxx is only needed for optional Mooncake Conductor/KV Events.
    # Explicit --deps still invokes the full SDK dependency installer.
    return {
        "yalantinglibs": [
            os.path.join(
                install_prefix,
                "lib",
                "cmake",
                "yalantinglibs",
                "config.cmake",
            ),
        ],
        "zstd-header": [
            "/usr/include/zstd.h",
            "/usr/local/include/zstd.h",
        ],
        "zstd-library": [os.path.join(path, "libzstd.so") for path in library_dirs],
        "liburing-header": [
            "/usr/include/liburing.h",
            "/usr/local/include/liburing.h",
        ],
        "liburing-library": [os.path.join(path, "liburing.so") for path in library_dirs],
        "xxhash-header": [
            "/usr/include/xxhash.h",
            "/usr/local/include/xxhash.h",
        ],
        "xxhash-library": [os.path.join(path, "libxxhash.so") for path in library_dirs],
    }


def _collect_missing_dependencies(
    dependency_files: dict[str, list[str]],
) -> dict[str, list[str]]:
    missing: dict[str, list[str]] = {}
    for name, candidate_files in dependency_files.items():
        normalized_candidates = [os.path.abspath(os.path.expanduser(file_path)) for file_path in candidate_files]
        if not _is_dependency_installed(normalized_candidates):
            missing[name] = normalized_candidates
    return missing


def _export_cmake_prefix_paths(prefix_paths: list[str]) -> None:
    existing = os.environ.get("CMAKE_PREFIX_PATH", "")
    merged_paths: list[str] = []

    for path in existing.split(os.pathsep):
        if not path:
            continue
        normalized_path = os.path.abspath(os.path.expanduser(path))
        if normalized_path and normalized_path not in merged_paths:
            merged_paths.append(normalized_path)

    for path in prefix_paths:
        if not path:
            continue
        normalized_path = os.path.abspath(os.path.expanduser(path))
        if normalized_path and normalized_path not in merged_paths:
            merged_paths.append(normalized_path)

    if not merged_paths:
        return

    os.environ["CMAKE_PREFIX_PATH"] = os.pathsep.join(merged_paths)
    logger.info(f"✅ Export CMAKE_PREFIX_PATH to environment: {os.environ['CMAKE_PREFIX_PATH']}")


def _mooncake_dependency_manual_commands(mooncake_source_dir: str) -> list[str]:
    # Keep a caller-provided repository URL out of build logs. The shell
    # expansion resolves the environment value when the command is run.
    repo_url_fallback = _MSGPACK_CXX_REPO_URL_DEFAULT
    return [
        f"cd {shlex.quote(mooncake_source_dir)}",
        f'MSGPACK_CXX_REPO_URL="${{MSGPACK_CXX_REPO_URL:-{repo_url_fallback}}}" {_MOONCAKE_DEPENDENCIES_COMMAND}',
    ]


def _run_dependencies_script_or_exit(script_path: str) -> None:
    mooncake_source_dir = _get_mooncake_source_dir(script_path)
    if not os.environ.get("MSGPACK_CXX_REPO_URL"):
        os.environ["MSGPACK_CXX_REPO_URL"] = _MSGPACK_CXX_REPO_URL_DEFAULT
    if not _run_shell_command(
        _MOONCAKE_DEPENDENCIES_COMMAND,
        cwd=mooncake_source_dir,
        passthrough_output=True,
    ):
        logger.error(f"❌ Run shell command '{_MOONCAKE_DEPENDENCIES_COMMAND}' failed!")
        _print_manual_check_commands(_mooncake_dependency_manual_commands(mooncake_source_dir))
        exit(1)


def sync_submodules(repo_root: str, device: str, *, force: bool = False, dry_run: bool = False) -> list[list[str]]:
    normalized_device = _normalize_device(device)
    policy = _get_submodule_policy(normalized_device)
    commands = _get_submodule_update_commands(policy, force=force)
    device_label = normalized_device.upper() or "DEFAULT"
    for command in commands:
        if dry_run:
            print(shlex.join(command))
            continue
        logger.info("Syncing %s submodules: %s", device_label, shlex.join(command))
        ok, _, error = _run_command(command, cwd=repo_root, passthrough_output=True)
        if not ok:
            logger.error("%s submodule update failed: %s", device_label, error)
            exit(1)
    return commands


def _prepare_submodules_or_exit(repo_root: str, device: str) -> None:
    normalized_device = _normalize_device(device)
    policy = _get_submodule_policy(normalized_device)
    issues = _collect_policy_submodule_issues(repo_root, policy)
    if not issues:
        return

    if policy.auto_update:
        sync_submodules(repo_root, normalized_device)
        issues = _collect_policy_submodule_issues(repo_root, policy)
    if issues:
        logger.error("❌ Submodule commit check failed. Repositories not correctly initialized:")
        for path in sorted(issues):
            logger.error("   - %s: %s", path, issues[path])
        logger.error("Please align submodules and try again:")
        if policy.recursive:
            logger.error("   git submodule update --init --recursive [-f|--force]")
        else:
            for command in _get_submodule_update_commands(policy):
                logger.error("   %s", shlex.join(command))
            logger.error(
                "Or run: python3 -m scripts.build_support.utils --sync-submodules --device %s [--force]",
                normalized_device,
            )
        exit(1)


def _ensure_prebuild_dependencies_installed(
    script_path: str,
    force_install: bool = False,
) -> None:
    mooncake_source_dir = _get_mooncake_source_dir(script_path)
    dependency_files = _get_required_dependency_files()
    # Mooncake v0.3.14 provides YLT during CMake configuration.
    if os.path.isfile(os.path.join(mooncake_source_dir, "mooncake-common", "FindYLT.cmake")):
        dependency_files.pop("yalantinglibs", None)
    missing_dependencies = _collect_missing_dependencies(dependency_files)
    required_go_version = _get_mooncake_go_version(mooncake_source_dir)
    if required_go_version is None:
        logger.error("Failed to determine the required Mooncake Go version")
        exit(1)
    try:
        # Select Go before dependencies.sh, so its installer never overlays the image's Go.
        ensure_go_toolchain(required_go_version)
    except (OSError, ValueError, RuntimeError) as error:
        logger.error(f"Failed to prepare Mooncake Go {required_go_version}: {error}")
        exit(1)

    if force_install or missing_dependencies:
        if force_install:
            logger.info("ℹ️ Forcing Mooncake dependency installation because --deps was specified.")
        else:
            logger.info(
                f"ℹ️ Missing third-party dependencies: {', '.join(sorted(missing_dependencies))}. Running dependencies.sh ..."
            )
        _run_dependencies_script_or_exit(script_path)

        missing_dependencies = _collect_missing_dependencies(dependency_files)
        if missing_dependencies:
            logger.error("❌ Some third-party dependencies are still missing after running dependencies.sh:")
            manual_commands = _mooncake_dependency_manual_commands(mooncake_source_dir)
            for name in sorted(missing_dependencies):
                logger.error(f"   - {name}")
                for file_path in missing_dependencies[name]:
                    logger.error(f"     missing file: {file_path}")
                    manual_commands.append(f"test -f {file_path}")
            _print_manual_check_commands(manual_commands)
            exit(1)

    _export_mooncake_go_proxy()
    _export_cmake_prefix_paths([_get_yalantinglibs_prefix()])


def _get_cmake_cache_path() -> str:
    plat_name = sysconfig.get_platform()
    dir_name = f"cmake.{plat_name}-{sys.implementation.name}-{get_python_version()}"
    return os.path.join(get_base_dir(), "build", dir_name, "CMakeCache.txt")


def _xllm_ops_vendor_name(opp_root: str) -> str:
    """Return the xllm_ops vendor directory installed under ``opp_root``.

    CMakeLists.txt writes the git marker to ``vendors/xllm`` unless the
    DeepSeekV4 / CANN 9.0 tree ``vendors/custom_xllm_math/op_api/include/aclnnop``
    is present. Callers must use this probe instead of a fixed directory name.
    """
    custom_headers = os.path.join(opp_root, "vendors", "custom_xllm_math", "op_api", "include", "aclnnop")
    if os.path.isdir(custom_headers):
        return "custom_xllm_math"
    return "xllm"


def _get_xllm_ops_marker_path() -> str:
    opp_root = os.getenv("ASCEND_OPP_PATH")
    if not opp_root:
        logger.error("ASCEND_OPP_PATH is not initialized for NPU build.")
        _print_manual_check_commands(["echo $ASCEND_OPP_PATH"])
        exit(1)

    opp_root = os.path.abspath(os.path.expanduser(opp_root))
    # The marker must be read from the same vendor directory CMakeLists.txt writes
    # it to; otherwise the incremental-build cache never hits.
    vendor = _xllm_ops_vendor_name(opp_root)
    return os.path.join(opp_root, "vendors", vendor, ".xllm_ops_git_head")


def _clear_xllm_ops_cache_git_head(cache_path: str) -> bool:
    if not os.path.isfile(cache_path):
        return False

    cache_prefix = "XLLM_OPS_GIT_HEAD_CACHED:"
    with open(cache_path, encoding="utf-8") as cache_file:
        old_lines = cache_file.readlines()

    new_lines = [line for line in old_lines if not line.startswith(cache_prefix)]
    if new_lines == old_lines:
        return False

    temp_file_path = f"{cache_path}.tmp"
    with open(temp_file_path, "w", encoding="utf-8") as cache_file:
        cache_file.writelines(new_lines)
    os.replace(temp_file_path, cache_path)
    return True


def _get_xllm_ops_source_git_head() -> str | None:
    repo_root = _join_path("third_party", "xllm_ops")
    ok, output, err = _run_command(
        ["git", "-c", f"safe.directory={repo_root}", "rev-parse", "HEAD"],
        cwd=repo_root,
        check=True,
    )
    if ok:
        return output.strip() or None
    logger.error(f"❌ Failed to get git HEAD for {repo_root}.")
    if err:
        logger.error(f"   {err}")
    return None


def _read_version_info(file_path: str) -> str | None:
    if not os.path.isfile(file_path):
        return None

    with open(file_path, encoding="utf-8") as version_info:
        for line in version_info:
            if line.startswith("Version="):
                version = line.split("=", 1)[1].strip()
                return version or None
    return None


def _get_cann_version_info(cann_root: str | None = None) -> tuple[str, str | None]:
    """Return ``compiler/version.info`` and its full ``Version=`` value.

    ``cann_root`` is the toolkit root, such as ``ASCEND_HOME_PATH``. When it is
    omitted, derive that root from the installed xllm_ops marker under ``opp/vendors``.
    """
    if not cann_root:
        marker_path = _get_xllm_ops_marker_path()
        opp_root = os.path.dirname(os.path.dirname(os.path.dirname(marker_path)))
        cann_root = os.path.dirname(opp_root)
    version_info_path = os.path.join(cann_root, "compiler", "version.info")
    return version_info_path, _read_version_info(version_info_path)


def _parse_major_minor_version(version: str) -> tuple[int, int] | None:
    version_parts = version.strip().split(".")
    if len(version_parts) < 2:
        return None

    try:
        return int(version_parts[0]), int(version_parts[1])
    except ValueError:
        return None


def _ensure_xllm_ops_rebuild_state(device: str) -> None:
    if device != "npu":
        return

    set_npu_envs()
    source_git_head = _get_xllm_ops_source_git_head()
    if source_git_head is None:
        logger.error("❌ Failed to determine third_party/xllm_ops git HEAD.")
        _print_manual_check_commands([f"git -C {_join_path('third_party', 'xllm_ops')} rev-parse HEAD"])
        exit(1)

    marker_path = _get_xllm_ops_marker_path()
    installed_git_head = None
    if os.path.isfile(marker_path):
        with open(marker_path, encoding="utf-8") as marker_file:
            installed_git_head = marker_file.readline().strip() or None
    if installed_git_head == source_git_head:
        os.environ["XLLM_OPS_GIT_HEAD_CACHED"] = source_git_head
        logger.info(f"✅ xllm_ops is already installed in {os.path.dirname(marker_path)} with a matching git HEAD.")
        return

    os.environ.pop("XLLM_OPS_GIT_HEAD_CACHED", None)
    if _clear_xllm_ops_cache_git_head(_get_cmake_cache_path()):
        logger.info("✅ Cleared XLLM_OPS_GIT_HEAD_CACHED from CMake cache to trigger xllm_ops rebuild.")

    if installed_git_head is None:
        logger.info(f"ℹ️ xllm_ops marker not found at {marker_path}. A rebuild is required.")
    else:
        logger.info("ℹ️ Installed xllm_ops marker does not match third_party/xllm_ops HEAD. A rebuild is required.")
        logger.info(f"   installed git HEAD: {installed_git_head}")
        logger.info(f"   source git HEAD:    {source_git_head}")

    version_info_path, cann_version = _get_cann_version_info()
    if cann_version is None:
        logger.error("❌ Cannot find CANN version.info. xllm_ops compilation requires CANN 8.5.")
        _print_manual_check_commands([f"test -f {version_info_path}"])
        exit(1)

    parsed_version = _parse_major_minor_version(cann_version)
    if parsed_version is None:
        logger.error(f"❌ Failed to parse CANN version from {version_info_path}: {cann_version}")
        exit(1)

    if parsed_version < (8, 5):
        logger.error(
            f"❌ xllm_ops compilation requires CANN 8.5 or higher, but detected {cann_version} "
            f"from {version_info_path},"
            f"please use the latest image."
        )
        exit(1)


def _ensure_openeuler_arm_linker_dependencies() -> None:
    """Provision the linker inputs used by Folly and FFmpeg on openEuler ARM."""
    compiler = shlex.split(os.environ.get("CXX") or "c++")
    libraries = {"libunwind.so": "libunwind-devel", "libatomic.so": "libatomic"}

    def missing_libraries() -> list[str]:
        missing = []
        for library in libraries:
            ok, path, error = _run_command([*compiler, f"-print-file-name={library}"])
            if not ok:
                raise RuntimeError(f"Failed to query {library} with the C++ compiler: {error}")
            if path == library or not os.path.isfile(path):
                missing.append(library)
        return missing

    missing = missing_libraries()
    if not missing:
        return
    install = ["dnf", "install", "-y", *(libraries[library] for library in missing)]
    if os.geteuid() != 0:
        raise RuntimeError(f"Missing linker inputs: {', '.join(missing)}. Install with: sudo {shlex.join(install)}")
    logger.info("Installing openEuler ARM linker dependencies: %s", ", ".join(missing))
    ok, _, error = _run_command(install, passthrough_output=True)
    if not ok:
        raise RuntimeError(f"Failed to install linker dependencies with {shlex.join(install)}: {error}")
    missing = missing_libraries()
    if missing:
        raise RuntimeError(f"Linker inputs still missing after installation: {', '.join(missing)}")


def pre_build(device: str, force_dependencies: bool = False) -> None:
    script_path = get_base_dir()

    _ensure_git_safe_directory_or_exit(_get_mooncake_source_dir(script_path))
    _prepare_submodules_or_exit(script_path, device)
    if device == "npu" and platform.system() == "Linux" and get_cpu_arch() == "arm":
        if platform.freedesktop_os_release().get("ID", "").lower() == "openeuler":
            _ensure_openeuler_arm_linker_dependencies()
    _ensure_prebuild_dependencies_installed(script_path, force_install=force_dependencies)
    _ensure_xllm_ops_rebuild_state(device)


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="xLLM build support utilities.")
    parser.add_argument(
        "--sync-submodules",
        action="store_true",
        help="Initialize/update only the submodules required by --device.",
    )
    parser.add_argument("--device", help="Target backend device (e.g. musa, mlu, npu, cuda).")
    parser.add_argument("--force", action="store_true", help="Pass --force to git submodule update.")
    parser.add_argument("--dry-run", action="store_true", help="Print git submodule commands without running them.")
    args = parser.parse_args(argv)
    if args.sync_submodules:
        if not args.device or not args.device.strip():
            parser.error("--device is required with --sync-submodules")
        sync_submodules(get_base_dir(), args.device, force=args.force, dry_run=args.dry_run)
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
