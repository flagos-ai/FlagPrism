"""Setuptools integration policy for the bundled FlagPrism components."""

from __future__ import annotations

import os
import shutil
import sys
import sysconfig
from dataclasses import dataclass
from pathlib import Path

_SUPPORTED_BACKENDS = frozenset({
    "all",
    "ascend",
    "mthreads",
    "iluvatar",
    "enflame",
    "nvidia",
    "amd",
    "metax",
    "hcu",
})


def _check_env_flag(name: str, default: str = "") -> bool:
    return os.getenv(name, default).upper() in ("ON", "1", "YES", "TRUE", "Y")


def _flagprism_enabled(default: bool = True) -> bool:
    return _check_env_flag("TRITON_BUILD_FLAGPRISM",
                           "ON" if default else "OFF")


def _is_editable_build() -> bool:
    return any(command in sys.argv
               for command in ("editable_wheel", "develop"))


@dataclass(frozen=True)
class FlagPrismBuildConfig:
    enabled: bool
    relative_root: Path
    root: Path

    @classmethod
    def from_environment(
            cls,
            project_root: Path,
            source_root: Path | None = None) -> "FlagPrismBuildConfig":
        configured_root = os.getenv("FLAGPRISM_SOURCE_DIR", "").strip()
        # The host may already have resolved the override before loading us.
        root = source_root
        if root is None:
            root = (Path(configured_root)
                    if configured_root else Path("third_party") / "FlagPrism")
        if not root.is_absolute():
            root = project_root / root
        root = root.resolve()
        relative_root = Path(os.path.relpath(root, project_root.resolve()))
        return cls(
            enabled=_flagprism_enabled(),
            relative_root=relative_root,
            root=root,
        )

    def validate_sources(self) -> None:
        required = []
        if self.enabled:
            required.extend((
                self.root / "cmake" / "FlagPrism.cmake",
                self.root / "Debugger" / "native" / "CMakeLists.txt",
                self.root / "Debugger" / "python" / "flagtree_debugger" /
                "__init__.py",
                self.root / "Debugger" / "python" / "flagtree_debugger" /
                "language.py",
                self.root / "Debugger" / "python" / "flagtree_debugger" /
                "statement.py",
                self.root / "Profiler" / "CMakeLists.txt",
                self.root / "Profiler" / "python" / "flagtree_profiler" /
                "__init__.py",
            ))
        missing = [
            str(self.relative_root / path.relative_to(self.root))
            for path in required if not path.is_file()
        ]
        if missing:
            raise RuntimeError(
                "FlagPrism sources are missing. Initialize the submodule "
                "with `git submodule update --init --recursive`. Missing: " +
                ", ".join(missing))

    def cmake_args(self, build_lib: str) -> list[str]:
        args = [
            "-DTRITON_BUILD_FLAGPRISM=" + ("ON" if self.enabled else "OFF"),
        ]
        # FLAGPRISM_BACKEND lets a caller route the CMake-side backend
        # selection independently of FLAGTREE_BACKEND (e.g. the NVIDIA-only
        # FLAGPRISM_SOURCE_DIR override path in setup.py), but every ordinary
        # build sets only FLAGTREE_BACKEND; fall back to it so callers don't
        # have to know about a second, near-identical variable. Without this,
        # a plain `FLAGTREE_BACKEND=amd` build never tells the Profiler
        # CMakeLists which backend is active, so it defaults to requiring
        # CUDA/CUPTI and fails with "CUPTI include directory not defined".
        explicit_backend = os.getenv("FLAGPRISM_BACKEND", "").strip().lower()
        flagtree_backend = os.getenv("FLAGTREE_BACKEND", "").strip().lower()
        if explicit_backend:
            backend = explicit_backend
        elif flagtree_backend and (self.enabled
                                   or flagtree_backend in _SUPPORTED_BACKENDS):
            backend = flagtree_backend
        else:
            backend = ""
        if backend:
            args.append("-DFLAGPRISM_BACKEND=" + backend)
        if self.enabled:
            args.extend([
                "-DFLAGPRISM_SOURCE_DIR=" + str(self.root),
                "-DFLAGPRISM_PYTHON_DIR=" + os.path.abspath(build_lib),
                "-DPYTHON_EXTENSION_SUFFIX=" +
                (sysconfig.get_config_var("EXT_SUFFIX") or ".so"),
            ])
        return args

    def prepare_build_tree(self, build_lib: str) -> None:
        build_root = Path(build_lib)
        triton_root = build_root / "triton"
        flagtree_root = build_root / "flagtree"

        # A reused setuptools tree may contain packages from the former split
        # wheels. Remove them before CMake writes the current native outputs.
        for package in ("debugger", "profiler"):
            shutil.rmtree(triton_root / package, ignore_errors=True)
        for package in ("flagtree_debugger", "flagtree_profiler"):
            shutil.rmtree(build_root / package, ignore_errors=True)
        for package in ("debugger", "profiler"):
            shutil.rmtree(flagtree_root / package, ignore_errors=True)
        for module in ("_components.py", "_devtools.py",
                       "_statement_metadata.py"):
            (triton_root / module).unlink(missing_ok=True)
        for module in ("_components", "_devtools", "_statement_metadata"):
            for artifact in (triton_root /
                             "__pycache__").glob(f"{module}.*.pyc"):
                artifact.unlink(missing_ok=True)
        for artifact in (triton_root / "_C").glob("libproton*"):
            artifact.unlink(missing_ok=True)

    def finalize_build_tree(self, build_lib: str) -> None:
        """Remove source-tree artifacts copied after the native build."""
        build_root = Path(build_lib)
        triton_root = build_root / "triton"
        flagtree_root = build_root / "flagtree"

        for package in ("debugger", "profiler"):
            shutil.rmtree(triton_root / package, ignore_errors=True)
        for package in ("flagtree_debugger", "flagtree_profiler"):
            shutil.rmtree(build_root / package, ignore_errors=True)
        for module in ("_components.py", "_devtools.py",
                       "_statement_metadata.py"):
            (triton_root / module).unlink(missing_ok=True)
        for module in ("_components", "_devtools", "_statement_metadata"):
            for artifact in (triton_root /
                             "__pycache__").glob(f"{module}.*.pyc"):
                artifact.unlink(missing_ok=True)

        if not self.enabled:
            shutil.rmtree(flagtree_root / "debugger", ignore_errors=True)
            shutil.rmtree(flagtree_root / "profiler", ignore_errors=True)
            for artifact in (triton_root / "_C").glob("libproton*"):
                artifact.unlink(missing_ok=True)
            return

        for artifact in (triton_root / "_C").glob("libproton*"):
            artifact.unlink(missing_ok=True)

        expected_native = "_native" + (sysconfig.get_config_var("EXT_SUFFIX")
                                       or ".so")
        native_modules = (
            (
                flagtree_root / "debugger" / expected_native,
                self.root / "Debugger" / "python" / "flagtree_debugger" /
                expected_native,
            ),
            (
                flagtree_root / "profiler" / expected_native,
                self.root / "Profiler" / "python" / "flagtree_profiler" /
                expected_native,
            ),
        )
        missing = [
            str(source) for source, _ in native_modules
            if not source.is_file()
        ]
        if missing:
            raise RuntimeError("FlagPrism native modules were not built: " +
                               ", ".join(missing))

        if _is_editable_build():
            # Editable package mappings point at the component source trees,
            # while pip deletes build_lib after creating the editable wheel.
            for source, destination in native_modules:
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
            source, target = native_modules[1]
            sass = source.with_name("_sass.so")
            target_sass = target.with_name(sass.name)
            if sass.is_file():
                shutil.copy2(sass, target_sass)
            else:
                target_sass.unlink(missing_ok=True)
            for component in ("Debugger", "Profiler"):
                name = component.lower()
                destination = (self.root / component / "python" /
                               f"flagtree_{name}" / "_bin")
                for executable in (flagtree_root / name /
                                   "_bin").glob("*-timeline"):
                    destination.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(executable, destination / executable.name)

    def package_dirs(self) -> tuple[tuple[str, str], ...]:
        if not self.enabled:
            return ()
        return (
            (
                "flagtree.debugger",
                str(self.relative_root / "Debugger" / "python" /
                    "flagtree_debugger"),
            ),
            (
                "flagtree.profiler",
                str(self.relative_root / "Profiler" / "python" /
                    "flagtree_profiler"),
            ),
            (
                "flagtree.profiler.hooks",
                str(self.relative_root / "Profiler" / "python" /
                    "flagtree_profiler" / "hooks"),
            ),
        )

    def packages(self) -> tuple[str, ...]:
        return tuple(package for package, _ in self.package_dirs())

    def console_scripts(self) -> list[str]:
        if not self.enabled:
            return []
        return [
            "flagtree-profiler = flagtree.profiler.cli:main",
            "flagtree-profiler-viewer = flagtree.profiler.viewer:main",
        ]


def create_build_config(
        project_root: Path,
        source_root: Path | None = None) -> FlagPrismBuildConfig:
    config = FlagPrismBuildConfig.from_environment(project_root, source_root)
    config.validate_sources()
    return config
