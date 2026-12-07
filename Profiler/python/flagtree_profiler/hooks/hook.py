from triton.compiler import LazyDict
from abc import abstractmethod
from typing import Dict, Any, Optional
from collections import defaultdict
from math import prod
import sys
import triton.knobs as knobs
from flagtree import _flagprism

RecordingHook = getattr(_flagprism, "RecordingHook", object)


class RecordingAllocator(RecordingHook):
    """Validate the compiled scratch layout and allocate from the same recording session."""

    def allocate_for_launch(self, metadata, function, grid, stream):
        mode = getattr(metadata, "instrumentation_mode", None)
        if not mode or getattr(self, "recording_mode", None) != mode:
            raise RuntimeError(
                "This kernel requires an active FlagPrism allocator for its compiled recording mode"
            )
        size = metadata.profile_scratch_size
        alignment = metadata.profile_scratch_align
        num_ctas = getattr(metadata, "num_ctas", 1)
        self.validate_launch(function=function,
                             grid=grid,
                             scratch_size=size,
                             alignment=alignment,
                             num_ctas=num_ctas,
                             stream=stream)
        return self(prod(grid) * num_ctas * size, alignment, stream)


class Hook:
    priority: int = 0

    @abstractmethod
    def init_handle(self, module: Any, function: Any, name: str,
                    metadata_group: Dict[str, str],
                    hash: str) -> None:  # noqa: D401
        raise NotImplementedError

    @abstractmethod
    def enter(self, metadata: LazyDict) -> None:
        raise NotImplementedError

    @abstractmethod
    def exit(self, metadata: LazyDict) -> None:
        raise NotImplementedError

    def abort_enter(self, metadata: LazyDict, error: BaseException) -> None:
        """Release a successful enter when a later hook rejects the launch."""
        self.exit(metadata)

    @abstractmethod
    def activate(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def deactivate(self) -> None:
        raise NotImplementedError


class HookManager:
    # active hooks
    active_hooks: list[Hook] = []
    # session_id -> (hook_type -> active)
    session_hooks: Dict[int,
                        Dict[Hook,
                             bool]] = defaultdict(lambda: defaultdict(bool))

    @staticmethod
    def init_handle(module: Any, function: Any, name: str,
                    metadata_group: Dict[str, str], hash: str) -> None:
        for hook in HookManager.active_hooks:
            hook.init_handle(module, function, name, metadata_group, hash)

    @staticmethod
    def enter(metadata: LazyDict) -> None:
        entered = []
        try:
            for hook in tuple(HookManager.active_hooks):
                hook.enter(metadata)
                entered.append(hook)
        except BaseException as error:
            for hook in reversed(entered):
                try:
                    hook.abort_enter(metadata, error)
                except BaseException as cleanup_error:
                    if hasattr(error, "add_note"):
                        error.add_note(
                            f"{type(hook).__name__} rollback failed: {cleanup_error}"
                        )
                    else:
                        print(
                            f"{type(hook).__name__} rollback failed: {cleanup_error}",
                            file=sys.stderr)
            raise

    @staticmethod
    def exit(metadata: LazyDict) -> None:
        # It's important to reverse the order of hooks so that we keep the first in last out order
        for hook in reversed(HookManager.active_hooks):
            hook.exit(metadata)

    @staticmethod
    def activate(session: Optional[int] = None) -> None:
        if session is None:
            sessions = HookManager.session_hooks.keys()
        else:
            sessions = [session]

        for session in sessions:
            for hook in HookManager.session_hooks.get(session, {}):
                if hook not in HookManager.active_hooks:
                    hook.activate()
                    HookManager.active_hooks.append(hook)
                HookManager.session_hooks[session][hook] = True
        # Sort active_hooks by priority
        HookManager.active_hooks.sort(key=lambda x: x.priority, reverse=True)

    @staticmethod
    def deactivate(session: Optional[int] = None) -> None:
        if session is None:
            sessions = HookManager.session_hooks.keys()
        else:
            sessions = [session]

        deactivated_hooks = set()
        for session in sessions:
            for hook in HookManager.session_hooks.get(session, {}):
                if hook in HookManager.active_hooks:
                    deactivated_hooks.add(hook)
                HookManager.session_hooks[session][hook] = False

        # Check if any other sessions rely on this hook
        for hook in deactivated_hooks:
            if not any(
                    session_hooks.get(hook, False)
                    for session_hooks in HookManager.session_hooks.values()):
                hook.deactivate()
                HookManager.active_hooks.remove(hook)

    @staticmethod
    def register(hook: Hook, session: int) -> None:
        HookManager.session_hooks[session][hook] = True
        if hook not in HookManager.active_hooks:
            hook.activate()
            HookManager.active_hooks.append(hook)
        # Sort active_hooks by priority
        HookManager.active_hooks.sort(key=lambda x: x.priority, reverse=True)

        # Register the heads
        knobs.runtime.kernel_load_end_hook.add(HookManager.init_handle)
        knobs.runtime.launch_enter_hook.add(HookManager.enter)
        knobs.runtime.launch_exit_hook.add(HookManager.exit)

    @staticmethod
    def unregister(session: Optional[int] = None) -> None:
        if session is not None and session not in HookManager.session_hooks:
            return
        if session is None:
            removed = list(HookManager.active_hooks)
            HookManager.session_hooks.clear()
        else:
            popped = HookManager.session_hooks.pop(session)
            removed = [
                hook for hook, active in popped.items() if active and not any(
                    hooks.get(hook, False)
                    for hooks in HookManager.session_hooks.values())
            ]
        errors = []
        for hook in removed:
            try:
                hook.deactivate()
            except Exception as error:
                errors.append(error)
            finally:
                if hook in HookManager.active_hooks:
                    HookManager.active_hooks.remove(hook)
        if not HookManager.active_hooks:
            for dispatcher, callback in ((knobs.runtime.kernel_load_end_hook,
                                          HookManager.init_handle),
                                         (knobs.runtime.launch_enter_hook,
                                          HookManager.enter),
                                         (knobs.runtime.launch_exit_hook,
                                          HookManager.exit)):
                try:
                    dispatcher.remove(callback)
                except Exception as error:
                    errors.append(error)
        if errors:
            raise RuntimeError("Hook cleanup failed: " +
                               "; ".join(str(error)
                                         for error in errors)) from errors[0]
