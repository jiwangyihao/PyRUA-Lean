# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""What every RPent-backed host shares: locating the checkout and adapting
an RPent ``Toolkit`` to the :class:`pyrualean.Backend` contract.

A host module (``rpent_libero``, ``rpent_robocasa``, ``rpent_robotwin``,
``rpent_robodojo``) exposes ``Cell``, ``add_cell_args(parser)``,
``add_boot_args(parser)``, ``cell_from_args(args)``, ``boot_options(args)``,
``boot(cell, out_dir, *, rpent_root=None, env_only=False, **options)`` and
``dump_card(toolkit, cell, out_dir)``; ``pyrualean.play`` drives any of
them through the robot's adapter.  A host may also define
``make_backend(toolkit)`` returning a :class:`RpentBackend` subclass when
RPent's toolkit lacks ``solved()`` / ``primitives`` or counts steps in
another unit than frames.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
import threading
from pathlib import Path
from typing import Any

RESULT_SCHEMA = "pyrualean-episode-v2"
_CUDA_LAUNCH_LOCK = threading.RLock()


def resolve_rpent_root(explicit: str | None = None) -> Path:
    """Locate the RPent checkout and make it importable."""

    candidates = [explicit, os.environ.get("RPENT_ROOT"), os.environ.get("RPENT_REPO_ROOT")]
    for value in candidates:
        if value:
            root = Path(value).expanduser().resolve()
            if (root / "rpent").is_dir() and (root / "robots").is_dir():
                if str(root) not in sys.path:
                    sys.path.insert(0, str(root))
                return root
            raise FileNotFoundError(f"not an RPent checkout: {root}")
    try:
        import rpent  # type: ignore[import-not-found]

        root = Path(rpent.__file__).resolve().parent.parent
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        return root
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise FileNotFoundError(
            "RPent not found: set RPENT_ROOT or run inside RPent's environment"
        ) from exc


@contextlib.contextmanager
def preserve_rpent_cuda_allocation(rpent_root: str | None = None):
    """Keep an inherited scheduler allocation in this service's RPent children.

    RPent's ``--cuda-device`` selects a physical device, whereas the service
    uses logical device zero within its inherited mask. Adapt only owned
    daemon construction during boot; do not change the installed RPent code,
    selected interpreter, process lifetime, or the parent's environment.
    """
    allocation = os.environ.get("CUDA_VISIBLE_DEVICES")
    if allocation is None:
        yield
        return
    resolve_rpent_root(rpent_root)
    from rpent.utils.daemon import ProcessDaemon

    arguments = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    arguments.add_argument("--cuda-device")
    with _CUDA_LAUNCH_LOCK:
        original = ProcessDaemon.__init__

        def initialize(self, name, cmd, **options):
            command = list(cmd)
            # RPent builds Python daemon commands; removing its physical GPU
            # selector preserves the child's default logical cuda:0. Keep the
            # executable and entrypoint, including "-m" wrappers, unchanged.
            if len(command) >= 2:
                _, remaining = arguments.parse_known_args(command[2:])
                command = command[:2] + remaining
            options["env_overrides"] = {
                **(options.get("env_overrides") or {}),
                "CUDA_VISIBLE_DEVICES": allocation,
            }
            original(self, name, command, **options)

        ProcessDaemon.__init__ = initialize
        try:
            yield
        finally:
            ProcessDaemon.__init__ = original


class RpentBackend:
    """Adapt an RPent ``Toolkit`` to the :class:`pyrualean.Backend` contract."""

    def __init__(self, toolkit: Any):
        self._toolkit = toolkit

    @property
    def toolkit(self) -> Any:
        return self._toolkit

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> Any:
        return self._toolkit.execute_tool(name, input_dict)

    def solved(self) -> bool:
        """The environment's own success flag (never the agent's claim).

        RPent toolkits normally implement ``solved()``; one that leaves the
        base method unimplemented (RoboTwin) keeps the latest
        ``episode_status`` in ``_latest_status``, whose ``eval_success`` is
        the same flag.  Cheap on purpose: ``robo.done`` asks every turn.
        """
        try:
            return bool(self._toolkit.solved())
        except NotImplementedError:
            status = getattr(self._toolkit, "_latest_status", None) or {}
            return bool(status.get("eval_success"))

    def artifact(self, name: str, step: int = -1) -> bytes:
        return self._toolkit.state.load_bytes(name, step=step)

    def env_steps(self) -> int | None:
        """Frames recorded so far, from ``toolkit.primitives`` (or RPent's
        private ``_primitives``); ``None`` when the toolkit offers neither.

        This is a *frame* count.  A host whose step unit differs (RoboTwin
        counts native VLA actions) returns its own backend from
        ``make_backend(toolkit)`` and overrides this method.
        """
        primitives = getattr(self._toolkit, "primitives", None)
        if primitives is None:
            primitives = getattr(self._toolkit, "_primitives", None)
        try:
            return int(primitives.recorded_frame_count())
        except Exception:  # noqa: BLE001 - optional metadata
            return None

    def cancel(self) -> None:
        self._toolkit.cancel_active_and_wait()


def stop_all(toolkit: Any, daemons: list[Any]) -> list[str]:
    """Close owned resources in reverse order, retaining every cleanup failure.

    Callers that only need best-effort shutdown may ignore the returned list.
    No caller-owned daemon should appear in ``daemons``.
    """
    errors: list[str] = []
    if toolkit is not None:
        try:
            toolkit.close()
        except Exception as exc:
            errors.append(f"toolkit.close: {type(exc).__name__}: {exc}")
    for daemon in reversed(daemons):
        try:
            daemon.stop()
        except Exception as exc:
            errors.append(f"{type(daemon).__name__}.stop: {type(exc).__name__}: {exc}")
    return errors


__all__ = ["RESULT_SCHEMA", "RpentBackend", "resolve_rpent_root", "stop_all"]
