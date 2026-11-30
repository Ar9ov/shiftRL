from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path


class DummyLogger:
    """
    Minimal no-op logger used only to satisfy the reference
    CCAC source import.

    ShiftSafe does not use the upstream simulator-training
    logger/checkpoint-selection path.
    """

    def __init__(self, *args, **kwargs):
        pass

    def store(self, *args, **kwargs):
        pass

    def write(self, *args, **kwargs):
        pass

    def save_config(self, *args, **kwargs):
        pass

    def save_checkpoint(self, *args, **kwargs):
        pass


class WandbLogger(DummyLogger):
    """
    Import-compatibility placeholder only.

    We intentionally do not use W&B in the frozen CCAC
    baseline training protocol.
    """
    pass


def install_fsrl_logger_shim() -> None:
    """
    Provide only the two names imported by the pinned
    CCAC algorithm source.

    This avoids importing legacy FSRL/W&B logging code.
    """

    fsrl_module = types.ModuleType("fsrl")
    utils_module = types.ModuleType("fsrl.utils")

    utils_module.DummyLogger = DummyLogger
    utils_module.WandbLogger = WandbLogger

    fsrl_module.utils = utils_module

    sys.modules["fsrl"] = fsrl_module
    sys.modules["fsrl.utils"] = utils_module


def load_reference_ccac(
    reference_osrl: str | Path,
):
    """
    Load the pinned CCAC algorithm file directly without
    executing osrl.algorithms.__init__, while preserving
    imports from the pinned osrl.common implementation.
    """

    reference_osrl = Path(
        reference_osrl
    ).resolve()

    source = (
        reference_osrl
        / "osrl"
        / "algorithms"
        / "ccac.py"
    )

    if not source.is_file():
        raise FileNotFoundError(source)

    install_fsrl_logger_shim()

    ref_str = str(reference_osrl)

    if ref_str not in sys.path:
        sys.path.insert(
            0,
            ref_str,
        )

    module_name = (
        "_shiftsafe_pinned_ccac_reference"
    )

    spec = importlib.util.spec_from_file_location(
        module_name,
        source,
    )

    if spec is None or spec.loader is None:
        raise ImportError(
            f"cannot load {source}"
        )

    module = importlib.util.module_from_spec(
        spec
    )

    sys.modules[module_name] = module

    spec.loader.exec_module(module)

    return module.CCAC
