"""Load the registered official point backbones from local pinned checkouts."""
import importlib
from pathlib import Path
import sys

from .common import git_state


def load_litept(resources, *, in_channels=None):
    try:
        checkout = Path(resources["litept_repo"]).resolve(strict=True)
        pin = resources["litept_commit"]
    except (KeyError, FileNotFoundError) as error:
        raise ValueError("LitePT requires a local official git checkout and pinned commit") from error
    source = git_state(checkout)
    if source["sha"] != pin or source["dirty"]:
        raise ValueError("LitePT checkout must be clean and match its configured commit")
    sys.path.insert(0, str(checkout))
    try:
        official = importlib.import_module("litept.model")
    except (ImportError, OSError) as error:
        raise RuntimeError("LitePT imports need the active Torch ABI's FlashAttention, spconv and torch-scatter") from error
    finally:
        sys.path.remove(str(checkout))
    if not Path(official.__file__).resolve().is_relative_to(checkout):
        raise ValueError("The imported LitePT module differs from the configured checkout")
    return official.LitePT() if in_channels is None else official.LitePT(in_channels=in_channels)
