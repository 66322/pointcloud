"""Load the registered official point backbones from local pinned checkouts."""
import importlib
from pathlib import Path
import sys

from .common import git_state


LITEPT_COMMIT = "436d04801c8151faebe66a1b2d368a9711e7e6aa"


def litept_source(resources):
    try:
        checkout = Path(resources["litept_repo"]).resolve(strict=True)
        pin = resources["litept_commit"]
    except (KeyError, FileNotFoundError) as error:
        raise ValueError("LitePT requires a local official git checkout and pinned commit") from error
    source = git_state(checkout)
    if pin != LITEPT_COMMIT or source != {"sha": pin, "dirty": ""}:
        raise ValueError("LitePT checkout must be clean and match its configured commit")
    for relative in ("LICENSE", "litept/model.py", "libs/pointrope/__init__.py"):
        if not (checkout / relative).resolve().is_relative_to(checkout) or not (checkout / relative).is_file():
            raise ValueError(f"LitePT checkout is missing its pinned standalone source: {relative}")
    return checkout


def load_litept(resources, *, in_channels=None):
    checkout = litept_source(resources)
    sys.path.insert(0, str(checkout))
    try:
        official = importlib.import_module("litept.model")
        pointrope = importlib.import_module("libs.pointrope")
    except (ImportError, OSError) as error:
        raise RuntimeError("LitePT imports need the active Torch ABI's FlashAttention, spconv and torch-scatter") from error
    finally:
        sys.path.remove(str(checkout))
    if (Path(official.__file__).resolve() != checkout / "litept/model.py"
            or Path(pointrope.__file__).resolve() != checkout / "libs/pointrope/__init__.py"):
        raise ValueError("The imported LitePT module differs from the configured checkout")
    return official.LitePT() if in_channels is None else official.LitePT(in_channels=in_channels)
