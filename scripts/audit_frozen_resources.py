"""Compatibility entry point for the frozen resource audit."""
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pointcloud_lab.resource_audit import main

if __name__ == "__main__":
    main()
