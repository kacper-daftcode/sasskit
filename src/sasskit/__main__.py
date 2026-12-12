"""CLI entry point for `python -m sasskit`."""

from __future__ import annotations

import sys

from sasskit.cli import main

if __name__ == "__main__":
    sys.exit(main())
