#!/usr/bin/env python3
"""
Cross-platform launcher for the TimesFM Forecaster GUI.

Usage:
    python launch_gui.py

Works on Windows, macOS, and Linux.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(cmd, check=False):
    """Run a shell command."""
    print(f"  > {' '.join(cmd)}")
    return subprocess.run(cmd, check=check)


def main():
    print("=" * 60)
    print("  TimesFM Forecaster — Setup & Launch")
    print("=" * 60)
    print()

    # 1. Install GUI dependencies
    print("[1/3] Installing GUI dependencies...")
    run(
        [sys.executable, "-m", "pip", "install", "-r",
         str(ROOT / "gui" / "requirements.txt"), "-q"],
    )

    # 2. Install timesfm package
    print("\n[2/3] Installing timesfm package...")
    run([sys.executable, "-m", "pip", "install", "-e", str(ROOT), "-q"])

    # 3. Launch
    print("\n[3/3] Launching GUI...")
    print()
    print("=" * 60)
    print("  Opening browser at http://localhost:7860")
    print("  Press Ctrl+C to stop the server.")
    print("=" * 60)
    print()

    try:
        subprocess.run(
            [sys.executable, str(ROOT / "gui" / "app.py")],
            check=True,
        )
    except KeyboardInterrupt:
        print("\nShutting down.")


if __name__ == "__main__":
    main()
