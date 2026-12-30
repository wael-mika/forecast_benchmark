"""Code-version stamp recorded in every training summary.

Runs are only reproducible when the code that produced them is known, so each
training summary stores the git commit and whether the working tree had
uncommitted changes to tracked files at launch time.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def code_version() -> dict[str, object]:
    """Return ``{"git_commit": sha, "git_dirty": bool}`` (``None`` values outside a git checkout)."""
    def _git(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", "-C", str(PROJECT_ROOT), *args], capture_output=True, text=True, timeout=10
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {"git_commit": commit, "git_dirty": None if status is None else bool(status)}
