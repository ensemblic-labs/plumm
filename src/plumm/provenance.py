"""What code wrote a run: its version, its commit and the result-affecting fixes it contains.

plumm.production.run records code_identity() in a run's manifest at every launch, and refuses to extend data
written by code that lacks one of FIXES. A release that changes what a run computes from the same inputs (a bias
that was wrong, a restore that lost state) adds a Fix here, naming the first version that contains it; runs
written by code without it are then named as such when they are resumed or checked, instead of being extended
into a result nobody can trust.
"""
from dataclasses import dataclass
from pathlib import Path
import platform
import subprocess


@dataclass(frozen=True)
class Fix:
    name: str
    version: str
    summary: str


FIXES = ()


class KnownBadCodeError(RuntimeError):
    """A run directory holds data written by code without a result-affecting fix."""

    def __init__(self, directory, fixes):
        self.directory, self.fixes = directory, tuple(fixes)
        lines = "\n".join(f"  {fix.name} (PLUMM {fix.version}): {fix.summary}" for fix in self.fixes)
        super().__init__(f"{directory} was written by code without\n{lines}\nStart a new run, or pass the names "
                         "in accept= if the run does not use what they fix")


def _git(*arguments):
    try:
        result = subprocess.run(["git", "-C", str(Path(__file__).parent), *arguments], capture_output=True,
                                text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def code_identity():
    """The running code: plumm's version, its git commit (None outside a checkout) and whether the package
    differs from it, the names of the FIXES it contains, and the OpenMM and Python versions."""
    import openmm as mm
    from . import __version__
    commit = _git("rev-parse", "HEAD")
    changed = _git("status", "--porcelain", "--untracked-files=no", "--", ".") if commit else None
    return dict(version=__version__, commit=commit, modified=bool(changed) if commit else None,
                fixes=[fix.name for fix in FIXES], openmm=mm.__version__, python=platform.python_version())


def missing_fixes(identity):
    """The FIXES that the code of ``identity`` (a code_identity(), or None for a run without a record) lacks."""
    have = set() if identity is None else set(identity.get("fixes", ()))
    return [fix for fix in FIXES if fix.name not in have]
