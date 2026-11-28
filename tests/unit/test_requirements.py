"""tests/unit/test_requirements.py

requirements.txt is uv.lock, exported (Known problem 14 in
docs/architecture.md). The Docker image and `make install` install it with
pip, and a file of floors, resolved fresh on 2026-11-12, drifted from the
lock on 106 of 173 packages: pyarrow 26 among them, which refuses the
pinned NumPy, so every table on the dashboard failed. `make requirements`
writes the file from the lock; these tests keep the two equal.

Equal means the same pins under environment markers that mean the same
thing. uv releases write equivalent markers in different forms (0.13.9
factors `(a and linux) or (b and linux)` into `(a or b) and linux`, where
CI's 0.13.8 does not), so a newer local uv must not fail the suite while
the file still installs exactly what the lock holds.
"""

import itertools
import os
import re
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest
from packaging.markers import Marker, default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[2]
REQUIREMENTS = (ROOT / "requirements.txt").read_text(encoding="utf-8")
MAKEFILE = (ROOT / "Makefile").read_text(encoding="utf-8")

# The one recipe. The Makefile's requirements target runs it with
# --output-file requirements.txt, and uv writes that command into the
# file's header. --no-editable makes the package's own line ".", which
# installs it; --extra dev keeps pytest and the other tools make test and
# make lint need, as CI's `uv sync --locked --extra dev` does.
EXPORT = (
    "uv export --format requirements.txt --frozen --no-hashes --no-editable --extra dev"
)
WRITE = f"{EXPORT} --output-file requirements.txt"


def _lines(text: str) -> list[str]:
    """The requirement lines: comments, uv's "# via" notes and blanks out."""
    found = []
    for line in text.splitlines():
        line = line.split(" #", 1)[0].strip()
        if line and not line.startswith("#"):
            found.append(line)
    return found


def _requirements(text: str) -> set[str]:
    """Each requirement parsed and written back one way (name, version,
    markers), whatever spacing or quoting uv used. "." is the package."""
    found = set()
    for line in _lines(text):
        if line == ".":
            found.add(line)
            continue
        req = Requirement(line)
        marker = f" ; {req.marker}" if req.marker else ""
        found.add(f"{canonicalize_name(req.name)}{req.specifier}{marker}")
    return found


def _pins(text: str) -> dict[str, Marker | None]:
    """Each pin ("name==version", or "." for the package) and its marker.
    A pin listed twice would make the marker ambiguous, so it fails here."""
    found: dict[str, Marker | None] = {}
    for line in _lines(text):
        if line == ".":
            pin, marker = line, None
        else:
            req = Requirement(line)
            pin, marker = f"{canonicalize_name(req.name)}{req.specifier}", req.marker
        assert pin not in found, f"{pin} is listed twice"
        found[pin] = marker
    return found


# One quoted literal compared with a marker variable, in either order.
_LITERAL = re.compile(
    r"""(\w+)\s*(?:[=!<>~]=|[<>]|not in|in)\s*['"]([^'"]*)['"]"""
    r"""|['"]([^'"]*)['"]\s*(?:not in|in)\s*(\w+)"""
)
# Python's version, however a marker spells it. They are tied together in
# any real interpreter, so one full version drives all three; set apart,
# uv swapping python_version for python_full_version would look like a
# change of meaning when it is not.
_VERSION_VARS = {"python_version", "python_full_version", "implementation_version"}


def _around(version: str) -> set[str]:
    """Full versions at, just above and just below a marker's version, so
    every comparison with it comes out both ways."""
    major, minor, micro = (*Version(version).release, 0, 0)[:3]
    below = (
        f"{major}.{minor}.{micro - 1}"
        if micro
        else f"{major}.{minor - 1}.99"
        if minor
        else f"{major - 1}.99.99"
    )
    return {
        f"{major}.{minor}.{micro}",
        f"{major}.{minor}.{micro + 1}",
        f"{major}.{minor + 1}.0",
        below,
    }


def _environments(*markers: Marker) -> Iterator[dict[str, str]]:
    """Every combination of the values the markers test, plus a value none
    of them names. Two markers that agree on all of these agree everywhere:
    between two of the values, nothing a marker tests can change."""
    strings: dict[str, set[str]] = {}
    versions: set[str] = set()
    for marker in markers:
        for var, value, rvalue, rvar in _LITERAL.findall(str(marker)):
            var, value = (var, value) if var else (rvar, rvalue)
            if var in _VERSION_VARS:
                versions |= _around(value)
            else:
                strings.setdefault(var, {"<none of these>"}).add(value)
    # A TypedDict of str values; plain dict for the overrides below.
    base = cast(dict[str, str], default_environment())
    names = sorted(strings)
    for full in sorted(versions) or [base["python_full_version"]]:
        tied = {
            "python_full_version": full,
            "python_version": ".".join(full.split(".")[:2]),
            "implementation_version": full,
        }
        for values in itertools.product(*(sorted(strings[n]) for n in names)):
            yield {**base, **tied, **dict(zip(names, values, strict=True))}


def _same_meaning(a: Marker | None, b: Marker | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return all(a.evaluate(env) == b.evaluate(env) for env in _environments(a, b))


def _differences(have: str, want: str) -> list[str]:
    """What keeps requirements text `have` from installing what `want`
    does: pins only one side lists, and pins whose markers differ."""
    mine, theirs = _pins(have), _pins(want)
    found = [
        f"only in requirements.txt: {p}" for p in sorted(mine.keys() - theirs.keys())
    ]
    found += [f"only in uv.lock: {p}" for p in sorted(theirs.keys() - mine.keys())]
    found += [
        f"markers differ for {p}: {mine[p]} vs {theirs[p]}"
        for p in sorted(mine.keys() & theirs.keys())
        if not _same_meaning(mine[p], theirs[p])
    ]
    return found


def _uv() -> str:
    """The uv that runs this suite (uv run sets UV), or the one on PATH. CI
    and both workflows install uv, so there a missing one is a failure."""
    found = os.environ.get("UV") or shutil.which("uv")
    if found is None:
        if os.environ.get("CI"):
            pytest.fail("uv is not on PATH, and CI installs it")
        pytest.skip("uv is not installed")
    return found


def test_every_requirement_is_an_exact_version():
    """No floors: each line pins one version, so pip installs what the lock
    holds and nothing newer (pyarrow 26 came in through a floor)."""
    loose = [
        line
        for line in _lines(REQUIREMENTS)
        if line != "." and not str(Requirement(line).specifier).startswith("==")
    ]
    assert not loose, loose


def test_requirements_txt_is_uv_lock_exported():
    exported = subprocess.run(
        [_uv(), *EXPORT.split()[1:]],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    ).stdout
    found = _differences(REQUIREMENTS, exported)
    assert not found, (
        f"requirements.txt differs from uv.lock; run make requirements. {found[:8]}"
    )


# The nvidia lines as uv 0.13.8 (CI) and 0.13.9 (Homebrew, 2026-11-28) wrote them.
_UV_0_13_8 = (
    "nvidia-nvtx==13.0.85 ; (platform_machine == 'aarch64' and sys_platform == 'linux')"
    " or (platform_machine == 'x86_64' and sys_platform == 'linux')\n"
)
_UV_0_13_9 = (
    "nvidia-nvtx==13.0.85 ; (platform_machine == 'aarch64' or platform_machine == 'x86_64')"
    " and sys_platform == 'linux'\n"
)


def test_markers_written_differently_with_the_same_meaning_are_equal():
    assert _differences(_UV_0_13_8, _UV_0_13_9) == []
    # python_version and python_full_version name the same thing.
    assert _same_meaning(
        Marker("python_version < '3.12'"), Marker("python_full_version < '3.12'")
    )


@pytest.mark.parametrize(
    "changed",
    [
        # Linux dropped: the wheel would install on macOS and Windows too.
        "nvidia-nvtx==13.0.85 ; platform_machine == 'aarch64' or platform_machine == 'x86_64'\n",
        # One architecture dropped.
        "nvidia-nvtx==13.0.85 ; platform_machine == 'x86_64' and sys_platform == 'linux'\n",
        # The marker gone.
        "nvidia-nvtx==13.0.85\n",
        # Another version.
        "nvidia-nvtx==13.0.86 ; (platform_machine == 'aarch64' or platform_machine == 'x86_64')"
        " and sys_platform == 'linux'\n",
    ],
)
def test_a_change_of_meaning_is_caught(changed: str):
    assert _differences(_UV_0_13_8, changed)


def test_a_version_boundary_moved_by_one_release_is_caught():
    assert not _same_meaning(
        Marker("python_full_version >= '3.12'"),
        Marker("python_full_version >= '3.12.1'"),
    )
    assert not _same_meaning(
        Marker("python_full_version < '3.12'"), Marker("python_full_version <= '3.12'")
    )


def test_make_requirements_writes_it_with_the_same_command():
    body = MAKEFILE.split("\nrequirements:\n", 1)[1].split("\n\n", 1)[0]
    assert body.strip() == WRITE
    header = REQUIREMENTS.splitlines()[:2]
    assert header[0].startswith("# This file was autogenerated by uv"), header
    assert header[1].lstrip("#").strip() == WRITE, header


def test_the_pins_the_models_rely_on_come_through():
    """pyproject.toml pins these exactly (the boosters link against NumPy's
    ABI; a pandas downgrade crashed LightGBM); the export keeps them."""
    pins = _requirements(REQUIREMENTS)
    for pin in ("numpy==1.26.4", "pandas==2.2.2", "sqlalchemy==2.0.30"):
        assert pin in pins, pin
