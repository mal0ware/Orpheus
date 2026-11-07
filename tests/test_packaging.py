"""Packaging invariants — extras exist, markers registered, no heavy import at core import time,
and the built wheel carries every runtime file exactly once."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tomllib
import zipfile
from collections import Counter
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

# Non-.py files the server reads at runtime, as paths inside the wheel.
RUNTIME_FILES = [
    "orpheus_mcp/bridge/lua/orpheus_bridge.lua",
    "orpheus_mcp/data/sound_pack.json",
    "orpheus_mcp/data/vst_catalog.json",
    "orpheus_mcp/data/fx_param_maps.json",
    "orpheus_mcp/_vendor/msst/config_scnet_large.yaml",
    "orpheus_mcp/_vendor/msst/LICENSE",
    "orpheus_mcp/_vendor/btc/LICENSE",
]


def _pyproject():
    return tomllib.loads(Path("pyproject.toml").read_text("utf-8"))

def test_extras_declared():
    extras = _pyproject()["project"]["optional-dependencies"]
    assert {"analysis", "separation", "transcribe", "dev"} <= set(extras)
    assert any(d.startswith("librosa") for d in extras["analysis"])
    assert any(d.startswith("torch") for d in extras["analysis"])
    # audio-separator lives in an ISOLATED env (D9) - its deps cap fastmcp<3.4
    assert not any(d.startswith("audio-separator") for d in extras["separation"])
    assert any(d.startswith("faster-whisper") for d in extras["separation"])
    # ctranslate2 (a faster-whisper dep) still does `import pkg_resources` at import time;
    # setuptools 81 dropped it (83 removed it outright) - pinned until ctranslate2 drops it.
    assert any(d.startswith("setuptools<81") for d in extras["separation"])

def test_markers_registered():
    ini = _pyproject()["tool"]["pytest"]["ini_options"]
    assert any(m.startswith("desktop") for m in ini["markers"])
    assert any(m.startswith("gpu") for m in ini["markers"])

def test_core_import_stays_lean():
    # subprocess, not importlib.reload — reload of a package with submodules is unreliable
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import orpheus_mcp, sys;"
                "bad=[m for m in ('torch','librosa','audio_separator',"
                "'faster_whisper') if m in sys.modules];"
                "sys.exit(1 if bad else 0)"
            ),
        ],
        capture_output=True,
    )
    assert out.returncode == 0  # analysis extras load lazily, inside functions


def test_core_dependencies_have_no_gpl_matchering():
    # MIT package: GPL-3.0 Matchering may only ever be an optional extra (spec 2026-10-23 §3).
    deps = _pyproject()["project"]["dependencies"]
    assert not any(d.lower().startswith("matchering") for d in deps)


def test_force_include_stays_outside_the_package():
    # `packages = ["src/orpheus_mcp"]` already ships every non-ignored file in the package,
    # .py or not. Force-including a directory under it adds those files a second time and
    # hatchling aborts the build ("A second file is being added to the wheel archive").
    # Only paths outside the package, like data/, belong in force-include.
    wheel = _pyproject()["tool"]["hatch"]["build"]["targets"]["wheel"]
    package_dirs = [p.rstrip("/") for p in wheel["packages"]]
    inside = [
        src
        for src in wheel.get("force-include", {})
        if any(src == d or src.startswith(f"{d}/") for d in package_dirs)
    ]
    assert not inside, f"already shipped by `packages`, remove from force-include: {inside}"


@pytest.fixture(scope="module")
def wheel_names(tmp_path_factory: pytest.TempPathFactory) -> list[str]:
    """Build the wheel the way a release would and return its entry names."""
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv is not on PATH, so the wheel cannot be built")
    out_dir = tmp_path_factory.mktemp("wheel")
    proc = subprocess.run(
        [uv, "build", "--wheel", "--out-dir", str(out_dir), str(REPO)],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 0, f"uv build --wheel failed:\n{proc.stderr[-4000:]}"
    (wheel,) = out_dir.glob("*.whl")
    with zipfile.ZipFile(wheel) as zf:
        return zf.namelist()


def test_wheel_has_no_duplicate_entries(wheel_names: list[str]):
    dupes = sorted(name for name, n in Counter(wheel_names).items() if n > 1)
    assert not dupes


def test_wheel_ships_runtime_files(wheel_names: list[str]):
    missing = [f for f in RUNTIME_FILES if f not in wheel_names]
    assert not missing, f"missing from the wheel: {missing}"


def test_wheel_ships_every_tracked_package_and_data_file(wheel_names: list[str]):
    # Catches new runtime files (data/*.json, jsfx/*.jsfx, ...) without listing each one.
    try:
        tracked = subprocess.run(
            ["git", "ls-files", "-z", "--", "src/orpheus_mcp", "data"],
            cwd=REPO,
            capture_output=True,
            check=True,
        ).stdout.decode("utf-8")
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout, so the tracked file list is unavailable")
    expected = {
        p.replace("src/orpheus_mcp/", "orpheus_mcp/", 1)
        if p.startswith("src/")
        else p.replace("data/", "orpheus_mcp/data/", 1)
        for p in tracked.split("\0")
        if p
    }
    missing = sorted(expected - set(wheel_names))
    assert not missing, f"tracked files missing from the wheel: {missing}"
