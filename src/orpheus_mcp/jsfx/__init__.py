"""Orpheus's own JSFX: small effects REAPER's stock plug-ins don't cover (MIT, written here).

``install_jsfx`` copies the bundled ``*.jsfx`` files into REAPER's resource folder under
``Effects/Orpheus/``, where REAPER lists them as ``JS: <desc>``. It is idempotent and careful
with the owner's edits: a record (``Scripts/orpheus/jsfx-installed.json``, next to the bridge
and outside ``Effects`` so REAPER never scans it as an effect) keeps the sha256 of every file
Orpheus wrote, so a later install updates a file only while it is still exactly what Orpheus
put there. A file that differs from both (the owner changed it, or put their own file there) is
kept and reported, never overwritten. Standard library only.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from orpheus_mcp.install import find_reaper_resource_dir

BUNDLED_DIR = Path(__file__).resolve().parent
SUBDIR = ("Effects", "Orpheus")
RECORD = ("Scripts", "orpheus", "jsfx-installed.json")
RESOURCE_DIR_ENV = "ORPHEUS_REAPER_RESOURCE_DIR"

# desc name (what TrackFX_AddByName finds) -> bundled file
EFFECTS: dict[str, str] = {
    "Orpheus Tape Wobble": "orpheus_tape_wobble.jsfx",
}


def add_name(fx: str) -> str:
    """The name to add an Orpheus JSFX by: its path under Effects. REAPER finds a JSFX by its
    desc only after it has indexed the file, which a fresh install hasn't (live, REAPER 7.83,
    2026-10-27: "Orpheus Tape Wobble" was refused, "JS:Orpheus/orpheus_tape_wobble.jsfx" added)."""
    return f"JS:{'/'.join(SUBDIR[1:])}/{EFFECTS[fx]}"


def bundled_files() -> list[Path]:
    return sorted(BUNDLED_DIR / name for name in EFFECTS.values())


def resource_dir() -> Path | None:
    """REAPER's resource folder: ``ORPHEUS_REAPER_RESOURCE_DIR`` if set (read at call time),
    else the per-OS default ``install.find_reaper_resource_dir`` finds."""
    env = os.environ.get(RESOURCE_DIR_ENV)
    return Path(env) if env else find_reaper_resource_dir()


def target_dir(resource: Path | None = None) -> Path | None:
    resource = resource if resource is not None else resource_dir()
    return Path(resource).joinpath(*SUBDIR) if resource is not None else None


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _record_path(resource: Path) -> Path:
    return Path(resource).joinpath(*RECORD)


def _read_record(resource: Path) -> dict[str, str]:
    try:
        data = json.loads(_record_path(resource).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {k: v for k, v in data.get("files", {}).items() if isinstance(v, str)}


def installed(fx_name: str, resource: Path | None = None) -> bool:
    """Is the Orpheus JSFX called ``fx_name`` present in REAPER's Effects/Orpheus folder?"""
    dest = target_dir(resource)
    return dest is not None and fx_name in EFFECTS and (dest / EFFECTS[fx_name]).is_file()


def install_jsfx(resource: Path | None = None) -> dict:
    """Copy the bundled JSFX into ``<resource>/Effects/Orpheus``. Per file: ``installed`` (was
    missing), ``updated`` (still Orpheus's earlier copy, now replaced), ``unchanged``, or
    ``kept_yours`` (it differs from what Orpheus last wrote: left alone, with a note). Raises
    FileNotFoundError when no REAPER resource folder can be found."""
    resource = resource if resource is not None else resource_dir()
    if resource is None:
        raise FileNotFoundError(
            "Could not find REAPER's resource folder (is REAPER installed and run once?). Set "
            f"{RESOURCE_DIR_ENV} to it."
        )
    dest = target_dir(resource)
    assert dest is not None
    dest.mkdir(parents=True, exist_ok=True)
    record = _read_record(resource)
    result: dict[str, list[str]] = {"installed": [], "updated": [], "unchanged": [],
                                    "kept_yours": []}
    notes: list[str] = []
    for src in bundled_files():
        data = src.read_bytes()
        target = dest / src.name
        if not target.exists():
            target.write_bytes(data)
            record[src.name] = _sha256(data)
            result["installed"].append(src.name)
            continue
        current = _sha256(target.read_bytes())
        if current == _sha256(data):
            record[src.name] = current
            result["unchanged"].append(src.name)
        elif record.get(src.name) == current:
            target.write_bytes(data)
            record[src.name] = _sha256(data)
            result["updated"].append(src.name)
        else:
            result["kept_yours"].append(src.name)
            notes.append(
                f"{target} differs from Orpheus's copy and isn't the one Orpheus last wrote, so "
                f"it was kept as it is. To get Orpheus's version, move it aside and install again."
            )
    rec = _record_path(resource)
    rec.parent.mkdir(parents=True, exist_ok=True)
    rec.write_text(json.dumps({"files": record}, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8")
    if result["installed"] or result["updated"]:
        notes.append("If REAPER doesn't list a new effect yet, refresh its FX browser (F5).")
    return {"dir": str(dest), **result, "notes": notes}
