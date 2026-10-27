# src/orpheus_mcp/library.py
"""The instrument library: niche public-domain sample instruments Orpheus can fetch on request.

Each instrument is one SFZ from a GitHub repo at a pinned commit, listed in
``data/instrument_library.json`` (written by ``scripts/pin_instrument_library.py``) with every
file it needs: path, size and git blob SHA-1, read from GitHub's tree API so pinning never
downloads audio. Nothing is fetched until the owner says yes (``fetch_instrument(confirm=True)``
in the tools layer). A fetch downloads each file from raw.githubusercontent.com at the pinned
commit, checks its size and git blob SHA-1, and writes it under ``~/.orpheus/library/<id>/``
exactly as the repo lays it out, so the SFZ finds its samples by relative path.

Loading turns the SFZ into REAPER sampler (RS5k) zones for the bridge's ``add_sampler_zones``,
one velocity layer and one round robin per note, so there is no plugin, installer or rescan.
Only CC0 / public-domain libraries go in the manifest. Standard library only.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any

from orpheus_mcp.sfz import SfzRegion, parse_sfz, rs5k_zones
from orpheus_mcp.soundpack import _http_get, raw_url

LIBRARY_DIR = Path.home() / ".orpheus" / "library"
LIBRARY_DIR_ENV = "ORPHEUS_LIBRARY_DIR"
SCHEMA_VERSION = 1


def library_dir() -> Path:
    """Where fetched instruments live: ``ORPHEUS_LIBRARY_DIR`` if set, else
    ``~/.orpheus/library``. Read at call time so tests (and users) can point it elsewhere."""
    env = os.environ.get(LIBRARY_DIR_ENV)
    return Path(env) if env else LIBRARY_DIR


def manifest_path() -> Path:
    package_path = Path(__file__).resolve().parent / "data" / "instrument_library.json"
    if package_path.exists():
        return package_path
    return Path(__file__).resolve().parents[2] / "data" / "instrument_library.json"


def load_manifest() -> dict:
    data = json.loads(manifest_path().read_text(encoding="utf-8"))
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"{manifest_path()}: unsupported schema_version {data.get('schema_version')!r}"
        )
    return data


def git_blob_sha1(data: bytes) -> str:
    """Git's object id for a file's bytes: what GitHub's tree API reports as a blob ``sha``."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()  # noqa: S324 (git id)


def _git_blob_sha1_file(path: Path) -> str:
    h = hashlib.sha1(b"blob %d\0" % path.stat().st_size)  # noqa: S324 (git id)
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _file_ok(path: Path, spec: dict, *, full_check: bool) -> bool:
    if not path.is_file() or path.stat().st_size != spec["size"]:
        return False
    return _git_blob_sha1_file(path) == spec["git_sha1"] if full_check else True


def get_instrument(instrument_id: str, manifest: dict | None = None) -> dict:
    manifest = manifest if manifest is not None else load_manifest()
    inst = next((i for i in manifest["instruments"] if i["id"] == instrument_id), None)
    if inst is None:
        known = ", ".join(i["id"] for i in manifest["instruments"])
        raise ValueError(f"unknown library instrument {instrument_id!r} (have: {known})")
    return inst


def instrument_size(inst: dict) -> int:
    return sum(int(f["size"]) for f in inst["files"])


def source_url(inst: dict) -> str:
    return f"https://github.com/{inst['repo']}/tree/{inst['commit']}"


def is_installed(inst: dict, root: Path | None = None) -> bool:
    """Every pinned file present at its pinned size (a fast check; fetching verifies hashes)."""
    base = (Path(root) if root is not None else library_dir()) / inst["id"]
    return all(_file_ok(base / f["path"], f, full_check=False) for f in inst["files"])


def installed_instruments(root: Path | None = None, manifest: dict | None = None) -> list[dict]:
    manifest = manifest if manifest is not None else load_manifest()
    return [i for i in manifest["instruments"] if is_installed(i, root)]


def instrument_for_role(
    role: str, root: Path | None = None, manifest: dict | None = None
) -> dict | None:
    """The first installed library instrument whose ``role`` is ``role``, or None. Roles are the
    selection ladder's ('keys', 'bass', 'guitar', 'strings', 'mallets', ...)."""
    return next((i for i in installed_instruments(root, manifest) if i.get("role") == role), None)


def describe(inst: dict, root: Path | None = None) -> dict:
    """What the owner needs to say yes: name, source, size, licence, and what is there now."""
    size = instrument_size(inst)
    return {
        "id": inst["id"],
        "name": inst["name"],
        "source": source_url(inst),
        "repo": inst["repo"],
        "commit": inst["commit"],
        "license": inst["license"],
        "license_note": inst.get("license_note", ""),
        "size_bytes": size,
        "size_mb": round(size / 1e6, 1),
        "files": len(inst["files"]),
        "installed": is_installed(inst, root),
    }


# --------------------------------------------------------------------------- fetch
def fetch_instrument(
    instrument_id: str,
    root: Path | None = None,
    fetch: Callable[[str], bytes] | None = None,
    manifest: dict | None = None,
) -> dict:
    """Download and verify every pinned file of one instrument. A file already present with the
    right size and git blob SHA-1 is kept. A download whose size or hash doesn't match the pin is
    not written; it is reported in ``failed`` (with any download error), and the other files are
    still fetched. ``installed`` is true only when every file is in place and verified."""
    inst = get_instrument(instrument_id, manifest)
    fetch = fetch or _http_get
    base = (Path(root) if root is not None else library_dir()) / inst["id"]
    downloaded = kept = 0
    failed: list[dict] = []
    for spec in inst["files"]:
        dest = base / spec["path"]
        if _file_ok(dest, spec, full_check=True):
            kept += 1
            continue
        url = raw_url(inst["repo"], inst["commit"], spec["path"])
        try:
            data = fetch(url)
        except Exception as exc:  # noqa: BLE001 - every download error is reported, not raised
            failed.append({"path": spec["path"], "error": f"download failed: {exc}"})
            continue
        digest = git_blob_sha1(data)
        if len(data) != spec["size"] or digest != spec["git_sha1"]:
            failed.append({
                "path": spec["path"],
                "error": f"checksum mismatch: got {len(data)} bytes, git sha1 {digest}; "
                         f"pinned {spec['size']} bytes, {spec['git_sha1']}. Not written.",
            })
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        tmp.write_bytes(data)
        os.replace(tmp, dest)
        downloaded += 1
    return {
        "id": inst["id"],
        "name": inst["name"],
        "installed": not failed,
        "dir": str(base),
        "downloaded_files": downloaded,
        "already_present": kept,
        "failed": failed,
        "size_bytes": instrument_size(inst),
        "license": inst["license"],
    }


# --------------------------------------------------------------------------- zones
def _num(opcodes: dict[str, str], key: str, default: float) -> float:
    try:
        return float(opcodes[key])
    except (KeyError, ValueError):
        return default


def _xfade_gain(region: SfzRegion, velocity: int) -> float:
    """The region's velocity-crossfade gain at ``velocity`` (1.0 without crossfade opcodes)."""
    op = region.opcodes
    gain = 1.0
    if "xfin_lovel" in op or "xfin_hivel" in op:
        lo, hi = _num(op, "xfin_lovel", 0), _num(op, "xfin_hivel", 0)
        if velocity < lo:
            return 0.0
        if velocity < hi:
            gain = min(gain, (velocity - lo) / (hi - lo))
    if "xfout_lovel" in op or "xfout_hivel" in op:
        lo, hi = _num(op, "xfout_lovel", 127), _num(op, "xfout_hivel", 127)
        if velocity > hi:
            return 0.0
        if velocity > lo:
            gain = min(gain, (hi - velocity) / (hi - lo))
    return gain


_CC_RANGE = re.compile(r"^(lo|hi)cc(\d+)$")


def _plays_by_default(region: SfzRegion) -> bool:
    """A region that sounds on a plain note: attack-triggered, first round robin, no keyswitch,
    and any CC condition met by a controller at rest (0)."""
    op = region.opcodes
    if region.trigger != "attack":
        return False
    if _num(op, "lorand", 0.0) > 0.0 or _num(op, "seq_position", 1) > 1:
        return False
    if any(k.startswith("sw_") for k in op):
        return False
    for key in op:
        m = _CC_RANGE.match(key)
        if m and ((m.group(1) == "lo" and _num(op, key, 0) > 0)
                  or (m.group(1) == "hi" and _num(op, key, 127) < 0)):
            return False
    return True


def pick_regions(
    regions: list[SfzRegion],
    velocity: int = 100,
    note_range: tuple[int, int] | None = None,
) -> list[SfzRegion]:
    """One region per note, the way RS5k zones need it: of the regions that sound on a plain
    note at ``velocity`` (see ``_plays_by_default``; velocity crossfades count), each key gets the
    loudest-at-that-velocity one, first in file order on a tie. Neighbouring keys that chose the
    same region become one region spanning them, so stacked layers or round robins never double
    a note. ``note_range`` drops keys outside it."""
    lo_limit, hi_limit = note_range if note_range else (0, 127)
    candidates = [
        (i, r) for i, r in enumerate(regions)
        if _plays_by_default(r) and r.lovel <= velocity <= r.hivel
        and _xfade_gain(r, velocity) > 0.0
    ]
    chosen: list[int | None] = []
    for key in range(128):
        best: tuple[float, int] | None = None
        if lo_limit <= key <= hi_limit:
            for i, r in candidates:
                if r.lokey <= key <= r.hikey:
                    g = _xfade_gain(r, velocity)
                    if best is None or g > best[0]:
                        best = (g, i)
        chosen.append(best[1] if best else None)

    out: list[SfzRegion] = []
    key = 0
    while key < 128:
        idx = chosen[key]
        if idx is None:
            key += 1
            continue
        end = key
        while end + 1 < 128 and chosen[end + 1] == idx:
            end += 1
        out.append(dataclasses.replace(regions[idx], lokey=key, hikey=end))
        key = end + 1
    return out


def _note_range(inst: dict) -> tuple[int, int] | None:
    nr = inst.get("note_range")
    return (int(nr[0]), int(nr[1])) if nr else None


def layer_regions(sfz_text: str, inst: dict) -> list[SfzRegion]:
    """The regions an instrument entry plays: ``pick_regions`` at its ``velocity`` and
    ``note_range``."""
    return pick_regions(parse_sfz(sfz_text), int(inst.get("velocity", 100)), _note_range(inst))


def layer_samples(sfz_text: str, inst: dict) -> list[str]:
    """The sample paths (relative to the SFZ's folder) the entry's layer plays, sorted."""
    return sorted({r.sample for r in layer_regions(sfz_text, inst)})


def _tuning(region: SfzRegion) -> tuple[int, float]:
    """(whole semitones to move the root by, cents left over) for the region's ``tune`` and
    ``transpose`` opcodes. RS5k zones take a whole-note root, so a fine-tune rounds to the
    nearest semitone and the rest (at most 50 cents) can't be applied by the bridge today."""
    cents = _num(region.opcodes, "tune", 0.0) + 100.0 * _num(region.opcodes, "transpose", 0.0)
    semis = round(cents / 100.0)
    return semis, round(cents - 100.0 * semis, 1)


def _zones_from(regions: list[SfzRegion], inst: dict, base_dir: Path) -> list[dict[str, Any]]:
    velocity = int(inst.get("velocity", 100))
    shift = int(inst.get("key_shift", 0))
    obey = not inst.get("one_shot", False)
    by_range = {(r.lokey, r.hikey): r for r in regions}
    zones = []
    for z in rs5k_zones(regions, base_dir=base_dir, velocity=velocity):
        region = by_range[(z["note_lo"], z["note_hi"])]
        semis, cents = _tuning(region)
        lo, hi = z["note_lo"] + shift, z["note_hi"] + shift
        if hi < 0 or lo > 127:
            continue
        # A sample tuned up by n semitones plays as if its root were n notes lower.
        z.update(note_lo=max(lo, 0), note_hi=min(hi, 127), root=z["root"] + shift - semis,
                 obey=obey)
        gain = _num(region.opcodes, "volume", 0.0)
        if cents:
            z["tune_cents"] = cents  # add_sampler_zones takes whole-note roots: not applied yet
        if gain:
            z["gain_db"] = round(gain, 1)  # nor per-zone gain: RS5k plays the recorded level
        zones.append(z)
    return zones


def layer_summary(sfz_text: str, inst: dict) -> dict[str, Any]:
    """What a load will sound like, worked out from the SFZ alone: how many zones over which
    notes, how much quieter than the SFZ intends (``sfz_volume_db.median``, the trim RS5k zones
    can't apply) and how uneven (``spread``), and the largest pitch error left once fine-tunes
    round to whole semitones (``max_detune_cents``)."""
    zones = _zones_from(layer_regions(sfz_text, inst), inst, Path("."))
    gains = [float(z.get("gain_db", 0.0)) for z in zones]
    detune = max((abs(float(z.get("tune_cents", 0.0))) for z in zones), default=0.0)
    return {
        "zones": len(zones),
        "notes_covered": [zones[0]["note_lo"], zones[-1]["note_hi"]] if zones else None,
        "sfz_volume_db": {
            "median": round(statistics.median(gains), 1) if gains else 0.0,
            "spread": round(max(gains) - min(gains), 1) if gains else 0.0,
        },
        "max_detune_cents": round(detune, 1),
    }


def zones_for(
    instrument_id: str, root: Path | None = None, manifest: dict | None = None
) -> list[dict[str, Any]]:
    """RS5k zones for a fetched instrument, with absolute sample paths (an SFZ's sample paths
    are relative to the SFZ file's own folder). A zone also carries the SFZ's ``tune_cents``
    and ``gain_db`` when it has them; the bridge doesn't apply those yet."""
    inst = get_instrument(instrument_id, manifest)
    base = (Path(root) if root is not None else library_dir()) / inst["id"]
    sfz = base / inst["sfz"]
    if not sfz.is_file():
        raise FileNotFoundError(
            f"library instrument {inst['id']!r} is not fetched: {sfz} is missing. "
            f"Run fetch_instrument({inst['id']!r}, confirm=True) after the owner agrees."
        )
    text = sfz.read_text(encoding="utf-8", errors="replace")
    zones = _zones_from(layer_regions(text, inst), inst, sfz.parent)
    for z in zones:
        z["file"] = os.path.normpath(z["file"])
    return zones


def load_notes(inst: dict) -> list[str]:
    """Plain warnings for the owner about how a library instrument plays through RS5k."""
    notes = list(inst.get("notes", []))
    vol = inst.get("sfz_volume_db") or {}
    if float(vol.get("median", 0.0)) >= 3.0:
        notes.append(
            f"Plays about {vol['median']:g} dB quieter than its SFZ intends (RS5k zones play the "
            f"samples at their recorded level): raise the track about that much."
        )
    if float(vol.get("spread", 0.0)) >= 6.0:
        notes.append(
            f"Its notes can differ by up to {vol['spread']:g} dB: the SFZ evens them out with "
            f"per-note trims the bridge doesn't apply yet."
        )
    detune = float(inst.get("max_detune_cents", 0.0))
    if detune > 10.0:
        notes.append(
            f"Some notes are up to {detune:g} cents off pitch: the SFZ fine-tunes them, and the "
            f"bridge's sampler zones only take whole-note roots so far. Listen before using it."
        )
    return notes


# --------------------------------------------------------------------------- search
_WORD = re.compile(r"[a-z0-9]+")


def _words(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def match_score(query: str, *, names: list[str], tags: list[str]) -> int:
    """How well ``query`` fits: 3 for a whole phrase found in a name or tag, plus 1 for every
    query word found in a name or tag word (a plural 's' is ignored). 0 means no fit."""
    q = query.strip().lower()
    if not q:
        return 0
    phrases = [n.lower() for n in names + tags]
    score = 3 if any(q in p for p in phrases) else 0
    have = set().union(*(_words(p) for p in phrases)) if phrases else set()
    have |= {w.rstrip("s") for w in have}
    for word in _words(q):
        if word in have or word.rstrip("s") in have:
            score += 1
    return score


def search(query: str, root: Path | None = None, manifest: dict | None = None) -> list[dict]:
    """Library instruments that fit ``query``, best first: ``describe`` plus ``score`` and
    ``match`` ('direct', or 'similar' when only the instrument's ``similar_to`` list fits, e.g. a
    glassy bell offered when there is no music box)."""
    manifest = manifest if manifest is not None else load_manifest()
    out = []
    for idx, inst in enumerate(manifest["instruments"]):
        direct = match_score(query, names=[inst["name"], inst["id"].replace("_", " ")],
                             tags=list(inst.get("tags", [])) + [inst.get("role", "")])
        similar = match_score(query, names=[], tags=list(inst.get("similar_to", [])))
        if direct <= 0 and similar <= 0:
            continue
        row = describe(inst, root)
        row["match"] = "direct" if direct >= similar else "similar"
        row["score"] = direct if direct >= similar else max(similar - 1, 1)
        row["tags"] = list(inst.get("tags", []))
        if inst.get("notes"):
            row["notes"] = list(inst["notes"])
        out.append((-row["score"], idx, row))
    out.sort(key=lambda t: (t[0], t[1]))
    return [row for _, _, row in out]
