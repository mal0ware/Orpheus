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
        rel = Path(spec["path"])
        if rel.is_absolute() or ".." in rel.parts:  # every file stays inside <library>/<id>
            failed.append({"path": spec["path"], "error": "path leaves the instrument folder"})
            continue
        dest = base / rel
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
    missing = [f["path"] for f in inst["files"] if not _file_ok(base / f["path"], f,
                                                                full_check=False)]
    if missing:
        raise FileNotFoundError(
            f"library instrument {inst['id']!r} is only partly fetched: {len(missing)} of "
            f"{len(inst['files'])} files are missing or incomplete (first: {missing[0]}). Run "
            f"fetch_instrument({inst['id']!r}, confirm=True) again."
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


_STOP = {"a", "an", "and", "for", "in", "into", "like", "of", "on", "or", "some", "sound",
         "sounding", "the", "to", "with", "instrument", "i", "want", "need", "me", "something"}


def _query_words(query: str) -> set[str]:
    return {w for w in _words(query) if w not in _STOP and len(w) > 1}


def _norm(text: str) -> str:
    return " ".join(text.strip().lower().split())


def match_score(query: str, *, names: list[str], tags: list[str]) -> int:
    """How well ``query`` fits: 3 when the whole query is one of the tags or appears in a name
    ('piano' in 'Pianoteq 8'), plus 1 for every query word that is a word of a name or tag (a
    plural 's' is ignored; filler words like 'a' or 'for' don't count). 0 means no fit."""
    q = _norm(query)
    words = _query_words(q)
    if not words:
        return 0
    names_n = [_norm(n) for n in names if n]
    tags_n = [_norm(t) for t in tags if t]
    score = 3 if (q in tags_n or any(q in n for n in names_n)) else 0
    have: set[str] = set().union(*(_words(p) for p in names_n + tags_n))
    have |= {w.rstrip("s") for w in have}
    return score + sum(1 for w in words if w in have or w.rstrip("s") in have)


def _similar(query: str, phrases: list[str]) -> bool:
    """One of ``phrases`` (an instrument's ``similar_to``) is named in the query."""
    q = _norm(query)
    return any(re.search(rf"\b{re.escape(_norm(p))}s?\b", q) for p in phrases if p.strip())


def search(query: str, root: Path | None = None, manifest: dict | None = None) -> list[dict]:
    """Library instruments that fit ``query``, best first: ``describe`` plus ``score``, ``tags``,
    ``notes`` and ``match``: 'direct', or 'similar' when only one of the instrument's
    ``similar_to`` phrases is in the query (a glassy bell offered when asked for a music box)."""
    manifest = manifest if manifest is not None else load_manifest()
    out = []
    for idx, inst in enumerate(manifest["instruments"]):
        direct = match_score(query, names=[inst["name"], inst["id"].replace("_", " ")],
                             tags=list(inst.get("tags", [])))
        similar = _similar(query, list(inst.get("similar_to", [])))
        if direct <= 0 and not similar:
            continue
        row = describe(inst, root)
        row["match"] = "direct" if direct >= 2 or not similar else "similar"
        row["score"] = direct if row["match"] == "direct" else 2
        row["tags"] = list(inst.get("tags", []))
        row["notes"] = load_notes(inst)
        out.append((-row["score"], idx, row))
    out.sort(key=lambda t: (t[0], t[1]))
    return [row for _, _, row in out]


def unavailable_notes(query: str, manifest: dict | None = None) -> list[str]:
    """What was looked for and not found, for any ``unavailable`` want named in ``query``."""
    manifest = manifest if manifest is not None else load_manifest()
    q = " ".join(query.lower().split())
    return [
        f"No {u['want']} in the library ({u['checked']}). Nearest: {', '.join(u['nearest'])}."
        for u in manifest.get("unavailable", []) if u["want"] in q
    ]


# --------------------------------------------------------------------------- find (all sources)
_TIER = {"installed": 0, "fetchable": 1, "manual_install": 2}


def _vst_catalog_path() -> Path:
    package_path = Path(__file__).resolve().parent / "data" / "vst_catalog.json"
    if package_path.is_file():
        return package_path
    return Path(__file__).resolve().parents[2] / "data" / "vst_catalog.json"


def _catalog_instruments() -> list[dict]:
    data = json.loads(_vst_catalog_path().read_text(encoding="utf-8"))
    return [e for e in data.get("entries", []) if e.get("category") == "instrument"]


def _plugin_display(fx: str) -> str:
    return fx.split(":", 1)[1].strip() if ":" in fx else fx


def _is_instrument_plugin(fx: str) -> bool:
    """'VSTi: ...', 'VST3i: ...', 'CLAPi: ...', 'AUi: ...'; a bare name could be either."""
    if ":" not in fx:
        return True
    return fx.split(":", 1)[0].strip().lower().endswith("i")


def find(
    query: str,
    installed_fx: list[str] | None,
    *,
    limit: int = 8,
    root: Path | None = None,
    manifest: dict | None = None,
    pack_manifest: dict | None = None,
    pack_root: Path | None = None,
    catalog: list[dict] | None = None,
) -> dict:
    """Everything that could play ``query``, best fit first and, at equal fit, what is ready
    now first: instrument plugins already in REAPER (``installed_fx``, None when REAPER wasn't
    reachable), sound-pack and library instruments (installed, or fetchable with their size and
    licence), then free plugins from ``data/vst_catalog.json`` that the owner would install by
    hand. Each result says how to use it. Pure: the caller reads the bridge."""
    from orpheus_mcp import soundpack

    manifest = manifest if manifest is not None else load_manifest()
    pack_manifest = pack_manifest if pack_manifest is not None else soundpack.load_manifest()
    catalog = catalog if catalog is not None else _catalog_instruments()
    rows: list[tuple[int, int, int, dict]] = []
    notes: list[str] = []

    def add(score: int, status: str, row: dict) -> None:
        row["status"] = status
        row["score"] = score
        rows.append((-score, _TIER[status], len(rows), row))

    if installed_fx is None:
        notes.append("REAPER wasn't reachable, so installed plugins weren't checked.")
    installed_catalog: set[str] = set()
    for fx in installed_fx or []:
        if not _is_instrument_plugin(fx):
            continue
        # A catalog plugin that is already installed is ranked on its catalog intents too.
        known = [e for e in catalog if e["name"].lower() in fx.lower()]
        installed_catalog |= {e["name"] for e in known}
        score = match_score(query, names=[_plugin_display(fx)],
                            tags=[t for e in known for t in e.get("intents", [])])
        if score > 0:
            add(score, "installed", {
                "source": "installed_plugin", "name": fx,
                "how": f"add_instrument(track, kind='named', name={_plugin_display(fx)!r})",
            })

    pack_installed = {i["id"] for i in soundpack.installed_instruments(pack_root, pack_manifest)}
    for inst in pack_manifest["instruments"]:
        score = match_score(query, names=[inst["name"], inst["id"]], tags=[inst["role"]])
        if score > 0:
            ready = inst["id"] in pack_installed
            add(score, "installed" if ready else "fetchable", {
                "source": "sound_pack", "id": inst["id"], "name": inst["name"],
                "license": pack_manifest.get("license", ""),
                "how": (f"load_sound_pack_instrument(track, {inst['id']!r})" if ready else
                        "install_sound_pack(confirm=True) after the owner agrees, then "
                        f"load_sound_pack_instrument(track, {inst['id']!r})"),
            })

    for row in search(query, root, manifest):
        ready = row["installed"]
        row["source_url"] = row.pop("source")
        row["source"] = "library"
        row["how"] = (
            f"load_library_instrument(track, {row['id']!r})" if ready else
            f"fetch_instrument({row['id']!r}) to show the owner the download, "
            f"fetch_instrument({row['id']!r}, confirm=True) once they agree, then "
            f"load_library_instrument(track, {row['id']!r})"
        )
        add(row.pop("score"), "installed" if ready else "fetchable", row)

    for entry in catalog:
        if entry["name"] in installed_catalog:
            continue
        score = match_score(query, names=[entry["name"]], tags=list(entry.get("intents", [])))
        if score > 0:
            add(score, "manual_install", {
                "source": "free_plugin_catalog", "name": entry["name"],
                "vendor": entry.get("vendor", ""), "license": entry.get("license", ""),
                "url": entry.get("url", ""),
                "account_required": bool(entry.get("account_required", False)),
                "how": "The owner installs it from the link (Orpheus never installs plugins); "
                       "REAPER then needs a plugin rescan.",
            })

    rows.sort(key=lambda t: (t[0], t[1], t[2]))
    notes += unavailable_notes(query, manifest)
    if not rows:
        notes.append(f"Nothing fits {query!r}. Try a broader word (e.g. 'bells', 'strings', "
                     f"'piano', 'plucked').")
    return {"query": query, "results": [r for *_, r in rows[:limit]], "notes": notes}
