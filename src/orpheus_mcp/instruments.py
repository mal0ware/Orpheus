"""Deterministic instrument-selection ladder: prefer the user's own good instruments, then the
optional sound pack, then instruments fetched from the library, and guarantee sound with stock.
This module installs nothing."""
from __future__ import annotations

# Curated per-role allowlist of quality instruments to prefer if already installed.
# Substring-matched against the installed-FX inventory (names vary by version/format).
ROLE_ALLOWLIST: dict[str, list[str]] = {
    "keys": ["Vital", "Surge XT", "Pianoteq", "Kontakt", "Decent Sampler"],
    "bass": ["Vital", "Surge XT", "Kontakt"],
    "drums": ["MT-PowerDrumKit", "Battery", "EZdrummer", "Superior Drummer", "Kontakt"],
}


def _match(inventory: list[str], candidates: list[str]) -> str | None:
    for cand in candidates:
        for fx in inventory:
            if cand.lower() in fx.lower():
                return cand
    return None


def select_instrument(
    role: str,
    inventory: list[str],
    override: str | None = None,
    pack: dict | None = None,
    library: dict | None = None,
) -> dict:
    """Pick an instrument for `role` ('keys'|'bass'|'drums'|'guitar', or a library role such as
    'strings', 'cello', 'mallets', 'bells', 'harp') against the installed inventory. Ladder:
    override -> installed allowlist match -> sound pack -> fetched library instrument -> stock.

    `pack` is the installed sound-pack instrument for this role (see
    `orpheus_mcp.soundpack.instrument_for_role`), or None; `library` the fetched library
    instrument for it (`orpheus_mcp.library.instrument_for_role`), or None."""
    if override:
        return {"kind": "named", "name": override, "source": "override"}

    match = _match(inventory, ROLE_ALLOWLIST.get(role, []))
    if match:
        return {"kind": "named", "name": match, "source": "installed"}

    if pack is not None:
        return {"kind": "pack", "name": pack["id"], "source": "pack"}

    if library is not None:
        return {"kind": "library", "name": library["id"], "source": "library"}

    if role == "drums":
        return {"kind": "drumkit", "name": None, "source": "stock"}
    return {"kind": "named", "name": "ReaSynth", "source": "stock"}


def choose_instrument(role: str, inventory: list[str], override: str | None = None) -> dict:
    """`select_instrument` with the installed sound pack and fetched library looked up for you."""
    from orpheus_mcp import library, soundpack

    return select_instrument(
        role, inventory, override,
        pack=soundpack.instrument_for_role(role),
        library=library.instrument_for_role(role),
    )


ZONES_PER_CALL = 32  # the bridge's add_sampler_zones cap


def _add_zones(bridge, track: str, zones: list[dict]) -> tuple[int, list]:
    added, failed = 0, []
    for i in range(0, len(zones), ZONES_PER_CALL):
        res = bridge.call("add_sampler_zones", track=track, zones=zones[i:i + ZONES_PER_CALL])
        added += res.get("zones_added", 0)
        failed += res.get("failed", [])
    return added, failed


def load_instrument(bridge, track: str, choice: dict) -> dict:
    """Make `track` audible with a `select_instrument` choice: a named plugin, the stock
    drum kit, or a sound-pack or library instrument built as RS5k sampler zones."""
    if choice["kind"] == "drumkit":
        from orpheus_mcp.drumkit import load_drumkit

        return load_drumkit(bridge, track)
    if choice["kind"] == "pack":
        from orpheus_mcp import soundpack

        added, failed = _add_zones(bridge, track, soundpack.zones_for(choice["name"]))
        return {"track": track, "loaded": f"sound pack: {choice['name']}",
                "zones_added": added, "failed": failed}
    if choice["kind"] == "library":
        from orpheus_mcp import library

        inst = library.get_instrument(choice["name"])
        added, failed = _add_zones(bridge, track, library.zones_for(choice["name"]))
        gain = float((inst.get("sfz_volume_db") or {}).get("median", 0.0))
        return {"track": track, "loaded": f"library: {inst['name']}",
                "zones_added": added, "failed": failed,
                "suggested_track_gain_db": gain if gain >= 3.0 else 0.0,
                "notes": library.load_notes(inst)}
    return bridge.call("add_instrument", track=track, kind="named", name=choice["name"])
