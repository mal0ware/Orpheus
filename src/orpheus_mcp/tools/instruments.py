# src/orpheus_mcp/tools/instruments.py
"""Instrument discovery + loading tools. `list_installed_fx` and `find_instrument` are
read-only; `add_instrument` loads a synth or a stock drum kit; the sound pack and the
instrument library download only with `confirm=True` and load as RS5k zones. Thin wrappers:
the logic lives in `orpheus_mcp.instruments`, `soundpack` and `library`."""
from __future__ import annotations

from typing import Annotated

from fastmcp import FastMCP
from pydantic import Field

from orpheus_mcp.bridge import BridgeClient, BridgeError

_RO = {"readOnlyHint": True}
_DESTRUCTIVE = {"destructiveHint": True}


def register(mcp: FastMCP, *, include_stubs: bool = False) -> None:
    @mcp.tool(annotations=_RO)
    def list_installed_fx() -> dict:
        """List the plugins/instruments installed in REAPER (names). Read-only."""
        result = BridgeClient().call("list_installed_fx")
        return {"fx": result.get("fx", [])}

    @mcp.tool(annotations=_DESTRUCTIVE)
    def add_instrument(track: str, kind: str = "named", name: str | None = None) -> dict:
        """Load an instrument so a track is audible. kind='named' adds `name` (idempotent);
        kind='drumkit' loads a stock 3-voice kit (kick/snare/hat) from bundled samples."""
        if kind == "drumkit":
            from orpheus_mcp.drumkit import load_drumkit

            result = load_drumkit(BridgeClient(), track)
        else:
            if not name:
                raise ValueError("kind='named' requires an instrument name")
            result = BridgeClient().call(
                "add_instrument", track=track, kind="named", name=name
            )
        return {
            "track": result.get("track"),
            "loaded": result.get("loaded"),
            "already_present": result.get("already_present", False),
        }

    @mcp.tool(annotations=_DESTRUCTIVE)
    def install_sound_pack(confirm: bool = False) -> dict:
        """OPTIONAL, opt-in: download a small default sound pack. Three CC0 (public domain)
        FreePats instruments: Spanish classical guitar, picked electric bass, and an upright
        piano (loud layer). About 24.5 MB from FreePats' GitHub at pinned commits, every file
        sha256-checked, into ~/.orpheus/soundpack. They play through REAPER's own sampler
        (RS5k): no plugin, no installer, no rescan. Requires confirm=True. After installing,
        composers use these instead of stock ReaSynth when no better installed instrument
        exists, and load_sound_pack_instrument puts one on any track."""
        from orpheus_mcp import soundpack

        if not confirm:
            manifest = soundpack.load_manifest()
            size = sum(f["size"] for i in manifest["instruments"] for f in i["files"])
            names = ", ".join(i["name"] for i in manifest["instruments"])
            return {
                "installed": False,
                "note": f"Set confirm=True to download the CC0 FreePats pack "
                        f"({size / 1e6:.1f} MB: {names}). Stock instruments are used until then.",
            }
        return soundpack.install_sound_pack()

    @mcp.tool(annotations=_DESTRUCTIVE)
    def load_sound_pack_instrument(track: str, instrument: str) -> dict:
        """Put an installed sound-pack instrument ('piano', 'bass', 'guitar') on `track` as
        REAPER sampler (RS5k) zones, one per recorded note range. Run install_sound_pack first."""
        from orpheus_mcp.instruments import load_instrument

        return load_instrument(
            BridgeClient(), track, {"kind": "pack", "name": instrument, "source": "pack"}
        )

    @mcp.tool(annotations=_RO)
    def find_instrument(
        query: str, limit: Annotated[int, Field(ge=1, le=25)] = 8
    ) -> dict:
        """Find something that can play `query` ('celesta', 'solo cello', 'string ensemble',
        'tubular bells', 'kalimba', 'soft piano'...), best fit first, ready-now first at equal
        fit: instrument plugins installed in REAPER, sound-pack instruments, public-domain
        library instruments (installed, or fetchable, with download size and licence), and
        free plugins the owner would install by hand (with the link). Each result's `how` says
        the next call. `notes` says when the exact instrument isn't available and what's
        nearest. Read-only: downloads and installs nothing."""
        from orpheus_mcp import library

        try:
            installed: list[str] | None = BridgeClient().call("list_installed_fx").get("fx", [])
        except BridgeError:  # REAPER may be closed; the other sources still work
            installed = None
        return library.find(query, installed, limit=limit)

    @mcp.tool(annotations=_DESTRUCTIVE)
    def fetch_instrument(instrument: str, confirm: bool = False) -> dict:
        """Download a library instrument (an id from find_instrument) into
        ~/.orpheus/library/<id>. Without confirm=True it downloads nothing and returns the name,
        source, size and licence: tell the owner those and ask before calling again with
        confirm=True. With confirm=True every file is fetched from GitHub at the pinned commit
        and checked against its pinned size and git hash; files already present and correct
        are kept, and a file that doesn't match is not written (it is listed in `failed`)."""
        from orpheus_mcp import library

        inst = library.get_instrument(instrument)
        info = library.describe(inst)
        if not confirm:
            return {
                **info,
                "fetched": False,
                "notes": library.load_notes(inst),
                "note": f"Nothing downloaded. Ask the owner: download {info['name']} "
                        f"({info['size_mb']} MB, {info['files']} files, {info['license']}) from "
                        f"{info['source']} into {library.library_dir() / inst['id']}? Then call "
                        f"fetch_instrument({instrument!r}, confirm=True).",
            }
        result = library.fetch_instrument(instrument)
        result["fetched"] = result["installed"]
        if result["installed"]:
            result["next"] = f"load_library_instrument(track, {instrument!r})"
        return result

    @mcp.tool(annotations=_DESTRUCTIVE)
    def load_library_instrument(track: str, instrument: str) -> dict:
        """Put a fetched library instrument on `track` as REAPER sampler (RS5k) zones, one
        velocity layer, one zone per sampled note range (run fetch_instrument first). Returns
        the zones added, any that failed, `suggested_track_gain_db` (how much quieter than its
        SFZ intends it plays) and `notes` to pass on: uneven levels, or notes off pitch that the
        bridge can't fine-tune yet."""
        from orpheus_mcp.instruments import load_instrument

        return load_instrument(
            BridgeClient(), track, {"kind": "library", "name": instrument, "source": "library"}
        )
