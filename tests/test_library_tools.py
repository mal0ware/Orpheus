"""find_instrument / fetch_instrument / load_library_instrument over the real wire protocol, and
the selection ladder's library rung. No network: downloads go through a fake fetcher."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from fastmcp import Client, FastMCP

from fake_reaper import FakeReaperBridge, FakeReaperProject, FakeTrack, make_handlers
from orpheus_mcp import library
from orpheus_mcp.bridge.client import BridgeClient
from orpheus_mcp.instruments import choose_instrument, load_instrument, select_instrument
from orpheus_mcp.registry import register_tools

FIX = Path(__file__).resolve().parent / "fixtures" / "sfz" / "library"


@pytest.fixture(autouse=True)
def lib_dir(tmp_path, monkeypatch):
    d = tmp_path / "library"
    monkeypatch.setenv(library.LIBRARY_DIR_ENV, str(d))
    return d


def _make_track(project, name):
    return FakeTrack(guid=project._next_guid(), name=name)


@pytest.fixture
def project():
    p = FakeReaperProject(tempo=120.0)
    p.installed_fx = ["VSTi: ReaSynth (Cockos)", "VSTi: Surge XT (Surge Synth Team)",
                      "VST: ReaEQ (Cockos)"]
    return p


@pytest.fixture
def client(project, tmp_path):
    with FakeReaperBridge(tmp_path / "bridge", make_handlers(project)):
        yield BridgeClient(bridge_dir=tmp_path / "bridge")


@pytest.fixture
def mcp_client(project, tmp_path, monkeypatch):
    monkeypatch.setattr("orpheus_mcp.bridge.client.DEFAULT_BRIDGE_DIR", tmp_path / "bridge")
    mcp = FastMCP(name="OrpheusLibraryTest")
    register_tools(mcp, profile="default")
    with FakeReaperBridge(tmp_path / "bridge", make_handlers(project)):
        yield Client(mcp)


def _place_sfz(lib_dir: Path, instrument_id: str, *, samples: bool = True) -> dict:
    """Lay an instrument out the way a fetch would: the pinned SFZ text, and (unless
    ``samples=False``) every other pinned file as zeros of its pinned size."""
    inst = library.get_instrument(instrument_id)
    base = lib_dir / inst["id"]
    for f in inst["files"] if samples else []:
        path = base / f["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            fh.truncate(f["size"])
    dest = base / inst["sfz"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(FIX / f"{instrument_id}.sfz", dest)
    with dest.open("r+b") as fh:  # a Windows checkout's CRLF must not change the size
        data = fh.read().replace(b"\r\n", b"\n")
        fh.seek(0)
        fh.write(data)
        fh.truncate()
    return inst


# --------------------------------------------------------------------------- find
async def test_find_instrument_ranks_library_entries_with_size_and_licence(mcp_client):
    async with mcp_client as c:
        res = await c.call_tool("find_instrument", {"query": "solo cello"})
    top = res.data["results"][0]
    assert top["source"] == "library" and top["id"] == "cello"
    assert top["status"] == "fetchable" and top["license"] == "CC0-1.0"
    assert top["size_mb"] > 1
    assert top["source_url"].startswith("https://github.com/sfzinstruments/karoryfer-bigcat.cello/")
    assert "fetch_instrument('cello', confirm=True)" in top["how"]
    assert any("octave" in n for n in top["notes"])  # the cello's pinned mapping note


async def test_find_instrument_says_what_is_missing_and_what_is_nearest(mcp_client):
    async with mcp_client as c:
        res = await c.call_tool("find_instrument", {"query": "music box"})
    assert any(n.startswith("No music box in the library") for n in res.data["notes"])
    assert {r["id"] for r in res.data["results"]} >= {"glass", "kalimba"}
    assert all(r["match"] == "similar" for r in res.data["results"])


async def test_find_instrument_puts_installed_plugins_and_the_catalog_in(mcp_client):
    async with mcp_client as c:
        res = await c.call_tool("find_instrument", {"query": "synth pad"})
    rows = res.data["results"]
    assert rows[0]["source"] == "installed_plugin" and "Surge XT" in rows[0]["name"]
    catalog = [r for r in rows if r["source"] == "free_plugin_catalog"]
    assert catalog and all(r["url"].startswith("http") for r in catalog)
    assert "Surge XT" not in {r["name"] for r in catalog}  # installed already: not offered


async def test_find_instrument_without_reaper_still_searches(tmp_path, monkeypatch):
    monkeypatch.setattr("orpheus_mcp.bridge.client.DEFAULT_BRIDGE_DIR", tmp_path / "nobridge")
    mcp = FastMCP(name="OrpheusNoBridge")
    register_tools(mcp, profile="default")
    async with Client(mcp) as c:
        res = await c.call_tool("find_instrument", {"query": "tubular bells"})
    assert res.data["results"][0]["id"] == "tubular_bells"
    assert any("wasn't reachable" in n for n in res.data["notes"])


def test_find_ranks_an_installed_library_instrument_before_a_fetchable_one(monkeypatch):
    m = library.load_manifest()
    harp = next(i for i in m["instruments"] if i["id"] == "harp")
    monkeypatch.setattr(library, "is_installed", lambda inst, root=None: inst is harp)
    got = library.find("harp", [], manifest=m)
    assert got["results"][0]["id"] == "harp" and got["results"][0]["status"] == "installed"
    assert got["results"][0]["how"] == "load_library_instrument(track, 'harp')"


# --------------------------------------------------------------------------- fetch
def _test_manifest() -> tuple[dict, dict[str, bytes]]:
    files = {"Bells.sfz": b"<region> sample=s/C4.flac key=60", "LICENSE": b"CC0",
             "s/C4.flac": b"C4"}
    inst = {"id": "bells", "name": "Test Bells", "role": "bells", "tags": ["bells"],
            "repo": "owner/bells", "commit": "c" * 40, "sfz": "Bells.sfz", "velocity": 100,
            "one_shot": True, "license": "CC0-1.0", "license_note": "test",
            "sfz_volume_db": {"median": 0.0, "spread": 0.0}, "max_detune_cents": 0.0,
            "files": [{"path": p, "size": len(b), "git_sha1": library.git_blob_sha1(b)}
                      for p, b in files.items()]}
    served = {library.raw_url("owner/bells", "c" * 40, p): b for p, b in files.items()}
    return {"schema_version": 1, "instruments": [inst], "unavailable": []}, served


async def test_fetch_instrument_downloads_nothing_without_confirm(mcp_client, monkeypatch,
                                                                  lib_dir):
    manifest, served = _test_manifest()
    monkeypatch.setattr(library, "load_manifest", lambda: manifest)
    calls: list[str] = []
    monkeypatch.setattr(library, "_http_get", lambda url: calls.append(url) or served[url])
    async with mcp_client as c:
        res = await c.call_tool("fetch_instrument", {"instrument": "bells"})
    assert res.data["fetched"] is False and calls == []
    assert res.data["name"] == "Test Bells" and res.data["license"] == "CC0-1.0"
    assert res.data["size_bytes"] == 37 and res.data["source"].endswith("c" * 40)
    assert "confirm=True" in res.data["note"] and "Ask the owner" in res.data["note"]
    assert not lib_dir.exists()


async def test_fetch_instrument_with_confirm_downloads_and_verifies(mcp_client, monkeypatch,
                                                                   lib_dir):
    manifest, served = _test_manifest()
    monkeypatch.setattr(library, "load_manifest", lambda: manifest)
    monkeypatch.setattr(library, "_http_get", served.__getitem__)
    async with mcp_client as c:
        res = await c.call_tool("fetch_instrument", {"instrument": "bells", "confirm": True})
        again = await c.call_tool("fetch_instrument", {"instrument": "bells", "confirm": True})
    assert res.data["fetched"] is True and res.data["downloaded_files"] == 3
    assert res.data["next"] == "load_library_instrument(track, 'bells')"
    assert (lib_dir / "bells" / "s" / "C4.flac").read_bytes() == b"C4"
    assert again.data["downloaded_files"] == 0 and again.data["already_present"] == 3


async def test_fetch_instrument_reports_a_tampered_download(mcp_client, monkeypatch, lib_dir):
    manifest, served = _test_manifest()
    monkeypatch.setattr(library, "load_manifest", lambda: manifest)
    monkeypatch.setattr(library, "_http_get",
                        lambda url: b"XX" if url.endswith("C4.flac") else served[url])
    async with mcp_client as c:
        res = await c.call_tool("fetch_instrument", {"instrument": "bells", "confirm": True})
    assert res.data["fetched"] is False and res.data["failed"][0]["path"] == "s/C4.flac"
    assert not (lib_dir / "bells" / "s" / "C4.flac").exists()


async def test_fetch_instrument_names_an_unknown_id(mcp_client):
    async with mcp_client as c:
        res = await c.call_tool("fetch_instrument", {"instrument": "theremin"},
                                raise_on_error=False)
    assert res.is_error and "unknown library instrument 'theremin'" in str(res.content)


# --------------------------------------------------------------------------- load
async def test_load_library_instrument_builds_zones_with_notes(mcp_client, project, lib_dir):
    _place_sfz(lib_dir, "cello")
    project.tracks.append(_make_track(project, "Cello"))
    async with mcp_client as c:
        res = await c.call_tool("load_library_instrument",
                                {"track": "Cello", "instrument": "cello"})
    assert res.data["zones_added"] == 17 and res.data["failed"] == []
    assert res.data["loaded"].startswith("library: Solo Cello")
    zones = [fx for fx in project.resolve_track("Cello").fx if fx.startswith("RS5K:")]
    assert len(zones) == 17
    assert zones[0].endswith(":36-37@36")  # moved up an octave from the SFZ's MIDI 24
    assert res.data["suggested_track_gain_db"] == 0.0


def test_load_library_instrument_sends_zones_in_batches(client, project, lib_dir):
    _place_sfz(lib_dir, "old_piano")
    project.tracks.append(_make_track(project, "Piano"))
    res = load_instrument(client, "Piano", {"kind": "library", "name": "old_piano"})
    assert res["zones_added"] == 78  # 32 + 32 + 14
    assert len([fx for fx in project.resolve_track("Piano").fx if fx.startswith("RS5K:")]) == 78


def test_load_library_instrument_passes_on_level_and_pitch_warnings(client, project, lib_dir):
    _place_sfz(lib_dir, "kalimba")
    project.tracks.append(_make_track(project, "Kalimba"))
    res = load_instrument(client, "Kalimba", {"kind": "library", "name": "kalimba"})
    assert res["zones_added"] == 11
    assert res["suggested_track_gain_db"] == 4.8
    assert any("cents off pitch" in n for n in res["notes"])


def test_load_library_instrument_refuses_a_partial_fetch(client, project, lib_dir):
    _place_sfz(lib_dir, "harp", samples=False)
    project.tracks.append(_make_track(project, "Harp"))
    with pytest.raises(FileNotFoundError, match=r"only partly fetched: 25 of 26 files"):
        load_instrument(client, "Harp", {"kind": "library", "name": "harp"})
    assert project.resolve_track("Harp").fx == []


async def test_load_library_instrument_explains_a_missing_fetch(mcp_client, project):
    project.tracks.append(_make_track(project, "Harp"))
    async with mcp_client as c:
        res = await c.call_tool("load_library_instrument",
                                {"track": "Harp", "instrument": "harp"}, raise_on_error=False)
    assert res.is_error and "fetch_instrument('harp', confirm=True)" in str(res.content)


# --------------------------------------------------------------------------- ladder
def test_ladder_uses_a_fetched_library_instrument_before_stock():
    got = select_instrument("strings", ["VSTi: ReaSynth (Cockos)"],
                            library={"id": "violin_section", "role": "strings"})
    assert got == {"kind": "library", "name": "violin_section", "source": "library"}


def test_ladder_prefers_installed_plugins_and_the_pack_over_the_library():
    lib = {"id": "soft_upright_piano", "role": "keys"}
    assert select_instrument("keys", ["Surge XT"], library=lib)["source"] == "installed"
    got = select_instrument("keys", ["ReaSynth"], pack={"id": "piano"}, library=lib)
    assert got["source"] == "pack"


def test_ladder_is_unchanged_when_nothing_is_fetched():
    for role in ("keys", "bass", "guitar", "strings", "cello"):
        assert choose_instrument(role, ["VSTi: ReaSynth (Cockos)"]) == {
            "kind": "named", "name": "ReaSynth", "source": "stock"}
    assert choose_instrument("drums", [])["kind"] == "drumkit"


def test_choose_instrument_finds_a_fetched_library_instrument(monkeypatch, client, project,
                                                              lib_dir):
    inst = _place_sfz(lib_dir, "violin_section")
    monkeypatch.setattr(library, "installed_instruments",
                        lambda root=None, manifest=None: [inst])
    choice = choose_instrument("strings", ["VSTi: ReaSynth (Cockos)"])
    assert choice == {"kind": "library", "name": "violin_section", "source": "library"}
    project.tracks.append(_make_track(project, "Strings"))
    assert load_instrument(client, "Strings", choice)["zones_added"] == 11
