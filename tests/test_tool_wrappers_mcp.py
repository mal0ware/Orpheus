"""Thin bridge tools that no other test called through MCP: each one called the way a client
calls it (in-memory FastMCP client, real BridgeClient, fake REAPER), checked on the fake's state."""

from __future__ import annotations

import pytest
from fastmcp import Client, FastMCP
from fastmcp.exceptions import ToolError

from fake_reaper import FakeReaperBridge, FakeReaperProject, make_handlers
from orpheus_mcp.registry import register_tools


@pytest.fixture
def project():
    return FakeReaperProject(tempo=100.0)


@pytest.fixture
def mcp_client(project, tmp_path, monkeypatch):
    monkeypatch.setattr("orpheus_mcp.bridge.client.DEFAULT_BRIDGE_DIR", tmp_path)
    import tempfile

    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))  # the drum kit's samples
    mcp = FastMCP(name="OrpheusWrappers")
    register_tools(mcp, profile="default")
    with FakeReaperBridge(tmp_path, make_handlers(project)):
        yield Client(mcp)


async def test_add_instrument_named_is_idempotent(mcp_client, project):
    async with mcp_client as c:
        await c.call_tool("create_track", {"name": "Pad"})
        first = (await c.call_tool("add_instrument", {"track": "Pad", "name": "ReaSynth"})).data
        again = (await c.call_tool("add_instrument", {"track": "Pad", "name": "ReaSynth"})).data
    assert (first["loaded"], first["already_present"]) == ("ReaSynth", False)
    assert again["already_present"] is True
    assert project.resolve_track("Pad").fx == ["ReaSynth"]


async def test_add_instrument_drumkit_loads_three_samples_from_temp(mcp_client, project, tmp_path):
    async with mcp_client as c:
        await c.call_tool("create_track", {"name": "Kit"})
        got = (await c.call_tool("add_instrument", {"track": "Kit", "kind": "drumkit"})).data
    assert got["loaded"] == "drumkit"
    assert project.resolve_track("Kit").fx == ["ReaSamplOmatic5000"] * 3
    assert sorted(p.name for p in (tmp_path / "tmp" / "orpheus_drumkit").iterdir()) == [
        "hat.wav", "kick.wav", "snare.wav"]


async def test_add_instrument_named_needs_a_name(mcp_client):
    async with mcp_client as c:
        await c.call_tool("create_track", {"name": "Pad"})
        with pytest.raises(ToolError, match="requires an instrument name"):
            await c.call_tool("add_instrument", {"track": "Pad"})


async def test_create_midi_item_spans_its_bars(mcp_client, project):
    async with mcp_client as c:
        await c.call_tool("create_track", {"name": "Keys"})
        got = (await c.call_tool("create_midi_item",
                                 {"track": "Keys", "start_bar": 3, "length_bars": 2})).data
    assert (got["start_bar"], got["length_bars"], got["item_index"]) == (3, 2, 0)
    take = project.resolve_track("Keys").takes[0]
    assert (take.item_start_qn, take.item_end_qn) == (8.0, 16.0)


async def test_play_stop_record_drive_the_transport(mcp_client, project):
    async with mcp_client as c:
        assert (await c.call_tool("play_stop_record", {"command": " Play "})).data[
            "play_state"] == 1
        assert project.play_state == 1
        await c.call_tool("play_stop_record", {"command": "stop"})
        assert project.play_state == 0
        with pytest.raises(ToolError, match="command must be one of"):
            await c.call_tool("play_stop_record", {"command": "rewind"})


async def test_set_time_signature_changes_the_bar_length(mcp_client, project):
    async with mcp_client as c:
        got = (await c.call_tool("set_time_signature", {"numerator": 6, "denominator": 8})).data
        with pytest.raises(ToolError):
            await c.call_tool("set_time_signature", {"numerator": 0})
    assert got == {"time_signature": [6, 8]}
    assert (project.ts_num, project.ts_den, project.qn_per_bar()) == (6, 8, 3.0)


async def test_remove_fx_takes_one_off_and_the_rest_move_up(mcp_client, project):
    async with mcp_client as c:
        await c.call_tool("create_track", {"name": "Vox"})
        for fx in ("ReaEQ", "ReaComp", "ReaDelay"):
            await c.call_tool("add_fx_by_name", {"track": "Vox", "name": fx})
        got = (await c.call_tool("remove_fx", {"track": "Vox", "fx_index": 1})).data
        with pytest.raises(ToolError, match="no effect at index 5"):
            await c.call_tool("remove_fx", {"track": "Vox", "fx_index": 5})
    assert got["removed"] == "ReaComp"
    assert [f.name for f in project.resolve_track("Vox").fx_chain] == ["ReaEQ", "ReaDelay"]


async def test_project_tabs_list_and_close(mcp_client, project):
    project.tabs = [{"path": "C:/songs/a.rpp", "current": True, "tracks": 3},
                    {"path": "", "unsaved": True},
                    {"path": "C:/songs/scratch.rpp", "unsaved": True}]
    async with mcp_client as c:
        listed = (await c.call_tool("list_project_tabs", {})).data["tabs"]
        with pytest.raises(ToolError, match="untitled"):
            await c.call_tool("close_project_tab", {"index": 2, "save": True})
        with pytest.raises(ToolError, match="unsaved changes"):
            await c.call_tool("close_project_tab", {"index": 3})
        closed = (await c.call_tool("close_project_tab", {"index": 3, "save": True})).data
    assert [(t["index"], t["name"], t["current"]) for t in listed] == [
        (1, "a.rpp", True), (2, "", False), (3, "scratch.rpp", False)]
    assert closed["saved"] is True and len(closed["tabs"]) == 2
