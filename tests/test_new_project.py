"""new_project / save_project (2026-10-27): a song gets its own REAPER project."""

from __future__ import annotations

import pytest

from fake_reaper import FakeReaperBridge, FakeReaperProject, make_handlers
from orpheus_mcp.bridge.client import BridgeClient, BridgeError


@pytest.fixture
def project():
    p = FakeReaperProject(tempo=92.0, name="test.rpp", path="C:/x/test.rpp")
    p.meter_changes = [(5, 3, 4)]
    return p


@pytest.fixture
def client(project, tmp_path):
    with FakeReaperBridge(tmp_path, make_handlers(project)):
        yield BridgeClient(bridge_dir=tmp_path)


def test_a_new_tab_is_a_clean_unsaved_project(client, project):
    client.call("create_track", name="Old")
    out = client.call("new_project_tab")
    assert out == {"opened": True, "project_path": "", "project_name": ""}
    assert project.tracks == [] and project.meter_changes == [] and project.tempo == 120.0


def test_save_as_then_in_place(client, project):
    client.call("new_project_tab")
    out = client.call("save_project", path="C:/songs/Attention, Please/Attention, Please.rpp")
    assert out["project_name"] == "Attention, Please.rpp"
    assert client.call("save_project")["project_path"].endswith("Attention, Please.rpp")


def test_save_refuses_a_path_that_is_not_a_project(client):
    with pytest.raises(BridgeError, match=".rpp"):
        client.call("save_project", path="C:/songs/mix.wav")


def test_project_tabs_are_listed_and_test_tabs_closed_without_losing_anything(client, project):
    # 2026-10-28: five tabs were open and the owner couldn't tell which was the song
    project.tabs = [
        {"path": "C:/Songs/Attention, Please.rpp", "tracks": 22, "current": True},
        {"path": "C:/scratch/unpack check.rpp", "tracks": 9, "unsaved": True},
        {"path": "", "tracks": 1, "unsaved": True},
    ]
    tabs = client.call("list_project_tabs")["tabs"]
    assert [(t["index"], t["name"], t["current"], t["unsaved"]) for t in tabs] == [
        (1, "Attention, Please.rpp", True, False), (2, "unpack check.rpp", False, True),
        (3, "", False, True)]
    with pytest.raises(BridgeError, match="unsaved changes"):
        client.call("close_project_tab", index=2)
    with pytest.raises(BridgeError, match="untitled"):
        client.call("close_project_tab", index=3, save=True)
    r = client.call("close_project_tab", index=2, save=True)
    assert r["saved"] is True and [t["name"] for t in r["tabs"]] == ["Attention, Please.rpp", ""]
    assert r["tabs"][0]["current"] is True
