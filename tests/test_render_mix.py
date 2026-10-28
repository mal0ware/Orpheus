"""render_mix_region (2026-10-28): the whole mix as heard, master chain on, through the fake."""

from __future__ import annotations

import pytest

from fake_reaper import FakeReaperBridge, FakeReaperProject, make_handlers
from orpheus_mcp.bridge.client import BridgeClient, BridgeError


@pytest.fixture
def project():
    return FakeReaperProject(tempo=86.0)


@pytest.fixture
def client(project, tmp_path):
    with FakeReaperBridge(tmp_path, make_handlers(project)):
        yield BridgeClient(bridge_dir=tmp_path)


def _with_notes(client, name):
    guid = client.call("create_track", name=name)["guid"]
    client.call("insert_midi_notes", track=guid, at_bar=1,
                notes=[{"pitch": 60, "start_beat": 0.0, "duration_beats": 1.0}])
    return guid


def test_the_mix_renders_with_the_master_chain_and_ignores_listening_solos(client, project,
                                                                         tmp_path):
    keys = _with_notes(client, "Keys")
    _with_notes(client, "Pad")
    project.resolve_track(keys).i_solo = 2   # the owner soloed Keys to listen
    out = client.call("render_mix_region", start_s=0.0, end_s=2.0, out_dir=str(tmp_path),
                      basename="mix_master_0-2000")
    assert out["master_fx"] is True and out["path"].endswith("mix_master_0-2000.wav")
    assert project.render_observed_master_fxen == 1
    assert project.render_observed_solos == [0, 0]     # the whole mix, not just Keys
    assert project.resolve_track(keys).i_solo == 2     # and the solo is back afterwards


def test_respect_solos_renders_what_is_soloed(client, project, tmp_path):
    keys = _with_notes(client, "Keys")
    project.resolve_track(keys).i_solo = 2
    client.call("render_mix_region", start_s=0.0, end_s=2.0, out_dir=str(tmp_path),
                basename="solo", respect_solos=True)
    assert project.render_observed_solos == [2]


def test_the_master_chain_can_be_left_out(client, project, tmp_path):
    _with_notes(client, "Keys")
    out = client.call("render_mix_region", start_s=0.0, end_s=2.0, out_dir=str(tmp_path),
                      basename="pre", master_fx=False)
    assert out["master_fx"] is False and project.render_observed_master_fxen == 0
    assert project.master_fxen == 1  # restored


def test_an_empty_project_renders_silence_and_is_refused(client, tmp_path):
    with pytest.raises(BridgeError, match="silent"):
        client.call("render_mix_region", start_s=0.0, end_s=1.0, out_dir=str(tmp_path),
                    basename="empty")


def test_master_is_a_track_effects_can_go_on(client, project):
    client.call("add_fx_by_name", track="master", name="ReaComp")
    assert [fx.name for fx in project.master.fx_chain] == ["ReaComp"]
    assert client.call("get_fx_params", track="MASTER", fx_index=0)["fx_name"] == "ReaComp"
