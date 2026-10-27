"""Tempo and time-signature changes at bar lines (spec 2026-10-27 §2), Python half: the MCP
tool's validation and payload, and the fake bridge's map (the executable spec for the Lua verb).

The song this was built for: 4/4 at 86 BPM, a 6/8 bridge from bar 37, back to 4/4 at bar 51,
and an outro that slows from 86 to 70 BPM over bars 61-65.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from fake_reaper import FakeReaperBridge, FakeReaperProject, make_handlers
from orpheus_mcp.bridge.client import BridgeClient
from orpheus_mcp.models import TempoChange
from orpheus_mcp.tools.transport import set_tempo_map_impl, tempo_points

SONG = [
    TempoChange(bar=1, bpm=86, meter=(4, 4)),
    TempoChange(bar=37, meter=(6, 8)),
    TempoChange(bar=51, meter=(4, 4)),
    TempoChange(bar=61, bpm=86, ramp=True),
    TempoChange(bar=65, bpm=70),
]


@pytest.fixture
def project():
    return FakeReaperProject(tempo=120.0)


@pytest.fixture
def client(project, tmp_path):
    with FakeReaperBridge(tmp_path, make_handlers(project)):
        yield BridgeClient(bridge_dir=tmp_path)


def test_points_carry_only_what_each_change_sets():
    assert tempo_points(SONG) == [
        {"bar": 1, "bpm": 86.0, "meter": [4, 4]},
        {"bar": 37, "meter": [6, 8]},
        {"bar": 51, "meter": [4, 4]},
        {"bar": 61, "bpm": 86.0, "ramp": True},
        {"bar": 65, "bpm": 70.0},
    ]


@pytest.mark.parametrize("bad", [
    {"bar": 0, "bpm": 90},
    {"bar": 3, "bpm": 0},
    {"bar": 3, "bpm": 1000},
    {"bar": 3, "meter": (4, 3)},
    {"bar": 3, "meter": (0, 4)},
    {"bar": 3, "meter": (33, 4)},
])
def test_bad_changes_are_refused_by_the_model(bad):
    with pytest.raises(ValidationError):
        TempoChange(**bad)


def test_two_changes_at_one_bar_are_refused_before_the_bridge(client, project):
    with pytest.raises(ValueError, match="bar 9"):
        set_tempo_map_impl(client, [TempoChange(bar=9, bpm=90), TempoChange(bar=9, meter=(3, 4))])
    assert project.tempo_changes == [] and project.meter_changes == []


def test_the_song_map_lands_on_its_bars(client, project):
    out = set_tempo_map_impl(client, SONG)
    assert out["replaced"] is True
    by_bar = {pt["bar"]: pt for pt in out["tempo_map"]}
    assert sorted(by_bar) == [1, 37, 51, 61, 65]
    assert by_bar[1]["bpm"] == 86.0 and by_bar[1]["meter"] == [4, 4]
    assert by_bar[37]["meter"] == [6, 8] and by_bar[37]["bpm"] == pytest.approx(86.0)
    assert by_bar[51]["meter"] == [4, 4]
    assert by_bar[61]["linear"] is True
    assert by_bar[65]["bpm"] == pytest.approx(70.0)
    # 36 bars of 4/4, then 14 bars of 6/8 (3 QN each): bar 51 starts at QN 144 + 42 = 186.
    assert by_bar[37]["qn"] == pytest.approx(144.0)
    assert by_bar[51]["qn"] == pytest.approx(186.0)
    assert by_bar[51]["time_s"] == pytest.approx(186.0 * 60 / 86)


def test_bar_times_follow_tempo_changes(client):
    set_tempo_map_impl(client, [TempoChange(bar=1, bpm=120), TempoChange(bar=5, bpm=60)])
    assert client.call("get_bar_time", bar=5)["time_s"] == pytest.approx(8.0)   # 16 QN at 120
    assert client.call("get_bar_time", bar=6)["time_s"] == pytest.approx(12.0)  # + 4 QN at 60
    assert client.call("get_bar_time", bar=6)["bpm"] == pytest.approx(60.0)


def test_a_ramp_glides_to_the_next_tempo_linearly_in_time(project):
    # REAPER, live 2026-10-27: 92 -> 70 BPM over bars 11-13 (8 QN) took 5.926 s, and bar 12
    # (half the beats) read 81.74 BPM: a glide linear in time, not per beat.
    project.tempo = 92.0
    project.tempo_changes = [(11, 92.0, True), (13, 70.0, False)]
    t11 = project.qn_to_time(40.0)
    assert t11 == pytest.approx(40 * 60 / 92)
    assert project.qn_to_time(48.0) - t11 == pytest.approx(5.926, abs=1e-3)
    assert project.tempo_at_qn(44.0) == pytest.approx(81.74, abs=0.01)
    assert project.time_to_qn(project.qn_to_time(45.5)) == pytest.approx(45.5)
    assert project.bar_beat_at(project.qn_to_time(49.0)) == (13, pytest.approx(2.0))


def test_replace_false_adds_to_the_map(client, project):
    project.meter_changes = [(5, 3, 4)]
    set_tempo_map_impl(client, [TempoChange(bar=9, bpm=100)], replace=False)
    assert project.meter_changes == [(5, 3, 4)]
    assert project.tempo_changes == [(9, 100.0, False)]


def test_replace_clears_old_changes_and_keeps_bar_one(client, project):
    project.ts_num, project.ts_den = 3, 4
    project.meter_changes = [(5, 4, 4)]
    project.tempo_changes = [(7, 90.0, False)]
    set_tempo_map_impl(client, [TempoChange(bar=9, meter=(6, 8))])
    assert project.meter_changes == [(9, 6, 8)]
    assert (project.ts_num, project.ts_den, project.tempo) == (3, 4, 120.0)


def test_a_change_without_bpm_keeps_the_tempo_there(client, project):
    out = set_tempo_map_impl(client, [TempoChange(bar=1, bpm=92), TempoChange(bar=5, meter=(7, 8))])
    assert {p["bar"]: p["bpm"] for p in out["tempo_map"]}[5] == pytest.approx(92.0)


def test_the_bridge_refuses_bad_points_even_without_the_model(client, project):
    from orpheus_mcp.bridge.client import BridgeError

    with pytest.raises(BridgeError, match="bad meter"):
        client.call("set_tempo_map", points=[{"bar": 3, "meter": [4, 5]}])
    assert project.meter_changes == []
