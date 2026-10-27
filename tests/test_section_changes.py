"""Sections with their own meter, tempo and key (spec 2026-10-27 §3): effective settings, the
REAPER tempo map they need, YuE2 scores that change meter and key inside, parts split at tempo
changes, and the whole thing laid into the fake REAPER.

The shape is the owner's song: E-flat 4/4 at 86 BPM, a 6/8 bridge, a final chorus up a step in
F, and an outro that slows to 70 BPM.
"""

from __future__ import annotations

import pytest

from fake_reaper import FakeReaperBridge, FakeReaperProject, make_handlers
from orpheus_mcp.bridge.client import BridgeClient
from orpheus_mcp.models import LeadSheet, LeadSheetSection
from orpheus_mcp.notation.leadsheet import resolve_lead_sheet, section_settings, tempo_map_for
from orpheus_mcp.notation.yue2_abc import export_yue2, part_sheet, split_parts
from orpheus_mcp.notation.yue2_check import check_yue2_abc
from orpheus_mcp.tools.leadsheet import arrange_lead_sheet_impl, export_yue2_score_impl


def _sec(name, bars, **kw):
    return LeadSheetSection(name=name, bars=bars, **kw)


def song() -> LeadSheet:
    return LeadSheet(key="Eb", mode="major", meter=(4, 4), tempo_bpm=86, style="piano pop",
                     sections=[
                         _sec("Verse 1", 2, chart="Eb | Gm", melody="Eb4:h G4:h Bb4:w",
                              syllables="sun comes in"),
                         _sec("Chorus", 2, chart="Ab | Eb", melody="Bb4:q G4:q Ab4:q Eb4:q r:w",
                              syllables="at-ten-tion please"),
                         _sec("Bridge", 2, meter=(6, 8), chart="Cm | Ab",
                              melody="C5:q. Bb4:q. Ab4:q. G4:q.",
                              syllables="a wo-man in"),
                         _sec("Final Chorus", 2, meter=(4, 4), key="F",
                              chart="Bb | F", melody="C5:q A4:q Bb4:q F4:q r:w",
                              syllables="at-ten-tion please"),
                         _sec("Outro", 1, ramp_to_bpm=70, chart="Bb", melody="F4:w",
                              syllables="please"),
                     ])


def test_settings_carry_over_and_follow_ramps():
    st = section_settings(song())
    assert [s.start_bar for s in st] == [1, 3, 5, 7, 9]
    assert [s.meter for s in st] == [(4, 4), (4, 4), (6, 8), (4, 4), (4, 4)]
    assert [s.key for s in st] == ["Eb", "Eb", "Eb", "F", "F"]
    assert st[4].ramp and (st[4].tempo_bpm, st[4].end_bpm) == (86.0, 70.0)
    assert st[2].quarters == 6.0  # two bars of 6/8


def test_a_section_after_a_ramp_starts_at_the_ramps_tempo():
    sheet = LeadSheet(key="C", tempo_bpm=100, sections=[
        _sec("A", 2, ramp_to_bpm=80), _sec("B", 2)])
    assert section_settings(sheet)[1].tempo_bpm == 80.0


def test_tempo_map_for_the_song():
    changes, warnings = tempo_map_for(song())
    assert warnings == []
    got = [c.model_dump(exclude_defaults=True) for c in changes]
    assert got == [
        {"bar": 1, "bpm": 86.0, "meter": (4, 4)},
        {"bar": 5, "meter": (6, 8)},
        {"bar": 7, "meter": (4, 4)},
        {"bar": 9, "bpm": 86.0, "ramp": True},
        {"bar": 10, "bpm": 70.0},  # the last section's ramp ends one bar after the song
    ]


def test_a_ramp_into_a_section_with_its_own_tempo_is_warned():
    sheet = LeadSheet(key="C", tempo_bpm=100, sections=[
        _sec("A", 2, ramp_to_bpm=80), _sec("B", 2, tempo_bpm=120)])
    changes, warnings = tempo_map_for(sheet)
    assert [c.bpm for c in changes] == [100.0, 120.0]
    assert changes[0].ramp is True
    assert "glides to 120 instead" in warnings[0]


def test_charts_and_melodies_resolve_in_their_own_meter():
    resolved, warnings = resolve_lead_sheet(song())
    bridge = resolved.sections[2]
    assert [(c.symbol, c.bar, c.beats) for c in bridge.chords] == [("Cm", 1, 3.0), ("Ab", 2, 3.0)]
    assert bridge.meter == (6, 8) and resolved.sections[3].key == "F"
    assert not [w for w in warnings if "runs past" in w]


def test_one_score_carries_meter_and_key_changes_in_both_voices():
    resolved, _ = resolve_lead_sheet(song())
    sheet = resolved.model_copy(update={"sections": resolved.sections[:4]})  # one tempo
    out = export_yue2(sheet)
    assert check_yue2_abc(out.abc) == []
    lines = out.abc.splitlines()
    assert lines[3] == "L:1/32"  # 6/8 needs the finer grid, for every section
    assert lines[2] == "M:4/4" and lines[7] == "K:Eb"
    bridge_at = lines.index("% bridge")
    assert lines[bridge_at + 1:bridge_at + 3] == ["V: Vocal", "M:6/8"]
    assert lines[bridge_at + 4:bridge_at + 6] == ["V: Ins", "M:6/8"]
    final_at = lines.index("% chorus", bridge_at)
    assert lines[final_at + 1:final_at + 4] == ["V: Vocal", "M:4/4", "K:F"]
    assert not any("changes tempo" in w for w in out.warnings)


def test_parts_split_at_tempo_changes_and_ramps_end_a_part():
    resolved, _ = resolve_lead_sheet(LeadSheet(key="C", tempo_bpm=90, sections=[
        _sec("Intro", 2, tempo_bpm=72), _sec("Verse", 4, tempo_bpm=90), _sec("Chorus", 4),
        _sec("Outro", 4, ramp_to_bpm=60), _sec("Tag", 2)]))
    parts = split_parts(resolved)
    assert [(t.sections, t.start_bar, t.tempo_bpm) for t in parts] == [
        (["Intro"], 1, 72.0), (["Verse", "Chorus", "Outro"], 3, 90.0), (["Tag"], 15, 60.0)]
    assert parts[1].drift_s < 0 and "ahead of the bars" in (parts[1].note or "")
    # 16 QN sung at 90 = 10.67 s; REAPER's glide 90 -> 60 is linear in time: 16 * 120 / 150
    assert parts[1].drift_s == pytest.approx(16 * 60 / 90 - 16 * 120 / 150, abs=0.01)
    sub = part_sheet(resolved, parts[2])
    assert sub.tempo_bpm == 60.0 and [s.name for s in sub.sections] == ["Tag"]


def test_the_song_is_one_part_because_only_its_last_section_slows():
    out = export_yue2_score_impl(song())
    assert "parts" not in out and out["valid"], out["errors"]
    assert "M:6/8" in out["abc"] and "K:F" in out["abc"]
    assert any("Outro glides from 86 to 70 BPM" in w for w in out["warnings"])


def test_a_tempo_jump_makes_two_parts():
    sheet = song()
    sheet.sections[3] = sheet.sections[3].model_copy(update={"tempo_bpm": 92})
    out = export_yue2_score_impl(sheet)
    assert [t["start_bar"] for t in out["parts"]] == [1, 7]
    assert [t["tempo_bpm"] for t in out["parts"]] == [86.0, 92.0]
    assert all(t["valid"] for t in out["parts"])
    assert "Q:1/4=92" in out["parts"][1]["abc"]
    assert out["parts"][1]["abc"].splitlines()[7] == "K:F"  # the part starts in its own key


@pytest.fixture
def project():
    return FakeReaperProject(tempo=120.0)


@pytest.fixture
def client(project, tmp_path):
    with FakeReaperBridge(tmp_path, make_handlers(project)):
        yield BridgeClient(bridge_dir=tmp_path)


def test_arrange_writes_the_tempo_map_and_places_sections_on_their_bars(client, project):
    out = arrange_lead_sheet_impl(client, song())
    assert project.tempo == 86.0 and (project.ts_num, project.ts_den) == (4, 4)
    assert project.meter_changes == [(5, 6, 8), (7, 4, 4)]
    assert (9, 86.0, True) in project.tempo_changes and (10, 70.0, False) in project.tempo_changes
    assert [s["bar"] for s in out["sections"]] == [1, 3, 5, 7, 9]
    assert out["tempo_map"][1] == {"bar": 5, "meter": (6, 8)}
    final = next(m for m in project.markers if m["name"] == "Final Chorus")
    # bars 1-4 in 4/4 (16 QN) + bars 5-6 in 6/8 (6 QN): the final chorus starts at QN 22
    assert final["bar"] == 7 and project.bar_start_qn(7) == pytest.approx(22.0)
    # the final chorus's first melody note (C5) lands on bar 7's downbeat
    notes = client.call("get_track_midi", track="Lead", at_bar=7)["notes"]
    assert [(n["pitch"], n["start_beat"]) for n in notes if n["start_beat"] == 0.0] == [(72, 0.0)]
    # the bridge's dotted quarters start bar 5 at QN 16 and run 1.5 QN each
    bridge = client.call("get_track_midi", track="Lead", at_bar=5)["notes"]
    assert [n["start_beat"] for n in bridge if 0 <= n["start_beat"] < 6] == [0.0, 1.5, 3.0, 4.5]
