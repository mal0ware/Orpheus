"""End to end: the real server over stdio, driven by an MCP client, against the fake REAPER.

``examples/demo_session.py`` starts ``orpheus-mcp`` in its own process (the way Claude Desktop
or Claude Code does), lists its tools and runs a short session: tempo map, four tracks of MIDI
with instruments, markers, an EQ, an effect recipe, levels, a folder, a hand edit noticed by
``project_changes``, a mix bounce and a save. These tests check the fake REAPER's state after
that session (what landed in the project, not what the tools said), and that the committed
transcript ``examples/demo_transcript.md`` is what the session prints today.

If the transcript test fails after a deliberate change, regenerate it with
``python examples/demo_session.py`` and read the diff before committing it.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pytest
import soundfile as sf
from examples import demo_session as demo
from fastmcp import FastMCP

from orpheus_mcp.models import Note
from orpheus_mcp.registry import register_tools
from orpheus_mcp.theory.chords import resolve_progression, voice_lead
from orpheus_mcp.theory.melody import parse_melody
from orpheus_mcp.theory.patterns import bassline_notes, parse_drum_grid
from orpheus_mcp.tools.mix import load_param_maps, to_normalized

PPQ = 960  # the fake's ticks per quarter note, as REAPER's MIDI takes


@pytest.fixture(scope="module")
def run(tmp_path_factory) -> demo.SessionRun:
    return asyncio.run(demo.run_session(tmp_path_factory.mktemp("e2e")))


def _track(run, name):
    return run.project.resolve_track(name)


def _notes_qn(track):
    """(pitch, start_qn, end_qn, velocity) of a track's first take, in project quarter notes."""
    return [(n.pitch, n.start_ppq / PPQ, n.end_ppq / PPQ, n.velocity)
            for n in track.takes[0].notes]


# --------------------------------------------------------------------------- #
# The connection: tools and instructions as a client sees them
# --------------------------------------------------------------------------- #


async def test_stdio_lists_the_same_tools_as_the_default_profile(run):
    local = FastMCP(name="probe")
    register_tools(local, profile="default")
    expected = {t.name for t in await local.list_tools()}
    assert {t.name for t in run.tools} == expected
    assert len(expected) >= 60  # 80 with the [analysis] extra, fewer on a base install


def test_every_tool_says_whether_it_changes_the_project(run):
    for tool in run.tools:
        ann = tool.annotations
        assert ann is not None, tool.name
        assert bool(ann.readOnlyHint) != bool(ann.destructiveHint), tool.name


def test_the_session_tools_are_hinted_as_they_behave(run):
    hints = {t.name: t.annotations for t in run.tools}
    for name in ("get_connection_status", "list_tracks", "get_track_midi", "get_fx_params",
                 "get_project_timeline", "project_changes"):
        assert hints[name].readOnlyHint, name
    for name in ("new_project", "set_tempo_map", "create_track", "create_melody",
                 "apply_effect_recipe", "group_tracks", "render_mix_region", "save_project"):
        assert hints[name].destructiveHint, name


def test_instructions_arrive_on_connect(run):
    from orpheus_mcp.server import load_instructions

    assert run.instructions == load_instructions()


def test_only_the_missing_track_step_fails(run):
    failed = [(c.step.tool, c.step.args) for c in run.calls if c.is_error]
    assert failed == [("get_track_midi", {"track": "Strings"})]
    error = next(c.result for c in run.calls if c.is_error)
    assert "no track named 'Strings'" in error


# --------------------------------------------------------------------------- #
# What landed in the (fake) project
# --------------------------------------------------------------------------- #


def test_tempo_map_is_86_slowing_to_70(run):
    p = run.project
    assert (p.tempo, p.ts_num, p.ts_den, p.tempo_ramp) == (86.0, 4, 4, False)
    assert p.tempo_changes == [(5, 86.0, True), (9, 70.0, False)]
    assert p.meter_changes == []
    # bar 5 starts 16 beats in at a steady 86 BPM
    assert p.qn_to_time(p.bar_start_qn(5)) == pytest.approx(16 * 60 / 86)


def test_tracks_are_folded_in_order(run):
    tracks = run.project.tracks
    assert [t.name for t in tracks] == ["Band", "Keys", "Bass", "Drums", "Lead"]
    assert [t.folder_depth for t in tracks] == [1, 0, 0, -1, 0]
    assert tracks[0].color == "#884422"


def test_chords_are_the_voiced_progression_one_bar_each(run):
    voiced = voice_lead(resolve_progression(demo.CHORDS, key="A", mode="minor", octave=4))
    want = sorted((pitch, 4.0 * i, 4.0 * (i + 1), 90)
                  for i, chord in enumerate(voiced) for pitch in chord)
    assert sorted(_notes_qn(_track(run, "Keys"))) == want


def test_bass_plays_roots_and_fifths_under_the_chords(run):
    chords = resolve_progression(demo.CHORDS, key="A", mode="minor", octave=2)
    want = [(n["pitch"], n["start_beat"], n["start_beat"] + n["duration_beats"])
            for n in bassline_notes(chords, style="root_fifth")]
    notes = _notes_qn(_track(run, "Bass"))
    assert [n[:3] for n in notes] == want
    roots = [n[0] % 12 for n in notes if n[1] in (0.0, 4.0, 8.0, 12.0)]
    assert roots == [9, 5, 0, 7]  # A, F, C, G: i-VI-III-VII in A minor


def test_melody_reads_back_on_the_beats_it_was_written(run):
    written = parse_melody(demo.MELODY, key="A", mode="minor")
    assert [(n[0], n[1], n[2] - n[1]) for n in _notes_qn(_track(run, "Lead"))] == [
        (n["pitch"], n["start_beat"], n["duration_beats"]) for n in written]
    read = [Note(**n) for n in run.result("get_track_midi")["notes"]]
    assert [(n.pitch, n.start_beat, n.duration_beats) for n in read] == [
        (n["pitch"], n["start_beat"], n["duration_beats"]) for n in written]


def test_humanize_moved_the_drums_a_little_and_kept_every_hit(run):
    grid = sorted((h["pitch"], h["start_beat"], h["velocity"])
                  for h in parse_drum_grid(demo.DRUMS))
    got = sorted((n[0], n[1], n[3]) for n in _notes_qn(_track(run, "Drums")))
    assert [g[0] for g in got] == [g[0] for g in grid]
    max_shift_qn = 8 / 1000 * 86 / 60  # 8 ms at 86 BPM
    shifts = [abs(g[1] - w[1]) for g, w in zip(got, grid, strict=True)]
    assert max(shifts) <= max_shift_qn + 1 / PPQ
    assert any(s > 1 / PPQ for s in shifts)  # it did move something
    assert all(abs(g[2] - w[2]) <= 5 for g, w in zip(got, grid, strict=True))  # velocity


def test_instruments_load_so_every_part_is_audible(run):
    assert _track(run, "Keys").fx == ["ReaSynth"]
    assert _track(run, "Bass").fx == ["ReaSynth"]
    assert _track(run, "Lead").fx == ["ReaSynth"]
    assert set(_track(run, "Drums").fx) == {"ReaSamplOmatic5000"}


def test_eq_cut_is_written_as_the_mapped_knob_value(run):
    keys = _track(run, "Keys")
    assert [f.name for f in keys.fx_chain] == ["ReaEQ"]
    gain = load_param_maps()["ReaEQ"]["params"]["gain"]
    assert keys.fx_chain[0].params[gain["index"]] == pytest.approx(to_normalized(-3, gain))
    native = {p["mapped_name"]: p["value_native"]
              for p in run.result("get_fx_params")["params"] if "mapped_name" in p}
    assert native["gain"] == pytest.approx(-3.0)


def test_telephone_recipe_builds_its_whole_chain(run):
    lead = _track(run, "Lead")
    assert [f.name for f in lead.fx_chain] == [
        "RBJ Highpass/Lowpass Filters", "ReaEQ", "Saturation", "ReaComp"]
    assert all(f.params for f in lead.fx_chain)  # every effect had its params written
    result = run.result("apply_effect_recipe")
    assert result["applied"] is True and result["not_applied"] == []


def test_levels_colour_and_the_hand_edit(run):
    bass, lead = _track(run, "Bass"), _track(run, "Lead")
    assert bass.volume_db == pytest.approx(-4.5) and bass.color == "#3366CC"
    assert lead.mute is True


def test_markers_sit_on_their_bars(run):
    assert sorted((m["bar"], m["name"]) for m in run.project.markers) == [
        (1, "Verse"), (3, "the window holds the last light"), (5, "Slowdown")]
    timeline = run.result("get_project_timeline")
    assert [(m["bar"], m["beat"]) for m in timeline["markers"]] == [(1, 1.0), (3, 1.0), (5, 1.0)]


def test_list_tracks_shows_each_chain_and_item_count(run):
    rows = {r["name"]: r for r in run.result("list_tracks")}
    # each name as REAPER shows it, in the order the chain was built
    assert [f["name"] for f in rows["Keys"]["fx_chain"]] == [
        "VSTi: ReaSynth (Cockos)", "VST: ReaEQ (Cockos)"]
    assert [f["name"] for f in rows["Lead"]["fx_chain"]] == [
        "VSTi: ReaSynth (Cockos)", "JS: RBJ Highpass/Lowpass Filters", "VST: ReaEQ (Cockos)",
        "JS: Saturation", "VST: ReaComp (Cockos)"]
    # the plug-in maps still find a decorated name, as set_fx_param and recipes match them
    from orpheus_mcp.tools.mix import _plugin_entry

    assert _plugin_entry("VST: ReaEQ (Cockos)", load_param_maps())[0] == "ReaEQ"
    assert rows["Band"]["fx_chain"] == [] and rows["Band"]["num_items"] == 0
    assert rows["Drums"]["num_items"] == 1
    assert [rows[n]["index"] for n in ("Band", "Keys", "Bass", "Drums", "Lead")] == [1, 2, 3, 4, 5]


def test_project_changes_notices_the_mute(run):
    first, second = run.result("project_changes", 0), run.result("project_changes", 1)
    assert first["baseline_recorded"] is True and first["changes"] == []
    assert [c["summary"] for c in second["changes"]] == ["Track 'Lead' muted."]


def test_mix_bounce_is_a_real_wav_in_the_scratch_cache(run):
    path = run.result("render_mix_region")["path"]
    assert path.startswith(str(run.workdir / "cache"))
    audio, sr = sf.read(path)
    assert sr == 48000 and np.max(np.abs(audio)) > 0


def test_saved_where_asked_and_the_bridge_folder_is_clean(run):
    assert run.project.path == str(run.workdir / "songs" / "demo.rpp")
    leftovers = sorted(p.name for p in (run.workdir / "bridge").iterdir()
                       if p.name != "heartbeat.lock")
    assert leftovers == []  # every request was answered and every response collected


# --------------------------------------------------------------------------- #
# The transcript the README points at
# --------------------------------------------------------------------------- #


def test_committed_transcript_matches_this_session(run):
    text = demo.render_transcript(run)
    committed = demo.TRANSCRIPT.read_text(encoding="utf-8")
    assert committed == text, (
        "examples/demo_transcript.md is out of date: run `python examples/demo_session.py` "
        "and review the diff")
