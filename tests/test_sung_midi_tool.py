"""align_vocal_take(midi=True) through the fake bridge (2026-10-28): the notes a take actually
sang, on REAPER's bars, and where they differ from the written melody. A synthetic take sung 3%
fast that changes two notes, drops one and adds one; a 6/8 bridge and a slowing outro; a 6/8
REAPER doesn't have; a note sung before the first bar. The MIDI track appears only with the
import."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastmcp import Client, FastMCP

from fake_reaper import FakeReaperBridge, make_handlers
from orpheus_mcp.analysis import take_unpack as tu
from orpheus_mcp.analysis import vocal_align as va
from orpheus_mcp.bridge.client import BridgeClient
from orpheus_mcp.registry import register_tools
from orpheus_mcp.tools import sketch
from orpheus_mcp.tools.sketch import SKETCH_PREFIX, align_vocal_take_impl
from vocal_takes import BPM, first_sung, project_for, reaper_time, sheet, sing_changed

pytestmark = pytest.mark.analysis  # DTW is librosa's


@pytest.fixture
def bridge_dir(tmp_path, monkeypatch):
    d = tmp_path / "bridge"
    d.mkdir()
    monkeypatch.setattr("orpheus_mcp.bridge.client.DEFAULT_BRIDGE_DIR", d)
    return d


def _sketch(folder: Path, take, sections: list[str], start_bar: int = 3) -> Path:
    """A render_sketch folder: the take's WAV and its sketch.json."""
    folder.mkdir(parents=True)
    wav = folder / f"{sections[0]} to {sections[-1]} #1.wav"
    sf.write(str(wav), take.audio.astype(np.float32), take.sr, subtype="FLOAT")
    (folder / "sketch.json").write_text(json.dumps({
        "label": f"{sections[0]} to {sections[-1]}", "sections": sections,
        "start_bar": start_bar, "tempo_bpm": BPM, "part": 1, "variation": 1, "lm_seed": 1,
        "seed": 1, "wav": wav.name, "replay": None}), encoding="utf-8")
    return wav


def _vocal(tmp_path: Path, take) -> Path:
    stem = tmp_path / "vocal.wav"
    sf.write(str(stem), take.audio.astype(np.float32), take.sr)
    return stem


def _changes(melody: va.Melody):
    """Two notes sung a whole step up (never into a neighbour's pitch), one left out, and one
    note sung in the rest a phrase ends with (score seconds)."""
    notes = melody.notes

    def lone(i: int, p: int) -> bool:
        return all(notes[j].pitch != p for j in (i - 1, i + 1) if 0 <= j < len(notes))

    change = {i: notes[i].pitch + 2 for i in (5, 33) if lone(i, notes[i].pitch + 2)}
    assert len(change) == 2
    rests = [a.end_s for a, b in zip(notes, notes[1:], strict=False) if b.start_s - a.end_s > 0.5]
    add = ((rests[1] + 0.1, rests[1] + 0.4, 81),)
    return change, (12,), add


def test_midi_without_the_import_reports_the_changes_and_writes_nothing(tmp_path, bridge_dir,
                                                                        monkeypatch):
    s = sheet()
    project = project_for(s)
    names = [x.name for x in s.sections]
    first = first_sung(s)
    melody = va.written_melody(s, first, None, bpm=BPM)
    change, drop, add = _changes(melody)
    take = sing_changed(melody, speed=1.03, change=change, drop=drop, add=add)
    wav = _sketch(tmp_path / "sk", take, names[first:])
    monkeypatch.setattr(sketch, "MAX_CHANGES", 3)
    with FakeReaperBridge(bridge_dir, make_handlers(project)):
        r = align_vocal_take_impl(BridgeClient(), wav, s, vocal_stem=_vocal(tmp_path, take),
                                  pitch_tracker=lambda a, sr: take.pitch, midi=True)

    # read-only: no track, no undo step
    assert project.tracks == [] and project.undo_events == []
    sm = r["sung_melody"]
    assert sm["imported"] is False and sm["track"] is None and sm["at_bar"] == 3
    assert sm["notes"] == len(melody.notes) - 1 + 1  # one left out, one added

    # every change, at the written note's bar and beat as REAPER counts them
    notes = melody.notes
    want = [("changed", notes[i].start_s, tu.note_name(notes[i].pitch), tu.note_name(p))
            for i, p in change.items()]
    want += [("dropped", notes[i].start_s, tu.note_name(notes[i].pitch), None) for i in drop]
    want.sort(key=lambda w: w[1])
    data = json.loads(Path(r["pieces_json"]).read_text(encoding="utf-8"))["sung_melody"]
    changes = data["changes"]
    assert sm["changes_total"] == len(changes) == 4
    assert sm["changes"] == changes[:3]
    assert any("differs from the written melody in 4 places" in w for w in r["warnings"])
    written = [c for c in changes if c["change"] != "added"]
    for c, (kind, at, wrote, sang) in zip(written, want, strict=True):
        bar, beat = project.bar_beat_at(reaper_time(project, melody, at))
        assert (c["change"], c["written"], c["sung"]) == (kind, wrote, sang)
        assert c["bar"] == bar and c["beat"] == pytest.approx(beat, abs=0.01)
        assert c["section"] in names
    assert [c["semitones"] for c in written if c["change"] == "changed"] == [2, 2]
    (extra,) = [c for c in changes if c["change"] == "added"]
    bar, beat = project.bar_beat_at(reaper_time(project, melody, add[0][0]))
    assert (extra["sung"], extra["written"], extra["bar"]) == ("A5", None, bar)
    assert extra["beat"] == pytest.approx(beat, abs=0.1)

    rows = {row["section"]: row for row in r["sung_vs_written"]}
    assert sum(row["changed"] for row in rows.values()) == 2
    assert sum(row["dropped"] for row in rows.values()) == 1
    assert sum(row["added"] for row in rows.values()) == 1
    assert sum(row["written_notes"] for row in rows.values()) == len(notes)
    assert "Instrumental" not in rows

    # the JSON holds every note, on the bars and in project seconds
    assert len(data["notes"]) == sm["notes"]
    assert set(data["notes"][0]) == {"pitch", "start_beat", "duration_beats", "velocity",
                                     "start_s", "end_s"}
    assert data["sung_vs_written"] == r["sung_vs_written"]


def test_the_import_adds_a_muted_midi_track_on_reapers_beats_through_6_8_and_a_ramp(
        tmp_path, bridge_dir):
    s = sheet(odd_meter=True, ramp=True)
    project = project_for(s)
    names = [x.name for x in s.sections]
    first = first_sung(s)
    melody = va.written_melody(s, first, None, bpm=BPM)
    take = sing_changed(melody, speed=1.03)  # sung as written
    wav = _sketch(tmp_path / "sk", take, names[first:])
    with FakeReaperBridge(bridge_dir, make_handlers(project)):
        r = align_vocal_take_impl(BridgeClient(), wav, s, vocal_stem=_vocal(tmp_path, take),
                                  pitch_tracker=lambda a, sr: take.pitch, midi=True,
                                  import_to_reaper=True)
        sm = r["sung_melody"]
        got = BridgeClient().call("get_track_midi", track=sm["track_guid"], at_bar=3)["notes"]

    vocal, midi = project.tracks
    assert vocal.name == r["track"] == f"{SKETCH_PREFIX}{wav.stem} aligned"
    assert midi.name == sm["track"] == f"{SKETCH_PREFIX}{wav.stem} aligned · sung melody (MIDI)"
    assert midi.guid == sm["track_guid"] and sm["imported"] is True and sm["import_error"] is None
    assert midi.mute is True and vocal.mute is False
    assert midi.color == "#FF5FAF"
    assert [fx.name for fx in midi.fx_chain] == ["ReaSynth"]
    assert sm["changes_total"] == 0 and sm["range"] == [
        tu.note_name(min(n.pitch for n in melody.notes)),
        tu.note_name(max(n.pitch for n in melody.notes))]
    assert all(row["same_share"] == 1.0 for row in r["sung_vs_written"])

    # each written note has its sung note where REAPER's bars put it (in quarter notes from
    # bar 3): as close as the aligned vocal (50 ms) plus the pitch track's 10 ms frames, and
    # inside the slowing outro's pieces within 0.2 s
    qn0 = project.bar_start_qn(3)
    outro = melody.sections[-1]
    assert len(got) == len(melody.notes)
    for n in melody.notes:
        t = reaper_time(project, melody, n.start_s)
        want = project.time_to_qn(t) - qn0
        near = min((g for g in got if g["pitch"] == n.pitch),
                   key=lambda g: abs(g["start_beat"] - want))
        sung_t = project.qn_to_time(qn0 + near["start_beat"])
        assert abs(sung_t - t) < (0.2 if n.start_s >= outro.start_s else 0.07), n


def _landed(result: dict, take) -> list[tuple[float, va.WrittenNote]]:
    """Each sung note's onset where the aligned vocal put it (project seconds), from the pieces
    JSON."""
    pieces = json.loads(Path(result["pieces_json"]).read_text(encoding="utf-8"))["pieces"]
    out = []
    for (a, _e, _p), note in zip(take.sung, take.written, strict=True):
        for p in pieces:
            if p["kept"] and p["sung_s"][0] <= a + 0.05 < p["sung_s"][1]:
                out.append((p["placed_s"] + a - p["sung_s"][0], note))
                break
    return out


def test_midi_follows_reapers_own_quarters_where_its_meter_differs(tmp_path, bridge_dir):
    """REAPER has no 6/8 bridge: the take's 3-quarter bridge bars go on REAPER's 4/4 bar lines,
    and each MIDI note sounds where the aligned vocal sings it. (Counting the sheet's quarters
    instead would put the bridge's notes a beat earlier for every bar into it.)"""
    s = sheet(odd_meter=True)
    project = project_for(sheet())
    names = [x.name for x in s.sections]
    first = first_sung(s)
    melody = va.written_melody(s, first, None, bpm=BPM)
    take = sing_changed(melody, speed=1.0)
    with FakeReaperBridge(bridge_dir, make_handlers(project)):
        r = align_vocal_take_impl(BridgeClient(), _vocal(tmp_path, take), s,
                                  sections=names[first:], pitch_tracker=lambda a, sr: take.pitch,
                                  midi=True, import_to_reaper=True)
        got = BridgeClient().call("get_track_midi", track=r["sung_melody"]["track_guid"],
                                  at_bar=3)["notes"]
    assert any("REAPER's meter at bar 21" in w for w in r["warnings"])
    qn0 = project.bar_start_qn(3)
    bridge = melody.sections[-1]
    landed = _landed(r, take)
    assert len(landed) == len(melody.notes)
    for t, n in landed:
        near = min((g for g in got if g["pitch"] == n.pitch),
                   key=lambda g: abs(project.qn_to_time(qn0 + g["start_beat"]) - t))
        assert abs(project.qn_to_time(qn0 + near["start_beat"]) - t) < 0.03, n
    late = [(t, n) for t, n in landed if n.start_s >= bridge.start_s + 4.0]  # its last 2 bars
    assert len(late) >= 3
    assert all(project.bar_beat_at(t)[0] >= 23 for t, _n in late)


def test_a_note_sung_before_the_first_bar_starts_the_midi_a_bar_early(tmp_path, bridge_dir):
    s = sheet()
    project = project_for(s)
    names = [x.name for x in s.sections]
    first = first_sung(s)
    melody = va.written_melody(s, first, None, bpm=BPM)
    take = sing_changed(melody, lead_s=1.0, add=((-0.45, -0.12, 69),))  # a pickup into bar 3
    with FakeReaperBridge(bridge_dir, make_handlers(project)):
        r = align_vocal_take_impl(BridgeClient(), _vocal(tmp_path, take), s,
                                  sections=names[first:], pitch_tracker=lambda a, sr: take.pitch,
                                  midi=True, import_to_reaper=True)
        sm = r["sung_melody"]
        got = BridgeClient().call("get_track_midi", track=sm["track_guid"], at_bar=2)["notes"]
    assert sm["at_bar"] == 2
    bar3 = project.qn_to_time(project.bar_start_qn(3))
    pickup = min(got, key=lambda g: g["start_beat"])
    assert pickup["pitch"] == 69
    assert project.qn_to_time(project.bar_start_qn(2) + pickup["start_beat"]) == pytest.approx(
        bar3 - 0.45, abs=0.05)
    (extra,) = [c for c in sm["changes"] if c["change"] == "added"]
    bar, beat = project.bar_beat_at(bar3 - 0.45)
    assert (extra["bar"], extra["sung"], extra["section"]) == (2, "A4", "Verse 1")
    assert extra["beat"] == pytest.approx(beat, abs=0.1)
    assert sm["changes_total"] == 1


def test_no_midi_unless_asked(tmp_path, bridge_dir):
    s = sheet()
    names = [x.name for x in s.sections]
    first = first_sung(s)
    take = sing_changed(va.written_melody(s, first, None, bpm=BPM), speed=1.03)
    project = project_for(s)
    with FakeReaperBridge(bridge_dir, make_handlers(project)):
        r = align_vocal_take_impl(BridgeClient(), _vocal(tmp_path, take), s,
                                  sections=names[first:], pitch_tracker=lambda a, sr: take.pitch,
                                  import_to_reaper=True)
    assert "sung_melody" not in r and "sung_vs_written" not in r
    assert [t.name for t in project.tracks] == [r["track"]]
    assert "sung_melody" not in json.loads(Path(r["pieces_json"]).read_text(encoding="utf-8"))


async def test_the_tool_offers_midi(monkeypatch):
    monkeypatch.delenv("ORPHEUS_NC_BACKENDS", raising=False)
    mcp = FastMCP(name="MidiTest")
    register_tools(mcp, profile="default")
    async with Client(mcp) as c:
        tool = {t.name: t for t in await c.list_tools()}["align_vocal_take"]
    assert tool.inputSchema["properties"]["midi"]["default"] is False
    assert "sung_vs_written" in (tool.description or "")
