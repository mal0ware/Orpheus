"""align_stem_take through the fake bridge (2026-10-28): a sketch's band stems, played 3% fast
like YuE2, go on REAPER's bars with stretch markers, through a 6/8 bridge and a slowing outro.
The fake's set_stretch_markers is the executable spec for the Lua verb
(tests/lua/test_stretch_handlers.lua is the other half)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastmcp import Client, FastMCP

from fake_reaper import FakeReaperBridge, FakeReaperProject, FakeTrack, make_handlers
from orpheus_mcp.analysis import vocal_align as va
from orpheus_mcp.backends import yue2
from orpheus_mcp.bridge.client import BridgeClient, BridgeError
from orpheus_mcp.models import LeadSheet
from orpheus_mcp.registry import register_tools
from orpheus_mcp.tools.sketch import UNPACK_COLOURS, align_stem_take_impl
from vocal_takes import BPM, band, first_sung, project_for, reaper_time, sheet, sing

pytestmark = pytest.mark.analysis  # DTW, onsets and beats are librosa's


@pytest.fixture
def bridge_dir(tmp_path, monkeypatch):
    d = tmp_path / "bridge"
    d.mkdir()
    monkeypatch.setattr("orpheus_mcp.bridge.client.DEFAULT_BRIDGE_DIR", d)
    return d


def _sketch(folder: Path, audio: np.ndarray, sr: int, sections: list[str], start_bar: int,
            stems: dict[str, np.ndarray] | None = None) -> Path:
    """A render_sketch folder after unpack: the take, its sketch.json and its stems."""
    folder.mkdir(parents=True)
    wav = folder / f"{sections[0]} #8602.wav"
    sf.write(str(wav), audio.astype(np.float32), sr, subtype="FLOAT")
    (folder / "sketch.json").write_text(json.dumps({
        "label": sections[0], "sections": sections, "start_bar": start_bar, "tempo_bpm": BPM,
        "part": 1, "variation": 1, "lm_seed": 8602, "seed": 8602, "wav": wav.name,
        "replay": None}), encoding="utf-8")
    if stems:
        (folder / "stems").mkdir()
        for name, data in stems.items():
            sf.write(str(folder / "stems" / f"{wav.stem} - {name}.wav"), data.astype(np.float32),
                     sr)
    return wav


def _take(s: LeadSheet, speed: float = 1.03):
    first = first_sung(s)
    names = [x.name for x in s.sections][first:]
    melody = va.written_melody(s, first, None, bpm=BPM)
    take = sing(melody, speed=speed)
    return names, melody, take, band(take, melody, speed=speed)


def _track(project: FakeReaperProject, name: str) -> FakeTrack:
    (tr,) = [t for t in project.tracks if t.name == name]
    return tr


def _kick_errors(project, melody, track: FakeTrack, kicks) -> tuple[np.ndarray, np.ndarray]:
    """Each kick played through the track's stretch markers, minus REAPER's time for its beat;
    and each kick's score quarter."""
    (item,) = track.items
    t = np.array([k[0] for k in kicks])
    q = np.array([k[1] for k in kicks])
    want = np.array([reaper_time(project, melody, x * 60.0 / BPM) for x in q])
    return item.plays_at(t) - want, q


def test_a_stem_3_percent_fast_lands_on_the_grid(tmp_path, bridge_dir):
    s = sheet()
    names, melody, take, b = _take(s)
    silent = np.zeros_like(b.piano)
    wav = _sketch(tmp_path / "sk", take.audio, take.sr, names, 3,
                  {"vocals": take.audio, "drums": b.drums, "piano": b.piano, "guitar": silent})
    project = project_for(s)
    seen = []

    def tracker(audio, sr):
        seen.append(len(audio))
        return take.pitch

    with FakeReaperBridge(bridge_dir, make_handlers(project)):
        r = align_stem_take_impl(BridgeClient(), wav, s, pitch_tracker=tracker,
                                 stem_separator=lambda p: pytest.fail("stems are on disk"))

    assert seen == [len(take.audio)]  # the vocal, tracked once for every stem
    assert r["timing"] == "vocal+beats" and r["beats_from"] == "drums"
    assert r["sung_notes"] > 0.8 * len(melody.notes) and r["beats"] > 50
    assert r["separated"] is False
    assert [x["stem"] for x in r["stems"]] == ["drums", "piano"]
    assert r["skipped"] == [{"stem": "guitar", "why": "silent"}]

    drums = _track(project, "Take #8602 · drums on the bars")
    piano = _track(project, "Take #8602 · piano on the bars")
    errors, _q = _kick_errors(project, melody, drums, b.kicks)
    assert len(errors) >= 18 * 4  # every beat of the 18 bars, and the tail's
    assert np.max(np.abs(errors)) < 0.012, np.max(np.abs(errors))
    # one fit: the piano's markers are the drums' (only the stems' ends could differ)
    (d_item,), (p_item,) = drums.items, piano.items
    assert d_item.stretch_markers == p_item.stretch_markers
    assert d_item.preserve_pitch and not d_item.loop_source and d_item.playrate == 1.0
    assert d_item.position == pytest.approx(r["stems"][0]["start_s"], abs=1e-4)
    first_bar = project.qn_to_time(project.bar_start_qn(3))
    assert d_item.position == pytest.approx(first_bar, abs=0.02)
    # a marker on every bar line, at REAPER's own bar time
    bar_times = [project.qn_to_time(project.bar_start_qn(bar)) for bar in range(4, 3 + 18)]
    marker_times = [d_item.position + pos for pos, _src in d_item.stretch_markers]
    for t in bar_times:
        assert min(abs(m - t) for m in marker_times) < 1e-5
    assert d_item.length == pytest.approx(marker_times[-1] - marker_times[0], abs=1e-4)
    assert r["stems"][0]["markers"] == len(d_item.stretch_markers)

    # named, coloured and grouped like an unpacked take; playing; nothing else touched
    assert [t.name for t in project.tracks] == ["Take #8602 · stems on the bars",
                                                "Take #8602 · drums on the bars",
                                                "Take #8602 · piano on the bars"]
    assert r["folder"] == "Take #8602 · stems on the bars"
    assert not drums.mute and not piano.mute
    assert drums.color == UNPACK_COLOURS["drums"] and piano.color == UNPACK_COLOURS["piano"]
    assert project.tracks[0].color == UNPACK_COLOURS["folder"]
    begins = [d for e, d in project.undo_events if e == "begin"]
    ends = [d for e, d in project.undo_events if e == "end"]
    assert begins == ends and len([d for d in begins if "stretch markers" in d]) == 2

    before, after = r["drift_before"], r["beats_after"]
    assert before["percent_fast"] == pytest.approx(3.0, abs=0.3)
    assert before["early_s"] < -1.0 and before["late_s"] < 0.02
    assert after["from"] == "drums" and after["beats"] > 50
    assert abs(after["worst_ms"]) < 12.0 and after["within_30ms"] == 1.0
    sidecar = json.loads(Path(r["stretch_json"]).read_text(encoding="utf-8"))
    assert Path(r["stretch_json"]).name == f"{wav.stem} stretch.json"
    assert sidecar["timing"] == "vocal+beats" and len(sidecar["stems"]) == 2
    assert sidecar["bar_lines"][0][0] == 3
    assert r["warnings"] == []


def test_a_6_8_bridge_and_a_ramp_follow_reapers_bars(tmp_path, bridge_dir):
    s = sheet(odd_meter=True, ramp=True)
    names, melody, take, _b = _take(s)
    bridge, outro = melody.sections[-2], melody.sections[-1]
    qb0, qb1 = bridge.start_s * BPM / 60, bridge.end_s * BPM / 60
    b = band(take, melody, speed=1.03, compound=(qb0, qb1))  # a 6/8 groove in the bridge
    wav = _sketch(tmp_path / "sk", take.audio, take.sr, names, 3,
                  {"vocals": take.audio, "drums": b.drums, "piano": b.piano})
    project = project_for(s)
    with FakeReaperBridge(bridge_dir, make_handlers(project)):
        r = align_stem_take_impl(BridgeClient(), wav, s, stems=["drums"],
                                 pitch_tracker=lambda a, sr: take.pitch)
    assert [x["stem"] for x in r["stems"]] == ["drums"] and r["folder"] is None
    drums = _track(project, "Take #8602 · drums on the bars")
    errors, q = _kick_errors(project, melody, drums, b.kicks)
    in_bridge = (q >= qb0) & (q < qb1)
    in_outro = q >= outro.start_s * BPM / 60
    # 4 bars of 6/8, a kick on each dotted quarter (half of them between REAPER's quarters);
    # 4 bars of ramp
    assert in_bridge.sum() == 8 and np.sum(in_bridge & (q % 1 == 0.5)) == 4
    assert in_outro.sum() >= 16
    assert np.max(np.abs(errors)) < 0.012, np.max(np.abs(errors))
    assert np.max(np.abs(errors[in_bridge])) < 0.008
    # REAPER's 6/8 bar lines (three quarters apart) each carry a marker
    (item,) = drums.items
    marker_times = np.array([item.position + pos for pos, _src in item.stretch_markers])
    for bar in range(21, 25):
        t = project.qn_to_time(project.bar_start_qn(bar))
        assert np.min(np.abs(marker_times - t)) < 1e-5
    # the outro glides 90 -> 70 BPM in REAPER and was played steadily: a marker on every beat
    t0 = project.qn_to_time(project.bar_start_qn(25))
    t1 = project.qn_to_time(project.bar_start_qn(29))
    assert ((marker_times >= t0 - 1e-6) & (marker_times < t1 - 1e-6)).sum() == 16
    steady = project.qn_to_time(project.bar_start_qn(25)) + 16 * 60 / BPM
    assert t1 - steady > 0.9  # the bars really slow down there
    assert r["drift_before"]["percent_fast"] == pytest.approx(3.0, abs=0.3)
    assert r["warnings"] == []


def test_the_vocal_alone_can_place_the_band(tmp_path, bridge_dir):
    s = sheet()
    names, melody, take, b = _take(s, speed=0.98)  # a slow take
    wav = _sketch(tmp_path / "sk", take.audio, take.sr, names, 3,
                  {"vocals": take.audio, "drums": b.drums})
    project = project_for(s)
    with FakeReaperBridge(bridge_dir, make_handlers(project)):
        r = align_stem_take_impl(BridgeClient(), wav, s, timing="vocal",
                                 pitch_tracker=lambda a, sr: take.pitch)
    assert r["timing"] == "vocal" and r["beats"] == 0
    errors, _q = _kick_errors(project, melody,
                              _track(project, "Take #8602 · drums on the bars"), b.kicks)
    assert np.max(np.abs(errors)) < 0.012
    assert r["drift_before"]["percent_fast"] == pytest.approx(-2.0, abs=0.3)
    assert abs(r["beats_after"]["median_ms"]) < 6.0  # an independent check here


def test_an_instrumental_take_is_followed_by_its_beats(tmp_path, bridge_dir):
    s = LeadSheet.model_validate({"key": "A", "mode": "minor", "tempo_bpm": BPM, "sections": [
        {"name": "Intro", "bars": 2}, {"name": "Jam", "bars": 12}]})
    project = project_for(s)
    melody = va.written_melody(s, 1, None, bpm=BPM)
    n = int((12 * 4 * 60 / BPM / 1.03 + 2.0) * 16000)
    fake_take = type("T", (), {"audio": np.zeros((n, 2)), "sr": 16000})()
    b = band(fake_take, melody, speed=1.03)
    mix = b.drums + b.piano
    wav = _sketch(tmp_path / "sk", mix, 16000, ["Jam"], 3, None)
    separated = []

    def separator(p: Path):
        separated.append(p)
        d = p.parent / "stems"
        d.mkdir()
        out = {}
        for name, data in (("drums", b.drums), ("piano", b.piano)):
            out[name] = d / f"{p.stem} - {name}.wav"
            sf.write(str(out[name]), data.astype(np.float32), 16000)
        return out, "stub/2stem"

    with FakeReaperBridge(bridge_dir, make_handlers(project)):
        r = align_stem_take_impl(BridgeClient(), wav, s, stem_separator=separator,
                                 pitch_tracker=lambda a, sr: pytest.fail("no melody to track"))
    assert separated == [wav] and r["separated"] is True and r["stem_model"] == "stub/2stem"
    assert r["timing"] == "beats" and r["beats"] > 30
    assert any("counted from the take's start as bar 3's first beat" in w for w in r["warnings"])
    errors, _q = _kick_errors(project, melody,
                              _track(project, "Take #8602 · drums on the bars"), b.kicks)
    assert np.max(np.abs(errors)) < 0.015, np.max(np.abs(errors))
    assert r["drift_before"]["percent_fast"] == pytest.approx(3.0, abs=0.3)


def test_stems_by_file_and_bad_requests(tmp_path, bridge_dir):
    s = sheet()
    names, melody, take, b = _take(s)
    wav = _sketch(tmp_path / "sk", take.audio, take.sr, names, 3,
                  {"vocals": take.audio, "drums": b.drums})
    strings = tmp_path / "my strings.wav"
    sf.write(str(strings), b.piano.astype(np.float32), take.sr)
    with pytest.raises(ValueError, match="timing must be"):
        align_stem_take_impl(object(), wav, s, timing="groove")
    with pytest.raises(ValueError, match="at least one stem"):
        align_stem_take_impl(object(), wav, s, stems=[])
    with pytest.raises(ValueError, match="no stem file"):
        align_stem_take_impl(object(), wav, s, stems=[str(tmp_path / "gone.wav")])
    with pytest.raises(ValueError, match="no audio file"):
        align_stem_take_impl(object(), tmp_path / "missing.wav", s)
    with pytest.raises(ValueError, match="needs a melody"):
        align_stem_take_impl(object(), wav, s, sections=["Intro"], timing="vocal")
    project = project_for(s)
    with FakeReaperBridge(bridge_dir, make_handlers(project)):
        with pytest.raises(ValueError, match=r"no bass stem for this take \(it has: drums, "):
            align_stem_take_impl(BridgeClient(), wav, s, stems=["bass"],
                                 pitch_tracker=lambda a, sr: take.pitch)
        assert project.tracks == []  # refused before anything was added
        r = align_stem_take_impl(BridgeClient(), wav, s, stems=[str(strings), "Drums"],
                                 pitch_tracker=lambda a, sr: take.pitch)
    assert [x["stem"] for x in r["stems"]] == ["my strings", "drums"]
    assert r["beats_from"] == "drums"
    errors, _q = _kick_errors(project, melody,
                              _track(project, "Take #8602 · drums on the bars"), b.kicks)
    assert np.max(np.abs(errors)) < 0.012


def test_the_fake_verb_refuses_like_the_lua(tmp_path, bridge_dir):
    stem = tmp_path / "stem.wav"
    sf.write(str(stem), np.zeros((16000 * 4, 2), dtype=np.float32), 16000)
    project = FakeReaperProject()
    with FakeReaperBridge(bridge_dir, make_handlers(project)):
        bridge = BridgeClient()
        guid = bridge.call("import_audio_files", files=[str(stem)], at_s=1.0)["imported"][0][
            "track_guid"]
        project.undo_events.clear()
        for marks, want in (
                ([{"src_s": 0.0, "pos_s": 1.0}, {"src_s": 0.0, "pos_s": 2.0}], "must rise"),
                ([{"src_s": 0.0, "pos_s": 1.0}, {"src_s": 5.0, "pos_s": 6.0}],
                 "past the source's end"),
                ([{"src_s": 0.0, "pos_s": 0.5}], "before the item's start"),
                ([], "markers is required")):
            with pytest.raises(BridgeError, match=want):
                bridge.call("set_stretch_markers", track=guid, markers=marks)
        with pytest.raises(BridgeError, match="no item 2"):
            bridge.call("set_stretch_markers", track=guid, item=2,
                        markers=[{"src_s": 0.0, "pos_s": 1.0}])
        assert project.undo_events == []
        r = bridge.call("set_stretch_markers", track=guid, position_s=1.2, length_s=4.1,
                        markers=[{"src_s": 0.0, "pos_s": 1.2}, {"src_s": 4.0, "pos_s": 5.3}])
    assert r["markers_set"] == 2 and r["readback_moved_s"] == 0.0 and r["preserve_pitch"]
    assert r["first"] == {"src_s": 0.0, "pos_s": 1.2} and r["length_s"] == 4.1
    (item,) = project.tracks[0].items
    assert item.stretch_markers == [(0.0, 0.0), (pytest.approx(4.1), 4.0)]
    assert item.plays_at(2.0)[0] == pytest.approx(1.2 + 2.0 * 4.1 / 4.0)
    assert [e for e, _d in project.undo_events] == ["begin", "end"]


async def test_the_tool_is_registered_and_says_to_ask_first(monkeypatch):
    monkeypatch.delenv(yue2.NC_ENV, raising=False)
    mcp = FastMCP(name="StemAlignTest")
    register_tools(mcp, profile="default")
    async with Client(mcp) as c:
        tools = {t.name: t for t in await c.list_tools()}
    tool = tools["align_stem_take"]
    assert tool.annotations.destructiveHint is True
    assert "ask the user first" in tool.description
    assert tool.inputSchema["properties"]["timing"]["enum"] == ["auto", "vocal", "beats"]
