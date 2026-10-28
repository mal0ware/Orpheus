"""align_vocal_take through the fake bridge (2026-10-28): a sketch sung 3% fast is separated,
lined up phrase by phrase and written next to itself, on REAPER's own bars through a 6/8 bridge
and a slowing outro; the project changes only when the import is asked for. And
render_sketch(measure_drift=True) reports how far each take strayed."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastmcp import Client, FastMCP

from fake_reaper import FakeReaperBridge, make_handlers
from orpheus_mcp.analysis import vocal_align as va
from orpheus_mcp.backends import yue2
from orpheus_mcp.bridge.client import BridgeClient
from orpheus_mcp.registry import register_tools
from orpheus_mcp.tools.sketch import SKETCH_PREFIX, align_vocal_take_impl, render_sketch_impl
from vocal_takes import BODY_S, BPM, first_sung, project_for, reaper_time, sheet, sing

pytestmark = pytest.mark.analysis  # DTW and pitch tracking are librosa's

FAKE_CLI = Path(__file__).parent / "fixtures" / "fake_yue_synth.py"


@pytest.fixture
def bridge_dir(tmp_path, monkeypatch):
    d = tmp_path / "bridge"
    d.mkdir()
    monkeypatch.setattr("orpheus_mcp.bridge.client.DEFAULT_BRIDGE_DIR", d)
    return d


def _sketch(folder: Path, take, sections: list[str], start_bar: int) -> Path:
    """A render_sketch folder: the take's WAV and its sketch.json."""
    folder.mkdir(parents=True)
    wav = folder / f"{sections[0]} to {sections[-1]} #1.wav"
    sf.write(str(wav), take.audio.astype(np.float32), take.sr, subtype="FLOAT")
    (folder / "sketch.json").write_text(json.dumps({
        "label": f"{sections[0]} to {sections[-1]}", "sections": sections,
        "start_bar": start_bar, "tempo_bpm": BPM, "part": 1, "variation": 1, "lm_seed": 1,
        "seed": 1, "wav": wav.name, "replay": None}), encoding="utf-8")
    return wav


def _landed(result: dict, take) -> list[tuple[float, va.WrittenNote]]:
    """Each written note's sung onset where the aligned file put it, from the pieces JSON."""
    pieces = json.loads(Path(result["pieces_json"]).read_text(encoding="utf-8"))["pieces"]
    out = []
    for (a, _e, _p), note in zip(take.sung, take.written, strict=True):
        for p in pieces:
            if p["kept"] and p["sung_s"][0] <= a + BODY_S < p["sung_s"][1]:
                out.append((p["placed_s"] + a - p["sung_s"][0], note))
                break
    return out


def _pitch_at(path: str, start_s: float, t: float) -> float:
    """The loudest frequency, as a MIDI number, in 60 ms of the aligned file at project t."""
    y, sr = sf.read(path, always_2d=True)
    i = int((t - start_s) * sr)
    seg = y[i:i + int(0.06 * sr), 0] * np.hanning(int(0.06 * sr))
    spec = np.abs(np.fft.rfft(seg, 8 * len(seg)))
    hz = np.fft.rfftfreq(8 * len(seg), 1.0 / sr)[int(np.argmax(spec))]
    return 69.0 + 12.0 * np.log2(hz / 440.0)


def test_a_sketch_sung_fast_lands_on_reapers_bars_through_6_8_and_a_ramp(tmp_path, bridge_dir):
    s = sheet(odd_meter=True, ramp=True)
    project = project_for(s)
    first = first_sung(s)
    names = [x.name for x in s.sections]
    melody = va.written_melody(s, first, None, bpm=BPM)
    take = sing(melody, speed=1.03)
    wav = _sketch(tmp_path / "sketches" / "one", take, names[first:], 3)
    vocal = tmp_path / "vocal.wav"
    sf.write(str(vocal), take.audio.astype(np.float32), take.sr, subtype="FLOAT")
    separated: list[Path] = []

    def separator(p: Path):
        separated.append(p)
        return vocal, "test/separator"

    def tracker(audio, sr):
        assert sr == take.sr and len(audio) == len(take.audio)
        return take.pitch

    with FakeReaperBridge(bridge_dir, make_handlers(project)):
        r = align_vocal_take_impl(BridgeClient(), wav, s, separator=separator,
                                  pitch_tracker=tracker)

    assert separated == [wav]
    assert r["vocal"] == {"stem": str(vocal), "source": "separated", "model_id": "test/separator"}
    out = Path(r["aligned_wav"])
    assert out.parent == wav.parent and out.name == f"{wav.stem} aligned.wav" and out.is_file()
    assert Path(r["pieces_json"]).is_file()
    assert r["sections"] == names[first:] and r["start_bar"] == 3 and r["score_bpm"] == BPM
    assert r["first_bar_s"] == pytest.approx(project.qn_to_time(project.bar_start_qn(3)), abs=1e-6)
    assert r["start_s"] <= r["first_bar_s"] + 1e-9
    # read-only unless asked: no track, no undo step
    assert project.tracks == [] and project.undo_events == []
    assert r["imported"] is False and r["track"] is None

    landed = _landed(r, take)
    assert len(landed) == len(melody.notes)
    bridge, outro = melody.sections[-2], melody.sections[-1]
    steady = [(t, n) for t, n in landed if n.start_s < outro.start_s]
    errors = [abs(t - reaper_time(project, melody, n.start_s)) for t, n in steady]
    assert max(errors) < 0.05, max(errors)
    assert sum(bridge.start_s <= n.start_s < bridge.end_s for _t, n in steady) > 5
    # the outro slows 90 -> 70 BPM in REAPER and is sung steadily: each piece lands where the
    # slowing bars put it (its frames' median error), though inside a piece, never stretched,
    # the take keeps its own pace (22% faster than the bars by the end, so a 2 s piece is up to
    # 0.2 s off at its edges and its pitch-matched centre within 80 ms)
    pieces = json.loads(Path(r["pieces_json"]).read_text(encoding="utf-8"))["pieces"]
    in_outro = [(t, n) for t, n in landed if n.start_s >= outro.start_s]
    assert len(in_outro) > 5
    assert max(abs(t - reaper_time(project, melody, n.start_s)) for t, n in in_outro) < 0.2
    for p in pieces:
        a, e = p["sung_s"]
        if not p["kept"] or a * 1.03 < outro.start_s:
            continue
        sung = np.arange(a, e, 0.01)
        want = np.array([reaper_time(project, melody, x * 1.03) for x in sung])
        assert abs(float(np.median(p["placed_s"] + (sung - a) - want))) < 0.08
    last_t, last = in_outro[-1]
    steady_t = r["first_bar_s"] + last.start_s  # where a steady 90 BPM grid would put it
    assert reaper_time(project, melody, last.start_s) - steady_t > 0.9
    assert last_t - steady_t > 0.8
    # the file itself: the bridge's first note and the outro's last sound at their bars
    for note in (next(n for n in melody.notes if n.start_s >= bridge.start_s), melody.notes[-1]):
        t = reaper_time(project, melody, note.start_s) + 0.12
        assert _pitch_at(r["aligned_wav"], r["start_s"], t) == pytest.approx(note.pitch, abs=0.3)

    before, after = r["drift_before"], r["drift_after"]
    assert before["sung_bpm"] == pytest.approx(BPM * 1.03, abs=0.5)
    assert before["percent_fast"] == pytest.approx(3.0, abs=0.6)
    assert before["early_s"] < -1.0 and before["late_s"] < 0.1
    assert abs(after["worst_lag_s"]) <= 0.05
    assert after["confident_windows"] == after["windows"]
    assert [m["section"] for m in r["section_moves"]] == names[first:]
    assert r["section_moves"][1]["pieces"] == 0  # the instrumental bars
    assert r["warnings"] == []


def test_the_import_is_one_new_track_at_the_first_bar_and_only_when_asked(tmp_path, bridge_dir):
    s = sheet()
    project = project_for(s)
    first = first_sung(s)
    names = [x.name for x in s.sections]
    melody = va.written_melody(s, first, None, bpm=BPM)
    take = sing(melody, speed=1.03)
    wav = _sketch(tmp_path / "sk", take, names[first:], 3)
    stem = tmp_path / "vocal.wav"
    sf.write(str(stem), take.audio.astype(np.float32), take.sr)
    with FakeReaperBridge(bridge_dir, make_handlers(project)):
        r = align_vocal_take_impl(BridgeClient(), wav, s, vocal_stem=stem, import_to_reaper=True,
                                  pitch_tracker=lambda a, sr: take.pitch)
        again = align_vocal_take_impl(BridgeClient(), wav, s, vocal_stem=stem,
                                      pitch_tracker=lambda a, sr: take.pitch)
    assert r["vocal"]["source"] == "given"
    assert r["imported"] is True and r["import_error"] is None
    assert len(project.tracks) == 1
    track = project.tracks[0]
    assert track.guid == r["track_guid"]
    assert track.name == r["track"] == f"{SKETCH_PREFIX}{wav.stem} aligned"
    (item,) = track.items
    assert item.position == pytest.approx(r["start_s"])
    assert item.length == pytest.approx(sf.info(r["aligned_wav"]).duration)
    assert item.playrate == 1.0  # placed, not stretched
    assert [e for e, _d in project.undo_events] == ["begin", "end"]
    # a second run never overwrites the file REAPER now plays
    assert again["aligned_wav"] != r["aligned_wav"]
    assert Path(again["aligned_wav"]).name == f"{wav.stem} aligned 2.wav"
    assert len(project.tracks) == 1


def test_a_vocal_stem_of_any_take_is_used_as_it_is(tmp_path, bridge_dir):
    s = sheet()
    project = project_for(s)
    first = first_sung(s)
    names = [x.name for x in s.sections]
    melody = va.written_melody(s, first, None, bpm=BPM)
    take = sing(melody, speed=0.98)  # a slow singer this time
    stem = tmp_path / "my vocal.wav"
    sf.write(str(stem), take.audio.astype(np.float32), take.sr)
    sheet_file = tmp_path / "lead_sheet.json"
    sheet_file.write_text(s.model_dump_json(), encoding="utf-8")

    def no_separation(p):
        raise AssertionError("a plain vocal is not separated")

    with FakeReaperBridge(bridge_dir, make_handlers(project)):
        r = align_vocal_take_impl(BridgeClient(), stem, lead_sheet_path=sheet_file,
                                  sections=names[first:], separator=no_separation,
                                  pitch_tracker=lambda a, sr: take.pitch)
    assert r["vocal"]["source"] == "the file itself"
    assert r["drift_before"]["percent_fast"] == pytest.approx(-2.0, abs=0.6)
    errors = [abs(t - reaper_time(project, melody, n.start_s)) for t, n in _landed(r, take)]
    assert max(errors) < 0.05
    assert Path(r["aligned_wav"]).parent == tmp_path


def test_a_meter_reaper_does_not_have_is_warned_about(tmp_path, bridge_dir):
    s = sheet(odd_meter=True)
    project = project_for(sheet())  # REAPER never got the 6/8 bridge
    first = first_sung(s)
    names = [x.name for x in s.sections]
    melody = va.written_melody(s, first, None, bpm=BPM)
    take = sing(melody, speed=1.0)
    stem = tmp_path / "v.wav"
    sf.write(str(stem), take.audio.astype(np.float32), take.sr)
    with FakeReaperBridge(bridge_dir, make_handlers(project)):
        r = align_vocal_take_impl(BridgeClient(), stem, s, sections=names[first:],
                                  pitch_tracker=lambda a, sr: take.pitch)
    assert any("REAPER's meter at bar 21 is 4/4 but Bridge is in 6/8" in w for w in r["warnings"])


def test_bad_requests_fail_before_any_slow_work(tmp_path, bridge_dir):
    s = sheet()
    wav = tmp_path / "x.wav"
    sf.write(str(wav), np.zeros((1600, 2), dtype=np.float32), 16000)
    with pytest.raises(ValueError, match="lead_sheet"):
        align_vocal_take_impl(object(), wav)
    with pytest.raises(ValueError, match="not both"):
        align_vocal_take_impl(object(), wav, s, lead_sheet_path=tmp_path / "s.json")
    with pytest.raises(ValueError, match="no audio file"):
        align_vocal_take_impl(object(), tmp_path / "missing.wav", s)
    with pytest.raises(ValueError, match="no melody"):
        align_vocal_take_impl(object(), wav, s, sections=["Intro"])
    with pytest.raises(ValueError, match="no section named"):
        align_vocal_take_impl(object(), wav, s, sections=["Coda"])


def test_a_failed_separation_says_how_to_go_on(tmp_path, bridge_dir):
    s = sheet()
    first = first_sung(s)
    names = [x.name for x in s.sections]
    take = sing(va.written_melody(s, first, None, bpm=BPM))
    wav = _sketch(tmp_path / "sk", take, names[first:], 3)

    def broken(p):
        raise RuntimeError("no vocal model fits in VRAM")

    with FakeReaperBridge(bridge_dir, make_handlers(project_for(s))), \
            pytest.raises(ValueError, match="pass vocal_stem"):
        align_vocal_take_impl(BridgeClient(), wav, s, separator=broken,
                              pitch_tracker=lambda a, sr: take.pitch)


def test_the_real_pitch_tracker_on_a_sung_verse(tmp_path, bridge_dir):
    """pYIN itself (no injected pitch) on a 3%-fast verse: the default path works."""
    s = sheet()
    project = project_for(s)
    first = first_sung(s)
    melody = va.written_melody(s, first, first + 1, bpm=BPM)
    take = sing(melody, speed=1.03)
    stem = tmp_path / "verse.wav"
    sf.write(str(stem), take.audio.astype(np.float32), take.sr)
    with FakeReaperBridge(bridge_dir, make_handlers(project)):
        r = align_vocal_take_impl(BridgeClient(), stem, s, sections=["Verse 1"])
    errors = [abs(t - reaper_time(project, melody, n.start_s)) for t, n in _landed(r, take)]
    assert len(errors) == len(melody.notes) and max(errors) < 0.05, max(errors)
    assert r["drift_before"]["percent_fast"] == pytest.approx(3.0, abs=0.8)


async def _tools(monkeypatch, nc: str | None):
    if nc is None:
        monkeypatch.delenv(yue2.NC_ENV, raising=False)
    else:
        monkeypatch.setenv(yue2.NC_ENV, nc)
    mcp = FastMCP(name="AlignTest")
    register_tools(mcp, profile="default")
    async with Client(mcp) as c:
        return {t.name: t for t in await c.list_tools()}


async def test_the_tool_needs_no_yue2_opt_in(monkeypatch):
    tools = await _tools(monkeypatch, None)
    assert "align_vocal_take" in tools and "render_sketch" not in tools
    assert tools["align_vocal_take"].annotations.destructiveHint is True
    assert "ask the user first" in tools["align_vocal_take"].description
    tools = await _tools(monkeypatch, "yue2")
    assert "measure_drift" in tools["render_sketch"].inputSchema["properties"]


def test_render_sketch_measures_how_far_each_take_drifted(tmp_path, bridge_dir, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    install = yue2.Yue2Install(command=[sys.executable, "-I", str(FAKE_CLI)],
                               model=models / "YuE2-3B-Q8_0.gguf",
                               vae=models / "YuE2-Vae-F32.gguf", bin_dir=tmp_path)
    monkeypatch.setenv(yue2.SKETCH_DIR_ENV, str(tmp_path / "sketches"))
    s = sheet().model_copy(update={"style": "pop, male vocal"})
    first = first_sung(s)
    names = [x.name for x in s.sections]
    take = sing(va.written_melody(s, first, None, bpm=BPM), speed=1.03)
    seen: list[Path] = []

    def separator(p: Path):
        seen.append(p)
        return p, None

    with FakeReaperBridge(bridge_dir, make_handlers(project_for(s))):
        out = render_sketch_impl(BridgeClient(), s, sections=names[first:], install=install,
                                 seed=5, measure_drift=True, separator=separator, unpack=False,
                                 pitch_tracker=lambda a, sr: take.pitch)
    part = out["takes"][0]["tracks"][0]["parts"][0]
    assert seen == [Path(part["wav"])]
    drift = part["drift"]
    assert drift["score_bpm"] == BPM
    assert drift["sung_bpm"] == pytest.approx(BPM * 1.03, abs=0.5)
    assert drift["early_s"] < -1.0 and drift["early_at_bar"] >= 3
    assert any("align_vocal_take puts it on the bars" in w and "fast" in w
               for w in out["warnings"])
    with FakeReaperBridge(bridge_dir, make_handlers(project_for(s))):
        quiet = render_sketch_impl(BridgeClient(), s, sections=names[first:], install=install,
                                   seed=5, unpack=False)
    assert "drift" not in quiet["takes"][0]["tracks"][0]["parts"][0]
