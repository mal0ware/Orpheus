"""render_sketch unpacks each take (2026-10-28): a folder per take with the vocal on the bars
(playing), the sung melody as MIDI, the raw mix and the stems that play (muted), regions where
the voice's own effects change. End to end through the fake yue-synth and the fake bridge, with
a synthetic take sung 3% fast and stand-in stems."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from fake_reaper import FakeReaperBridge, make_handlers
from orpheus_mcp.analysis import vocal_align as va
from orpheus_mcp.backends import yue2
from orpheus_mcp.bridge.client import BridgeClient
from orpheus_mcp.tools.sketch import render_sketch_impl
from vocal_takes import BPM, first_sung, project_for, sheet, sing

pytestmark = pytest.mark.analysis  # DTW and pitch tracking are librosa's

FAKE_CLI = Path(__file__).parent / "fixtures" / "fake_yue_synth.py"


@pytest.fixture
def bridge_dir(tmp_path, monkeypatch):
    d = tmp_path / "bridge"
    d.mkdir()
    monkeypatch.setattr("orpheus_mcp.bridge.client.DEFAULT_BRIDGE_DIR", d)
    return d


@pytest.fixture
def install(tmp_path, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    monkeypatch.setenv(yue2.SKETCH_DIR_ENV, str(tmp_path / "sketches"))
    return yue2.Yue2Install(command=[sys.executable, "-I", str(FAKE_CLI)],
                            model=models / "YuE2-3B-Q8_0.gguf",
                            vae=models / "YuE2-Vae-F32.gguf", bin_dir=tmp_path)


def _song():
    s = sheet().model_copy(update={"style": "pop, male vocal"})
    first = first_sung(s)
    names = [x.name for x in s.sections]
    take = sing(va.written_melody(s, first, None, bpm=BPM), speed=1.03)
    return s, names[first:], take


def _stems(tmp_path: Path, take):
    """A stand-in separator: the synthetic take as the vocal, a piano that plays, drums that
    never get above -60 dBFS."""
    def separate(p: Path):
        d = tmp_path / "stems"
        d.mkdir(exist_ok=True)
        n = len(take.audio)
        t = np.arange(n) / take.sr
        vocal, piano, drums = d / "vocals.wav", d / "piano.wav", d / "drums.wav"
        sf.write(str(vocal), take.audio.astype(np.float32), take.sr)
        sf.write(str(piano), (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), take.sr)
        sf.write(str(drums), (0.001 * np.sin(2 * np.pi * 60 * t)).astype(np.float32), take.sr)
        return {"vocals": vocal, "piano": piano, "drums": drums}, "stub/6stem"
    return separate


def test_each_take_is_unpacked_into_a_folder(tmp_path, bridge_dir, install):
    s, sections, take = _song()
    project = project_for(s)
    bridge = BridgeClient()
    with FakeReaperBridge(bridge_dir, make_handlers(project)):
        out = render_sketch_impl(bridge, s, sections=sections, install=install, seed=5,
                                 stem_separator=_stems(tmp_path, take),
                                 pitch_tracker=lambda a, sr: take.pitch)
        sung = bridge.call("get_track_midi", track="Take #5 · sung melody (MIDI)")
    un = out["takes"][0]["tracks"][0]["unpacked"]

    # the folder and its tracks, in order, the lined-up vocal the only one playing
    order = ["Take #5 (YuE2)", "Take #5 · vocal on the bars", "Take #5 · sung melody (MIDI)",
             "Take #5 · raw mix (YuE2)", "Take #5 · piano (YuE2 timing)"]
    assert [t.name for t in project.tracks] == order
    assert [t.folder_depth for t in project.tracks] == [1, 0, 0, 0, -1]
    assert [t.mute for t in project.tracks[1:]] == [False, True, True, True]
    assert un["folder"] == "Take #5 (YuE2)"
    assert {r: v["muted"] for r, v in un["tracks"].items()} == {
        "vocal": False, "midi": True, "raw": True, "piano": True}
    assert out["track"] == "Take #5 · raw mix (YuE2)"
    assert project.tracks[1].color == "#FF2D95" and project.tracks[0].color == "#8CE600"
    assert "ReaSynth" in str(project.tracks[2].fx_chain) + str(project.tracks[2].fx)

    # empty stems get no track, and say so
    assert un["empty_stems"] == ["drums"]
    assert any("Take #5 has no drums" in w for w in out["warnings"])

    # the sung melody lands on the written one: the take sang it as written
    assert un["sung_vs_written"] and all(r["same_share"] >= 0.9 for r in un["sung_vs_written"])
    melody = va.written_melody(s, first_sung(s), None, bpm=BPM)
    assert len(sung["notes"]) == pytest.approx(len(melody.notes), abs=2)
    first_written = melody.notes[0].start_s * BPM / 60.0 + project.bar_start_qn(melody.start_bar)
    first_sung_qn = min(float(n.get("start_qn", n.get("start_beat"))) for n in sung["notes"])
    assert first_sung_qn == pytest.approx(first_written, abs=0.1)

    # a synthetic mono take has no voice effects; the drift was measured and fixed
    assert un["effects"] == []
    part = un["parts"][0]
    assert part["drift_before"]["percent_fast"] == pytest.approx(3.0, abs=0.6)
    assert abs(part["drift_after"]["worst_lag_s"] or 0.0) < 0.1


def test_a_failed_unpack_leaves_the_take_as_rendered(tmp_path, bridge_dir, install):
    s, sections, take = _song()
    project = project_for(s)

    def broken(p):
        raise RuntimeError("no separation stack here")

    with FakeReaperBridge(bridge_dir, make_handlers(project)):
        out = render_sketch_impl(BridgeClient(), s, sections=sections, install=install, seed=5,
                                 stem_separator=broken, pitch_tracker=lambda a, sr: take.pitch)
    track = out["takes"][0]["tracks"][0]
    assert "unpacked" not in track
    assert [t.name for t in project.tracks] == [track["track"]]  # just the raw take
    assert any("couldn't unpack Take #5 (no separation stack here)" in w
               for w in out["warnings"])


def test_unpack_false_leaves_the_take_alone(tmp_path, bridge_dir, install):
    s, sections, take = _song()
    project = project_for(s)
    with FakeReaperBridge(bridge_dir, make_handlers(project)):
        plain = render_sketch_impl(BridgeClient(), s, sections=sections, install=install,
                                   seed=5, unpack=False)
    assert "unpacked" not in plain["takes"][0]["tracks"][0]
    assert len(project.tracks) == 1
