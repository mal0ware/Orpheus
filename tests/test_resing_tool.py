"""resing_section (2026-10-28): one section re-sung in the take's own voice (YuE2's continuation
from the take's codes) and spliced into the vocal the project plays, in one undo step. End to
end through the fake yue-synth and the fake bridge: a take sung 3% fast and unpacked, then its
Chorus 1 re-sung two semitones up (so the new section is easy to find in the audio)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from fake_reaper import FakeReaperBridge, make_handlers
from orpheus_mcp.analysis import vocal_align as va
from orpheus_mcp.backends import yue2
from orpheus_mcp.bridge.client import BridgeClient
from orpheus_mcp.models import LeadSheet
from orpheus_mcp.tools.sketch import render_sketch_impl, resing_section_impl
from vocal_takes import BPM, first_sung, project_for, sheet, sing

pytestmark = pytest.mark.analysis  # DTW and pitch tracking are librosa's

FAKE_CLI = Path(__file__).parent / "fixtures" / "fake_yue_synth.py"
VOCAL = "Take #5 · vocal on the bars"
MIDI = "Take #5 · sung melody (MIDI)"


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


def _up(s: LeadSheet, section: str, semitones: int) -> LeadSheet:
    secs = []
    for sec in s.sections:
        if sec.name == section:
            sec = sec.model_copy(update={"melody_notes": [
                n.model_copy(update={"pitch": n.pitch + semitones}) for n in sec.melody_notes]})
        secs.append(sec)
    return s.model_copy(update={"sections": secs})


class _Song:
    """The original take rendered and unpacked; ``sing_next`` sets up the re-sung take's
    audio, which the stand-in separator and pitch tracker then hand back for its WAV."""

    def __init__(self, tmp_path: Path, project, install):
        self.tmp, self.project, self.install = tmp_path, project, install
        self.sheet = sheet().model_copy(update={"style": "pop, male vocal"})
        self.first = first_sung(self.sheet)
        self.names = [x.name for x in self.sheet.sections][self.first:]
        self.takes: dict[str, object] = {}  # WAV name -> synthetic take
        self.next = sing(va.written_melody(self.sheet, self.first, None, bpm=BPM), speed=1.03)
        self.pending: object | None = self.next

    def _take_for(self, wav: Path):
        if wav.name not in self.takes:
            self.takes[wav.name] = self.pending
        return self.takes[wav.name]

    def _vocal_file(self, wav: Path) -> Path:
        take = self._take_for(wav)
        out = self.tmp / "stems" / f"{wav.stem}.vocals.wav"
        out.parent.mkdir(exist_ok=True)
        if not out.exists():
            sf.write(str(out), take.audio.astype(np.float32), take.sr)
        return out

    def stems(self, wav: Path):
        return {"vocals": self._vocal_file(wav)}, "stub/6stem"

    def separator(self, wav: Path):
        return self._vocal_file(wav), "stub/vocals"

    def pitch(self, audio, sr):
        for take in self.takes.values():
            if len(take.audio) == len(audio):
                return take.pitch
        raise AssertionError("no synthetic take of that length")

    def render_original(self):
        return render_sketch_impl(BridgeClient(), self.sheet, sections=self.names,
                                  install=self.install, seed=5, stem_separator=self.stems,
                                  pitch_tracker=self.pitch)

    def sing_next(self, new_sheet, upto: str):
        stop = [x.name for x in new_sheet.sections].index(upto) + 1
        self.pending = sing(va.written_melody(new_sheet, self.first, stop, bpm=BPM), speed=1.02)


def _loudest_midi(path: str, t: float) -> float:
    y, sr = sf.read(path, always_2d=True)
    seg = y[int(t * sr):int((t + 0.08) * sr), 0] * np.hanning(int(0.08 * sr))
    spec = np.abs(np.fft.rfft(seg, 8 * len(seg)))
    hz = np.fft.rfftfreq(8 * len(seg), 1.0 / sr)[int(np.argmax(spec))]
    return 69.0 + 12.0 * np.log2(hz / 440.0)


def test_a_section_is_re_sung_in_the_take_s_voice_and_spliced_in(tmp_path, bridge_dir, install):
    song = _Song(tmp_path, project := project_for(sheet()), install)
    bridge = BridgeClient()
    with FakeReaperBridge(bridge_dir, make_handlers(project)):
        out = song.render_original()
        take_wav = out["takes"][0]["tracks"][0]["parts"][0]["wav"]
        before_items = bridge.call("get_track_items", track=VOCAL)["items"]
        before_midi = bridge.call("get_track_midi", track=MIDI)["notes"]
        new_sheet = _up(song.sheet, "Chorus 1", 2)
        song.sing_next(new_sheet, "Chorus 1")
        r = resing_section_impl(bridge, new_sheet, "Chorus 1", take_wav, vocal_track=VOCAL,
                                midi_track=MIDI, install=install, separator=song.separator,
                                pitch_tracker=song.pitch)
        after_items = bridge.call("get_track_items", track=VOCAL)["items"]
        after_midi = bridge.call("get_track_midi", track=MIDI)["notes"]

    # the render continued the take from its own codes, just before Chorus 1 as it was sung
    call = json.loads((Path(r["render"]["wav"]).parent / "fake_cli_call.json").read_text())
    req = call["request"]
    assert req["source_tokens"] == "1,2,3" and req["source_start"] == 0.0
    melody = va.written_melody(song.sheet, song.first, None, bpm=BPM)
    chorus = next(s for s in melody.sections if s.name == "Chorus 1")
    first_note = min(n.start_s for n in melody.notes if chorus.start_s <= n.start_s)
    assert req["source_end"] == pytest.approx((first_note - 0.15) / 1.03, abs=0.25)
    assert r["continued"] and r["continued_from_s"] == pytest.approx(req["source_end"], abs=1e-3)
    assert "Chorus" in req["abc"].lower() or "% chorus" in req["abc"]

    # the vocal track's one item now plays the spliced file, where it was
    assert len(after_items) == len(before_items) == 1
    assert after_items[0]["file"] == r["splice"]["file"] != before_items[0]["file"]
    assert after_items[0]["position_s"] == pytest.approx(before_items[0]["position_s"])
    spliced = r["splice"]["file"]
    t_bar = {b: project.qn_to_time(project.bar_start_qn(b)) for b in range(1, 30)}
    chorus_bar = next(st for st in va.written_melody(song.sheet, 0).sections
                      if st.name == "Chorus 1").start_bar
    assert t_bar[chorus_bar] - 0.6 <= r["splice"]["cut_s"][0] <= t_bar[chorus_bar] + 0.4
    origin = before_items[0]["position_s"]
    new_melody = va.written_melody(new_sheet, song.first, None, bpm=BPM)

    def sounded_at(note):  # where the bars put a written note, in the spliced file
        q = note.start_s * BPM / 60.0 + project.bar_start_qn(new_melody.start_bar)
        return project.qn_to_time(q) - origin + 0.12

    verse = [n for n in new_melody.notes if n.start_s < chorus.start_s][4:8]
    sung_chorus = [n for n in new_melody.notes if n.start_s >= chorus.start_s][4:8]
    for n in verse:  # the verse is the old take
        assert _loudest_midi(spliced, sounded_at(n)) == pytest.approx(n.pitch, abs=0.5)
    for n in sung_chorus:  # the chorus is the new one, two semitones up
        assert _loudest_midi(spliced, sounded_at(n)) == pytest.approx(n.pitch, abs=0.5)

    # the sung MIDI changed in the chorus only
    qa = project.bar_start_qn(chorus_bar)
    old_verse = sorted((round(n["start_beat"], 2), n["pitch"]) for n in before_midi
                       if n["start_beat"] < qa - 1)
    new_verse = sorted((round(n["start_beat"], 2), n["pitch"]) for n in after_midi
                       if n["start_beat"] < qa - 1)
    assert new_verse == old_verse
    old_ch = [n["pitch"] for n in sorted(before_midi, key=lambda n: n["start_beat"])
              if n["start_beat"] >= qa + 0.5][:6]
    new_ch = [n["pitch"] for n in sorted(after_midi, key=lambda n: n["start_beat"])
              if n["start_beat"] >= qa + 0.5][:6]
    assert [b - a for a, b in zip(old_ch, new_ch, strict=True)] == [2] * 6
    assert r["midi_notes_written"] > 0
    assert r["sung_vs_written"][0]["section"] == "Chorus 1"
    assert r["sung_vs_written"][0]["same_share"] >= 0.9


def test_nothing_renders_when_the_section_isnt_ready(tmp_path, bridge_dir, install):
    song = _Song(tmp_path, project := project_for(sheet()), install)
    with FakeReaperBridge(bridge_dir, make_handlers(project)):
        out = song.render_original()
        take_wav = out["takes"][0]["tracks"][0]["parts"][0]["wav"]
        dirs = set((tmp_path / "sketches").iterdir())
        with pytest.raises(ValueError, match="sang .*, not Bridge"):
            resing_section_impl(BridgeClient(), song.sheet, "Bridge", take_wav,
                                vocal_track=VOCAL, install=install)
        rewritten = song.sheet.model_copy(update={"sections": [
            s.model_copy(update={"lyrics": ["brand new words"]}) if s.name == "Chorus 1" else s
            for s in song.sheet.sections]})
        with pytest.raises(ValueError, match="isn't ready to sing.*fit_lyrics"):
            resing_section_impl(BridgeClient(), rewritten, "Chorus 1", take_wav,
                                vocal_track=VOCAL, install=install)
        with pytest.raises(ValueError, match="no items to splice into"):
            resing_section_impl(BridgeClient(), song.sheet, "Chorus 1", take_wav,
                                vocal_track="Take #5 (YuE2)", install=install)
    assert set((tmp_path / "sketches").iterdir()) == dirs  # no render ran


def test_the_first_section_is_sung_fresh_and_says_the_voice_may_differ(tmp_path, bridge_dir,
                                                                       install):
    song = _Song(tmp_path, project := project_for(sheet()), install)
    bridge = BridgeClient()
    with FakeReaperBridge(bridge_dir, make_handlers(project)):
        out = song.render_original()
        take_wav = out["takes"][0]["tracks"][0]["parts"][0]["wav"]
        new_sheet = _up(song.sheet, "Verse 1", 2)
        song.sing_next(new_sheet, "Verse 1")
        r = resing_section_impl(bridge, new_sheet, "Verse 1", take_wav, vocal_track=VOCAL,
                                install=install, separator=song.separator,
                                pitch_tracker=song.pitch)
    req = json.loads((Path(r["render"]["wav"]).parent / "fake_cli_call.json").read_text())
    assert "source_tokens" not in req["request"] and not r["continued"]
    assert any("sung fresh" in w and "voice may differ" in w for w in r["warnings"])
