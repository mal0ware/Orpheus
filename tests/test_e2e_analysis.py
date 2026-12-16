"""The analysis tools end to end: the real server over stdio, on audio made here.

``test_e2e_session.py`` drives the composing and mixing tools. This file drives the ones that
listen: recon, chords, sound character, section diffs, stem checks, the lead-sheet tools and
the two aligners, the way a client calls them (``orpheus-mcp`` in its own process, spoken to
over stdio by FastMCP's client, the fake REAPER answering the bridge). The audio is synthetic
and written to a temp folder: click tracks, a chord loop, a held-chord piece that changes key
and tempo halfway, a section repeated with a layer added, sine tones, a sung verse with its
band. Each test checks a measurement against what was generated (the tempo, the boundary, the
chords, the offset), not only that the call came back.

The server runs on the CPU only (``CUDA_VISIBLE_DEVICES=-1``) with an empty model cache,
so the tools that need a model (the PANNs tagger, a separator, the lyric stack) are checked for
a clean, actionable error instead. ``test_instrument_timeline_with_the_real_tagger`` runs the
real PANNs checkpoint on the CPU and is marked ``desktop``.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from examples import demo_session as demo

from fake_reaper import FakeReaperBridge, FakeReaperProject, FakeTrack, make_handlers
from orpheus_mcp.analysis import vocal_align as va
from test_lyric_fit import CHORUS, VERSE
from vocal_takes import BPM, band, first_sung, reaper_time, sheet, sing

pytestmark = pytest.mark.analysis  # recon, chords and pitch tracking are librosa's

_HAS_FASTER_WHISPER = importlib.util.find_spec("faster_whisper") is not None
SR = 22050
TWO_SECTION_SPLIT_S = 20.0  # where the held-chord piece changes key and tempo
STEM_SEED = 8602


# --------------------------------------------------------------------------- #
# Synthetic audio
# --------------------------------------------------------------------------- #

CHORDS = {  # MIDI voicings, bass note first
    "C": [48, 60, 64, 67], "G": [43, 59, 62, 67], "Am": [45, 60, 64, 69], "F": [41, 60, 65, 69],
    "F#": [42, 61, 66, 70], "Bb": [46, 58, 62, 65], "Eb": [51, 58, 63, 67],
}


def _clicks(bpm: float, seconds: float, sr: int = SR) -> np.ndarray:
    """A click on every beat, a higher one on each bar's first."""
    n = int(seconds * sr)
    y = np.zeros(n)
    t = np.arange(int(0.03 * sr)) / sr
    for k, at in enumerate(np.arange(0.0, seconds, 60.0 / bpm)):
        i = int(at * sr)
        hit = np.sin(2 * np.pi * (1500 if k % 4 == 0 else 1000) * t) * np.exp(-t * 150)
        y[i:i + len(hit)] += hit[:n - i]
    return y


def _chord(name: str, seconds: float, sr: int = SR) -> np.ndarray:
    """One chord held, each note a sine with its octave, faded in and out."""
    t = np.arange(int(seconds * sr)) / sr
    y = np.zeros_like(t)
    for m in CHORDS[name]:
        f = 440.0 * 2.0 ** ((m - 69) / 12.0)
        y += np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * 2 * f * t)
    return 0.15 * y * np.minimum(1, t / 0.02) * np.minimum(1, (seconds - t) / 0.05)


def _sine(hz: float, seconds: float, amp: float = 0.3, sr: int = SR) -> np.ndarray:
    return amp * np.sin(2 * np.pi * hz * np.arange(int(seconds * sr)) / sr)


def _write(path: Path, y: np.ndarray, sr: int = SR) -> str:
    sf.write(str(path), np.asarray(y, dtype=np.float32), sr)
    return str(path)


def _with_clicks(y: np.ndarray, bpm: float) -> np.ndarray:
    return y + 0.5 * _clicks(bpm, len(y) / SR)[:len(y)]


@dataclass
class Audio:
    """Every file the session analyses, and what was generated into it."""

    loop120: str  # C G Am F, one chord a bar at 120 BPM, three times: 24 s
    loop_bb: str  # Bb Eb F Bb, one chord a bar at 100 BPM, three times: 28.8 s
    click140: str  # clicks alone at 140 BPM
    two_sections: str  # 20 s of C at 100 BPM, then 20 s of F# at 140 BPM
    repeat: str  # an 8 s section, then the same 8 s with a 2 kHz layer entering 4 s in
    same_twice: str  # the 8 s section twice, unchanged
    a440: str
    a880: str
    wide: str  # two different noises left and right
    mix: str  # 330 Hz for 4 s, silence for 4 s, 330 Hz for 4 s
    stem_clean: str
    stem_dirty: str  # the same with noise where the mix is silent


def make_audio(folder: Path) -> Audio:
    folder.mkdir(parents=True, exist_ok=True)
    loop = np.concatenate([_chord(c, 2.0) for c in ["C", "G", "Am", "F"] * 3])
    loop_bb = np.concatenate([_chord(c, 2.4) for c in ["Bb", "Eb", "F", "Bb"] * 3])
    first = _with_clicks(_chord("C", TWO_SECTION_SPLIT_S), 100)
    second = _with_clicks(_chord("F#", 20.0), 140)
    section = _with_clicks(np.concatenate([_chord(c, 2.0) for c in ["C", "G", "Am", "F"]]), 120)
    layered = section.copy()
    t = np.arange(len(layered)) / SR
    layered[t >= 4.0] += 0.2 * np.sin(2 * np.pi * 2000 * t[t >= 4.0])
    rng = np.random.default_rng(1)
    wide = 0.2 * rng.standard_normal((4 * SR, 2))
    t12 = np.arange(12 * SR) / SR
    mix = _sine(330, 12.0)
    gap = (t12 >= 4.0) & (t12 < 8.0)
    mix[gap] = 0.0
    dirty = mix.copy()
    dirty[gap] = 0.2 * rng.standard_normal(int(gap.sum()))
    return Audio(
        loop120=_write(folder / "loop 120.wav", _with_clicks(loop, 120)),
        loop_bb=_write(folder / "loop b flat.wav", _with_clicks(loop_bb, 100)),
        click140=_write(folder / "click 140.wav", _clicks(140, 20.0)),
        two_sections=_write(folder / "two sections.wav", np.concatenate([first, second])),
        repeat=_write(folder / "repeat.wav", np.concatenate([section, layered])),
        same_twice=_write(folder / "same twice.wav", np.concatenate([section, section])),
        a440=_write(folder / "a440.wav", _sine(440, 4.0)),
        a880=_write(folder / "a880.wav", _sine(880, 4.0)),
        wide=_write(folder / "wide.wav", wide),
        mix=_write(folder / "mix.wav", mix),
        stem_clean=_write(folder / "stem clean.wav", mix),
        stem_dirty=_write(folder / "stem dirty.wav", dirty),
    )


# The mix's activity as instrument_timeline would report it: one frame a second, singing
# while the tone plays and nothing in the gap.
MIX_TIMELINE = {"classes": ["Singing"], "hop_s": 1.0,
                "frames": [[0.0] if 4 <= i < 8 else [0.9] for i in range(12)]}


# --------------------------------------------------------------------------- #
# The lead sheet, its sung verse and a sketch of it with stems
# --------------------------------------------------------------------------- #


def make_takes(folder: Path):
    """A vocal of Verse 1 sung 3% fast, and a render_sketch folder of it with its stems."""
    s = sheet()
    first = first_sung(s)
    melody = va.written_melody(s, first, first + 1, bpm=BPM)
    take = sing(melody, speed=1.03)
    vocal = folder / "verse vocal.wav"
    sf.write(str(vocal), take.audio.astype(np.float32), take.sr)
    drums = band(take, melody, speed=1.03)
    sketch = folder / "sketches" / "verse"
    (sketch / "stems").mkdir(parents=True)
    wav = sketch / f"Verse 1 #{STEM_SEED}.wav"
    sf.write(str(wav), take.audio.astype(np.float32), take.sr, subtype="FLOAT")
    (sketch / "sketch.json").write_text(json.dumps({
        "label": "Verse 1", "sections": ["Verse 1"], "start_bar": 3, "tempo_bpm": BPM,
        "part": 1, "variation": 1, "lm_seed": STEM_SEED, "seed": STEM_SEED, "wav": wav.name,
        "replay": None}), encoding="utf-8")
    for name, data in (("vocals", take.audio), ("drums", drums.drums)):
        sf.write(str(sketch / "stems" / f"{wav.stem} - {name}.wav"), data.astype(np.float32),
                 take.sr)
    return s, melody, take, vocal, wav, drums


# --------------------------------------------------------------------------- #
# The session
# --------------------------------------------------------------------------- #


@dataclass
class Run:
    project: FakeReaperProject
    audio: Audio
    tools: set[str]
    results: dict[str, Any]
    errors: dict[str, bool]
    melody: va.Melody
    take: Any
    drums: Any
    workdir: Path

    def ok(self, key: str) -> Any:
        assert not self.errors[key], self.results[key]
        return self.results[key]

    def error(self, key: str) -> str:
        assert self.errors[key], self.results[key]
        return self.results[key]


def _calls(a: Audio, s, vocal: Path, sketch_wav: Path) -> list[tuple[str, str, dict]]:
    """(key, tool, args) in the order a client would send them."""
    lead_sheet = s.model_dump(mode="json")
    short = ["Sun comes in sideways past pillars at eight", VERSE["lyrics"][1]]
    broken_rhyme = [*CHORUS["lyrics"][:3], "Attention, please - I'll be here, I will stay"]
    owners = {"key": "Eb", "tempo_bpm": 86, "sections": [dict(VERSE), dict(CHORUS)]}
    return [
        ("recon_loop", "recon_reference", {"file": a.loop120}),
        ("recon_click", "recon_reference", {"file": a.click140}),
        ("recon_bb", "recon_reference", {"file": a.loop_bb}),
        ("recon_two", "recon_reference", {"file": a.two_sections}),
        ("ask_recon", "analyze_reference", {"file": a.loop120}),
        ("ask_chords", "analyze_reference", {"file": a.loop120, "question_focus": "chords"}),
        ("ask_chords_bar3", "analyze_reference",
         {"file": a.loop120, "question_focus": "chords",
          "region": {"start_s": 4.2, "end_s": 5.8}}),
        ("ask_timeline", "analyze_reference", {"file": a.loop120, "question_focus": "timeline"}),
        ("ask_sound_at", "analyze_reference",
         {"file": a.loop120, "question_focus": "sound_at", "target": "vocals"}),
        ("ask_lyric", "analyze_reference",
         {"file": a.loop120, "question_focus": "lyric_navigate", "quote": "hold on"}),
        ("char_440", "characterize", {"source": a.a440}),
        ("char_880", "characterize", {"source": a.a880}),
        ("char_880_crop", "characterize",
         {"source": a.a880, "region": {"start_s": 1.0, "end_s": 2.0}}),
        ("char_wide", "characterize", {"source": a.wide}),
        ("sections_layer", "compare_sections",
         {"file": a.repeat, "section_a": [0, 8], "section_b": [8, 16]}),
        ("sections_same", "compare_sections",
         {"file": a.same_twice, "section_a": [0, 8], "section_b": [8, 16]}),
        ("sections_bad", "compare_sections",
         {"file": a.repeat, "section_a": [8, 0], "section_b": [8, 16]}),
        ("verify_clean", "verify_stem",
         {"stem_path": a.stem_clean, "mix_path": a.mix, "timeline": MIX_TIMELINE}),
        ("verify_dirty", "verify_stem",
         {"stem_path": a.stem_dirty, "mix_path": a.mix, "timeline": MIX_TIMELINE}),
        ("verify_bare", "verify_stem", {"stem_path": a.stem_dirty, "mix_path": a.mix}),
        ("timeline", "instrument_timeline", {"file": a.loop120}),
        ("separate", "separate_region",
         {"file": a.loop120, "target": "vocals", "region": {"start_s": 0, "end_s": 8}}),
        ("transcribe", "transcribe_lyrics", {"file": a.loop120}),
        ("locate", "locate_lyric", {"file": a.loop120, "quote": "hold on"}),
        ("fit_short", "fit_lyrics", {"lead_sheet": owners, "section": "Verse 1", "lyrics": short}),
        ("fit_rhyme", "fit_lyrics",
         {"lead_sheet": owners, "section": "Chorus 1", "lyrics": broken_rhyme}),
        ("fit_missing", "fit_lyrics",
         {"lead_sheet": owners, "section": "Bridge", "lyrics": ["la"]}),
        ("arrange", "arrange_lead_sheet", {"lead_sheet": lead_sheet}),
        ("align_vocal", "align_vocal_take",
         {"file": str(vocal), "lead_sheet": lead_sheet, "sections": ["Verse 1"]}),
        ("align_vocal_bad", "align_vocal_take",
         {"file": str(vocal), "lead_sheet": lead_sheet, "sections": ["Coda"]}),
        ("align_stems", "align_stem_take",
         {"file": str(sketch_wav), "lead_sheet": lead_sheet, "stems": ["drums"],
          "timing": "vocal"}),
        ("align_stems_bad", "align_stem_take",
         {"file": str(sketch_wav), "lead_sheet": lead_sheet, "timing": "groove"}),
    ]


def analysis_env(workdir: Path) -> dict[str, str]:
    """The demo's sandboxed server environment, on the CPU only."""
    env = demo.server_env(workdir)
    env["CUDA_VISIBLE_DEVICES"] = "-1"  # empty is not enough: torch still reports CUDA
    return env


async def _session(workdir: Path, calls, project: FakeReaperProject, env: dict[str, str]):
    from fastmcp import Client
    from fastmcp.client.transports import StdioTransport

    transport = StdioTransport(
        command=sys.executable, args=["-c", "from orpheus_mcp.server import main; main()"],
        env=env, cwd=str(workdir), keep_alive=False, log_file=workdir / "server.log")
    results: dict[str, Any] = {}
    errors: dict[str, bool] = {}
    with FakeReaperBridge(Path(env["REAPER_MCP_BRIDGE_DIR"]), make_handlers(project)):
        # A call that hangs fails the test instead of the run: the stdio server once hung
        # on Windows at the first tool that loaded scipy (server._move_stdin_off_the_std_handle).
        async with Client(transport, timeout=120) as client:
            tools = {t.name for t in await client.list_tools()}
            for key, tool, args in calls:
                res = await client.call_tool(tool, args, raise_on_error=False)
                results[key] = demo._payload(res)
                errors[key] = bool(res.is_error)
    return tools, results, errors


@pytest.fixture(scope="module")
def run(tmp_path_factory) -> Run:
    workdir = tmp_path_factory.mktemp("e2e_analysis")
    audio = make_audio(workdir / "audio")
    s, melody, take, vocal, sketch_wav, drums = make_takes(workdir)
    project = FakeReaperProject(tempo=120.0)  # arrange_lead_sheet sets it to the sheet's 90
    tools, results, errors = asyncio.run(
        _session(workdir, _calls(audio, s, vocal, sketch_wav), project, analysis_env(workdir)))
    return Run(project, audio, tools, results, errors, melody, take, drums, workdir)


# --------------------------------------------------------------------------- #
# Registered as a client sees them
# --------------------------------------------------------------------------- #


def test_every_analysis_tool_is_offered(run):
    assert {"recon_reference", "analyze_reference", "characterize", "compare_sections",
            "verify_stem", "locate_lyric", "fit_lyrics", "arrange_lead_sheet",
            "align_vocal_take", "align_stem_take"} <= run.tools
    # these need panns-inference + torch, which the [analysis] extra installs; they are
    # offered, and fail cleanly without their models. transcribe_lyrics also needs
    # faster-whisper ([separation]), so it is offered only where that is installed.
    assert {"instrument_timeline", "separate_region"} <= run.tools
    assert ("transcribe_lyrics" in run.tools) == _HAS_FASTER_WHISPER


# --------------------------------------------------------------------------- #
# T1 recon: tempo, grid, key, sections
# --------------------------------------------------------------------------- #


def test_recon_hears_120_bpm_in_c_major_with_a_bar_every_two_seconds(run):
    r = run.ok("recon_loop")
    assert r["duration_s"] == pytest.approx(24.0, abs=0.01)
    assert r["tempo_bpm"] == pytest.approx(120.0, abs=1.0)
    assert r["grid"]["meter"] == [4, 4]
    assert np.median(np.diff(r["grid"]["times_s"])) == pytest.approx(0.5, abs=0.02)
    assert np.median(np.diff(r["grid"]["downbeats_s"])) == pytest.approx(2.0, abs=0.05)
    assert (r["key"]["root"], r["key"]["mode"]) == ("C", "major")
    assert r["lufs_integrated"] is not None and -30 < r["lufs_integrated"] < -5
    assert abs(r["tuning_offset_cents"]) < 10  # every sine is on A440
    json.dumps(r)  # plain JSON all the way down (no numpy scalars)


def test_recon_hears_b_flat_major_at_100_bpm(run):
    r = run.ok("recon_bb")
    assert r["tempo_bpm"] == pytest.approx(100.0, abs=1.5)
    assert r["key"]["root"] in ("A#", "Bb") and r["key"]["mode"] == "major"  # spelled A#
    assert np.median(np.diff(r["grid"]["downbeats_s"])) == pytest.approx(2.4, abs=0.05)


def test_recon_hears_140_bpm_in_a_click_track(run):
    assert run.ok("recon_click")["tempo_bpm"] == pytest.approx(140.0, abs=2.0)


def test_recon_finds_the_boundary_where_key_and_tempo_change(run):
    r = run.ok("recon_two")
    assert r["duration_s"] == pytest.approx(40.0, abs=0.01)
    starts = [w["start_s"] for w in r["sections"]]
    assert starts[0] == 0.0 and r["sections"][-1]["end_s"] == pytest.approx(40.0, abs=0.01)
    assert min(abs(t - TWO_SECTION_SPLIT_S) for t in starts[1:]) < 1.0, starts
    # recon reports one tempo for a file: the beat grid follows the first section's 100 BPM
    # (the 140 BPM half is not tracked as such; see the README's list of what this covers)
    assert r["tempo_bpm"] == pytest.approx(100.0, abs=3.0)
    first_half = [t for t in r["grid"]["times_s"] if t < TWO_SECTION_SPLIT_S]
    assert np.median(np.diff(first_half)) == pytest.approx(0.6, abs=0.03)


# --------------------------------------------------------------------------- #
# analyze_reference: the router at each tier it can reach here
# --------------------------------------------------------------------------- #


def test_a_recon_question_answers_from_the_cached_recon(run):
    env, recon = run.ok("ask_recon"), run.ok("recon_loop")
    assert (env["question_class"], env["tier_reached"]) == ("recon", "T1")
    summary = env["recon_summary"]
    assert summary["tempo_bpm"] == pytest.approx(recon["tempo_bpm"])
    assert (summary["key"], summary["mode"]) == ("C", "major")
    assert env["artifacts"] == {} and env["capped_by_missing_extra"] is None
    assert "cache: recon HIT" in env["notes"]  # recon_reference ran first on the same file


def test_a_chords_question_names_the_loop_bar_by_bar(run):
    env = run.ok("ask_chords")
    assert (env["question_class"], env["tier_reached"]) == ("chords", "T2")
    segs = env["artifacts"]["chords"]["segments"]
    labels = [s["label"] for s in segs if s["label"] != "N"]
    collapsed = [c for i, c in enumerate(labels) if i == 0 or c != labels[i - 1]]
    assert collapsed == ["C", "G", "Am", "F"] * 3
    romans = {s["label"]: s["roman"] for s in segs}
    assert (romans["C"], romans["G"], romans["Am"], romans["F"]) == ("I", "V", "vi", "IV")
    for s in segs:  # each chord where it was played: one bar of two seconds
        mid = (s["start_s"] + s["end_s"]) / 2
        assert s["label"] == ["C", "G", "Am", "F"][int(mid // 2.0) % 4], s


def test_a_region_keeps_only_the_chords_inside_it(run):
    segs = run.ok("ask_chords_bar3")["artifacts"]["chords"]["segments"]
    assert [s["label"] for s in segs] == ["Am"]  # 4.2 to 5.8 s is the third bar


@pytest.mark.parametrize("key", ["ask_timeline", "ask_sound_at", "ask_lyric"])
def test_a_question_that_needs_the_tagger_answers_at_t1_and_says_why(run, key):
    """With no PANNs checkpoint, a timeline, sound or lyric question still answers with the
    recon facts and names what is missing (it raised before: see the router)."""
    env = run.ok(key)
    assert env["tier_reached"] == "T1"
    assert env["capped_by_missing_extra"] == "analysis"
    assert env["recon_summary"]["tempo_bpm"] == pytest.approx(120.0, abs=1.0)
    assert any("fetch-models" in n for n in env["notes"]), env["notes"]


# --------------------------------------------------------------------------- #
# characterize: what a source sounds like
# --------------------------------------------------------------------------- #


def test_a_sine_is_measured_where_it_was_generated(run):
    c440, c880 = run.ok("char_440"), run.ok("char_880")
    assert c440["spectral"]["centroid_hz"] == pytest.approx(440.0, rel=0.02)
    assert c880["spectral"]["centroid_hz"] == pytest.approx(880.0, rel=0.02)
    assert c440["spectral"]["band_242_487_db"] > c440["spectral"]["band_487_979_db"] + 40
    assert c880["spectral"]["band_487_979_db"] > c880["spectral"]["band_242_487_db"] + 40
    assert c440["source"]["channels"] == 1 and c440["source"]["sample_rate"] == SR
    # mono: stereo width is not measured, never made up
    assert set(c440["stereo"].values()) == {None}
    # a sine at 0.3 peak is about -13.5 LUFS and has a 3 dB crest factor
    assert c440["dynamics"]["crest_db"] == pytest.approx(3.01, abs=0.1)
    assert c440["dynamics"]["lufs_i"] == pytest.approx(-14.2, abs=1.0)


def test_a_region_crops_the_source(run):
    whole, crop = run.ok("char_880"), run.ok("char_880_crop")
    assert crop["source"]["region"] == {"start_s": 1.0, "end_s": 2.0}
    assert crop["spectral"]["centroid_hz"] == pytest.approx(880.0, rel=0.02)
    assert whole["source"]["region"] is None


def test_two_different_noises_measure_wide_and_uncorrelated(run):
    st = run.ok("char_wide")["stereo"]
    assert run.ok("char_wide")["source"]["channels"] == 2
    assert st["corr"] is not None and abs(st["corr"]) < 0.1
    assert all(st[k] is not None and st[k] > 0.5 for k in ("width_low", "width_mid", "width_high"))


# --------------------------------------------------------------------------- #
# compare_sections: what changed between two repeats
# --------------------------------------------------------------------------- #


def test_a_layer_added_to_the_repeat_is_flagged_in_its_band(run):
    r = run.ok("sections_layer")
    assert abs(r["lag_s"]) < 0.011  # the repeat starts exactly 8 s in: one 10 ms frame
    assert r["band_deltas_db"]["mid 800-2.5k"] > 6.0  # the 2 kHz layer
    assert all(abs(d) < 2.0 for band_name, d in r["band_deltas_db"].items()
               if band_name != "mid 800-2.5k")
    assert r["centroid_b_hz"] > r["centroid_a_hz"]
    assert r["onset_density_a"] == pytest.approx(r["onset_density_b"])  # same clicks
    assert any("800-2.5k" in f and "+" in f for f in r["flags"]), r["flags"]
    # lined up to the sample, the residual finds the layer where it plays: from 4 s in
    # (before the lag fix in sectiondiff it read 0.02 s and the residual was 'inconclusive')
    assert r["residual_peaks"] and all(p["offset_s"] >= 4.0 for p in r["residual_peaks"])
    assert not any("inconclusive" in f for f in r["flags"])


def test_an_unchanged_repeat_measures_the_same(run):
    r = run.ok("sections_same")
    assert abs(r["lag_s"]) < 0.011
    assert all(abs(d) < 0.5 for d in r["band_deltas_db"].values())
    assert abs(r["rms_delta_db"]) < 0.5
    assert not any("band" in f or "centroid" in f for f in r["flags"]), r["flags"]


def test_a_backwards_window_is_refused_with_its_name(run):
    assert "section_a must be [start_s, end_s]" in run.error("sections_bad")


# --------------------------------------------------------------------------- #
# verify_stem: silence honesty against the mix's timeline
# --------------------------------------------------------------------------- #


def test_a_stem_quiet_where_the_mix_is_silent_passes(run):
    g = run.ok("verify_clean")
    assert g["silence_honesty"]["verdict"] == "pass" and g["overall"] == "pass"
    assert g["mix_consistency"]["verdict"] == g["bleed"]["verdict"] == "na"


def test_a_stem_with_noise_in_the_silence_fails(run):
    g = run.ok("verify_dirty")
    assert g["silence_honesty"]["verdict"] == "fail" and g["overall"] == "fail"
    assert g["silence_honesty"]["value"] > -10.0  # the noise is loud, in dB


def test_without_a_timeline_there_is_nothing_to_check(run):
    g = run.ok("verify_bare")
    assert g["overall"] == "unverifiable"
    assert {g[k]["verdict"] for k in ("mix_consistency", "bleed", "silence_honesty",
                                      "agreement")} == {"na"}


# --------------------------------------------------------------------------- #
# The model tiers: a clean error that says what to do
# --------------------------------------------------------------------------- #


def test_instrument_timeline_without_its_checkpoint_says_to_fetch_it(run):
    msg = run.error("timeline")
    assert "PANNs SED checkpoint not found" in msg and "orpheus-mcp fetch-models" in msg
    assert "Traceback" not in msg


def test_separate_region_without_a_separator_says_how_to_set_one_up(run):
    msg = run.error("separate")
    assert "scripts/setup_separator_env.py" in msg and "Traceback" not in msg


@pytest.mark.parametrize("key", ["transcribe", "locate"])
def test_the_lyric_tools_without_their_models_say_what_is_missing(run, key):
    if key == "transcribe" and not _HAS_FASTER_WHISPER:
        pytest.skip("transcribe_lyrics is offered only with faster-whisper installed")
    msg = run.error(key)
    assert "orpheus-mcp fetch-models" in msg and "Traceback" not in msg


# --------------------------------------------------------------------------- #
# The lead-sheet tools
# --------------------------------------------------------------------------- #


def test_fit_lyrics_merges_two_notes_for_a_line_a_syllable_short(run):
    r = run.ok("fit_short")
    first = r["lines"][0]
    assert (first["syllables"], first["notes"], first["fits"]) == (10, 11, False)
    assert "merged" in first["change"]
    assert r["fitted"] is True and r["proposed"] is not None
    assert r["proposed"]["lyrics"][0] == "Sun comes in sideways past pillars at eight"
    assert len(r["proposed"]["syllables"].split()) == len(r["proposed"]["melody"].split())


def test_fit_lyrics_warns_when_a_rhyme_breaks(run):
    r = run.ok("fit_rhyme")
    assert r["lines"][3]["rhyme"] == "no"
    assert any("'stay'" in w and "'hello'" in w for w in r["warnings"])


def test_fit_lyrics_names_a_missing_section(run):
    assert "Bridge" in run.error("fit_missing")


def test_arrange_lays_the_sheet_on_reapers_bars(run):
    p, r = run.project, run.ok("arrange")
    assert p.tempo == BPM and (p.ts_num, p.ts_den) == (4, 4)
    assert [(m["name"], m["bar"]) for m in p.markers if m["name"] in
            ("Intro", "Verse 1", "Instrumental", "Chorus 1")] == [
        ("Intro", 1), ("Verse 1", 3), ("Instrumental", 11), ("Chorus 1", 13)]
    assert "Lead" in r["tracks"]
    lead = p.resolve_track("Lead").takes[0].notes
    s = sheet()
    written = [n for sec in s.sections for n in (sec.melody_notes or [])]
    assert [n.pitch for n in lead] == [n.pitch for n in written]
    assert p.ppq_to_qn(lead[0].start_ppq) == pytest.approx(8.0)  # Verse 1 at bar 3


# --------------------------------------------------------------------------- #
# The aligners, on the bars arrange_lead_sheet laid out
# --------------------------------------------------------------------------- #


def _landed(result: dict, take) -> list[tuple[float, va.WrittenNote]]:
    pieces = json.loads(Path(result["pieces_json"]).read_text(encoding="utf-8"))["pieces"]
    out = []
    for (a, _e, _p), note in zip(take.sung, take.written, strict=True):
        for p in pieces:
            if p["kept"] and p["sung_s"][0] <= a + 0.05 < p["sung_s"][1]:
                out.append((p["placed_s"] + a - p["sung_s"][0], note))
                break
    return out


def test_align_vocal_take_puts_a_fast_verse_on_the_bars(run):
    """pYIN on the server, not an injected pitch track: the take is sung 3% fast."""
    r = run.ok("align_vocal")
    assert r["vocal"]["source"] == "the file itself"
    assert r["start_bar"] == 3 and r["score_bpm"] == BPM
    assert r["first_bar_s"] == pytest.approx(run.project.qn_to_time(8.0), abs=1e-6)
    assert r["drift_before"]["percent_fast"] == pytest.approx(3.0, abs=0.8)
    landed = _landed(r, run.take)
    assert len(landed) == len(run.melody.notes)
    errors = [abs(t - reaper_time(run.project, run.melody, n.start_s)) for t, n in landed]
    assert max(errors) < 0.05, max(errors)
    assert Path(r["aligned_wav"]).is_file() and r["imported"] is False


def test_align_vocal_take_names_a_section_the_sheet_lacks(run):
    assert "no section named" in run.error("align_vocal_bad")


def _track(project: FakeReaperProject, name: str) -> FakeTrack:
    (tr,) = [t for t in project.tracks if t.name == name]
    return tr


def test_align_stem_take_stretches_the_drums_onto_the_bars(run):
    r = run.ok("align_stems")
    assert r["timing"] == "vocal" and [x["stem"] for x in r["stems"]] == ["drums"]
    assert r["drift_before"]["percent_fast"] == pytest.approx(3.0, abs=0.5)
    (item,) = _track(run.project, f"Take #{STEM_SEED} · drums on the bars").items
    kicks_t = np.array([k[0] for k in run.drums.kicks])
    kicks_q = np.array([k[1] for k in run.drums.kicks])
    inside = kicks_q < run.melody.bars * 4  # the verse's own eight bars
    want = np.array([reaper_time(run.project, run.melody, q * 60.0 / BPM)
                     for q in kicks_q[inside]])
    errors = item.plays_at(kicks_t[inside]) - want
    assert np.max(np.abs(errors)) < 0.03, np.max(np.abs(errors))


def test_align_stem_take_refuses_an_unknown_timing(run):
    assert "Input should be 'auto', 'vocal' or 'beats'" in run.error("align_stems_bad")


# --------------------------------------------------------------------------- #
# A real model, on the CPU (desktop only: needs the fetched PANNs checkpoint)
# --------------------------------------------------------------------------- #


def _real_panns_checkpoint() -> Path | None:
    root = Path(os.environ.get("ORPHEUS_CACHE_DIR", Path.home() / ".orpheus_cache"))
    hits = sorted((root / "checkpoints" / "tagger").rglob("*.pth"))
    return hits[0] if hits else None


@pytest.mark.desktop
def test_instrument_timeline_with_the_real_tagger(tmp_path):
    ckpt = _real_panns_checkpoint()
    if ckpt is None:
        pytest.skip("no PANNs checkpoint fetched (orpheus-mcp fetch-models)")
    audio = make_audio(tmp_path / "audio")
    env = analysis_env(tmp_path)
    dest = Path(env["ORPHEUS_CACHE_DIR"]) / "checkpoints" / ckpt.relative_to(ckpt.parents[2])
    dest.parent.mkdir(parents=True)
    try:
        os.link(ckpt, dest)  # no copy of 300 MB when the temp folder is on the same disk
    except OSError:
        shutil.copyfile(ckpt, dest)
    _tools, results, errors = asyncio.run(_session(
        tmp_path, [("tl", "instrument_timeline", {"file": audio.loop120})],
        FakeReaperProject(), env))
    assert not errors["tl"], results["tl"]
    tl = results["tl"]
    assert tl["hop_s"] == 1.0 and len(tl["frames"]) == 24
    assert all(len(f) == len(tl["classes"]) for f in tl["frames"])
    assert all(0.0 <= v <= 1.0 for f in tl["frames"] for v in f)
    # panns_inference's own prints went to the server log, not into the MCP stream
    assert "Using CPU." in (tmp_path / "server.log").read_text(encoding="utf-8", errors="replace")
