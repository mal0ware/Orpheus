"""Unpacking a sung take (2026-10-28): its notes, its stems' levels, its voice effects, and how
it compares with the written melody. Synthetic audio with known answers."""

from __future__ import annotations

import numpy as np
import pytest

from orpheus_mcp.analysis import take_unpack as tu
from orpheus_mcp.analysis import vocal_align as va

SR = 16000
FPS = 100


def _tones(notes: list[tuple[float, float, int]], length: float, *, sr: int = SR,
           amp: float = 0.3) -> np.ndarray:
    n = int(length * sr)
    freq, a = np.zeros(n), np.zeros(n)
    for s, e, p in notes:
        i, j = int(s * sr), int(e * sr)
        freq[i:j], a[i:j] = 440.0 * 2.0 ** ((p - 69) / 12.0), amp
    return a * np.sin(2 * np.pi * np.cumsum(freq) / sr)


def _pitch(notes: list[tuple[float, float, int]], length: float) -> np.ndarray:
    out = np.full(int(length * FPS) + 1, np.nan)
    for s, e, p in notes:
        out[int(np.ceil(s * FPS)):int(np.floor(e * FPS))] = p
    return out


def test_sung_notes_finds_each_note_its_pitch_and_a_slur():
    written = [(0.5, 1.0, 55), (1.0, 1.5, 57), (1.8, 2.6, 58), (3.0, 3.04, 70), (3.04, 3.6, 60)]
    pitch = _pitch(written, 4.0)
    pitch[150:153] = 57.3  # a wobble inside a note isn't a new note
    audio = _tones(written, 4.0)
    notes = tu.sung_notes(pitch, FPS, audio, SR)
    got = [(round(n.start_s, 1), round(n.end_s, 1), n.pitch) for n in notes]
    # the slur 55 -> 57 splits; the 40 ms blip at 3.0 folds into the note after
    assert got == [(0.5, 1.0, 55), (1.0, 1.5, 57), (1.8, 2.6, 58), (3.0, 3.6, 60)]
    assert all(30 <= n.velocity <= 112 for n in notes)


def test_stem_level_tells_an_empty_stem_from_a_quiet_one():
    t = np.arange(SR * 2) / SR
    assert tu.stem_level(0.004 * np.sin(2 * np.pi * 100 * t), SR).empty  # peaks at -48 dBFS
    quiet = tu.stem_level(0.05 * np.sin(2 * np.pi * 100 * t), SR)
    assert not quiet.empty and quiet.active_share == pytest.approx(1.0)
    half = np.concatenate([0.3 * np.sin(2 * np.pi * 100 * t), np.zeros(SR * 2)])
    assert tu.stem_level(half, SR).active_share == pytest.approx(0.5, abs=0.05)


def test_voice_effects_finds_a_wide_stretch_and_a_filtered_one():
    rng = np.random.default_rng(3)
    length = 20.0
    notes = [(0.2 + k, 1.1 + k, 50 + (k % 5)) for k in range(19)]  # low notes, under 300 Hz
    mono = _tones(notes, length)
    left, right = mono.copy(), mono.copy()
    a, e = int(6 * SR), int(9 * SR)  # 6-9 s: a doubled voice, the sides differ
    double = 0.25 * rng.standard_normal(e - a) * (np.abs(mono[a:e]) > 0)
    left[a:e] += double
    right[a:e] -= double
    f0, f1 = int(13 * SR), int(16 * SR)  # 13-16 s: the fundamental filtered away (an octave up)
    t = np.arange(f1 - f0) / SR
    up = np.sin(2 * np.pi * 2 * 440.0 * 2 ** ((52 - 69) / 12) * t) * (np.abs(mono[f0:f1]) > 0)
    left[f0:f1] = right[f0:f1] = 0.3 * up
    pitch = _pitch(notes, length)  # the sung pitch is still the low note
    effects = tu.voice_effects(np.stack([left, right], axis=1), SR, pitch, FPS)
    wide = [x for x in effects if x.kind == "wide"]
    filt = [x for x in effects if x.kind == "filtered"]
    assert len(wide) == 1 and 5.5 <= wide[0].start_s <= 6.5 and 8.5 <= wide[0].end_s <= 9.5
    assert wide[0].times_usual > 2
    assert len(filt) == 1 and 12.6 <= filt[0].start_s <= 13.6 and 15.4 <= filt[0].end_s <= 16.4
    assert "phone" in filt[0].label and "doubled" in wide[0].label


def test_a_plain_take_has_no_effects():
    notes = [(0.2 + k, 1.1 + k, 50 + (k % 5)) for k in range(15)]
    mono = _tones(notes, 16.0)
    assert tu.voice_effects(np.stack([mono, mono], axis=1), SR, _pitch(notes, 16.0), FPS) == []


def test_compare_to_written_counts_per_section():
    written = [("Verse", 0.0, 1.0, 60), ("Verse", 1.0, 2.0, 62), ("Verse", 2.0, 3.0, 64),
               ("Chorus", 3.0, 4.0, 65), ("Chorus", 4.0, 5.0, 67)]
    sung = [(0.0, 0.9, 60), (1.1, 1.9, 63), (2.1, 2.9, 52), (3.2, 3.9, 65)]
    rows = tu.compare_to_written(sung, written)
    assert [(r.section, r.written, r.same, r.semitone_off, r.octave_off, r.not_sung)
            for r in rows] == [("Verse", 3, 1, 1, 1, 0), ("Chorus", 2, 1, 0, 0, 1)]
    assert rows[0].same_share == pytest.approx(1 / 3)


def test_quarters_at_time_undoes_the_time_map_through_a_ramp():
    bars = [va.BarTime(5, 0.0, 10.0, 90.0), va.BarTime(6, 4.0, 10.0 + 4 * 60 / 90, 90.0),
            va.BarTime(7, 8.0, 10.0 + 8 * 60 / 90, 90.0)]
    span = 4 * 120.0 / (90.0 + 70.0)  # bar 7 glides 90 -> 70
    bars.append(va.BarTime(8, 12.0, bars[-1].time_s + span, 70.0))
    tmap = va.ProjectTimeMap(bars, bpm=90.0)
    q = np.array([0.0, 1.5, 4.0, 9.25, 11.9, 12.0, 14.0])
    assert tmap.quarters_at_time(tmap.time_at_quarters(q)) == pytest.approx(q, abs=1e-3)


def test_splice_replaces_a_section_and_cuts_where_it_is_quiet():
    sr = 8000
    t = np.arange(int(10 * sr)) / sr
    old = 0.3 * np.sin(2 * np.pi * 220 * t)
    old[int(3.85 * sr):int(4.05 * sr)] = 0.0  # a breath just before the section (at 4 s)
    old[int(7.1 * sr):int(7.3 * sr)] = 0.0  # and one just after it ends (at 7 s)
    new = 0.3 * np.sin(2 * np.pi * 330 * np.arange(int(6 * sr)) / sr)  # laid from 2.5 s
    new[int((3.85 - 2.5) * sr):int((4.05 - 2.5) * sr)] = 0.0
    new[int((7.1 - 2.5) * sr):int((7.3 - 2.5) * sr)] = 0.0
    out, cut_a, cut_b = tu.splice(old, new, sr, old_start_s=0.0, new_start_s=2.5,
                                  start_s=4.0, end_s=7.0)
    assert out.shape == (len(old), 1)
    assert 3.85 <= cut_a <= 4.05 and 7.1 <= cut_b <= 7.3  # the cuts land in the breaths

    def freq(t0):
        seg = out[int(t0 * sr):int((t0 + 0.2) * sr), 0]
        return np.fft.rfftfreq(len(seg), 1 / sr)[int(np.argmax(np.abs(np.fft.rfft(seg))))]
    assert freq(2.0) == pytest.approx(220, abs=6)   # the old take before
    assert freq(5.5) == pytest.approx(330, abs=6)   # the new section
    assert freq(8.5) == pytest.approx(220, abs=6)   # the old take after
    assert np.max(np.abs(np.diff(out[:, 0]))) < 0.3  # no click at either cut
