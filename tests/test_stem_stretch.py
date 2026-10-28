"""analysis.stem_stretch (2026-10-28): where in a take each bar line was played, from the vocal's
notes and the band's onsets, and the stretch markers that put it on REAPER's bars."""

from __future__ import annotations

import numpy as np
import pytest

from orpheus_mcp.analysis import stem_stretch as ss
from orpheus_mcp.analysis import vocal_align as va
from vocal_takes import BPM, first_sung, sheet, sing

pytestmark = pytest.mark.analysis  # DTW, onsets and beats are librosa's

SPQ = 60.0 / BPM


def _melody(**kw):
    s = sheet(**kw)
    return va.written_melody(s, first_sung(s), None, bpm=BPM)


@pytest.mark.parametrize("speed", [1.03, 0.97, 1.0])
def test_the_vocal_notes_carry_no_lean_from_dtw(speed):
    """DTW's 50 ms frames lean early on a fast take (+32 ms at 3% fast, measured); the middle of
    each sung note against the middle of the written one doesn't."""
    melody = _melody(odd_meter=True)
    take = sing(melody, speed=speed)
    warp = va.warp_to_score(take.pitch, va.PITCH_FPS, melody.notes)
    a = ss.vocal_anchors(warp, take.pitch, va.PITCH_FPS, melody)
    assert len(a) > 0.8 * len(melody.notes)
    err = a.take_s - a.quarters * SPQ / speed  # where it was sung minus where it should be
    assert abs(float(np.median(err))) < 0.005
    assert float(np.percentile(np.abs(err), 90)) < 0.01
    assert np.all(a.weight == ss.VOCAL_WEIGHT)


def _lines(bars: int, bar_q: float = 4.0) -> np.ndarray:
    return np.arange(bars + 1) * bar_q


def test_the_fit_follows_a_take_that_speeds_up_and_sets_a_wild_anchor_aside():
    lines = _lines(16)
    # 3% fast for 8 bars, then 6% fast; a beat on every quarter except bars 5-6 (a breakdown)
    q = np.arange(0.0, 64.0)
    t = np.where(q < 32, q * SPQ / 1.03, 32 * SPQ / 1.03 + (q - 32) * SPQ / 1.06)
    keep = (q < 16) | (q >= 24)
    q, t = q[keep], t[keep]
    t = t.copy()
    t[10] += 0.4  # a beat snapped to the wrong quarter
    fit = ss.fit_bar_lines(ss.Anchors.of(t, q), lines, bpm=BPM)
    truth = np.where(lines < 32, lines * SPQ / 1.03, 32 * SPQ / 1.03 + (lines - 32) * SPQ / 1.06)
    assert np.max(np.abs(fit.take_s - truth)) < 0.02
    assert fit.used[10] == 0.0  # set aside
    assert np.all(fit.used[np.arange(len(q)) != 10] > 0.5)
    # the breakdown is bridged at the take's pace, the end carried on at the last bar's
    assert np.max(np.abs(fit.take_s[4:7] - truth[4:7])) < 0.01
    tail = float(fit.take_at(72.0)[0])
    assert tail == pytest.approx(truth[-1] + 8 * SPQ / 1.06, abs=0.02)
    assert fit.bar_bpm()[-1] == pytest.approx(BPM * 1.06, rel=0.003)
    assert float(fit.quarters_at(fit.take_at(13.5))[0]) == pytest.approx(13.5)
    drift = ss.fit_drift(fit, BPM)
    assert BPM * 1.03 - 0.1 < drift.sung_bpm < BPM * 1.06 + 0.1  # the median bar's tempo
    assert drift.early_s == pytest.approx(float(truth[-1] - 64 * SPQ), abs=0.02)  # -1.83 s
    assert drift.early_line == 16 and drift.late_s == 0.0


def test_the_fit_refuses_what_it_cannot_follow():
    lines = _lines(4)
    with pytest.raises(ValueError, match="too little"):
        ss.fit_bar_lines(ss.Anchors.of([1.0], [1.0]), lines, bpm=BPM)
    with pytest.raises(ValueError, match="two bars"):
        ss.fit_bar_lines(ss.Anchors.of([1.0, 2.0], [1.0, 2.0]), [0.0, 4.0], bpm=BPM)
    # beats that say a bar took a few milliseconds
    with pytest.raises(ValueError, match="lost the take's timing"):
        ss.fit_bar_lines(ss.Anchors.of([0.0, 0.01, 0.02, 3.0], [0.0, 4.0, 8.0, 12.0], 50.0),
                         lines, bpm=BPM, stiffness=1e-6)
    with pytest.raises(ValueError, match="no sung notes"):
        ss.follow_take(lines, bpm=BPM)


def test_beats_are_counted_in_whole_quarters_from_the_take_start():
    period = SPQ / 1.03
    on = np.arange(0, 40) * period + 0.02  # on the beat, the take 20 ms in
    assert list(ss.counted_beats(on, BPM).quarters) == list(range(40))
    late = np.delete(np.arange(0, 40) * period + 0.73 * period, [7, 8])  # a lead-in; two missed
    assert list(ss.counted_beats(late, BPM).quarters) == list(np.delete(np.arange(40), [7, 8]))
    skipped = np.arange(2, 40) * period  # the tracker found nothing in the first two beats
    assert ss.counted_beats(skipped, BPM).quarters[0] == 2
    with pytest.raises(ValueError, match="8 to follow"):
        ss.counted_beats(on[:5], BPM)
    with pytest.raises(ValueError, match="don't follow"):
        ss.counted_beats(np.arange(0, 40) * period / 3.0, BPM)


def test_a_tracker_on_the_off_beats_is_moved_onto_the_strong_hits():
    period = SPQ / 1.03
    frames = int(42 * period * ss.ONSET_SR / ss.ONSET_HOP)
    envelope = np.zeros(frames)
    for k in range(41):  # strong hits on the beats, weak ones halfway
        for t, v in ((k * period, 1.0), ((k + 0.5) * period, 0.3)):
            envelope[min(int(round((t + ss.ONSET_LEAD_S) * ss.ONSET_SR / ss.ONSET_HOP)),
                         frames - 1)] = v
    off = np.arange(0, 40) * period + period / 2
    a = ss.counted_beats(off, BPM, envelope)
    assert np.allclose(a.take_s, np.arange(1, 40) * period)  # moved half a beat on
    assert list(a.quarters) == list(range(1, 40))
    on = np.arange(0, 40) * period
    assert np.allclose(ss.counted_beats(on, BPM, envelope).take_s, on)  # already on the beat


def test_an_onset_is_snapped_to_its_quarter_only_when_close():
    guide = lambda t: np.asarray(t) / SPQ  # noqa: E731
    times = np.array([0.0, 0.5 * SPQ, 1.02 * SPQ, 1.05 * SPQ, 2.2 * SPQ, 3.0 * SPQ])
    a = ss.snapped_beats(times, guide, 0.12)
    assert list(a.quarters) == [0.0, 1.0, 3.0]  # the off-beat and the late hit are left out
    assert a.take_s[1] == pytest.approx(1.02 * SPQ)  # the closer of the two on quarter 1


def test_in_6_8_an_onset_snaps_to_its_eighth():
    grid = ss.BeatGrid(np.array([0.0, 4.0, 7.0]), np.array([1.0, 0.5]))  # a 4/4 bar, a 6/8 bar
    a = ss.snapped_beats(np.array([1.0, 2.5, 4.5, 5.48, 6.25]), lambda t: np.asarray(t), 0.12,
                         grid)
    assert list(a.quarters) == [1.0, 4.5, 5.5]  # 2.5 is between 4/4 beats, 6.25 a 16th
    assert list(grid.nearest(np.array([7.6]))[1]) == [0.5]  # past the end: the last bar's unit


def _steady_map(bars: int) -> va.ProjectTimeMap:
    return va.ProjectTimeMap([va.BarTime(b, 4.0 * (b - 3), 10.0 + 4.0 * (b - 3) * SPQ, BPM)
                              for b in range(3, 3 + bars + 1)], bpm=BPM)


def test_markers_sit_on_every_bar_line_and_on_beats_only_where_reaper_ramps():
    lines = _lines(8)
    fit = ss.fit_bar_lines(ss.Anchors.of(lines * SPQ / 1.03, lines), lines, bpm=BPM)
    steady = _steady_map(8)
    source = 8 * 4 * SPQ / 1.03 + 1.0  # a second of tail
    marks = ss.stretch_markers(fit, steady.time_at_quarters, source)
    assert marks[0].src_s == 0.0 and marks[-1].src_s == pytest.approx(source)
    assert len(marks) == 2 + 7 + 1  # the ends, the inner bar lines, the last line in the tail
    for m, line in zip(marks[1:-1], lines[1:], strict=True):
        assert m.pos_s == pytest.approx(10.0 + line * SPQ, abs=1e-6)
        assert m.src_s == pytest.approx(line * SPQ / 1.03, abs=1e-3)
    assert all(b.src_s > a.src_s and b.pos_s > a.pos_s
               for a, b in zip(marks, marks[1:], strict=False))
    played = ss.play_time(marks, np.arange(0.0, 33.0) * SPQ / 1.03)
    assert np.allclose(played, 10.0 + np.arange(0.0, 33.0) * SPQ, atol=1e-3)
    # bars 5 and 6 glide 90 -> 70 BPM in REAPER: those bars get a marker on every beat
    ramp = [va.BarTime(3, 0.0, 10.0, BPM), va.BarTime(4, 4.0, 10.0 + 4 * SPQ, BPM),
            va.BarTime(5, 8.0, 10.0 + 8 * SPQ, BPM)]
    t5 = 10.0 + 8 * SPQ
    ramp.append(va.BarTime(6, 12.0, t5 + 4 * 120.0 / (90 + 80), 80.0))
    ramp.append(va.BarTime(7, 16.0, ramp[-1].time_s + 4 * 120.0 / (80 + 70), 70.0))
    for b in (8, 9, 10, 11):
        ramp.append(va.BarTime(b, 4.0 * (b - 3), ramp[-1].time_s + 4 * 60 / 70.0, 70.0))
    tmap = va.ProjectTimeMap(ramp, bpm=BPM)
    marks = ss.stretch_markers(fit, tmap.time_at_quarters, source)
    assert len(marks[1:-1]) == 8 + 2 * 3  # three beats inside each ramped bar
    beats = np.arange(8.0, 16.0)
    played = ss.play_time(marks, beats * SPQ / 1.03)
    assert np.max(np.abs(played - tmap.time_at_quarters(beats))) < 0.002
