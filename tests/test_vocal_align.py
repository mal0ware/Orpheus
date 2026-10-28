"""analysis.vocal_align (2026-10-28): a sung take moved onto REAPER's bars phrase by phrase.
Synthetic takes (tests/vocal_takes.py) sung 3% fast, as YuE2 sang take 8602 of "Attention,
Please", against REAPER's bar times from the fake project's own tempo math."""

from __future__ import annotations

import numpy as np
import pytest

from orpheus_mcp.analysis import vocal_align as va
from vocal_takes import (
    BPM,
    first_sung,
    landed,
    project_for,
    reaper_time,
    render,
    sheet,
    sing,
    time_map,
)

pytestmark = pytest.mark.analysis  # DTW and pitch tracking are librosa's


def test_written_melody_lays_the_sections_out_at_one_tempo():
    s = sheet(odd_meter=True)
    first = first_sung(s)
    m = va.written_melody(s, first, None, bpm=BPM)
    assert m.start_bar == 3 and m.bpm == BPM
    assert [x.name for x in m.sections] == ["Verse 1", "Instrumental", "Chorus 1", "Bridge"]
    assert m.bars == 8 + 2 + 8 + 4
    # 4/4 bars are four quarters, the 6/8 bridge's three
    assert m.bar_quarters[8] == 32.0 and m.bar_quarters[18] == 72.0
    assert m.bar_quarters[22] == 72.0 + 4 * 3.0
    bridge = m.sections[3]
    assert bridge.start_s == pytest.approx(72.0 * 60 / BPM)
    assert bridge.end_s == pytest.approx(84.0 * 60 / BPM)
    first_note = s.sections[first].melody_notes[0]
    assert m.notes[0].start_s == pytest.approx(first_note.start_beat * 60 / BPM)
    assert m.bar_at(bridge.start_s + 0.01) == 3 + 18
    assert m.quarters_at_bar(3 + 25) == 84.0 + 3 * 3.0  # past the end: the last bar's length


def test_time_map_follows_reapers_meter_change_and_ramp():
    s = sheet(odd_meter=True, ramp=True)
    project = project_for(s)
    m = va.written_melody(s, first_sung(s), None, bpm=BPM)
    tmap = time_map(project, m)
    score = np.linspace(-1.0, m.length_s + 3.0, 400)
    want = [reaper_time(project, m, x) if x >= 0 else
            project.qn_to_time(project.bar_start_qn(3)) + x for x in score]
    got = tmap(score)
    assert np.max(np.abs(got - np.array(want))) < 0.002
    outro = 3 + 8 + 2 + 8 + 4
    assert tmap.bars.index(outro) >= 0
    assert tmap.bar_at(project.qn_to_time(project.bar_start_qn(outro)) + 0.01) == outro


def test_breath_pieces_cut_at_breaths_and_split_long_phrases():
    s = sheet()
    m = va.written_melody(s, first_sung(s), None, bpm=BPM)
    take = sing(m)
    pieces = va.breath_pieces(take.audio, take.sr)
    assert pieces
    lengths = [(e - a) / take.sr for a, e, _ in pieces]
    assert max(lengths) <= va.MAX_PIECE_S + 0.01
    # no piece runs across a breath: every rest in the take lies outside every piece
    sung = sorted(take.sung)
    rests = [(e1, a2) for (_a1, e1, _p1), (a2, _e2, _p2) in zip(sung, sung[1:], strict=False)
             if a2 - e1 > 0.3]
    assert rests
    for r0, r1 in rests:
        for a, e, _ in pieces:
            assert not (a / take.sr < r0 + 0.1 and e / take.sr > r1 - 0.1)
    # a phrase split in two keeps its number
    phrases = [k for _a, _e, k in pieces]
    assert len(set(phrases)) < len(pieces)
    assert va.breath_pieces(np.zeros((16000, 2)), 16000) == []


def test_a_take_sung_3_percent_fast_lands_on_reapers_grid():
    s = sheet()
    project = project_for(s)
    m = va.written_melody(s, first_sung(s), None, bpm=BPM)
    tmap = time_map(project, m)
    take = sing(m, speed=1.03)
    al = va.align_take(take.audio, take.sr, take.pitch, m, tmap)
    placed = landed(al, take)
    assert len(placed) == len(m.notes)
    errors = [abs(t - reaper_time(project, m, n.start_s)) for t, n in placed]
    assert max(errors) < 0.05, max(errors)
    # untouched it would be 3% early: over a second by the end of the chorus
    late = m.notes[-1].start_s
    assert late - late / 1.03 > 1.0
    before = va.warp_drift(al.warp, take.pitch, va.PITCH_FPS, m.notes, BPM)
    assert before.sung_bpm == pytest.approx(BPM * 1.03, abs=0.5)
    assert before.early_s == pytest.approx(-(late - late / 1.03), abs=0.15)
    after = va.measure_drift(al.pitch, va.PITCH_FPS, va.placed_notes(m, tmap, al.start_s))
    assert after.worst is not None and abs(after.worst.lag_s) <= 0.04
    assert len(after.confident) == len(after.windows)


def test_pieces_move_whole_and_are_never_stretched():
    s = sheet()
    project = project_for(s)
    m = va.written_melody(s, first_sung(s), None, bpm=BPM)
    take = sing(m, speed=1.03)
    al = va.align_take(take.audio, take.sr, take.pitch, m, time_map(project, m))
    fade = int(round(va.FADE_S * take.sr))
    moves = [p.move_s for p in al.placed]
    assert min(moves) < -0.1 or max(moves) > 0.1  # the pieces really moved, by different amounts
    assert max(moves) - min(moves) > 0.5
    spans = []
    for p in al.placed:
        a, e = int(round(p.sung_start_s * take.sr)), int(round(p.sung_end_s * take.sr))
        spans.append((a, e, int(round((p.placed_s - al.start_s) * take.sr))))
    for i, (a, e, k) in enumerate(spans):
        alone = np.ones(e - a, dtype=bool)  # samples no neighbour's fade reaches
        alone[:fade] = alone[-fade:] = False
        for j, (a2, e2, k2) in enumerate(spans):
            if j != i:
                lo, hi = max(k, k2) - k, min(k + (e - a), k2 + (e2 - a2)) - k
                if hi > lo:
                    alone[max(lo, 0):hi] = False
        assert alone.mean() > 0.8
        out = al.audio[k:k + (e - a)]
        np.testing.assert_allclose(out[alone], take.audio[a:e][alone], atol=1e-6)
        assert len(out) == e - a  # same length as sung: nothing stretched


def test_silence_stays_silence_and_an_adlib_over_an_instrumental_bar_is_left_out():
    s = sheet()
    project = project_for(s)
    m = va.written_melody(s, first_sung(s), None, bpm=BPM)
    tmap = time_map(project, m)
    inter = m.sections[1]  # Instrumental: two bars, no melody
    a = (inter.start_s + 0.9) / 1.03
    adlib = ((a, a + 0.6, 64), (a + 0.8, a + 1.4, 67))
    take = sing(m, speed=1.03, extra=adlib)
    al = va.align_take(take.audio, take.sr, take.pitch, m, tmap)
    left = [p for p in al.pieces if not p.kept]
    assert len(left) == 2  # two notes with a breath between
    assert all(p.why == "sung where the score has no melody" for p in left)
    assert left[0].sung_start_s < a < left[0].sung_end_s
    assert left[1].sung_end_s == pytest.approx(a + 1.4, abs=0.05)
    # nothing over the instrumental bars, and digital silence between the placed pieces
    lo = int((float(tmap(inter.start_s)[0]) + 0.6 - al.start_s) * take.sr)
    hi = int((float(tmap(inter.end_s)[0]) - 0.6 - al.start_s) * take.sr)
    assert not np.any(al.audio[lo:hi])
    covered = np.zeros(len(al.audio), dtype=bool)
    for p in al.placed:
        k = int(round((p.placed_s - al.start_s) * take.sr))
        covered[max(k, 0):k + int(round(p.length_s * take.sr))] = True
    assert not np.any(al.audio[~covered])
    kept = va.align_take(take.audio, take.sr, take.pitch, m, tmap, keep_unwritten=True)
    assert all(p.kept for p in kept.pieces)


def test_a_line_the_score_has_no_room_for_is_left_out():
    s = sheet()
    project = project_for(s)
    m = va.written_melody(s, first_sung(s), None, bpm=BPM)
    tmap = time_map(project, m)
    # the verse's second phrase sung twice: everything after it comes a phrase later
    plain = sing(m, speed=1.0)
    phrase = 8.0 * 60 / BPM
    second = [(a, e, p) for a, e, p in plain.sung if phrase <= a < 2 * phrase]
    sung = [(a + phrase, e + phrase, p) if a >= 2 * phrase else (a, e, p)
            for a, e, p in plain.sung]
    take = render(sung, plain.written, tuple((a + phrase, e + phrase, p) for a, e, p in second))
    al = va.align_take(take.audio, take.sr, take.pitch, m, tmap)
    # DTW may share the written line between the two sung ones; either way one copy is left out
    left = [p for p in al.pieces if not p.kept]
    assert left and all(p.why and ("no room" in p.why or "sings this line twice" in p.why)
                        for p in left)
    assert sum(p.length_s for p in left) == pytest.approx(phrase - 60 / BPM, abs=0.3)
    # what is placed lands on the bars, and nothing is stacked on anything else
    for t, n in landed(al, take):
        assert abs(t - reaper_time(project, m, n.start_s)) < 0.05
    spans = sorted((p.placed_s, p.placed_s + p.length_s) for p in al.placed)
    assert all(b0 >= a1 - 0.07 for (_a0, a1), (b0, _b1) in zip(spans, spans[1:], strict=False))


def test_measure_drift_reads_a_steady_lag_and_ignores_unsung_windows():
    s = sheet()
    m = va.written_melody(s, first_sung(s), None, bpm=BPM)
    take = sing(m, speed=1.0, lead_s=0.3)
    d = va.measure_drift(take.pitch, va.PITCH_FPS, m.notes)
    assert d.windows and all(abs(w.lag_s - 0.3) < 0.025 for w in d.confident)
    assert d.slope is not None and abs(d.slope) < 1e-3
    assert d.sung_bpm(BPM) == pytest.approx(BPM, abs=0.1)
    silent = va.measure_drift(np.full(len(take.pitch), np.nan), va.PITCH_FPS, m.notes)
    assert silent.windows == [] and silent.worst is None
