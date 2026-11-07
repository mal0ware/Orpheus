"""Unpacking a sung take (2026-10-28): its notes, its stems' levels, its voice effects, and how
it compares with the written melody, note by note. Synthetic audio with known answers."""

from __future__ import annotations

import numpy as np
import pytest

from orpheus_mcp.analysis import take_unpack as tu
from orpheus_mcp.analysis import vocal_align as va
from vocal_takes import BPM, first_sung, project_for, sheet, sing_changed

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
    sung = [(0.0, 0.9, 60), (1.1, 1.9, 63), (2.1, 2.9, 52), (3.2, 3.9, 65), (5.2, 5.6, 69)]
    rows = tu.compare_to_written(sung, written, [("Verse", 0.0), ("Chorus", 3.0)])
    assert [(r.section, r.written, r.same, r.changed, r.semitone_off, r.octave_off, r.dropped,
             r.added) for r in rows] == [("Verse", 3, 1, 2, 1, 1, 0, 0),
                                          ("Chorus", 2, 1, 0, 0, 0, 1, 1)]
    assert rows[0].same_share == pytest.approx(1 / 3)


# --------------------------------------------------------------------------- #
# The sung melody against the written one, note by note
# --------------------------------------------------------------------------- #


def _kinds(diffs: list[tu.NoteDiff]) -> list[tuple[str, int | None, int | None]]:
    return [(d.kind, d.written, d.sung) for d in diffs]


def test_a_take_sung_as_written_is_all_the_same():
    written = [("A", 0.0, 0.5, 60), ("A", 0.5, 1.0, 62), ("A", 1.5, 2.5, 64)]
    sung = [(0.03, 0.48, 60), (0.52, 0.97, 62), (1.55, 2.45, 64)]
    assert _kinds(tu.diff_to_written(sung, written)) == [
        ("same", 60, 60), ("same", 62, 62), ("same", 64, 64)]


def test_changed_dropped_and_added_notes_are_told_apart():
    written = [("Verse", 0.0, 1.0, 60), ("Verse", 1.0, 2.0, 62), ("Verse", 2.0, 3.0, 64),
               ("Chorus", 4.0, 5.0, 65)]
    sung = [(0.0, 1.0, 60), (1.0, 2.0, 61),  # a semitone flat
            (2.35, 2.6, 66),  # 25% of the note, on another pitch: not sung, and one added
            (3.2, 3.7, 67),  # a note sung in the rest, before the chorus
            (4.0, 5.0, 77)]  # an octave up
    diffs = tu.diff_to_written(sung, written, [("Verse", 0.0), ("Chorus", 3.5)])
    assert _kinds(diffs) == [("same", 60, 60), ("changed", 62, 61), ("dropped", 64, None),
                             ("added", None, 66), ("added", None, 67), ("changed", 65, 77)]
    assert [d.interval for d in diffs] == [0, -1, None, None, None, 12]
    added = diffs[4]
    assert added.section == "Verse" and (added.start_s, added.end_s) == (3.2, 3.7)
    # without section starts, an added note belongs with the written note before it
    assert tu.diff_to_written(sung, written)[4].section == "Verse"
    # a written note sung short, on its own pitch, is still sung
    short = [(0.0, 1.0, 60), (2.1, 2.3, 64)]
    assert _kinds(tu.diff_to_written(short, written[::2]))[1] == ("same", 64, 64)


def test_notes_sung_a_little_early_or_late_are_the_same():
    """A line of quick notes (180 ms) sung 140 ms early: by overlap alone each note would land
    on the one after it."""
    written = [("A", 1.0, 1.18, 56), ("A", 1.18, 1.36, 60), ("A", 1.36, 1.54, 58),
               ("A", 1.54, 2.04, 56)]
    sung = [(a - 0.14, e - 0.14, p) for _s, a, e, p in written]
    assert _kinds(tu.diff_to_written(sung, written)) == [
        ("same", 56, 56), ("same", 60, 60), ("same", 58, 58), ("same", 56, 56)]
    strict = tu.diff_to_written(sung, written, early_late=0.0)
    assert [d.kind for d in strict if d.written] == ["changed", "changed", "changed", "same"]
    # a note sung on another pitch is still changed when its own pitch is nowhere near, and a
    # line sung a whole note late is read as changed notes, not as on time
    assert _kinds(tu.diff_to_written([(1.0, 1.18, 62)], written[:1])) == [("changed", 56, 62)]
    late = [(a + 0.18, e + 0.18, p) for _s, a, e, p in written[:3]]
    assert [d.kind for d in tu.diff_to_written(late, written[:3]) if d.written] == [
        "dropped", "changed", "changed"]


def test_scoops_glides_and_fall_offs_are_ornaments_not_added_notes():
    written = [("A", 1.0, 2.0, 60), ("A", 2.0, 3.0, 64), ("A", 4.0, 5.0, 62)]
    sung = [(0.8, 1.0, 58),  # a 200 ms scoop up from a step below, after a breath
            (1.0, 1.9, 60), (1.9, 2.05, 62),  # a glide up through D
            (2.05, 2.9, 64), (2.9, 3.1, 61),  # a fall-off
            (3.4, 3.7, 67),  # a note on its own in the rest
            (4.0, 4.6, 62), (4.6, 5.0, 65)]  # 400 ms on another note: too long to decorate
    diffs = tu.diff_to_written(sung, written)
    assert _kinds(diffs) == [
        ("ornament", None, 58), ("same", 60, 60), ("ornament", None, 62), ("same", 64, 64),
        ("ornament", None, 61), ("added", None, 67), ("same", 62, 62), ("added", None, 65)]
    (row,) = tu.section_counts(diffs)
    assert (row.written, row.same, row.added, row.ornaments) == (3, 3, 2, 3)
    # the same 200 ms note after a breath, on its own, is an added note
    alone = [(0.7, 0.9, 58), (1.0, 2.0, 60)]
    assert _kinds(tu.diff_to_written(alone, written[:1]))[0] == ("added", None, 58)


def test_a_note_sung_in_two_pieces_or_two_notes_sung_as_one_are_the_same():
    written = [("A", 0.0, 1.0, 60), ("A", 1.0, 1.5, 62), ("A", 1.5, 2.0, 62)]
    sung = [(0.0, 0.45, 60), (0.6, 1.0, 60),  # a breath in the middle of the first note
            (1.0, 2.0, 62)]  # the repeated D held as one note
    assert _kinds(tu.diff_to_written(sung, written)) == [
        ("same", 60, 60), ("same", 62, 62), ("same", 62, 62)]


def test_a_run_inside_a_written_note_adds_its_notes_but_not_a_scoop():
    written = [("A", 1.0, 3.0, 60)]
    sung = [(0.92, 1.02, 57),  # a 100 ms scoop up into the note
            (1.02, 2.2, 60), (2.2, 2.5, 62), (2.5, 2.8, 64), (2.8, 3.0, 62)]
    assert _kinds(tu.diff_to_written(sung, written)) == [
        ("same", 60, 60), ("added", None, 62), ("added", None, 64), ("added", None, 62)]
    # min_added sets how long an unexplained note must be
    assert len(tu.diff_to_written(sung, written, min_added=0.25)) == 3


def test_a_take_that_changes_the_tune_from_its_pitch_track():
    """A synthetic take (sine tones, its exact pitch track) that sings two notes a step off,
    leaves two out and adds two in the rests: sung_notes then diff_to_written find just those."""
    s = sheet()
    melody = va.written_melody(s, first_sung(s), None, bpm=BPM)
    notes = melody.notes

    def lone(i: int, p: int) -> bool:  # a changed pitch must not run into its neighbours'
        return all(notes[j].pitch != p for j in (i - 1, i + 1) if 0 <= j < len(notes))

    changed = {i: notes[i].pitch + 2 for i in (4, 30) if lone(i, notes[i].pitch + 2)}
    assert len(changed) == 2
    dropped = (10, 41)
    rests = [(a.end_s, b.start_s) for a, b in zip(notes, notes[1:], strict=False)
             if b.start_s - a.end_s > 0.5]
    added = tuple((r0 + 0.1, r0 + 0.4, 81) for r0, _r1 in (rests[1], rests[5]))
    take = sing_changed(melody, change=changed, drop=dropped, add=added)
    sung = tu.sung_notes(take.pitch, va.PITCH_FPS, take.audio, take.sr)
    written = [(sec, n.start_s, n.end_s, n.pitch) for sec, n in zip(
        [next(x.name for x in melody.sections if x.start_s <= n.start_s < x.end_s)
         for n in notes], notes, strict=True)]
    diffs = tu.diff_to_written([(n.start_s, n.end_s, n.pitch) for n in sung], written,
                               [(x.name, x.start_s) for x in melody.sections])
    off = [d for d in diffs if d.kind != "same"]
    assert sorted(_kinds(off), key=str) == sorted(
        [("changed", notes[i].pitch, p) for i, p in changed.items()]
        + [("dropped", notes[i].pitch, None) for i in dropped]
        + [("added", None, 81)] * 2, key=str)
    assert sum(d.kind == "same" for d in diffs) == len(notes) - 4
    # each at its own note, in time order
    assert [d.start_s for d in off if d.kind != "added"] == pytest.approx(
        sorted(notes[i].start_s for i in [*changed, *dropped]))
    assert [d.start_s for d in off if d.kind == "added"] == pytest.approx(
        [a for a, _e, _p in added], abs=0.02)
    assert [d.start_s for d in diffs] == sorted(d.start_s for d in diffs)
    rows = tu.section_counts(diffs, [x.name for x in melody.sections])
    assert sum(r.added for r in rows) == 2 and sum(r.dropped for r in rows) == 2
    assert "Instrumental" not in [r.section for r in rows]  # nothing written or sung there


def test_on_the_bars_follows_reapers_quarters_through_6_8_and_a_ramp():
    s = sheet(odd_meter=True, ramp=True)
    project = project_for(s)
    melody = va.written_melody(s, first_sung(s), None, bpm=BPM)
    qn0 = project.bar_start_qn(melody.start_bar)
    bars = range(melody.start_bar - 1, melody.start_bar + melody.bars + 3)
    beats = va.ProjectTimeMap(
        [va.BarTime(b, project.bar_start_qn(b) - qn0, project.qn_to_time(project.bar_start_qn(b)),
                    project.tempo_at_qn(project.bar_start_qn(b))) for b in bars], bpm=BPM)
    origin = project.qn_to_time(qn0) - 0.5  # the audio starts half a second before the bar
    want = [(-0.5, 0.5), (3.0, 1.0), (33.5, 0.25), (75.0, 1.5),  # 75: the 6/8 bridge
            (90.5, 2.0)]  # inside the slowing outro
    notes = [tu.SungNote(project.qn_to_time(qn0 + q) - origin,
                         project.qn_to_time(qn0 + q + d) - origin, 60, 90) for q, d in want]
    got = tu.on_the_bars(notes, origin, beats.quarters_at_time)
    assert [(n.start_beat, n.duration_beats) for n in got] == [
        pytest.approx(w, abs=2e-3) for w in want]
    assert got[0].as_midi() == {"pitch": 60, "start_beat": got[0].start_beat,
                                "duration_beats": got[0].duration_beats, "velocity": 90}
    assert got[1].start_s == pytest.approx(project.qn_to_time(qn0 + 3.0), abs=1e-4)
    short = tu.on_the_bars([tu.SungNote(1.0, 1.001, 60, 90)], origin, beats.quarters_at_time)
    assert short[0].duration_beats == tu.MIN_BEATS


def test_note_names_use_flats_and_middle_c_is_c4():
    assert [tu.note_name(p) for p in (60, 61, 70, 47, 81)] == ["C4", "Db4", "Bb4", "B2", "A5"]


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
