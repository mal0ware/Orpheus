"""A small offline key benchmark for the recon key estimator (``analysis/recon.py``).

All 24 major and minor keys, each rendered four ways from additive tones: a chord loop
(I IV V I in major, i iv V7 i with the raised leading tone in minor) and a scale melody up
and down (major, or harmonic minor), each in two timbres. "pure" is the e2e test's voice, a
sine with a quiet octave. "rich" has eight harmonics at 1/k, so the fifth and the major
third of every note (3rd and 5th harmonics) leak into the chroma the way a real instrument's
overtones do. 96 clips, about 10 minutes of audio in all.

Each reading is scored exact, relative (C major read as A minor or back), parallel (C major
read as C minor or back), a fifth away, or other. The estimator used to take the per-pitch
median of the chroma and scored 46 of 96 here: 19 parallel swaps (every minor loop in the
rich timbre read as major) and 10 of 48 scale melodies right. With the log-compressed mean it
scores 96 of 96; the thresholds below leave room for librosa version drift.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

pytestmark = pytest.mark.analysis

SR = 22050
PITCH_CLASSES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")

MAJOR_LOOP = [[0, 4, 7], [5, 9, 12], [7, 11, 14], [0, 4, 7]]  # I IV V I
MINOR_LOOP = [[0, 3, 7], [5, 8, 12], [7, 11, 14, 17], [0, 3, 7]]  # i iv V7 i
MAJOR_SCALE = [0, 2, 4, 5, 7, 9, 11, 12]
HARMONIC_MINOR_SCALE = [0, 2, 3, 5, 7, 8, 11, 12]


def _hz(midi: float) -> float:
    return 440.0 * 2.0 ** ((midi - 69) / 12.0)


def _tone(hz: float, seconds: float, timbre: str) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    if timbre == "pure":
        y = np.sin(2 * np.pi * hz * t) + 0.3 * np.sin(2 * np.pi * 2 * hz * t)
    else:
        y = sum(np.sin(2 * np.pi * k * hz * t) / k for k in range(1, 9) if k * hz < SR / 2)
    fade = np.minimum(1, t / 0.02) * np.minimum(1, (seconds - t) / 0.05)
    return y * fade


def chord_loop(tonic: int, mode: str, timbre: str, seconds_per_chord: float = 2.0) -> np.ndarray:
    """One pass of the loop: the chord root in the bass (octave 2), the chord two octaves up."""
    bass = 36 + tonic
    chords = MAJOR_LOOP if mode == "major" else MINOR_LOOP
    bars = []
    for chord in chords:
        y = _tone(_hz(bass + chord[0]), seconds_per_chord, timbre)
        for interval in chord:
            y = y + _tone(_hz(bass + 24 + interval), seconds_per_chord, timbre)
        bars.append(0.12 * y)
    return np.concatenate(bars)


def scale_melody(tonic: int, mode: str, timbre: str, seconds_per_note: float = 0.35) -> np.ndarray:
    steps = MAJOR_SCALE if mode == "major" else HARMONIC_MINOR_SCALE
    notes = steps + steps[-2::-1]  # up and back down to the tonic
    return np.concatenate(
        [0.3 * _tone(_hz(60 + tonic + s), seconds_per_note, timbre) for s in notes]
    )


def classify(truth: tuple[int, str], reading: tuple[int, str]) -> str:
    (root, mode), (got_root, got_mode) = truth, reading
    if (root, mode) == (got_root, got_mode):
        return "exact"
    if got_mode != mode:
        if got_root == root:
            return "parallel"
        relative = (root + 9) % 12 if mode == "major" else (root + 3) % 12
        if got_root == relative:
            return "relative"
    elif (got_root - root) % 12 in (5, 7):
        return "fifth"
    return "other"


def read_key_and_close(y: np.ndarray):
    import librosa

    from orpheus_mcp.analysis.recon import _key_estimates

    y = np.ascontiguousarray(y, dtype=np.float32)
    tuning = float(librosa.estimate_tuning(y=y, sr=SR))  # as run_recon does
    best, _, close = _key_estimates(y, SR, tuning)
    return best, close


def read_key(y: np.ndarray) -> tuple[int, str]:
    best, _ = read_key_and_close(y)
    return PITCH_CLASSES.index(best.root), best.mode


def test_key_benchmark_24_keys_loops_and_scales():
    pytest.importorskip("librosa")

    results: dict[tuple[str, str, str], Counter] = {}
    misses = []
    for timbre in ("pure", "rich"):
        for kind, render in (("loop", chord_loop), ("scale", scale_melody)):
            for mode in ("major", "minor"):
                tally: Counter = Counter()
                for tonic in range(12):
                    reading = read_key(render(tonic, mode, timbre))
                    verdict = classify((tonic, mode), reading)
                    tally[verdict] += 1
                    if verdict != "exact":
                        misses.append(
                            f"{timbre} {kind} {PITCH_CLASSES[tonic]} {mode} -> "
                            f"{PITCH_CLASSES[reading[0]]} {reading[1]} ({verdict})"
                        )
                results[(timbre, kind, mode)] = tally

    total: Counter = sum(results.values(), Counter())
    n = sum(total.values())
    summary = ", ".join(f"{k} {v}" for k, v in sorted(total.items()))
    print(f"\nkey benchmark: {total['exact']}/{n} exact ({summary})")
    for miss in misses:
        print("  " + miss)

    assert n == 96
    # 96/96 when this was written; the old median estimator scored 46.
    assert total["exact"] >= 88, misses
    assert total["parallel"] <= 4, misses
    # No group of 12 (one timbre, one kind, one mode) may collapse on its own.
    for group, tally in results.items():
        assert tally["exact"] >= 10, (group, misses)


@pytest.mark.parametrize("timbre", ["pure", "rich"])
def test_e_minor_loop_with_raised_leading_tone_reads_e_minor(timbre):
    """The case that started this: Em Am B7 Em read as E major. D# (the B7's third) is the
    only accidental and G (the minor third) sounds in half the bars. With overtones the old
    median read E major; now E minor stands clear, with nothing close to it."""
    pytest.importorskip("librosa")

    y = np.concatenate([chord_loop(4, "minor", timbre) for _ in range(3)])
    best, close = read_key_and_close(y)
    assert (best.root, best.mode) == ("E", "minor")
    assert close == []


def test_a_profile_between_parallel_keys_returns_both():
    """A pitch-class profile halfway between E major and E minor: whichever wins, the other
    comes back in key_close with its own confidence, inside KEY_CLOSE_MARGIN."""
    from orpheus_mcp.analysis.recon import (
        _KS_MAJOR_PROFILE,
        _KS_MINOR_PROFILE,
        KEY_CLOSE_MARGIN,
        _rank_keys,
    )

    e = PITCH_CLASSES.index("E")
    halfway = np.roll(_KS_MAJOR_PROFILE, e) + np.roll(_KS_MINOR_PROFILE, e)
    best, _, close = _rank_keys(halfway)
    assert best.root == "E"
    other = "minor" if best.mode == "major" else "major"
    parallel = [k for k in close if (k.root, k.mode) == ("E", other)]
    assert parallel
    assert 0.0 <= best.confidence - parallel[0].confidence <= KEY_CLOSE_MARGIN
    # Only the four neighbour keys can ever be listed.
    relative = ("G", "major") if best.mode == "minor" else ("C#", "minor")
    neighbours = {("E", other), relative, ("B", best.mode), ("A", best.mode)}
    assert {(k.root, k.mode) for k in close} <= neighbours


def test_a_profile_between_a_key_and_its_dominant_returns_both():
    """Halfway between C major and G major (one sharp apart, the commonest fifth confusion
    on real tracks): whichever wins, the other comes back in key_close."""
    from orpheus_mcp.analysis.recon import _KS_MAJOR_PROFILE, KEY_CLOSE_MARGIN, _rank_keys

    halfway = _KS_MAJOR_PROFILE + np.roll(_KS_MAJOR_PROFILE, PITCH_CLASSES.index("G"))
    best, _, close = _rank_keys(halfway)
    assert (best.root, best.mode) in {("C", "major"), ("G", "major")}
    other = "G" if best.root == "C" else "C"
    fifth = [k for k in close if (k.root, k.mode) == (other, "major")]
    assert fifth
    assert 0.0 <= best.confidence - fifth[0].confidence <= KEY_CLOSE_MARGIN


def test_modulation_up_a_fifth_halfway_through():
    """The harder case: two passes of the loop in one key, then two a fifth up (C major to
    G major, A minor to E minor), 16 s each side. There is no single right answer, so this
    scores what the global reading does with it. When written: the best reading was one of
    the two keys in 48/48 clips and the other key was among the two alternates in 36/48, but
    it was never close enough (0.05) to land in key_close. One global key can't describe a
    modulating track, and this test records how far short it falls."""
    librosa = pytest.importorskip("librosa")
    from orpheus_mcp.analysis.recon import _key_estimates

    one_of_two = other_in_alternates = other_in_close = 0
    for timbre in ("pure", "rich"):
        for mode in ("major", "minor"):
            for tonic in range(12):
                first = chord_loop(tonic, mode, timbre)
                second = chord_loop((tonic + 7) % 12, mode, timbre)
                y = np.concatenate([first, first, second, second]).astype(np.float32)
                tuning = float(librosa.estimate_tuning(y=y, sr=SR))
                best, alternates, close = _key_estimates(y, SR, tuning)
                keys = {(PITCH_CLASSES[tonic], mode), (PITCH_CLASSES[(tonic + 7) % 12], mode)}
                top = (best.root, best.mode)
                if top not in keys:
                    continue
                one_of_two += 1
                (other,) = keys - {top}
                other_in_alternates += other in {(k.root, k.mode) for k in alternates}
                other_in_close += other in {(k.root, k.mode) for k in close}
    print(
        f"\nmodulation: best one of the two keys {one_of_two}/48, other key in alternates "
        f"{other_in_alternates}/48, in key_close {other_in_close}/48"
    )
    assert one_of_two >= 44
    assert other_in_alternates >= 28
