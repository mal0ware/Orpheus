"""Put a sung take on REAPER's bars, phrase by phrase (2026-10-28).

YuE2 doesn't hold its score's tempo: take 8602 of "Attention, Please" ran about 3% fast (3 s
early by 100 s), fell behind through the 6/8 bridge, then caught up. One offset can't place a
take like that, and stretching it would smear the voice. So:

1. the written melody is mapped onto the sung pitch with DTW: 50 ms frames, 12 pitch-class bins
   (a circular Gaussian of 0.6 semitones, times voicing) plus a silence bin, cosine distance,
   a band of about +-12 s;
2. the vocal is cut at its breaths (150 ms 38 dB under its loud level), and pieces longer than
   2.5 s are split at their quietest point, so little drift is left inside a piece;
3. each piece moves, whole and unstretched, by the median of its frames' offsets to where
   REAPER's own timeline puts their score time (so meter changes and tempo ramps come out
   right), with 12 ms fades. A piece sung where the score has no melody (an ad-lib over an
   instrumental bar) is left out unless asked for.

The drift check slides 8 s windows over a take, finds each window's best lag (+-3 s) by how much
of the written melody is sung within a semitone there, and fits a line through the confident
windows: its slope gives the tempo the take was really sung at.

Score seconds are the melody laid out at one steady tempo from the first sung bar, as a YuE2
score is sung (its one ``Q:``). Pure: no REAPER, no files; librosa (DTW, pitch tracking) is
imported when used.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from orpheus_mcp.models import LeadSheet
from orpheus_mcp.notation.leadsheet import resolve_lead_sheet, section_settings

FPS = 20  # DTW frames per second
PITCH_FPS = 100  # pitch track frames per second (10 ms)
PITCH_SR = 16000  # pitch tracking sample rate
BAND_S = 12.0  # how far DTW may stray from the score's own timing
PC_SIGMA = 0.6  # semitones: the width of a sung pitch's pitch-class bump
SCORE_TAIL_S = 2.0  # silence after the last written note, for the DTW's end

QUIET_DB = 38.0  # under the 95th-percentile level is quiet
BREATH_S = 0.15  # this much quiet ends a phrase
EDGE_S = 0.03  # kept either side of a phrase's loud part
MAX_PIECE_S = 2.5  # longer pieces are split at their quietest point
FADE_S = 0.012
UNWRITTEN_S = 0.5  # a piece further than this from every written note is an ad-lib
NO_ROOM_SLOPE = 0.25  # score seconds per sung second under which DTW found no room for a piece
REFINE_S = 0.15  # a piece's DTW offset (50 ms frames) is refined this far either way, in 10 ms
STACK_SHARE = 0.5  # a piece covering this much of another phrase's placed piece is a repeat
NOTE_HEAD_S = 0.04  # pitch matching skips each written note's first 40 ms
NOTE_TAIL_S = 0.02  # and its last 20 ms
LOCAL_S = 16.0  # stretch over which the take's own tempo is read off the warp

WINDOW_S = 8.0
WINDOW_HOP_S = 4.0
MAX_LAG_S = 3.0
LAG_STEP_S = 0.02
CONFIDENT = 0.5  # a window counts when half its melody is sung within a semitone
MIN_MELODY_S = 1.5  # a window needs this much written melody to be checked


# --------------------------------------------------------------------------- #
# The written melody
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class WrittenNote:
    start_s: float  # score seconds after the first sung bar
    end_s: float
    pitch: int


@dataclass(frozen=True)
class SectionSpan:
    name: str
    start_bar: int
    start_s: float  # score seconds
    end_s: float


@dataclass(frozen=True)
class Melody:
    """The chosen sections' melody in score seconds: quarters * 60 / ``bpm`` after the first
    sung bar. ``bar_quarters`` holds each bar line's quarters after ``start_bar`` (one more
    than ``bars``), in the sheet's own meters."""

    notes: list[WrittenNote]
    sections: list[SectionSpan]
    start_bar: int
    bars: int
    bpm: float
    bar_quarters: list[float]

    @property
    def length_s(self) -> float:
        return self.sections[-1].end_s if self.sections else 0.0

    def quarters_at_bar(self, bar: int) -> float:
        """Quarters from ``start_bar`` to ``bar``'s line; bars past the end keep the last
        bar's length."""
        k = bar - self.start_bar
        if k < 0:
            raise ValueError(f"bar {bar} is before the first sung bar {self.start_bar}")
        if k < len(self.bar_quarters):
            return self.bar_quarters[k]
        last = self.bar_quarters[-1] - self.bar_quarters[-2]
        return self.bar_quarters[-1] + (k - len(self.bar_quarters) + 1) * last

    def bar_at(self, score_s: float) -> int:
        """The sheet's bar at a score time (clamped to the chosen sections)."""
        q = score_s * self.bpm / 60.0
        k = int(np.searchsorted(self.bar_quarters, q, side="right")) - 1
        return self.start_bar + min(max(k, 0), self.bars - 1)


def written_melody(sheet: LeadSheet, first: int = 0, stop: int | None = None, *,
                   bpm: float | None = None) -> Melody:
    """Sections ``first:stop`` of ``sheet`` laid out at a steady ``bpm`` (default: the first
    section's tempo), as YuE2 sings one score part."""
    resolved, _warnings = resolve_lead_sheet(sheet)
    settings = section_settings(resolved)
    stop = len(resolved.sections) if stop is None else stop
    if not 0 <= first < stop <= len(resolved.sections):
        raise ValueError(f"no sections {first}:{stop} in a sheet of {len(resolved.sections)}")
    tempo = float(bpm) if bpm is not None else float(settings[first].tempo_bpm)
    if tempo <= 0:
        raise ValueError("the score's tempo must be above 0 BPM")
    spq = 60.0 / tempo
    notes: list[WrittenNote] = []
    spans: list[SectionSpan] = []
    bar_quarters = [0.0]
    qn = 0.0
    for sec, st in zip(resolved.sections[first:stop], settings[first:stop], strict=True):
        for n in sec.melody_notes:
            notes.append(WrittenNote((qn + n.start_beat) * spq,
                                     (qn + n.start_beat + n.duration_beats) * spq, n.pitch))
        bar_len = st.meter[0] * 4.0 / st.meter[1]
        for _ in range(st.bars):
            bar_quarters.append(bar_quarters[-1] + bar_len)
        spans.append(SectionSpan(sec.name, st.start_bar, qn * spq, (qn + st.quarters) * spq))
        qn += st.quarters
    notes.sort(key=lambda n: (n.start_s, n.pitch))
    return Melody(notes, spans, settings[first].start_bar, len(bar_quarters) - 1, tempo,
                  bar_quarters)


# --------------------------------------------------------------------------- #
# REAPER's timeline
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class BarTime:
    """A bar line as REAPER places it: ``time_s`` and the tempo there (``get_bar_time``), and
    ``quarters`` after the first sung bar by the sheet."""

    bar: int
    quarters: float
    time_s: float
    bpm: float


class ProjectTimeMap:
    """Score seconds -> REAPER project seconds, through REAPER's own bar times. Inside a bar
    time runs at its tempo, or glides linearly in time where REAPER ramps (the bar's length then
    matches a glide between the tempos at its two lines); before the first and past the last
    bar line it runs at their tempo. Any other bar is filled in linearly."""

    def __init__(self, bars: Sequence[BarTime], *, bpm: float):
        if not bars:
            raise ValueError("no bar times to map onto")
        ordered = sorted(bars, key=lambda b: b.quarters)
        self.bpm = float(bpm)
        self._q = np.array([b.quarters for b in ordered], dtype=float)
        self._t = np.array([b.time_s for b in ordered], dtype=float)
        self._tempo = np.array([b.bpm for b in ordered], dtype=float)
        self.bars = [b.bar for b in ordered]
        n = len(ordered)
        self._ramp = np.zeros(max(n - 1, 0), dtype=bool)
        for k in range(n - 1):
            length = self._q[k + 1] - self._q[k]
            span = self._t[k + 1] - self._t[k]
            a, b = self._tempo[k], self._tempo[k + 1]
            steady = abs(span - length * 60.0 / a) <= 1e-3
            glide = abs(b - a) > 1e-6 and abs(span - length * 120.0 / (a + b)) <= 2e-3
            self._ramp[k] = glide and not steady
        self._inverse: tuple[np.ndarray, np.ndarray] | None = None  # quarters_at_time's table

    def time_at_quarters(self, quarters: np.ndarray | float) -> np.ndarray:
        q = np.atleast_1d(np.asarray(quarters, dtype=float))
        out = np.empty_like(q)
        last = len(self._q) - 1
        k = np.clip(np.searchsorted(self._q, q, side="right") - 1, 0, last)
        local = q - self._q[k]
        before = local < 0
        after = k == last
        out[before] = self._t[0] + local[before] * 60.0 / self._tempo[0]
        out[after & ~before] = self._t[last] + local[after & ~before] * 60.0 / self._tempo[last]
        inside = ~before & ~after
        if inside.any():
            ki, li = k[inside], local[inside]
            length = self._q[ki + 1] - self._q[ki]
            span = self._t[ki + 1] - self._t[ki]
            t = li / length * span
            ramp = self._ramp[ki]
            if ramp.any():
                a, b = self._tempo[ki[ramp]], self._tempo[ki[ramp] + 1]
                c = (b - a) / (2.0 * span[ramp])  # 60 q = a t + c t^2
                t[ramp] = (-a + np.sqrt(a * a + 240.0 * c * li[ramp])) / (2.0 * c)
            out[inside] = self._t[ki] + t
        return out

    def __call__(self, score_s: np.ndarray | float) -> np.ndarray:
        return self.time_at_quarters(np.asarray(score_s, dtype=float) * self.bpm / 60.0)

    def quarters_at_time(self, time_s: np.ndarray | float) -> np.ndarray:
        """The other way: quarters after the first sung bar at REAPER project seconds, so a
        note heard at a time lands on REAPER's bars and beats (ramps and meter changes
        included). Sampled every 1/64 quarter and interpolated; time only ever moves forward."""
        if self._inverse is None:
            grid = np.arange(self._q[0] - 64.0, self._q[-1] + 64.0, 1.0 / 64.0)
            self._inverse = (self.time_at_quarters(grid), grid)
        times, grid = self._inverse
        return np.interp(np.atleast_1d(np.asarray(time_s, dtype=float)), times, grid)

    def bar_at(self, time_s: float) -> int:
        """The bar whose line is the last at or before ``time_s`` (the first bar before it)."""
        k = int(np.searchsorted(self._t, time_s, side="right")) - 1
        return self.bars[max(k, 0)]


# --------------------------------------------------------------------------- #
# Pitch, features and the warp
# --------------------------------------------------------------------------- #


def pitch_track(audio: np.ndarray, sr: int) -> np.ndarray:
    """The sung pitch as MIDI numbers per 10 ms frame (NaN where unvoiced): librosa's pYIN at
    16 kHz between 70 and 800 Hz. Slow (about a fifth of real time)."""
    import librosa

    mono = np.asarray(audio, dtype=np.float32)
    if mono.ndim == 2:
        mono = mono.mean(axis=1)
    if sr != PITCH_SR:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=PITCH_SR)
    f0, voiced, _prob = librosa.pyin(mono, fmin=70, fmax=800, sr=PITCH_SR, frame_length=1024,
                                     hop_length=PITCH_SR // PITCH_FPS)
    midi = librosa.hz_to_midi(np.nan_to_num(f0, nan=1.0))
    return np.where(voiced, midi, np.nan)


def _pc_features(pitch: np.ndarray) -> np.ndarray:
    """12 pitch-class bins (a circular Gaussian around the pitch) times voicing, plus a silence
    bin that is 1 where nothing is sung."""
    voiced = ~np.isnan(pitch)
    pc = np.where(voiced, pitch, 0.0) % 12.0
    d = (np.arange(12)[:, None] - pc[None, :] + 6.0) % 12.0 - 6.0
    f = np.zeros((13, len(pitch)))
    f[:12] = np.exp(-0.5 * (d / PC_SIGMA) ** 2) * voiced
    f[12] = ~voiced
    return f


def _frames(pitch: np.ndarray, pitch_fps: float, fps: float = FPS) -> np.ndarray:
    """The pitch track at ``fps``: each block's median, NaN unless half of it is voiced."""
    step = max(1, int(round(pitch_fps / fps)))
    n = math.ceil(len(pitch) / step)
    padded = np.full(n * step, np.nan)
    padded[:len(pitch)] = pitch
    blocks = padded.reshape(n, step)
    count = np.sum(~np.isnan(blocks), axis=1)
    out = np.full(n, np.nan)
    ok = count >= max(1, step // 2)
    if ok.any():
        out[ok] = np.nanmedian(blocks[ok], axis=1)
    return out


@dataclass(frozen=True)
class Warp:
    """Sung seconds -> score seconds, monotone (DTW's path averaged per sung frame)."""

    sung_s: np.ndarray
    score_s: np.ndarray

    def score_of(self, sung_s: np.ndarray | float) -> np.ndarray:
        return np.interp(sung_s, self.sung_s, self.score_s)


def warp_to_score(pitch: np.ndarray, pitch_fps: float, notes: Sequence[WrittenNote]) -> Warp:
    """Map the written melody onto the sung pitch with DTW (cosine distance over pitch-class
    and silence bins, a band of ``BAND_S`` around the score's own timing)."""
    import librosa

    if not notes:
        raise ValueError("no written melody to align to")
    if not np.any(~np.isnan(pitch)):
        raise ValueError("no sung pitch found in the take")
    score_len = max(n.end_s for n in notes) + SCORE_TAIL_S
    t = np.arange(0.0, score_len, 1.0 / FPS)
    want = np.full(len(t), np.nan)
    for n in notes:
        want[(t >= n.start_s) & (t < n.end_s)] = n.pitch
    sung = _frames(pitch, pitch_fps)
    x, y = _pc_features(want), _pc_features(sung)
    band = min(1.0, BAND_S * FPS / min(x.shape[1], y.shape[1]))
    _cost, path = librosa.sequence.dtw(X=x, Y=y, metric="cosine", global_constraints=True,
                                       band_rad=band)
    path = path[::-1]  # (score frame, sung frame), ascending
    uniq, inv = np.unique(path[:, 1], return_inverse=True)
    score = np.bincount(inv, weights=path[:, 0] / FPS) / np.bincount(inv)
    return Warp(uniq / FPS, score)


# --------------------------------------------------------------------------- #
# Pieces
# --------------------------------------------------------------------------- #


def _level_db(mono: np.ndarray, hop: int) -> np.ndarray:
    """Level in dB every ``hop`` samples, over a ``hop``-long window centred there."""
    if len(mono) == 0:
        return np.zeros(0)
    c = np.concatenate([[0.0], np.cumsum(mono.astype(np.float64) ** 2)])
    i = np.arange(0, len(mono), hop)
    lo = np.clip(i - hop // 2, 0, len(mono))
    hi = np.clip(i - hop // 2 + hop, 0, len(mono))
    return 10.0 * np.log10((c[hi] - c[lo]) / hop + 1e-12)


def breath_pieces(audio: np.ndarray, sr: int) -> list[tuple[int, int, int]]:
    """(start, end, phrase) sample spans of the sung phrases: cut where it is quiet
    (``QUIET_DB`` under the 95th-percentile level) for ``BREATH_S``, with ``EDGE_S`` kept either
    side; pieces longer than ``MAX_PIECE_S`` are split at their quietest point and keep their
    phrase's number."""
    mono = np.asarray(audio, dtype=np.float64)
    if mono.ndim == 2:
        mono = mono.mean(axis=1)
    hop = max(1, int(round(0.01 * sr)))
    db = _level_db(mono, hop)
    if len(db) == 0 or db.max() < -100.0:
        return []
    loud = db > np.percentile(db, 95) - QUIET_DB
    gap_max = int(round(BREATH_S * 100))
    edge = int(round(EDGE_S * 100))
    segs: list[tuple[int, int]] = []
    i = 0
    while i < len(loud):
        if not loud[i]:
            i += 1
            continue
        j, gap = i, 0
        while j < len(loud) and gap < gap_max:
            gap = gap + 1 if not loud[j] else 0
            j += 1
        segs.append((max(0, i - edge), min(len(loud), j - gap + edge)))
        i = j
    longest = int(round(MAX_PIECE_S * 100))

    def split(a: int, e: int) -> list[tuple[int, int]]:
        if e - a <= longest:
            return [(a, e)]
        lo = a + (e - a) // 5
        mid = db[lo:e - (e - a) // 5]
        cut = lo + int(np.argmin(np.convolve(mid, np.ones(3) / 3.0, mode="same")))
        return split(a, cut) + split(cut, e)

    return [(a * hop, min(len(mono), e * hop), k)
            for k, s in enumerate(segs) for a, e in split(*s)]


def _written_on_timeline(notes: Sequence[WrittenNote],
                         to_project: Callable[[np.ndarray], np.ndarray],
                         fps: float) -> tuple[np.ndarray, float]:
    """The written pitch on REAPER's timeline at ``fps`` (NaN between notes), each note less
    its first ``NOTE_HEAD_S`` and last ``NOTE_TAIL_S`` (a voice glides into and out of a
    note), and the project time of its first frame."""
    on = to_project(np.array([n.start_s for n in notes]))
    off = to_project(np.array([n.end_s for n in notes]))
    origin = float(on.min()) - 2 * REFINE_S - 1.0
    out = np.full(int(math.ceil((float(off.max()) - origin) * fps)) + 1, np.nan)
    for a, b, n in zip(on, off, notes, strict=True):
        out[int(round((a + NOTE_HEAD_S - origin) * fps)):
            int(round((b - NOTE_TAIL_S - origin) * fps))] = n.pitch
    return out, origin


def _refine(sung: np.ndarray, written: np.ndarray, at: float, fps: float) -> float:
    """The shift (seconds, within +-``REFINE_S``) at which the piece's sung pitch best matches
    the written pitch from frame ``at`` on: most frames within a semitone, any octave, where at
    least half the piece's sung frames meet a written note. Across a plateau of equal fits (a
    held note) it takes the middle, so a flat stretch doesn't pull the piece aside."""
    steps = int(round(REFINE_S * fps))
    voiced = ~np.isnan(sung)
    if voiced.sum() < 0.1 * fps:
        return 0.0
    shifts = np.arange(-steps, steps + 1)
    idx = int(round(at)) + shifts[:, None] + np.arange(len(sung))[None, :]
    ok = (idx >= 0) & (idx < len(written))
    want = np.full(idx.shape, np.nan)
    want[ok] = written[idx[ok]]
    both = voiced[None, :] & ~np.isnan(want)
    counts = both.sum(axis=1)
    fit = np.where(counts >= 0.5 * voiced.sum(),
                   _closeness(sung[None, :], want).sum(axis=1) / voiced.sum(), -1.0)
    if fit.max() < 0:
        return 0.0
    return float(shifts[_best_of(fit)]) / fps


def _closeness(sung: np.ndarray, want: np.ndarray) -> np.ndarray:
    """How close a sung pitch is to the written one, any octave: 1 on it, a quarter a
    semitone off (the DTW's 0.6-semitone Gaussian), 0 where either is missing."""
    d = (sung - want + 6.0) % 12.0 - 6.0
    return np.nan_to_num(np.exp(-0.5 * (d / PC_SIGMA) ** 2), nan=0.0)


def _best_of(fit: np.ndarray, tolerance: float = 0.005) -> int:
    """Index of the best fit (``fit`` runs over symmetric shifts): the middle of the run of
    near-best values around it, or, when that run reaches the end of the search, its point
    nearest no shift (the run's true middle is out of sight, so the coarse estimate stands)."""
    good = fit >= fit.max() - tolerance
    lo = hi = int(np.argmax(fit))
    while lo > 0 and good[lo - 1]:
        lo -= 1
    while hi < len(fit) - 1 and good[hi + 1]:
        hi += 1
    if lo == 0 or hi == len(fit) - 1:
        return int(np.clip(len(fit) // 2, lo, hi))
    return (lo + hi) // 2


@dataclass(frozen=True)
class Piece:
    """One piece of the take: where it was sung (seconds into the take), where it now starts on
    REAPER's timeline, and whether it was placed (``kept``) or left out (``why``)."""

    sung_start_s: float
    sung_end_s: float
    placed_s: float
    move_s: float  # placed minus where it sat with the take's start on the first sung bar
    kept: bool = True
    why: str | None = None

    @property
    def length_s(self) -> float:
        return self.sung_end_s - self.sung_start_s


@dataclass
class Alignment:
    audio: np.ndarray  # the placed pieces, (samples, channels), from start_s
    sr: int
    start_s: float  # project seconds where ``audio`` starts
    pieces: list[Piece]
    pitch: np.ndarray  # the take's pitch track moved with its pieces, PITCH_FPS from start_s
    warp: Warp

    @property
    def placed(self) -> list[Piece]:
        return [p for p in self.pieces if p.kept]


def align_take(audio: np.ndarray, sr: int, pitch: np.ndarray, melody: Melody,
               to_project: Callable[[np.ndarray], np.ndarray], *,
               pitch_fps: float = PITCH_FPS, keep_unwritten: bool = False) -> Alignment:
    """Move each breath-cut piece of a sung take to where ``to_project`` (score seconds ->
    project seconds) puts its frames' score times: the median offset, no stretching, 12 ms
    fades. ``audio`` starts at score second 0 as sung; ``pitch`` is its pitch track."""
    data = np.asarray(audio, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, None]
    warp = warp_to_score(pitch, pitch_fps, melody.notes)
    anchor = float(to_project(np.array([0.0]))[0])
    on = to_project(np.array([n.start_s for n in melody.notes]))
    off = to_project(np.array([n.end_s for n in melody.notes]))
    fade = max(1, int(round(FADE_S * sr)))
    timeline, origin = _written_on_timeline(melody.notes, to_project, pitch_fps)

    spans: list[tuple[int, int]] = []
    pieces: list[Piece] = []
    phrases: list[int] = []
    last: tuple[int, float, bool] | None = None  # the piece before: phrase, offset, placed
    for a, e, phrase in breath_pieces(data, sr):
        if e - a <= 2 * fade:
            continue
        s0, s1 = a / sr, e / sr
        ts = np.arange(s0, s1, 1.0 / pitch_fps)
        score = warp.score_of(ts)
        offset = float(np.median(to_project(score) - ts))
        why, glued = None, False
        if (score[-1] - score[0]) < NO_ROOM_SLOPE * (s1 - s0):
            # DTW held the score still across it: the take sings more here than is written
            # (a note held on, a line sung twice). Split from the piece before, it stays with
            # it; a phrase of its own has no place in the score.
            if last is not None and last[0] == phrase and last[2]:
                offset, glued = last[1], True
            elif not keep_unwritten:
                why = "the score has no room for it (the take sings more here than is written)"
        if why is None and not glued:  # DTW's frames are 50 ms: finish the move in 10 ms steps
            frames = pitch[int(round(s0 * pitch_fps)):int(round(s1 * pitch_fps))]
            offset += _refine(frames, timeline, (s0 + offset - origin) * pitch_fps, pitch_fps)
        placed = s0 + offset
        written = bool(np.any((on < placed + (s1 - s0) + UNWRITTEN_S)
                              & (off > placed - UNWRITTEN_S)))
        if why is None and not written and not keep_unwritten:
            why = "sung where the score has no melody"
        if why is None and not keep_unwritten and any(
                min(placed + (s1 - s0), p.placed_s + p.length_s) - max(placed, p.placed_s)
                > STACK_SHARE * min(s1 - s0, p.length_s)
                for p, k in zip(pieces, phrases, strict=True) if p.kept and k != phrase):
            why = "it would land on a piece already placed (the take sings this line twice)"
        pieces.append(Piece(s0, s1, placed, placed - (anchor + s0), kept=why is None, why=why))
        phrases.append(phrase)
        spans.append((a, e))
        last = (phrase, offset, why is None)

    kept = [(p, span) for p, span in zip(pieces, spans, strict=True) if p.kept]
    channels = data.shape[1]
    if not kept:
        return Alignment(np.zeros((0, channels)), sr, anchor, pieces, np.zeros(0), warp)
    start = max(0.0, min(anchor, min(p.placed_s for p, _ in kept)))
    end = max(p.placed_s + p.length_s for p, _ in kept)
    out = np.zeros((int(math.ceil((end - start) * sr)) + 1, channels))
    moved_pitch = np.full(int(math.ceil((end - start) * pitch_fps)) + 1, np.nan)
    ramp_in = np.linspace(0.0, 1.0, fade)[:, None]
    for p, (a, e) in kept:
        seg = data[a:e].copy()
        seg[:fade] *= ramp_in
        seg[-fade:] *= ramp_in[::-1]
        k = int(round((p.placed_s - start) * sr))
        if k < 0:  # before the project's start: the head is cut
            seg, k = seg[-k:], 0
        out[k:k + len(seg)] += seg
        src = pitch[int(round(p.sung_start_s * pitch_fps)):int(round(p.sung_end_s * pitch_fps))]
        d = int(round((p.placed_s - start) * pitch_fps))
        lo, hi = max(0, -d), min(len(src), len(moved_pitch) - d)
        if hi > lo:
            moved_pitch[d + lo:d + hi] = src[lo:hi]
    return Alignment(out, sr, start, pieces, moved_pitch, warp)


# --------------------------------------------------------------------------- #
# Drift
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class DriftWindow:
    centre_s: float
    lag_s: float  # sung minus written
    in_tune: float  # share of the window's written melody sung within a semitone at that lag


@dataclass(frozen=True)
class Drift:
    windows: list[DriftWindow]
    slope: float | None  # lag gained per second, over the confident windows
    worst: DriftWindow | None  # the confident window furthest from the score
    median_abs_lag_s: float | None

    @property
    def confident(self) -> list[DriftWindow]:
        return [w for w in self.windows if w.in_tune >= CONFIDENT]

    def sung_bpm(self, bpm: float) -> float | None:
        """The tempo the take was sung at, if the score is at ``bpm``."""
        if self.slope is None or self.slope <= -1:
            return None
        return bpm / (1.0 + self.slope)


def measure_drift(pitch: np.ndarray, pitch_fps: float, notes: Sequence[WrittenNote]) -> Drift:
    """How far a take sits from its melody: ``WINDOW_S`` windows every ``WINDOW_HOP_S``, each
    window's best lag within +-``MAX_LAG_S`` by how much of the written melody (each note less
    its first 40 ms and last 20 ms) is sung within a semitone, any octave, where it is sung. A
    lag counts only where at least half the window's written melody meets sung pitch, so a
    window can't settle on one held note at its edge. ``notes`` are in the pitch track's own
    seconds. Independent of the warp, so it checks an alignment."""
    if not notes:
        return Drift([], None, None, None)
    end = max(n.end_s for n in notes)
    total = int(math.ceil((end + WINDOW_S) * pitch_fps)) + 1
    want = np.full(total, np.nan)
    t = np.arange(total) / pitch_fps
    for n in notes:
        lo = int(np.searchsorted(t, n.start_s + NOTE_HEAD_S))
        hi = int(np.searchsorted(t, n.end_s - NOTE_TAIL_S))
        want[lo:hi] = n.pitch
    win = int(round(WINDOW_S * pitch_fps))
    lags = np.round(np.arange(-MAX_LAG_S, MAX_LAG_S + 1e-9, LAG_STEP_S) * pitch_fps).astype(int)
    need_melody = MIN_MELODY_S * pitch_fps
    need_both = need_melody * 2.0 / 3.0
    windows: list[DriftWindow] = []
    for w0 in np.arange(0.0, max(end - WINDOW_S, 0.0) + WINDOW_HOP_S, WINDOW_HOP_S):
        i0 = int(round(w0 * pitch_fps))
        target = want[i0:i0 + win]
        written = ~np.isnan(target)
        if written.sum() < need_melody:
            continue
        idx = np.arange(i0, i0 + len(target))[None, :] + lags[:, None]
        ok = (idx >= 0) & (idx < len(pitch))
        sung = np.full(idx.shape, np.nan)
        sung[ok] = pitch[idx[ok]]
        both = ~np.isnan(sung) & written[None, :]
        d = (sung - target[None, :] + 6.0) % 12.0 - 6.0
        hits = np.sum(both & (np.abs(np.nan_to_num(d, nan=99.0)) <= 1.0), axis=1)
        counts = both.sum(axis=1)
        enough = max(need_both, 0.5 * written.sum())
        # the lag is chosen by how closely the written melody is sung (a written note over
        # sung silence counts against it), the middle of a run of equal fits; in_tune is the
        # share of what overlaps that is within a semitone
        fit = np.where(counts >= enough,
                       _closeness(sung, target[None, :]).sum(axis=1) / written.sum(), -1.0)
        if fit.max() < 0:
            continue
        best = _best_of(fit)
        windows.append(DriftWindow(round(w0 + WINDOW_S / 2, 3), round(lags[best] / pitch_fps, 3),
                                   round(float(hits[best] / max(counts[best], 1)), 3)))
    good = [w for w in windows if w.in_tune >= CONFIDENT]
    slope = None
    if len(good) > 3:
        slope = float(np.polyfit([w.centre_s for w in good], [w.lag_s for w in good], 1)[0])
    worst = max(good, key=lambda w: abs(w.lag_s)) if good else None
    median = float(np.median([abs(w.lag_s) for w in good])) if good else None
    return Drift(windows, slope, worst, median)


@dataclass(frozen=True)
class TakeDrift:
    """How a take strayed from its score, read off the warp at its sung frames: no window or
    lag limit, so a take seconds ahead and later seconds behind shows both."""

    sung_bpm: float | None  # its usual tempo: the median over LOCAL_S stretches
    early_s: float  # furthest ahead of the score (sung minus written, so negative)
    early_at_s: float  # where, in seconds into the take
    late_s: float  # furthest behind (positive)
    late_at_s: float

    @property
    def worst_s(self) -> float:
        return self.early_s if -self.early_s >= self.late_s else self.late_s


def warp_drift(warp: Warp, pitch: np.ndarray, pitch_fps: float, notes: Sequence[WrittenNote],
               bpm: float) -> TakeDrift:
    """The take's lag against its score at every sung frame the warp puts on a written note,
    and its usual tempo (the median slope of score time over sung time across ``LOCAL_S``
    stretches, times ``bpm``)."""
    t = np.nonzero(~np.isnan(pitch))[0] / pitch_fps
    score = warp.score_of(t)
    starts = np.array([n.start_s for n in notes])
    ends = np.array([n.end_s for n in notes])
    k = np.clip(np.searchsorted(starts, score, side="right") - 1, 0, max(len(notes) - 1, 0))
    on_note = (score >= starts[k] - 0.1) & (score < ends[k] + 0.1) if len(notes) else \
        np.zeros(len(t), dtype=bool)
    t, score = t[on_note], score[on_note]
    if len(t) == 0:
        return TakeDrift(None, 0.0, 0.0, 0.0, 0.0)
    lag = t - score
    i, j = int(np.argmin(lag)), int(np.argmax(lag))
    ratios = []
    for w0 in np.arange(t[0], max(t[-1] - LOCAL_S, t[0]) + 1e-9, WINDOW_HOP_S):
        m = (t >= w0) & (t < w0 + LOCAL_S)
        if m.sum() >= LOCAL_S / 4 * pitch_fps:
            ratios.append(float(np.polyfit(t[m], score[m], 1)[0]))
    sung = bpm * float(np.median(ratios)) if ratios else None
    return TakeDrift(sung, round(min(float(lag[i]), 0.0), 3), round(float(t[i]), 2),
                     round(max(float(lag[j]), 0.0), 3), round(float(t[j]), 2))


def placed_notes(melody: Melody, to_project: Callable[[np.ndarray], np.ndarray],
                 origin_s: float) -> list[WrittenNote]:
    """The melody on REAPER's timeline, in seconds after ``origin_s``."""
    on = to_project(np.array([n.start_s for n in melody.notes])) - origin_s
    off = to_project(np.array([n.end_s for n in melody.notes])) - origin_s
    return [WrittenNote(float(a), float(b), n.pitch)
            for a, b, n in zip(on, off, melody.notes, strict=True)]


def section_moves(alignment: Alignment, melody: Melody,
                  to_project: Callable[[np.ndarray], np.ndarray]) -> list[dict]:
    """Per section: how many pieces were placed in it (by their middle) and their median
    move."""
    starts = to_project(np.array([s.start_s for s in melody.sections]))
    out = []
    for i, sec in enumerate(melody.sections):
        lo = starts[i] if i else -math.inf
        hi = starts[i + 1] if i + 1 < len(starts) else math.inf
        moves = [p.move_s for p in alignment.placed
                 if lo <= p.placed_s + p.length_s / 2 < hi]
        out.append({"section": sec.name, "bar": sec.start_bar, "pieces": len(moves),
                    "median_move_s": round(float(np.median(moves)), 3) if moves else None})
    return out
