"""Put a continuous stem of a sung take on REAPER's bars with stretch markers (2026-10-28).

``align_vocal_take`` cuts a vocal at its breaths and moves each piece whole. Drums, bass and
piano never pause, so there is nothing to cut: a band stem is stretched instead, by REAPER
itself, with a stretch marker on every bar line (and on every beat of a bar where REAPER ramps),
each at the moment of the take where that bar line was played. Between two markers the stem
keeps an even pace. The markers stay on the item, where the owner can see and drag them.

Where each bar line was played comes from a fit to anchors, (take seconds, score quarters):

- the vocal: the DTW warp (``vocal_align.warp_to_score``) at every sung frame within a semitone
  of the written note it is warped onto. The vocal and the band were rendered together, so they
  share their timing;
- the beats: onsets of the drums (or of the mix) close to a beat by that warp (a quarter, or an
  eighth in 6/8: the meter's own unit), snapped to it, twice, each time closer;
- with no melody to follow: the beats of the mix (librosa's tracker held near the score's tempo),
  counted from the take's start.

The fit is least squares, linear in quarters inside each bar, with a penalty on the change of
seconds per quarter from one bar to the next, so an instrumental gap or the tail is bridged at an
even tempo; anchors far off the fit (a beat snapped to the wrong quarter) are down-weighted and
the fit redone. Pure: no REAPER, no files; librosa is imported when used.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from orpheus_mcp.analysis import vocal_align as va

ONSET_SR = 22050
ONSET_HOP = 256  # 11.6 ms onset frames
# librosa reports a hit at the first frame after it: synthetic kicks and hats came out 5.8 ms
# late (median), half a frame, so onsets are moved half a frame earlier
ONSET_LEAD_S = 0.5 * ONSET_HOP / ONSET_SR
NOTE_PC = 0.5  # a frame sung within this many semitones of a written note sings it
NOTE_REACH_S = 0.15  # a note's run is looked for this far beyond where the warp puts it
RUN_GAP_S = 0.04  # a run of frames on a note survives a gap this short
MIN_NOTE_S = 0.08
VOCAL_WEIGHT = 1.0  # per sung note when the vocal places the stem (a beat counts 1)
GUIDE_WEIGHT = 0.1  # per sung note beside the beats: the band's own hits decide
STIFFNESS = 4.0  # the penalty on a change of seconds per quarter from bar to bar
SNAP_Q = (0.12, 0.08)  # an onset within this share of a beat unit of a beat is that beat
ROBUST_ITER = 3
ROBUST_MIN_S = 0.01  # the robust weights never treat misfits under ~47 ms (4.7x this) as wild
PRIOR_WEIGHT = 1e-6  # the score's own timing, only so a stretch with no anchors is still solved
RAMP_TOL_S = 0.001  # a bar where REAPER's beats stray this far from even gets a marker per beat
TEMPO_STD_OCT = 0.1  # the beat tracker's tempo stays within about 7% of the score's
MIN_BEATS = 8
LEAD_IN_BEATS = 0.9  # a first beat this soon after the take's start is its first downbeat
LOW_HZ = 200.0  # the kick's band, for telling the beats from the off-beats
OFFBEAT_RATIO = 1.2  # onsets this much stronger between the beats: the tracker is off the beat
MIN_BAR_SHARE = 0.25  # a bar fitted to under a quarter of its written length is a lost fit
ON_BEAT_Q = 0.125  # an onset within an eighth of a beat unit counts in the after check (a 32nd
# in 4/4, so 16ths don't)
NEAR_S = 0.03


# --------------------------------------------------------------------------- #
# Anchors
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Anchors:
    """Moments of the take whose score position is known: seconds into the take, quarters
    after the first sung bar, and how much each counts."""

    take_s: np.ndarray
    quarters: np.ndarray
    weight: np.ndarray

    def __len__(self) -> int:
        return len(self.take_s)

    @staticmethod
    def of(take_s: Sequence[float] | np.ndarray, quarters: Sequence[float] | np.ndarray,
           weight: float | Sequence[float] | np.ndarray = 1.0) -> Anchors:
        t = np.asarray(take_s, dtype=float)
        q = np.asarray(quarters, dtype=float)
        w = np.broadcast_to(np.asarray(weight, dtype=float), t.shape).copy()
        return Anchors(t, q, w)

    @staticmethod
    def join(*parts: Anchors) -> Anchors:
        return Anchors(np.concatenate([p.take_s for p in parts]),
                       np.concatenate([p.quarters for p in parts]),
                       np.concatenate([p.weight for p in parts]))


def _pc_off(a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray:
    """Semitones between two pitches, any octave (NaN stays NaN)."""
    return np.abs((np.asarray(a, dtype=float) - b + 6.0) % 12.0 - 6.0)


def vocal_anchors(warp: va.Warp, pitch: np.ndarray, pitch_fps: float, melody: va.Melody, *,
                  weight: float = VOCAL_WEIGHT) -> Anchors:
    """One anchor per written note the take clearly sings: the middle of the run of frames
    sung within ``NOTE_PC`` semitones of it (any octave) near where the warp puts it, matched
    to the middle of the written note. Middles, because a voice glides into and out of a note
    about alike; DTW's own frames are 50 ms and lean early on a fast take, so the warp only
    finds the note. A note the run doesn't fit (under half or over 1.6 times its warped length)
    or that runs into a neighbour of the same pitch is skipped."""
    notes = melody.notes
    if not notes or not np.any(~np.isnan(pitch)):
        return Anchors.of([], [])
    reach = int(round(NOTE_REACH_S * pitch_fps))
    gap = int(round(RUN_GAP_S * pitch_fps))
    take_s, quarters = [], []
    for i, n in enumerate(notes):
        if any(_pc_off(m.pitch, n.pitch) < 0.5
               and (abs(m.start_s - n.end_s) < 0.1 or abs(n.start_s - m.end_s) < 0.1)
               for m in notes[max(0, i - 1):i + 2] if m is not n):
            continue
        a, b = np.interp([n.start_s, n.end_s], warp.score_s, warp.sung_s)
        if b - a < MIN_NOTE_S:
            continue
        lo = max(0, int(a * pitch_fps) - reach)
        hi = min(len(pitch), int(b * pitch_fps) + reach + 1)
        idx = np.nonzero(_pc_off(pitch[lo:hi], n.pitch) <= NOTE_PC)[0]  # NaN compares False
        if not len(idx):
            continue
        cut = np.nonzero(np.diff(idx) > gap)[0]
        runs = zip(np.concatenate([[idx[0]], idx[cut + 1]]),
                   np.concatenate([idx[cut], [idx[-1]]]) + 1, strict=True)
        best, overlap = None, 0.0
        for r0, r1 in runs:
            t0, t1 = (lo + r0) / pitch_fps, (lo + r1) / pitch_fps
            o = min(t1, b) - max(t0, a)
            if o > overlap:
                best, overlap = (t0, t1), o
        if best is None or not 0.5 * (b - a) <= best[1] - best[0] <= 1.6 * (b - a):
            continue
        take_s.append((best[0] + best[1]) / 2.0)
        quarters.append((n.start_s + n.end_s) / 2.0 * melody.bpm / 60.0)
    return Anchors.of(take_s, quarters, weight)


def onset_envelope(audio: np.ndarray, sr: int, *, low: bool = False) -> np.ndarray:
    """librosa's onset strength of the mono signal at 22.05 kHz, one value per 256 samples;
    ``low``: only under ``LOW_HZ``, where the kick is (the on-beat check of counted beats)."""
    import librosa

    mono = np.asarray(audio, dtype=np.float32)
    if mono.ndim == 2:
        mono = mono.mean(axis=1)
    if sr != ONSET_SR:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=ONSET_SR)
    if low:
        return librosa.onset.onset_strength(y=mono, sr=ONSET_SR, hop_length=ONSET_HOP,
                                            fmax=LOW_HZ, n_mels=16)
    return librosa.onset.onset_strength(y=mono, sr=ONSET_SR, hop_length=ONSET_HOP)


def onset_times(envelope: np.ndarray) -> np.ndarray:
    """The onsets' times in seconds (librosa's peak picking, half a frame earlier)."""
    import librosa

    frames = librosa.onset.onset_detect(onset_envelope=envelope, sr=ONSET_SR,
                                        hop_length=ONSET_HOP)
    times = librosa.frames_to_time(frames, sr=ONSET_SR, hop_length=ONSET_HOP)
    return np.maximum(np.asarray(times, dtype=float) - ONSET_LEAD_S, 0.0)


def beat_times(envelope: np.ndarray, bpm: float) -> np.ndarray:
    """The beats in seconds: librosa's tempo estimate held near ``bpm``, then its beat tracker
    at that tempo, weak beats at either end trimmed (untrimmed, it put a beat in the silent
    half second before a chorus of take 8602 began, and the count started a beat early)."""
    import librosa

    tempo = float(np.atleast_1d(librosa.feature.tempo(
        onset_envelope=envelope, sr=ONSET_SR, hop_length=ONSET_HOP, start_bpm=bpm,
        std_bpm=TEMPO_STD_OCT))[0])
    _tempo, beats = librosa.beat.beat_track(onset_envelope=envelope, sr=ONSET_SR,
                                            hop_length=ONSET_HOP, bpm=tempo, trim=True,
                                            units="time")
    return np.maximum(np.asarray(beats, dtype=float) - ONSET_LEAD_S, 0.0)


@dataclass(frozen=True)
class BeatGrid:
    """Where the beats are in score quarters: each bar's line and its beat unit, the meter's
    own note (a quarter in 4/4, an eighth in 6/8); past the last line the last bar's unit."""

    lines: np.ndarray
    units: np.ndarray  # one per bar (len(lines) - 1)

    @staticmethod
    def quarters(lines: Sequence[float] | np.ndarray) -> BeatGrid:
        q = np.asarray(lines, dtype=float)
        return BeatGrid(q, np.ones(max(len(q) - 1, 1)))

    def nearest(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The nearest beat to each score position, and the beat unit there."""
        q = np.asarray(q, dtype=float)
        k = np.clip(np.searchsorted(self.lines, q, side="right") - 1, 0, len(self.units) - 1)
        unit = self.units[k]
        return self.lines[k] + np.round((q - self.lines[k]) / unit) * unit, unit


def snapped_beats(times: np.ndarray, guide: Callable[[np.ndarray], np.ndarray],
                  tolerance: float, grid: BeatGrid | None = None) -> Anchors:
    """Each onset the guide (take seconds -> score quarters) puts within ``tolerance`` of a
    beat of ``grid`` (that share of its beat unit; default every quarter), as that beat; where
    two land on one beat, the closer."""
    times = np.asarray(times, dtype=float)
    if not len(times):
        return Anchors.of([], [])
    g = guide(times)
    if grid is None:
        n, unit = np.round(g), np.ones(len(g))
    else:
        n, unit = grid.nearest(g)
    off = np.abs(g - n) / unit
    best: dict[float, int] = {}
    for i in np.nonzero(off <= tolerance)[0]:
        j = best.get(float(n[i]))
        if j is None or off[i] < off[j]:
            best[float(n[i])] = int(i)
    keep = np.array(sorted(best.values()), dtype=int)
    return Anchors.of(times[keep], n[keep])


def _strength(envelope: np.ndarray, times: np.ndarray) -> np.ndarray:
    """The onset envelope's peak within a frame either side of each time."""
    frames = np.round((np.asarray(times) + ONSET_LEAD_S) * ONSET_SR / ONSET_HOP).astype(int)
    out = np.zeros(len(frames))
    for i, f in enumerate(frames):
        seg = envelope[max(f - 1, 0):min(f + 2, len(envelope))]
        out[i] = float(seg.max()) if len(seg) else 0.0
    return out


def counted_beats(beats: np.ndarray, bpm: float,
                  envelope: np.ndarray | None = None) -> Anchors:
    """Beats with no melody to place them, counted from the take's start, which is taken to be
    its first bar line: each beat is a whole quarter on from the one before (as many as its gap
    holds, at least one), and a first beat within ``LEAD_IN_BEATS`` of the start is the first
    bar's downbeat (YuE2 can start a beat's worth late: 0.5 s on a chorus of take 8602). A
    tracker can lock onto the off-beats (a hi-hat between the kicks, loudest in a log-mel
    onset strength): when ``envelope`` (the low one: kicks) is ``OFFBEAT_RATIO`` times stronger
    halfway between the beats than on them, the beats are moved there."""
    beats = np.sort(np.asarray(beats, dtype=float))
    if len(beats) < MIN_BEATS:
        raise ValueError(f"found {len(beats)} beats; a stem needs {MIN_BEATS} to follow")
    gaps = np.diff(beats)
    period = float(np.median(gaps))
    if period <= 0 or not 0.5 < period * bpm / 60.0 < 2.0:
        raise ValueError(f"the beats found ({60.0 / max(period, 1e-9):.0f} BPM) don't follow the "
                         f"score's {bpm:g} BPM")
    if envelope is not None:
        mid = beats[:-1] + gaps / 2.0
        if np.median(_strength(envelope, mid)) > OFFBEAT_RATIO * np.median(
                _strength(envelope, beats)):
            beats = mid
            gaps = np.diff(beats)
    count = [math.floor(beats[0] / period + (1.0 - LEAD_IN_BEATS))]
    for gap in gaps:
        count.append(count[-1] + max(1, round(gap / period)))
    return Anchors.of(beats, count)


# --------------------------------------------------------------------------- #
# The fit
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class BarFit:
    """Where in the take each bar line was played. ``quarters`` are the bar lines' score
    quarters after the first sung bar, ``take_s`` their times in the take; in between, time
    runs evenly in quarters, and past either end at the end bar's pace."""

    quarters: np.ndarray
    take_s: np.ndarray
    anchors: Anchors
    residual_s: np.ndarray  # each anchor's take time minus the fit's
    used: np.ndarray  # each anchor's weight in the final fit (0 where it was set aside)

    def take_at(self, quarters: np.ndarray | float) -> np.ndarray:
        return _extrap(np.atleast_1d(np.asarray(quarters, dtype=float)), self.quarters,
                       self.take_s)

    def quarters_at(self, take_s: np.ndarray | float) -> np.ndarray:
        return _extrap(np.atleast_1d(np.asarray(take_s, dtype=float)), self.take_s,
                       self.quarters)

    def bar_bpm(self) -> np.ndarray:
        """The tempo each bar was played at."""
        return np.diff(self.quarters) * 60.0 / np.diff(self.take_s)


def _extrap(x: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """``np.interp`` that carries on past both ends along the end pieces."""
    out = np.interp(x, xp, fp)
    lo, hi = x < xp[0], x > xp[-1]
    out[lo] = fp[0] + (x[lo] - xp[0]) * (fp[1] - fp[0]) / (xp[1] - xp[0])
    out[hi] = fp[-1] + (x[hi] - xp[-1]) * (fp[-1] - fp[-2]) / (xp[-1] - xp[-2])
    return out


def fit_bar_lines(anchors: Anchors, bar_quarters: Sequence[float] | np.ndarray, *, bpm: float,
                  stiffness: float = STIFFNESS) -> BarFit:
    """Bar-line times in the take from ``anchors``: weighted least squares (linear in quarters
    inside a bar) plus ``stiffness`` times the squared change of seconds per quarter between
    neighbouring bars, then refitted ``ROBUST_ITER`` times with Tukey weights so anchors far off
    stop counting."""
    q = np.asarray(bar_quarters, dtype=float)
    if len(q) < 3 or np.any(np.diff(q) <= 0):
        raise ValueError("need at least two bars of rising bar lines to fit")
    if len(anchors) < 2:
        raise ValueError("found too little in the take to follow its timing")
    n, lengths = len(q), np.diff(q)
    k = np.clip(np.searchsorted(q, anchors.quarters, side="right") - 1, 0, n - 2)
    f = (anchors.quarters - q[k]) / lengths[k]
    data = np.zeros((len(anchors), n))
    rows = np.arange(len(anchors))
    data[rows, k] = 1.0 - f
    data[rows, k + 1] += f
    smooth = np.zeros((n - 2, n))
    for j in range(1, n - 1):
        smooth[j - 1, j - 1] = 1.0 / lengths[j - 1]
        smooth[j - 1, j] = -1.0 / lengths[j - 1] - 1.0 / lengths[j]
        smooth[j - 1, j + 1] = 1.0 / lengths[j]
    prior = np.eye(n) * math.sqrt(PRIOR_WEIGHT)
    prior_at = q * 60.0 / bpm * math.sqrt(PRIOR_WEIGHT)
    base = anchors.weight
    w = base.copy()
    x = q * 60.0 / bpm
    resid = np.zeros(len(anchors))
    for it in range(ROBUST_ITER + 1):
        sw = np.sqrt(w)
        system = np.vstack([data * sw[:, None], smooth * math.sqrt(stiffness), prior])
        target = np.concatenate([anchors.take_s * sw, np.zeros(n - 2), prior_at])
        x = np.linalg.lstsq(system, target, rcond=None)[0]
        resid = anchors.take_s - data @ x
        if it == ROBUST_ITER:
            break
        counted = resid[w > 0]
        sigma = max(1.4826 * float(np.median(np.abs(counted))) if len(counted) else 0.0,
                    ROBUST_MIN_S)
        u = resid / (4.685 * sigma)
        w = base * np.where(np.abs(u) < 1.0, (1.0 - u * u) ** 2, 0.0)
    steps = np.diff(x)
    short = np.nonzero(steps <= MIN_BAR_SHARE * lengths * 60.0 / bpm)[0]
    if len(short):
        raise ValueError(f"lost the take's timing {int(short[0])} bar(s) after the first sung "
                         "bar (a bar came out far shorter than written)")
    return BarFit(q, x, anchors, resid, w)


@dataclass(frozen=True)
class Followed:
    fit: BarFit
    timing: str  # "vocal+beats", "vocal", "beats"
    notes: int  # vocal anchors found
    beats: int  # onsets snapped to a quarter in the final fit (counted beats with no snaps)


def follow_take(bar_quarters: Sequence[float] | np.ndarray, *, bpm: float,
                vocal: Anchors | None = None, onsets: np.ndarray | None = None,
                beats: np.ndarray | None = None, envelope: np.ndarray | None = None,
                grid: BeatGrid | None = None, stiffness: float = STIFFNESS) -> Followed:
    """Bar-line times of a take. The guide is the vocal's notes (or, with none, ``beats``
    counted from the start, checked against the low onset ``envelope``); then the ``onsets``
    within ``SNAP_Q`` of a beat (of ``grid``, default every quarter) by the guide are snapped to
    it and fitted with the guide at a tenth of its weight, twice, closer the second time. Too
    few snapped onsets (``MIN_BEATS``) and the guide's fit stands."""
    if vocal is not None and len(vocal) >= 2:
        guide, kind = vocal, "vocal"
    elif beats is not None:
        guide, kind = counted_beats(beats, bpm, envelope), "beats"
    else:
        raise ValueError("found no sung notes on the melody and no beats to follow")
    fit = fit_bar_lines(guide, bar_quarters, bpm=bpm, stiffness=stiffness)
    snapped = 0
    if onsets is not None and len(onsets):
        quiet = Anchors(guide.take_s, guide.quarters, guide.weight * GUIDE_WEIGHT)
        for tolerance in SNAP_Q:
            hits = snapped_beats(onsets, fit.quarters_at, tolerance, grid)
            if len(hits) < MIN_BEATS:
                break
            fit = fit_bar_lines(Anchors.join(hits, quiet), bar_quarters, bpm=bpm,
                                stiffness=stiffness)
            snapped = len(hits)
    timing = f"{kind}+beats" if snapped and kind == "vocal" else kind
    return Followed(fit, timing, len(vocal) if vocal is not None else 0,
                    snapped or (len(guide) if kind == "beats" else 0))


# --------------------------------------------------------------------------- #
# Markers
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Marker:
    src_s: float  # seconds into the stem
    pos_s: float  # REAPER project seconds where that moment plays


def stretch_markers(fit: BarFit, to_project: Callable[[np.ndarray], np.ndarray],
                    source_s: float) -> list[Marker]:
    """A marker at the stem's start and end, on every bar line between, and on every quarter of
    a bar where REAPER's own time isn't even (a ramp). ``to_project`` maps score quarters to
    project seconds (``ProjectTimeMap.time_at_quarters``)."""
    if source_s <= 0:
        raise ValueError("the stem is empty")
    q0 = float(fit.quarters_at(0.0)[0])
    q1 = float(fit.quarters_at(source_s)[0])
    lines = fit.quarters
    marks: list[float] = []
    for a, b in zip(lines[:-1], lines[1:], strict=True):
        marks.append(float(a))
        inner = a + np.arange(1.0, math.ceil(b - a - 1e-9))
        if len(inner):
            ta, tb = to_project(np.array([a, b]))
            even = ta + (inner - a) / (b - a) * (tb - ta)
            if float(np.max(np.abs(to_project(inner) - even))) > RAMP_TOL_S:
                marks.extend(float(v) for v in inner)
    marks.append(float(lines[-1]))
    inside = np.array([m for m in marks if q0 < m < q1])
    src = np.concatenate([[0.0], fit.take_at(inside) if len(inside) else [], [source_s]])
    pos = to_project(np.concatenate([[q0], inside, [q1]]))
    return [Marker(round(float(s), 6), round(float(p), 6)) for s, p in zip(src, pos, strict=True)]


def play_time(markers: Sequence[Marker], src_s: np.ndarray | float) -> np.ndarray:
    """Where a stretched stem plays each source moment: linear between its markers."""
    src = np.array([m.src_s for m in markers])
    pos = np.array([m.pos_s for m in markers])
    return _extrap(np.atleast_1d(np.asarray(src_s, dtype=float)), src, pos)


# --------------------------------------------------------------------------- #
# What the fit says, and how the beats land
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class FitDrift:
    """How the take strayed from its score by the fit: its usual tempo, and how far ahead
    (negative) and behind its bar lines got, over the bars its anchors cover."""

    sung_bpm: float | None
    early_s: float
    early_line: int  # bar lines after the first sung bar
    late_s: float
    late_line: int


def fit_drift(fit: BarFit, bpm: float) -> FitDrift:
    used = fit.anchors.quarters[fit.used > 0]
    if not len(used):
        return FitDrift(None, 0.0, 0, 0.0, 0)
    lo = int(np.clip(np.searchsorted(fit.quarters, used.min(), side="right") - 1, 0,
                     len(fit.quarters) - 2))
    hi = int(np.clip(np.searchsorted(fit.quarters, used.max(), side="left"), lo + 1,
                     len(fit.quarters) - 1))
    span = slice(lo, hi + 1)
    lag = fit.take_s[span] - fit.quarters[span] * 60.0 / bpm
    tempos = fit.bar_bpm()[lo:hi]
    i, j = int(np.argmin(lag)), int(np.argmax(lag))
    return FitDrift(float(np.median(tempos)) if len(tempos) else None,
                    round(min(float(lag[i]), 0.0), 3), lo + i,
                    round(max(float(lag[j]), 0.0), 3), lo + j)


@dataclass(frozen=True)
class BeatCheck:
    """Where a stretched stem's on-beat onsets land against REAPER's beats."""

    beats: int  # onsets within ON_BEAT_Q of a beat unit of a beat
    median_ms: float | None
    worst_ms: float | None
    worst_at_s: float | None  # project seconds
    near_share: float | None  # of those beats within 30 ms


def check_beats(onsets: np.ndarray, markers: Sequence[Marker], tmap: va.ProjectTimeMap,
                *, grid: BeatGrid | None = None, from_s: float | None = None,
                to_s: float | None = None) -> BeatCheck:
    """Each onset played through ``markers``, against the nearest of REAPER's beats (``grid``
    in quarters after the first sung bar, default every quarter, placed by ``tmap``); only
    onsets within ``ON_BEAT_Q`` of a beat unit count, between ``from_s`` and ``to_s``
    (project seconds) when given."""
    if not len(onsets):
        return BeatCheck(0, None, None, None, None)
    pos = play_time(markers, onsets)
    q = tmap.quarters_at_time(pos)
    if grid is None:
        n, unit = np.round(q), np.ones(len(q))
    else:
        n, unit = grid.nearest(q)
    on = np.abs(q - n) / unit <= ON_BEAT_Q
    if from_s is not None:
        on &= pos >= from_s
    if to_s is not None:
        on &= pos <= to_s
    if not on.any():
        return BeatCheck(0, None, None, None, None)
    off = pos[on] - tmap.time_at_quarters(n[on])
    i = int(np.argmax(np.abs(off)))
    return BeatCheck(int(on.sum()), round(float(np.median(np.abs(off))) * 1000.0, 1),
                     round(float(off[i]) * 1000.0, 1), round(float(pos[on][i]), 3),
                     round(float(np.mean(np.abs(off) <= NEAR_S)), 3))
