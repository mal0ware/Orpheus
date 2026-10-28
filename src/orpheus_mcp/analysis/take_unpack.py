"""What a sung take holds, as things the owner can see and edit (2026-10-28).

YuE2 renders a take as one stereo WAV, so its band, its melody and its voice effects are baked
in ("not enough is being seen", the owner, making "Attention, Please"). ``render_sketch``
unpacks each take into tracks; this module is the measuring half, pure (no REAPER, no files):

- ``sung_notes``: the melody a take actually sang, as notes, from a pitch track (pyin, 10 ms):
  a note starts where the voice starts or moves more than 0.6 semitones off the note it's on for
  40 ms; notes under 70 ms fold into the one before; pitch is the note's median, rounded;
  velocity follows its loudness.
- ``stem_level``: a stem's peak and how much of it is playing, so empty stems (a take with no
  drums) aren't put on tracks.
- ``voice_effects``: stretches where the take's own vocal processing changes: much wider stereo
  than the take usually is (doubling, spread), or a filtered voice (a phone or radio sound: a low
  note with its fundamental cut away).
- ``on_the_bars``: sung notes as quarter notes after the first sung bar, through REAPER's own
  tempo map (meter changes and ramps included), ready for ``insert_midi_notes``.
- ``diff_to_written``: note by note, what the take did with the written melody (2026-10-28,
  for ``align_vocal_take(midi=True)``: a singer or YuE2 sometimes changes the tune, and the
  owner wants to see where). Each written note is sung as written (``same``), sung on another
  pitch (``changed``) or not sung (``dropped``); a sung note the melody doesn't explain is
  ``added``, or an ``ornament`` when it is a short scoop, glide, fall-off or turn joined to the
  melody. ``compare_to_written`` counts them per section.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

MOVE_ST = 0.6  # semitones off the current note that start a new one
MOVE_FRAMES = 4  # for this many 10 ms frames
MIN_NOTE_S = 0.07
SMOOTH_FRAMES = 5  # median filter on the pitch track
MIN_BEATS = 0.05  # the shortest note written to MIDI, in quarter notes

COVER_MIN = 0.3  # a written note is sung when sung notes cover this share of it
EARLY_LATE_S = 0.15  # its own pitch starting this close is the note, sung early or late
ADDED_MIN_S = 0.12  # shorter unexplained notes are pitch-track blips, not counted at all
ORNAMENT_S = 0.25  # a shorter unexplained note joined to a note of the melody decorates it
JOINED_S = 0.03  # sung notes this close have no breath between them
NOTE_NAMES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")  # the owner's

EMPTY_PEAK_DB = -40.0  # a stem that never gets louder than this is empty
ACTIVE_DB = -40.0  # a 100 ms frame louder than this is playing

WIDE_WINDOW_S = 0.5
WIDE_MIN_S = 1.0  # a wide stretch lasts at least this long
WIDE_MADS = 3.0  # this many median absolute deviations over the take's usual width
WIDE_TIMES = 2.0  # and at least twice the usual width
FILTER_WINDOW_S = 0.4
FILTER_MIN_S = 0.8
FILTER_LOW_HZ = 300.0  # a voice under this pitch has its fundamental below the cut
FILTER_SHARE = 0.15  # a filtered window keeps under this share of the take's usual low energy
VOICED_DB = -40.0


@dataclass(frozen=True)
class SungNote:
    start_s: float  # seconds into the audio the pitch track came from
    end_s: float
    pitch: int
    velocity: int


@dataclass(frozen=True)
class StemLevel:
    peak_db: float
    active_share: float  # of 100 ms frames louder than ACTIVE_DB

    @property
    def empty(self) -> bool:
        return self.peak_db < EMPTY_PEAK_DB


@dataclass(frozen=True)
class VoiceEffect:
    start_s: float
    end_s: float
    kind: str  # "wide" or "filtered"
    times_usual: float  # wide: width over the take's usual; filtered: low energy over usual

    @property
    def label(self) -> str:
        if self.kind == "wide":
            return f"wide voice ({self.times_usual:.0f}x usual width: doubled or spread)"
        return "filtered voice (low end cut away: a phone or radio sound)"


def _mono(audio: np.ndarray) -> np.ndarray:
    a = np.asarray(audio, dtype=np.float64)
    return a.mean(axis=1) if a.ndim == 2 else a


def _db(x: float) -> float:
    return 20.0 * float(np.log10(max(x, 1e-12)))


def sung_notes(pitch: np.ndarray, pitch_fps: float, audio: np.ndarray, sr: int) -> list[SungNote]:
    """The notes in a pitch track (MIDI numbers per frame, NaN unvoiced), with velocities from
    ``audio`` (the same timeline)."""
    from scipy.signal import medfilt

    raw = np.asarray(pitch, dtype=float)
    voiced = ~np.isnan(raw)
    smooth = raw.copy()
    if voiced.any():
        smooth[voiced] = medfilt(np.nan_to_num(raw, nan=0.0), SMOOTH_FRAMES)[voiced]
    runs: list[tuple[int, int, list[float]]] = []
    cur: list | None = None  # [first frame, pitches]
    dev = 0
    for i, v in enumerate(smooth):
        if np.isnan(v):
            if cur is not None:
                runs.append((cur[0], i, cur[1]))
                cur = None
            continue
        if cur is None:
            cur, dev = [i, [float(v)]], 0
            continue
        if abs(v - float(np.median(cur[1][-20:]))) > MOVE_ST:
            dev += 1
            if dev >= MOVE_FRAMES:  # it moved for 40 ms: a new note from where it moved
                head = cur[1][:-(MOVE_FRAMES - 1)]
                if head:
                    runs.append((cur[0], i - MOVE_FRAMES + 1, head))
                cur = [i - MOVE_FRAMES + 1, cur[1][-(MOVE_FRAMES - 1):] + [float(v)]]
                dev = 0
                continue
        else:
            dev = 0
        cur[1].append(float(v))
    if cur is not None:
        runs.append((cur[0], len(smooth), cur[1]))

    min_frames = int(round(MIN_NOTE_S * pitch_fps))
    merged: list[tuple[int, int, list[float]]] = []
    for a, e, ps in runs:
        if merged and (e - a) < min_frames and a - merged[-1][1] <= 2:
            ma, _me, mps = merged[-1]
            merged[-1] = (ma, e, mps + ps)
            continue
        merged.append((a, e, list(ps)))
    mono = _mono(audio)
    out = []
    for a, e, ps in merged:
        if e - a < min_frames:
            continue
        t0, t1 = a / pitch_fps, e / pitch_fps
        seg = mono[int(t0 * sr):int(t1 * sr)]
        level = _db(float(np.sqrt(np.mean(seg ** 2)))) if len(seg) else -120.0
        velocity = int(np.clip(40 + (level + 40.0) * 70.0 / 30.0, 30, 112))
        out.append(SungNote(round(t0, 4), round(t1, 4), int(round(float(np.median(ps)))),
                            velocity))
    return out


def stem_level(audio: np.ndarray, sr: int) -> StemLevel:
    mono = _mono(audio)
    if not len(mono):
        return StemLevel(-120.0, 0.0)
    hop = max(1, int(0.1 * sr))
    frames = [mono[i:i + hop] for i in range(0, len(mono) - hop + 1, hop)] or [mono]
    loud = [_db(float(np.sqrt(np.mean(f ** 2)))) > ACTIVE_DB for f in frames]
    peak = float(np.max(np.abs(np.asarray(audio, dtype=np.float64))))
    return StemLevel(round(_db(peak), 1), round(float(np.mean(loud)), 3))


def _runs(times: np.ndarray, flag: np.ndarray, step: float, min_s: float,
          values: np.ndarray) -> list[tuple[float, float, float]]:
    """(start, end, mean value) of flagged windows that touch, lasting at least ``min_s``."""
    out, i = [], 0
    while i < len(times):
        if not flag[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(times) and flag[j + 1] and times[j + 1] - times[j] <= step * 1.2:
            j += 1
        if times[j] + step - times[i] >= min_s:
            out.append((float(times[i]), float(times[j] + step), float(values[i:j + 1].mean())))
        i = j + 1
    return out


def voice_effects(audio: np.ndarray, sr: int, pitch: np.ndarray,
                  pitch_fps: float) -> list[VoiceEffect]:
    """Wide and filtered stretches of a vocal, against the take's own usual sound."""
    data = np.asarray(audio, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, None]
    mono = data.mean(axis=1)
    effects: list[VoiceEffect] = []

    if data.shape[1] >= 2:  # width: side over mid, where the voice is there
        win = int(WIDE_WINDOW_S * sr)
        side = (data[:, 0] - data[:, 1]) / 2.0
        t, width = [], []
        for k in range(0, len(mono) - win + 1, win):
            m = np.sqrt(np.mean(mono[k:k + win] ** 2))
            if _db(float(m)) < VOICED_DB:
                continue
            t.append(k / sr)
            width.append(float(np.sqrt(np.mean(side[k:k + win] ** 2)) / m))
        if len(width) >= 8:
            w = np.array(width)
            usual = float(np.median(w))
            mad = float(np.median(np.abs(w - usual))) + 1e-9
            flag = (w > usual + WIDE_MADS * mad) & (w > WIDE_TIMES * max(usual, 0.02))
            for a, e, mean in _runs(np.array(t), flag, WIDE_WINDOW_S, WIDE_MIN_S, w):
                effects.append(VoiceEffect(round(a, 2), round(e, 2), "wide",
                                           round(mean / max(usual, 1e-6), 1)))

    win = int(FILTER_WINDOW_S * sr)  # filter: a low voice with its fundamental cut away
    if win > 0:
        freqs = np.fft.rfftfreq(win, 1.0 / sr)
        low = freqs < FILTER_LOW_HZ
        t, share = [], []
        p = np.asarray(pitch, dtype=float)
        for k in range(0, len(mono) - win + 1, win):
            seg = mono[k:k + win]
            if _db(float(np.sqrt(np.mean(seg ** 2)))) < VOICED_DB:
                continue
            f = p[int(k / sr * pitch_fps):int((k + win) / sr * pitch_fps)]
            f = f[~np.isnan(f)]
            if len(f) < 0.4 * FILTER_WINDOW_S * pitch_fps:
                continue
            hz = 440.0 * 2.0 ** ((float(np.median(f)) - 69.0) / 12.0)
            if hz >= FILTER_LOW_HZ:
                continue
            spec = np.abs(np.fft.rfft(seg * np.hanning(win))) ** 2
            t.append(k / sr)
            share.append(float(spec[low].sum() / (spec.sum() + 1e-12)))
        if len(share) >= 8:
            s = np.array(share)
            usual = float(np.median(s))
            flag = s < FILTER_SHARE * usual
            for a, e, mean in _runs(np.array(t), flag, FILTER_WINDOW_S, FILTER_MIN_S, s):
                effects.append(VoiceEffect(round(a, 2), round(e, 2), "filtered",
                                           round(mean / max(usual, 1e-6), 2)))
    return sorted(effects, key=lambda x: x.start_s)


SPLICE_BEFORE_S = 0.6  # a cut near a section's start may land this far before it
SPLICE_AFTER_S = 0.4  # or this far into it (and the mirror at its end)
SPLICE_FADE_S = 0.03


def _quietest(sigs: list[tuple[np.ndarray, float]], sr: int, t0: float, t1: float) -> float:
    """The project time in [t0, t1] where the louder of the signals (each (audio, start_s)) is
    quietest over 20 ms, in 10 ms steps."""
    win = int(0.02 * sr)
    best_t, best = (t0 + t1) / 2.0, np.inf
    for t in np.arange(t0, t1, 0.01):
        level = 0.0
        for audio, start in sigs:
            i = int(round((t - start) * sr))
            seg = audio[max(0, i):max(0, i + win)] if i + win > 0 else audio[:0]
            if len(seg):
                level = max(level, float(np.sqrt(np.mean(np.asarray(seg, dtype=np.float64) ** 2))))
        if level < best - 1e-12:
            best, best_t = level, float(t)
    return best_t


def splice(old: np.ndarray, new: np.ndarray, sr: int, *, old_start_s: float, new_start_s: float,
           start_s: float, end_s: float) -> tuple[np.ndarray, float, float]:
    """``old`` (audio laid from ``old_start_s`` on the project's timeline) with the stretch from
    ``start_s`` to ``end_s`` replaced by ``new`` (laid from ``new_start_s``): each cut at the
    quietest 20 ms of either signal near its edge (from 0.6 s outside the section to 0.4 s
    inside it), with 30 ms equal-power crossfades. Same sample rate and channels; returns the
    spliced audio, as long as ``old``, and the two cut times."""
    a = np.asarray(old, dtype=np.float64)
    b = np.asarray(new, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    if b.ndim == 1:
        b = b[:, None]
    if b.shape[1] != a.shape[1]:
        b = np.repeat(b[:, :1], a.shape[1], axis=1)
    sigs = [(a, old_start_s), (b, new_start_s)]
    cut_a = _quietest(sigs, sr, start_s - SPLICE_BEFORE_S, start_s + SPLICE_AFTER_S)
    cut_b = _quietest(sigs, sr, end_s - SPLICE_AFTER_S, end_s + SPLICE_BEFORE_S)
    out = a.copy()
    n = len(out)
    i_a = int(round((cut_a - old_start_s) * sr))
    i_b = int(round((cut_b - old_start_s) * sr))
    i_a, i_b = max(0, min(n, i_a)), max(0, min(n, i_b))
    piece = np.zeros((max(0, i_b - i_a), a.shape[1]))
    j_a = int(round((cut_a - new_start_s) * sr))
    lo, hi = max(0, -j_a), min(len(piece), len(b) - j_a)
    if hi > lo:
        piece[lo:hi] = b[j_a + lo:j_a + hi]
    out[i_a:i_b] = piece
    f = max(1, int(SPLICE_FADE_S * sr))
    ramp = np.linspace(0.0, np.pi / 2.0, f)[:, None]
    for edge, into_new in ((i_a, True), (i_b, False)):
        s0, s1 = max(0, edge - f // 2), min(n, edge - f // 2 + f)
        if s1 <= s0:
            continue
        k = np.arange(s0, s1)
        r = ramp[:s1 - s0]
        old_part = a[k]
        jj = k + int(round((old_start_s - new_start_s) * sr))  # the same moment in ``new``
        new_part = np.zeros_like(old_part)
        ok = (jj >= 0) & (jj < len(b))
        new_part[ok] = b[jj[ok]]
        w_new, w_old = (np.sin(r), np.cos(r)) if into_new else (np.cos(r), np.sin(r))
        out[s0:s1] = old_part * w_old + new_part * w_new
    return out, round(cut_a, 3), round(cut_b, 3)


def note_name(pitch: int) -> str:
    """A MIDI number as the owner writes notes: flats, middle C is C4 (61 -> 'Db4')."""
    return f"{NOTE_NAMES[pitch % 12]}{pitch // 12 - 1}"


# --------------------------------------------------------------------------- #
# The sung melody on REAPER's bars, against the written one
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class BeatNote:
    """A sung note on REAPER's bars: quarter notes after the first sung bar (negative before
    it), and where it sounds in project seconds."""

    pitch: int
    start_beat: float
    duration_beats: float
    velocity: int
    start_s: float
    end_s: float

    def as_midi(self) -> dict:
        """The note as ``insert_midi_notes`` takes it."""
        return {"pitch": self.pitch, "start_beat": self.start_beat,
                "duration_beats": self.duration_beats, "velocity": self.velocity}


def on_the_bars(notes: Sequence[SungNote], origin_s: float,
                quarters_at_time: Callable[[np.ndarray], np.ndarray]) -> list[BeatNote]:
    """``notes`` (seconds after ``origin_s``, a project time) in quarter notes after the first
    sung bar, by ``quarters_at_time`` (``ProjectTimeMap.quarters_at_time`` built on REAPER's
    own quarter notes), so a note lands where it sounds through meter changes and ramps. Each
    is at least ``MIN_BEATS`` long."""
    if not notes:
        return []
    on = np.array([origin_s + n.start_s for n in notes])
    off = np.array([origin_s + n.end_s for n in notes])
    q0, q1 = quarters_at_time(on), quarters_at_time(off)
    return [BeatNote(n.pitch, round(float(a), 4), round(max(MIN_BEATS, float(b - a)), 4),
                     n.velocity, round(float(s), 4), round(float(e), 4))
            for n, a, b, s, e in zip(notes, q0, q1, on, off, strict=True)]


@dataclass(frozen=True)
class NoteDiff:
    """One written note and what was sung there, or one sung note the melody doesn't explain.
    ``kind``: ``same``, ``changed`` (sung on another pitch), ``dropped`` (written, nothing sung
    there), ``added`` (sung, not written) or ``ornament`` (a short note joined to the melody: a
    scoop into a note, a glide, a fall-off, a turn). Times are the written note's, or the sung
    note's."""

    kind: str
    section: str
    start_s: float
    end_s: float
    written: int | None
    sung: int | None

    @property
    def interval(self) -> int | None:
        """Sung minus written, in semitones, for a changed note."""
        if self.written is None or self.sung is None:
            return None
        return self.sung - self.written


def diff_to_written(sung: Sequence[tuple[float, float, int]],
                    written: Sequence[tuple[str, float, float, int]],
                    sections: Sequence[tuple[str, float]] = (), *,
                    min_added: float = ADDED_MIN_S,
                    early_late: float = EARLY_LATE_S) -> list[NoteDiff]:
    """Note by note, the take against its melody. ``sung``: (start, end, pitch); ``written``:
    (section, start, end, pitch); ``sections``: (name, start), all on one timeline (seconds,
    for ``min_added`` and ``early_late``).

    A written note is ``same`` when a sung note of its pitch overlaps ``COVER_MIN`` of the
    shorter of the two, or starts within ``early_late`` of it (sung a little early or late,
    which by overlap alone lands a quick line on its neighbours' notes). Otherwise it is
    ``dropped`` when sung notes cover under ``COVER_MIN`` of it (a breath, a rest or a slide
    where a note was written), else ``changed`` to the sung note overlapping it most. A sung
    note is explained when it is that note for some written note, or is sung as one by that
    rule (one note sung in two pieces, two repeated notes sung as one). Any other note at least
    ``min_added`` long is an ``ornament`` when it is shorter than ``ORNAMENT_S`` and joined to
    an explained note (on take 8602, 45 of 74 such notes: scoops a step below into a note,
    glides, fall-offs, turns), else ``added`` (a note sung in a rest, a held note the melody
    doesn't have, a run). Sorted by time."""
    s_on = np.array([a for a, _e, _p in sung], dtype=float)
    s_off = np.array([e for _a, e, _p in sung], dtype=float)
    s_pitch = np.array([p for _a, _e, p in sung], dtype=int)
    explained = np.zeros(len(sung), dtype=bool)
    out: list[NoteDiff] = []
    for section, a, e, want in written:
        overlap = np.minimum(e, s_off) - np.maximum(a, s_on)
        hit = overlap > 0
        shorter = np.maximum(np.minimum(e - a, s_off - s_on), 1e-9)
        near = (s_pitch == want) & ((hit & (overlap >= COVER_MIN * shorter))
                                    | (np.abs(s_on - a) <= early_late))
        if near.any():
            explained |= near
            out.append(NoteDiff("same", section, a, e, want, want))
            continue
        cover = float(overlap[hit].sum()) / (e - a) if e > a else 0.0
        if not hit.any() or cover < COVER_MIN:
            out.append(NoteDiff("dropped", section, a, e, want, None))
            continue
        k = int(np.argmax(np.where(hit, overlap, -np.inf)))
        explained[k] = True
        got = int(s_pitch[k])
        out.append(NoteDiff("same" if got == want else "changed", section, a, e, want, got))

    starts = sorted(sections, key=lambda x: x[1])

    def section_at(t: float) -> str:
        if starts:
            return next((name for name, s in reversed(starts) if s <= t), starts[0][0])
        before = [w for w in written if w[1] <= t] or list(written[:1])
        return max(before, key=lambda w: w[1])[0] if before else ""

    order = [int(j) for j in np.argsort(s_on, kind="stable")]
    for at, j in enumerate(order):
        length = s_off[j] - s_on[j]
        if explained[j] or length < min_added:
            continue
        before = order[at - 1] if at else None
        after = order[at + 1] if at + 1 < len(order) else None
        joined = ((before is not None and explained[before]
                   and s_on[j] - s_off[before] <= JOINED_S)
                  or (after is not None and explained[after]
                      and s_on[after] - s_off[j] <= JOINED_S))
        kind = "ornament" if joined and length < ORNAMENT_S else "added"
        out.append(NoteDiff(kind, section_at(float(s_on[j])), float(s_on[j]), float(s_off[j]),
                            None, int(s_pitch[j])))
    return sorted(out, key=lambda d: (d.start_s, d.written is None))


@dataclass(frozen=True)
class SectionMatch:
    section: str
    written: int
    same: int
    changed: int  # sung on another pitch: semitone_off and octave_off are among these
    semitone_off: int
    octave_off: int
    dropped: int  # a slide, a breath or a rest where a note was written
    added: int  # sung notes the melody doesn't have
    ornaments: int = 0  # short notes joined to the melody: scoops, glides, fall-offs, turns

    @property
    def same_share(self) -> float:
        return self.same / self.written if self.written else 0.0


def section_counts(diffs: Sequence[NoteDiff],
                   order: Sequence[str] = ()) -> list[SectionMatch]:
    """``diff_to_written``'s notes counted per section: in ``order`` (names), then any others
    as they come."""
    rows: dict[str, list[int]] = {name: [0] * 8 for name in order}
    for d in diffs:
        r = rows.setdefault(d.section, [0] * 8)
        if d.kind in ("added", "ornament"):
            r[6 if d.kind == "added" else 7] += 1
            continue
        r[0] += 1
        if d.kind == "same":
            r[1] += 1
        elif d.kind == "dropped":
            r[5] += 1
        else:
            r[2] += 1
            step = abs(d.interval or 0)
            r[3] += step == 1
            r[4] += step % 12 == 0
    return [SectionMatch(name, *vals) for name, vals in rows.items() if any(vals)]


def compare_to_written(sung: Sequence[tuple[float, float, int]],
                       written: Sequence[tuple[str, float, float, int]],
                       sections: Sequence[tuple[str, float]] = (), *,
                       min_added: float = ADDED_MIN_S) -> list[SectionMatch]:
    """Per section, how many written notes were sung as written, on another pitch (a semitone
    or an octave off among them) or not at all, and how many notes were added or decorate the
    melody (``diff_to_written``). One row per section with notes, in order."""
    return section_counts(diff_to_written(sung, written, sections, min_added=min_added),
                          [name for name, _s in sections])
