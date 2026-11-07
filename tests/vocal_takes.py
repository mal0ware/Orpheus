"""Synthetic sung takes for the aligner tests: a lead sheet of two-bar phrases (each ending a
beat early, for a breath) and a take of it sung as sine tones, faster than written, with its
exact pitch track and where every note was sung."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fake_reaper import FakeReaperProject
from orpheus_mcp.analysis import vocal_align as va
from orpheus_mcp.models import LeadSheet

BPM = 90.0
SR = 16000
BODY_S = 0.05  # a note is judged by where its body went
SCALE = [57, 59, 60, 62, 64, 65, 67, 69, 71, 72, 74, 76]


def phrases(rng: np.random.Generator, bars: int, meter: tuple[int, int] = (4, 4)) -> list[dict]:
    """melody_notes: two-bar phrases of half-beat to two-beat notes on a walk through A minor
    (never the same pitch twice running), each ending a beat early."""
    bar_q = meter[0] * 4.0 / meter[1]
    notes, k = [], 5
    for start in np.arange(0.0, bars * bar_q, 2 * bar_q):
        q, end = float(start), float(start) + 2 * bar_q - 1.0
        while end - q > 0.25:
            dur = min(float(rng.choice([0.5, 1.0, 1.0, 1.5, 2.0])), end - q)
            k = int(np.clip(k + int(rng.choice([-3, -2, -1, 1, 2, 3])), 0, len(SCALE) - 1))
            notes.append({"pitch": SCALE[k], "start_beat": q, "duration_beats": dur})
            q += dur
    return notes


def sheet(*, seed: int = 7, odd_meter: bool = False, ramp: bool = False) -> LeadSheet:
    """Intro (no melody), Verse 1, an instrumental Interlude, Chorus 1; ``odd_meter`` adds a
    6/8 Bridge, ``ramp`` an Outro that slows from 90 to 70 BPM."""
    rng = np.random.default_rng(seed)
    secs: list[dict] = [
        {"name": "Intro", "bars": 2},
        {"name": "Verse 1", "bars": 8, "melody_notes": phrases(rng, 8)},
        {"name": "Instrumental", "bars": 2},
        {"name": "Chorus 1", "bars": 8, "melody_notes": phrases(rng, 8)},
    ]
    if odd_meter:
        secs.append({"name": "Bridge", "bars": 4, "meter": [6, 8],
                     "melody_notes": phrases(rng, 4, (6, 8))})
    if ramp:
        secs.append({"name": "Outro", "bars": 4, "meter": [4, 4], "ramp_to_bpm": 70.0,
                     "melody_notes": phrases(rng, 4)})
    return LeadSheet.model_validate({"key": "A", "mode": "minor", "tempo_bpm": BPM,
                                     "sections": secs})


@dataclass
class Take:
    audio: np.ndarray  # (samples, 2)
    sr: int
    pitch: np.ndarray  # MIDI per 10 ms, NaN unvoiced
    sung: list[tuple[float, float, int]]  # every sung note: start, end (take seconds), pitch
    written: list[va.WrittenNote]  # the written note each melody entry of ``sung`` sings


def sing(melody: va.Melody, *, speed: float = 1.03, lead_s: float = 0.0,
         extra: tuple[tuple[float, float, int], ...] = (), sr: int = SR) -> Take:
    """The melody sung ``speed`` times as fast as written (from ``lead_s`` into the take), as
    phase-continuous sine tones with a short dip at each note's start; ``extra`` notes (take
    seconds) are sung on top, such as an ad-lib over an instrumental bar."""
    written = list(melody.notes)
    sung = [(lead_s + n.start_s / speed, lead_s + n.end_s / speed, n.pitch) for n in written]
    return render(sung, written, extra, sr=sr)


def sing_changed(melody: va.Melody, *, speed: float = 1.0, lead_s: float = 0.0,
                 change: dict[int, int] | None = None, drop: tuple[int, ...] = (),
                 add: tuple[tuple[float, float, int], ...] = (), sr: int = SR) -> Take:
    """The melody sung as ``sing`` does, with its tune changed: ``change`` maps a written
    note's index to the pitch sung instead, notes in ``drop`` aren't sung, and ``add`` notes
    (score seconds) are sung as well."""
    change = change or {}
    kept = [(i, n) for i, n in enumerate(melody.notes) if i not in drop]
    sung = [(lead_s + n.start_s / speed, lead_s + n.end_s / speed, change.get(i, n.pitch))
            for i, n in kept]
    extra = tuple((lead_s + a / speed, lead_s + e / speed, p) for a, e, p in add)
    return render(sung, [n for _i, n in kept], extra, sr=sr)


def render(sung: list[tuple[float, float, int]], written: list[va.WrittenNote],
           extra: tuple[tuple[float, float, int], ...] = (), *, sr: int = SR) -> Take:
    """``sung`` (the written notes, in order, where they are sung) and ``extra`` notes as sine
    tones, and their exact pitch track."""
    allnotes = list(sung) + list(extra)
    length = max(e for _a, e, _p in allnotes) + 2.0
    n = int(length * sr)
    freq, amp = np.zeros(n), np.zeros(n)
    dip = int(0.02 * sr)
    for a, e, p in allnotes:
        i, j = int(round(a * sr)), int(round(e * sr))
        freq[i:j] = 440.0 * 2.0 ** ((p - 69) / 12.0)
        amp[i:j] = 0.3
        amp[i:i + dip] *= np.linspace(0.2, 1.0, dip)
    mono = amp * np.sin(2 * np.pi * np.cumsum(freq) / sr)
    pitch = np.full(int(length * va.PITCH_FPS) + 1, np.nan)
    for a, e, p in allnotes:
        pitch[int(np.ceil(a * va.PITCH_FPS)):int(np.floor(e * va.PITCH_FPS))] = p
    return Take(np.stack([mono, mono], axis=1), sr, pitch, list(sung), written)


@dataclass
class Band:
    """Stand-in band stems played along with a take: ``kicks`` holds every kick as (take
    seconds, score quarter after the first sung bar)."""

    drums: np.ndarray
    piano: np.ndarray
    kicks: list[tuple[float, float]]


def band(take: Take, melody: va.Melody, *, speed: float, sr: int = SR,
         compound: tuple[float, float] | None = None) -> Band:
    """Drums (a kick on every score quarter, a hi-hat on every off-beat eighth; between the
    score quarters ``compound`` a 6/8 groove instead: kicks on the dotted quarters, hi-hats on
    the eighths between) and a piano (a two-note chord struck every two quarters, ringing on),
    played ``speed`` times as fast as written from the take's start to its end: on through the
    instrumental bars and the tail."""
    n = len(take.audio)
    spq = 60.0 / melody.bpm / speed  # take seconds per score quarter
    rng = np.random.default_rng(3)
    drums, piano = np.zeros(n), np.zeros(n)
    kicks = []
    total_q = n / sr / spq
    c0, c1 = compound if compound else (-1.0, -1.0)
    hits = [(q, "kick") for q in np.arange(0.0, total_q) if not c0 <= q < c1]
    hits += [(q + 0.5, "hat") for q in np.arange(0.0, total_q) if not c0 <= q < c1]
    for j in range(int(round((c1 - c0) / 0.5))):
        hits.append((c0 + 0.5 * j, "kick" if j % 3 == 0 else "hat"))
    for q, kind in sorted(hits):
        t = q * spq
        i = int(round(t * sr))
        m = min(n - i, int(0.15 * sr))
        if m <= int(0.05 * sr):
            continue
        tt = np.arange(m) / sr
        if kind == "kick":
            kicks.append((t, float(q)))
            drums[i:i + m] += 0.5 * np.sin(2 * np.pi * (60 + 100 * np.exp(-tt * 40)) * tt) \
                * np.exp(-tt * 25)
        else:
            drums[i:i + m] += 0.15 * rng.standard_normal(m) * np.exp(-tt * 60)
    for q in np.arange(0.0, total_q):
        if q % 2 == 0:
            i = int(round(q * spq * sr))
            m = min(n - i, int(2 * spq * sr))
            tt = np.arange(m) / sr
            chord = np.sin(2 * np.pi * 220 * tt) + np.sin(2 * np.pi * 277.2 * tt)
            piano[i:i + m] += 0.1 * chord * np.exp(-tt * 1.5)
    return Band(np.stack([drums, drums], axis=1), np.stack([piano, piano], axis=1), kicks)


def landed(alignment: va.Alignment, take: Take) -> list[tuple[float, va.WrittenNote]]:
    """Where each written note's sung onset ended up (project seconds), through the piece that
    holds the note (its first 50 ms: a piece may be cut right at an onset); notes in pieces
    that were left out are skipped."""
    out = []
    for (a, _e, _p), note in zip(take.sung, take.written, strict=True):
        for piece in alignment.placed:
            if piece.sung_start_s <= a + BODY_S < piece.sung_end_s:
                out.append((piece.placed_s + (a - piece.sung_start_s), note))
                break
    return out


def first_sung(s: LeadSheet) -> int:
    names = [x.name for x in s.sections]
    return names.index("Verse 1")


def project_for(s, **kw) -> FakeReaperProject:
    """A fake REAPER project laid out as the sheet: its meter and tempo changes at their bars."""
    from orpheus_mcp.notation.leadsheet import tempo_map_for

    project = FakeReaperProject(tempo=BPM, **kw)
    changes, _w = tempo_map_for(s)
    for c in changes:
        if c.bar == 1:
            continue
        if c.meter:
            project.meter_changes.append((c.bar, *c.meter))
        bpm = c.bpm if c.bpm is not None else project.tempo_at_qn(project.bar_start_qn(c.bar))
        if c.bpm is not None or c.ramp:
            project.tempo_changes.append((c.bar, float(bpm), c.ramp))
    return project


def time_map(project: FakeReaperProject, melody: va.Melody) -> va.ProjectTimeMap:
    bars = range(melody.start_bar, melody.start_bar + melody.bars + 5)
    return va.ProjectTimeMap(
        [va.BarTime(b, melody.quarters_at_bar(b), project.qn_to_time(project.bar_start_qn(b)),
                    project.tempo_at_qn(project.bar_start_qn(b))) for b in bars], bpm=melody.bpm)


def reaper_time(project: FakeReaperProject, melody: va.Melody, score_s: float) -> float:
    """Where REAPER puts a score time: its bar by the sheet, the beats in from there."""
    q = score_s * melody.bpm / 60.0
    k = int(np.searchsorted(melody.bar_quarters, q, side="right")) - 1
    bar = melody.start_bar + k
    return project.qn_to_time(project.bar_start_qn(bar) + (q - melody.bar_quarters[k]))
