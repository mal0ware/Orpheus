"""Expand a LeadSheet written like the owner's sheet into timed chords, riff and melody
(spec 2026-10-24 §3). Pure; every problem comes back as a warning, never a silent guess."""

from __future__ import annotations

import re
from dataclasses import dataclass

from orpheus_mcp.models import LeadSheet, LeadSheetSection, SectionLabel, SheetNote, TempoChange
from orpheus_mcp.notation.chart import parse_chord_chart
from orpheus_mcp.notation.tab import parse_riff_tab
from orpheus_mcp.theory.melody import parse_melody

# Checked in order: "pre-chorus" before "chorus", "post-chorus" before "chorus".
_LABEL_WORDS: list[tuple[str, SectionLabel]] = [
    (r"pre-?chorus", "pre-chorus"),
    (r"post-?chorus", "post-chorus"),
    (r"chorus|hook|refrain", "chorus"),
    (r"intro", "intro"),
    (r"outro|coda|ending", "outro"),
    (r"verse", "verse"),
    (r"bridge|middle 8", "bridge"),
    (r"solo", "solo"),
    (r"interlude|break(?!down)", "interlude"),
    (r"instrumental", "instrumental"),
]


def derive_label(name: str) -> SectionLabel | None:
    """YuE2's section label from a section name ("Chorus A" -> "chorus"), or None."""
    low = name.lower()
    if "instrumental" in low:
        return "instrumental"
    for pattern, label in _LABEL_WORDS:
        if re.search(rf"\b(?:{pattern})\b", low):
            return label
    return None


def _syllable_tokens(text: str) -> list[str]:
    out: list[str] = []
    for word in text.split():
        if word == "_":
            out.append("_")
            continue
        parts = [p for p in word.split("-") if p]
        if not parts:
            continue
        last = parts[-1] + ("-" if word.endswith("-") else "")  # "a- bout": a word continues
        out.extend([p + "-" for p in parts[:-1]] + [last])
    return out


def attach_syllables(notes: list[SheetNote], text: str) -> tuple[list[SheetNote], list[str]]:
    """One syllable per note in order: words split at hyphens ("ra-ther" -> "ra-", "ther"),
    "_" continues the previous syllable. Count mismatches are warned, never padded or merged."""
    tokens = _syllable_tokens(text)
    warnings = []
    if len(tokens) != len(notes):
        warnings.append(f"{len(notes)} notes but {len(tokens)} syllables")
    out = [n.model_copy(update={"syllable": tokens[i] if i < len(tokens) else None})
           for i, n in enumerate(notes)]
    return out, warnings


def _resolve_section(
    sec: LeadSheetSection, meter: tuple[int, int]
) -> tuple[LeadSheetSection, list[str]]:
    warnings: list[str] = []
    update: dict = {}
    bar_beats = meter[0] * 4.0 / meter[1]
    span = sec.bars * bar_beats

    label = sec.label or derive_label(sec.name)
    if label is None:
        label = "verse"
        warnings.append(f"no section type in the name {sec.name!r}: treated as a verse")
    update["label"] = label

    if sec.chart:
        chart = parse_chord_chart(sec.chart, bars=sec.bars, meter=meter)
        update["chords"] = chart.chords
        update["notes"] = list(sec.notes) + chart.notes
        warnings += [n for n in chart.notes if n.startswith("chart has")]
    if sec.tab:
        tab = parse_riff_tab(sec.tab, meter=meter)
        update["riff"] = tab.notes
        warnings += tab.warnings
        if tab.bars != sec.bars:
            warnings.append(f"tab has {tab.bars} bars, section says {sec.bars}")
    if sec.melody:
        notes = [SheetNote(pitch=n["pitch"], start_beat=n["start_beat"],
                           duration_beats=n["duration_beats"])
                 for n in parse_melody(sec.melody)]  # no key snapping: chromatic notes are meant
        if sec.syllables:
            notes, syl_warn = attach_syllables(notes, sec.syllables)
            warnings += syl_warn
        update["melody_notes"] = notes
        end = max((n.start_beat + n.duration_beats for n in notes), default=0.0)
        if end > span + 1e-9:
            warnings.append(f"melody runs past bar {sec.bars} ({end:g} of {span:g} beats)")
    return sec.model_copy(update=update), [f"{sec.name}: {w}" for w in warnings]


@dataclass(frozen=True)
class SectionSettings:
    """A section's effective meter, tempo and key (spec 2026-10-27 §3): its own, or carried over
    from the section before; the first section falls back to the sheet's."""

    index: int
    name: str
    start_bar: int  # 1-based, in sheet order
    bars: int
    meter: tuple[int, int]
    tempo_bpm: float  # at the section's start
    end_bpm: float  # at its end: ``ramp_to_bpm``, or ``tempo_bpm`` when it doesn't ramp
    ramp: bool
    key: str
    mode: str

    @property
    def quarters(self) -> float:
        return self.bars * self.meter[0] * 4.0 / self.meter[1]


def section_settings(sheet: LeadSheet) -> list[SectionSettings]:
    """Each section's effective settings. A section that sets nothing starts where the one
    before it ended (after a ramp, at the ramp's tempo)."""
    meter, tempo = (int(sheet.meter[0]), int(sheet.meter[1])), float(sheet.tempo_bpm)
    key, mode = sheet.key, sheet.mode
    bar, out = 1, []
    for i, sec in enumerate(sheet.sections):
        meter = (int(sec.meter[0]), int(sec.meter[1])) if sec.meter else meter
        tempo = float(sec.tempo_bpm) if sec.tempo_bpm is not None else tempo
        key = sec.key or key
        mode = sec.mode or mode
        end = float(sec.ramp_to_bpm) if sec.ramp_to_bpm is not None else tempo
        out.append(SectionSettings(i, sec.name, bar, sec.bars, meter, tempo, end,
                                   sec.ramp_to_bpm is not None, key, mode))
        bar += sec.bars
        tempo = end
    return out


def tempo_map_for(sheet: LeadSheet) -> tuple[list[TempoChange], list[str]]:
    """REAPER tempo-map points for the sheet: bar 1, then every bar where the meter or tempo
    changes. A ramping section glides from its start to a point at the next section's start (or
    one bar after the song). Returns (changes, warnings)."""
    settings = section_settings(sheet)
    points: dict[int, dict] = {}
    warnings: list[str] = []
    prev_meter: tuple[int, int] | None = None
    prev_tempo = 0.0
    for i, st in enumerate(settings):
        pt: dict = {}
        if i == 0:
            pt = {"bpm": st.tempo_bpm, "meter": st.meter}
        else:
            if st.meter != prev_meter:
                pt["meter"] = st.meter
            if abs(st.tempo_bpm - prev_tempo) > 1e-9:
                pt["bpm"] = st.tempo_bpm
        if st.ramp:
            pt["bpm"], pt["ramp"] = st.tempo_bpm, True
        if pt:
            points.setdefault(st.start_bar, {}).update(pt)
        prev_meter, prev_tempo = st.meter, st.end_bpm
        if st.ramp:
            nxt = settings[i + 1] if i + 1 < len(settings) else None
            end_bar = st.start_bar + st.bars
            if nxt is not None and abs(nxt.tempo_bpm - st.end_bpm) > 1e-9:
                warnings.append(f"{st.name} ramps to {st.end_bpm:g} BPM but {nxt.name} starts at "
                                f"{nxt.tempo_bpm:g} BPM, so the ramp glides to "
                                f"{nxt.tempo_bpm:g} instead")
            else:
                points.setdefault(end_bar, {})["bpm"] = st.end_bpm
    changes = [TempoChange(bar=bar, bpm=pt.get("bpm"), meter=pt.get("meter"),
                           ramp=pt.get("ramp", False))
               for bar, pt in sorted(points.items())]
    return changes, warnings


def resolve_lead_sheet(sheet: LeadSheet) -> tuple[LeadSheet, list[str]]:
    """Every section expanded from its as-written fields, in its own meter, with its effective
    meter, tempo, key and mode filled in; returns (sheet, warnings)."""
    sections, warnings = [], []
    for sec, st in zip(sheet.sections, section_settings(sheet), strict=True):
        resolved, w = _resolve_section(sec, st.meter)
        sections.append(resolved.model_copy(update={
            "meter": st.meter, "tempo_bpm": st.tempo_bpm, "key": st.key, "mode": st.mode}))
        warnings += w
    return sheet.model_copy(update={"sections": sections}), warnings
