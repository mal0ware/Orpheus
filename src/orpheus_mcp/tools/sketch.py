"""Sung sketches (spec 2026-10-24 sketch; YuE2's full request, spec 2026-10-27 §4): a lead
sheet's sections go to YuE2 and each take lands on a new REAPER track at the first section's bar.
Registered only when ``ORPHEUS_NC_BACKENDS`` names ``yue2``, because YuE2's weights are CC BY-NC
4.0.

A YuE2 score has one tempo, so a sheet that changes tempo is sung in parts (one render each),
all placed on the take's one track. ``takes`` sings different performances (new tracks);
``variations`` re-sings each performance under new acoustic noise from its replay JSON.

YuE2 doesn't hold its score's tempo (take 8602 of "Attention, Please" ran about 3% fast, 3 s early
by 100 s), so ``align_vocal_take`` (2026-10-28) moves a take's vocal onto REAPER's bars phrase by
phrase (``analysis.vocal_align``). It works on any sung take of a lead sheet, so it needs only
librosa, not the YuE2 opt-in; ``render_sketch(measure_drift=True)`` reports how far each take
strayed. A band never pauses, so ``align_stem_take`` (2026-10-28) puts a take's other stems on
the bars with REAPER's stretch markers instead (``analysis.stem_stretch``)."""

from __future__ import annotations

import json
import re
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from fastmcp import FastMCP
from pydantic import Field

from orpheus_mcp.analysis import take_unpack as tu
from orpheus_mcp.analysis import vocal_align as va
from orpheus_mcp.backends import yue2
from orpheus_mcp.bridge import BridgeClient
from orpheus_mcp.models import LeadSheet, LeadSheetSection, YueAdapter, YueSampling
from orpheus_mcp.notation.leadsheet import SectionSettings, resolve_lead_sheet, section_settings
from orpheus_mcp.notation.yue2_abc import (
    ScorePart,
    Yue2Export,
    export_yue2,
    part_sheet,
    split_parts,
)
from orpheus_mcp.notation.yue2_check import check_yue2_abc
from orpheus_mcp.tools.compose import _write_notes

_DESTRUCTIVE = {"destructiveHint": True}
_RO = {"readOnlyHint": True}

SKETCH_PREFIX = "SKETCH (YuE2) "
TAIL_S = 4.0  # room after the last bar for the final note to ring
# YuE2 often keeps writing past the owner's last bar; when the tail cuts it off, the REAPER item
# fades out over this long (owner decision 2026-10-25). The WAV itself is left as rendered.
FADE_OUT_S = 2.0
MAX_TAKES = 8
MAX_VARIATIONS = 4
META_NAME = "sketch.json"  # what a sketch folder was, so replay_of can place a re-sung take
_UNSAFE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


@dataclass
class _Part:
    part: ScorePart
    score: Yue2Export
    cot: str
    duration: float
    meter: tuple[int, int]
    at: dict = field(default_factory=dict)  # REAPER's get_bar_time at the part's start bar


def render_sketch_impl(
    bridge, sheet: LeadSheet | None = None, *, sections: list[str] | None = None,
    style: str | None = None, seed: int | None = None,
    install: yue2.Yue2Install | None = None, takes: int = 1, variations: int = 1,
    steps: int | None = None, guidance: float | None = None,
    melody_sampling: YueSampling | dict | None = None,
    sound_sampling: YueSampling | dict | None = None,
    adapters: list[YueAdapter] | list[dict] | None = None, compose_melody: bool = False,
    replay_of: str | Path | None = None, measure_drift: bool = False,
    separator: Separator | None = None, pitch_tracker: PitchTracker | None = None,
    unpack: bool = True, stem_separator: StemSeparator | None = None,
) -> dict:
    """Scores checked, then REAPER's bar times (so a closed REAPER fails before the GPU runs),
    then one yue-synth render per part, take and variation, each imported time-locked
    (and, with ``measure_drift``, measured against its score). Then, with ``unpack``, every
    take unpacked into its folder of tracks (``_unpack_take``), after all the renders."""
    if not 1 <= takes <= MAX_TAKES:
        raise ValueError(f"takes must be 1 to {MAX_TAKES}")
    if not 1 <= variations <= MAX_VARIATIONS:
        raise ValueError(f"variations must be 1 to {MAX_VARIATIONS}")
    if replay_of is not None:
        return _replay(bridge, Path(replay_of), seed=seed, steps=steps, variations=variations,
                       install=install)
    if sheet is None:
        raise ValueError("give a lead_sheet to sing, or replay_of to re-sing an earlier sketch")

    resolved, warnings = resolve_lead_sheet(sheet)
    settings = section_settings(resolved)
    first, stop = _select(resolved.sections, sections)
    chosen = resolved.sections[first:stop]
    style_text = style if style is not None else resolved.style
    if not style_text:
        warnings.append("the sheet has no style text, so YuE2 picks its own sound and voice")
    if compose_melody:
        if not any(sec.lyrics or any(n.syllable for n in sec.melody_notes) for sec in chosen):
            raise ValueError("compose_melody needs lyrics in the chosen sections for YuE2 to "
                             "set to music")
    else:
        for sec in chosen:
            if sec.melody_notes:
                continue
            if sec.lyrics:
                warnings.append(f"{sec.name} has lyrics but no melody, so YuE2 is not given its "
                                "words (a score is sung note by note; words with no notes, "
                                "such as a PA announcement, would push the rest off their notes)")
            else:
                warnings.append(f"no melody in {sec.name}: YuE2 has no tune to sing there")
    abc_sampling = _sampling(melody_sampling)
    semantic_sampling = _sampling(sound_sampling)
    stacked = _adapters(adapters)

    score_parts = split_parts(resolved, first, stop)
    if compose_melody and len(score_parts) > 1:
        warnings.append("YuE2 writes its own tune and timing, so the sketch is one render "
                        "across the sheet's tempo changes")
        head = score_parts[0]
        score_parts = [ScorePart(first, stop, head.start_bar, head.tempo_bpm,
                                 [s.name for s in chosen])]
    parts = [_score(resolved, settings, part, style_text, compose_melody, warnings)
             for part in score_parts]
    if compose_melody:
        warnings.append("YuE2 writes the tune, so its timing follows YuE2's own plan, not "
                        "REAPER's bars; planned_score has its score for import_yue2_score")
        if measure_drift:
            warnings.append("measure_drift needs the sheet's melody, so it is skipped when "
                            "YuE2 writes its own")
            measure_drift = False
    install = install or yue2.find_install()

    for p in parts:  # every bar time before any GPU work
        p.at = bridge.call("get_bar_time", bar=p.part.start_bar)
        warnings += _grid_warnings(p.at, p.part.tempo_bpm, p.meter, p.part.start_bar)

    base = seed if seed is not None else secrets.randbelow(2**31 - MAX_TAKES - MAX_VARIATIONS)
    if base + takes + variations - 2 >= 2**31:
        raise ValueError("seed is too large for that many takes and variations")
    label = chosen[0].name if len(chosen) == 1 else f"{chosen[0].name} to {chosen[-1].name}"

    out_takes: list[dict] = []
    for i in range(takes):
        lm_seed = base + i
        sung: list[yue2.RenderResult] = []
        tracks: list[dict] = []
        for j in range(variations):
            noise = lm_seed + j
            stem_base = f"{_safe(label)} #{lm_seed}" + (f" v{j + 1}" if j else "")
            track_guid, track_name, parts_out = None, None, []
            for k, p in enumerate(parts):
                stem = stem_base if k == 0 else f"{stem_base} part {k + 1}"
                if j == 0:
                    request = yue2.build_request(
                        style=style_text or "", lyrics=p.score.lyrics,
                        abc="" if compose_melody else p.score.abc, cot=p.cot,
                        duration=p.duration, lm_seed=lm_seed, seed=noise,
                        compose=compose_melody, steps=steps, cfg_scale=guidance,
                        abc_sampling=abc_sampling, semantic_sampling=semantic_sampling,
                        adapters=stacked)
                else:
                    replay = sung[k].replay
                    if replay is None:
                        warnings.append(f"take #{lm_seed} part {k + 1} wrote no replay JSON, so "
                                        "it can't be re-sung as a variation")
                        break
                    request = yue2.replay_request(replay, seed=noise, steps=steps)
                result = yue2.render(install, request, _new_dir(noise), stem,
                                     write_score=compose_melody and j == 0)
                if j == 0:
                    sung.append(result)
                _write_meta(result, label=label, part=p, part_no=k + 1, variation=j + 1)
                guid, import_error = _import(bridge, result, p.at, track_guid)
                if guid and track_guid is None:
                    track_guid, track_name = guid, SKETCH_PREFIX + stem
                if import_error:
                    warnings.append(f"the sketch rendered but REAPER did not import it "
                                    f"({import_error}); drag {result.wav} onto bar "
                                    f"{p.part.start_bar} by hand")
                part_out = _part_out(p, result, import_error)
                if measure_drift:
                    try:
                        part_out["drift"] = part_drift(result.wav, resolved, p.part,
                                                       separator=separator,
                                                       pitch_tracker=pitch_tracker)
                    except Exception as exc:  # a measurement never fails the render
                        warnings.append(f"couldn't measure how {stem} drifted ({exc})")
                    else:
                        note = _drift_warning(stem, part_out["drift"])
                        if note:
                            warnings.append(note)
                parts_out.append(part_out)
            if parts_out:
                tracks.append({"variation": j + 1, "seed": noise, "track": track_name,
                               "track_guid": track_guid, "parts": parts_out})
        out_takes.append({"lm_seed": lm_seed, "tracks": tracks})

    if unpack and compose_melody:
        warnings.append("unpack lines the vocal up with the sheet's melody, so a take whose tune "
                        "YuE2 wrote is left as rendered")
    elif unpack:
        for take in out_takes:
            for tr in take["tracks"]:
                if not tr["track_guid"]:
                    continue
                label = f"Take #{take['lm_seed']}" + (f" v{tr['variation']}"
                                                      if tr["variation"] > 1 else "")
                try:
                    tr["unpacked"] = _unpack_take(bridge, sheet, label, tr,
                                                  stem_separator=stem_separator,
                                                  pitch_tracker=pitch_tracker,
                                                  warnings=warnings)
                except Exception as exc:  # the take is rendered and on its track either way
                    warnings.append(f"couldn't unpack {label} ({exc}); the raw take is on "
                                    f"{tr['track']}")
                else:
                    tr["track"] = tr["unpacked"]["tracks"]["raw"]["name"]

    head_track = out_takes[0]["tracks"][0]
    head = head_track["parts"][0]
    out = {
        "track": head_track["track"],
        "track_guid": head_track["track_guid"],
        "sections": [s.name for s in chosen],
        "start_bar": parts[0].part.start_bar,
        "start_s": float(parts[0].at["time_s"]),
        "wav": head["wav"],
        "sketch_dir": head["sketch_dir"],
        "render_s": head["render_s"],
        "total_render_s": round(sum(pt["render_s"] for t in out_takes for tr in t["tracks"]
                                    for pt in tr["parts"]), 2),
        "audio_s": head["audio_s"],
        "duration_s": head["duration_s"],
        "truncated": head["truncated"],
        "ending": head["ending"],
        "cot": parts[0].cot,
        "lm_seed": head_track["parts"][0]["lm_seed"],
        "seed": head_track["parts"][0]["seed"],
        "reductions": [r for p in parts for r in p.score.reductions],
        "vocal_shift": parts[0].score.vocal_shift,
        "warnings": warnings,
        "import_error": head["import_error"],
        "parts": [{"sections": p.part.sections, "start_bar": p.part.start_bar,
                   "tempo_bpm": p.part.tempo_bpm, "drift_s": p.part.drift_s} for p in parts],
        "takes": out_takes,
    }
    if compose_melody:
        out["planned_score"] = head.get("planned_score")
    return out


def _score(resolved: LeadSheet, settings: list[SectionSettings], part: ScorePart,
           style_text: str | None, compose: bool, warnings: list[str]) -> _Part:
    sub = part_sheet(resolved, part).model_copy(update={"style": style_text})
    if not compose:  # words with no notes stay out of the lyrics (warned in render_sketch_impl)
        sub = sub.model_copy(update={"sections": [
            sec.model_copy(update={"lyrics": []}) if sec.lyrics and not sec.melody_notes else sec
            for sec in sub.sections]})
    score = export_yue2(sub)
    if not compose:
        errors = check_yue2_abc(score.abc)
        if errors:
            raise ValueError("the score fails YuE2's rules, nothing was rendered: "
                             + "; ".join(errors))
    warnings += score.warnings
    if part.note:
        warnings.append(part.note)
    bpm = round(part.tempo_bpm)  # the score's Q: line
    if bpm != part.tempo_bpm:
        warnings.append(f"YuE2's score rounds {part.tempo_bpm:g} BPM to {bpm} BPM, so the sketch "
                        "drifts slowly against REAPER's grid")
    quarters = sum(st.quarters for st in settings[part.first:part.stop])
    secs = resolved.sections[part.first:part.stop]
    cot = "full" if compose or any(sec.chords for sec in secs) else "melody"
    return _Part(part, score, cot, quarters * 60.0 / bpm + TAIL_S, settings[part.first].meter)


def _sampling(given: YueSampling | dict | None) -> dict | None:
    if given is None:
        return None
    if isinstance(given, YueSampling):
        data = given.model_dump(exclude_none=True)
    else:
        data = YueSampling.model_validate(given).model_dump(exclude_none=True)
    return data or None


def _adapters(given: list[YueAdapter] | list[dict] | None) -> list[dict] | None:
    if not given:
        return None
    items = [a if isinstance(a, YueAdapter) else YueAdapter.model_validate(a) for a in given]
    have = yue2.list_adapters()
    missing = [a.name for a in items if a.name not in have]
    if missing:
        raise ValueError(f"no YuE2 adapter named {', '.join(missing)} in "
                         f"{yue2.adapters_dir()} (have: {', '.join(have) or 'none'})")
    return [a.model_dump() for a in items]


def _import(bridge, result: yue2.RenderResult, at: dict,
            track_guid: str | None) -> tuple[str | None, str | None]:
    """Import one rendered WAV at the part's time: onto the take's track once it exists."""
    params: dict = {"files": [str(result.wav)], "at_s": float(at["time_s"]),
                    "name_prefix": SKETCH_PREFIX}
    if result.truncated:
        params["fade_out_s"] = FADE_OUT_S
    if track_guid:
        params["track"] = track_guid
    imported = bridge.call("import_audio_files", **params)
    done = list(imported.get("imported") or [])
    if not done:
        failed = list(imported.get("failed") or [])
        return None, "; ".join(str(f.get("error")) for f in failed) or "nothing was imported"
    return done[0].get("track_guid") or track_guid, None


def _part_out(p: _Part, result: yue2.RenderResult, import_error: str | None) -> dict:
    if result.truncated:
        ending = (f"YuE2 kept playing past the last bar, so the sketch stops {TAIL_S:g} s after "
                  f"it with a {FADE_OUT_S:g} s fade-out on the REAPER item")
    else:
        ending = "YuE2 ended the sketch on its own"
    out = {"sections": p.part.sections, "start_bar": p.part.start_bar,
           "start_s": float(p.at["time_s"]), "tempo_bpm": p.part.tempo_bpm,
           "wav": str(result.wav), "sketch_dir": str(result.wav.parent),
           "render_s": round(result.render_s, 2), "audio_s": result.audio_s,
           "duration_s": p.duration, "truncated": result.truncated, "ending": ending,
           "lm_seed": result.lm_seed, "seed": result.seed, "import_error": import_error}
    if result.score is not None:
        out["planned_score"] = result.score.read_text(encoding="utf-8")
    return out


def _write_meta(result: yue2.RenderResult, *, label: str, part: _Part, part_no: int,
                variation: int) -> None:
    meta = {"label": label, "sections": part.part.sections, "start_bar": part.part.start_bar,
            "tempo_bpm": part.part.tempo_bpm, "part": part_no, "variation": variation,
            "lm_seed": result.lm_seed, "seed": result.seed, "wav": result.wav.name,
            "replay": result.replay.name if result.replay else None}
    (result.wav.parent / META_NAME).write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _replay(bridge, path: Path, *, seed: int | None, steps: int | None, variations: int,
            install: yue2.Yue2Install | None) -> dict:
    """Re-sing an earlier sketch part from its replay JSON (same performance, new noise or more
    steps) onto a new track at the bar it was sung at."""
    folder = path if path.is_dir() else path.parent
    meta_path = folder / META_NAME
    if not meta_path.is_file():
        raise ValueError(f"{folder} is not an Orpheus sketch folder (it has no {META_NAME})")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    replay = path if path.is_file() else folder / str(meta.get("replay") or "")
    if not replay.is_file():
        raise ValueError(f"no replay JSON in {folder}, so that sketch can't be re-sung")
    install = install or yue2.find_install()
    at = bridge.call("get_bar_time", bar=int(meta["start_bar"]))
    base = seed if seed is not None else secrets.randbelow(2**31 - MAX_VARIATIONS)
    warnings: list[str] = []
    tracks = []
    for j in range(variations):
        noise = base + j
        request = yue2.replay_request(replay, seed=noise, steps=steps)
        stem = f"{_safe(meta['label'])} #{meta['lm_seed']} re-sung #{noise}"
        result = yue2.render(install, request, _new_dir(noise), stem)
        result_meta = {**meta, "seed": result.seed,
                       "replay": result.replay.name if result.replay else None,
                       "wav": result.wav.name, "re_sung_from": str(replay)}
        (result.wav.parent / META_NAME).write_text(json.dumps(result_meta, indent=2),
                                                   encoding="utf-8")
        guid, import_error = _import(bridge, result, at, None)
        if import_error:
            warnings.append(f"the sketch rendered but REAPER did not import it ({import_error}); "
                            f"drag {result.wav} onto bar {meta['start_bar']} by hand")
        tracks.append({"track": SKETCH_PREFIX + stem if guid else None, "track_guid": guid,
                       "wav": str(result.wav), "sketch_dir": str(result.wav.parent),
                       "seed": result.seed, "render_s": round(result.render_s, 2),
                       "truncated": result.truncated, "import_error": import_error})
    return {"replay_of": str(replay), "start_bar": int(meta["start_bar"]),
            "start_s": float(at["time_s"]), "sections": meta.get("sections"),
            "track": tracks[0]["track"], "track_guid": tracks[0]["track_guid"],
            "wav": tracks[0]["wav"], "lm_seed": meta.get("lm_seed"), "seed": tracks[0]["seed"],
            "tracks": tracks, "warnings": warnings}


def _select(sections: list[LeadSheetSection], wanted: list[str] | None) -> tuple[int, int]:
    """All sections, or the first contiguous run whose names match ``wanted`` (any case)."""
    if wanted is None:
        return 0, len(sections)
    if not wanted:
        raise ValueError("name at least one section, or leave sections out to sing them all")
    names = [s.name for s in sections]
    have = [n.casefold() for n in names]
    want = [n.casefold() for n in wanted]
    unknown = [n for n in wanted if n.casefold() not in have]
    if unknown:
        raise ValueError(f"no section named {', '.join(unknown)}; the sheet has: "
                         + ", ".join(names))
    for i in range(len(have) - len(want) + 1):
        if have[i:i + len(want)] == want:
            return i, i + len(want)
    raise ValueError("sections must be a contiguous run in the sheet's order "
                     f"(the sheet has: {', '.join(names)})")


def _grid_warnings(at: dict, bpm: float, meter: tuple[int, int], bar: int) -> list[str]:
    out = []
    here = at.get("bpm")
    if here is not None and abs(float(here) - bpm) > 0.01:
        out.append(f"REAPER's tempo at bar {bar} is {float(here):g} BPM but the sheet's is "
                   f"{bpm:g} BPM: the sketch will not line up with the bars")
    reaper_meter = at.get("meter")
    if reaper_meter and tuple(int(m) for m in reaper_meter) != tuple(meter):
        out.append(f"REAPER's meter at bar {bar} is {reaper_meter[0]}/{reaper_meter[1]} but the "
                   f"sheet is in {meter[0]}/{meter[1]}: the sketch will not line up with the "
                   "bars")
    return out


def _safe(name: str) -> str:
    """A section name as a file name (Windows-safe); it also becomes the track name."""
    cleaned = re.sub(r"\s+", " ", _UNSAFE.sub("-", name)).strip(" .")
    return cleaned[:60] or "sketch"


def _new_dir(seed: int) -> Path:
    base = yue2.sketch_root() / f"{time.strftime('%Y%m%d-%H%M%S')}-{seed}"
    path, n = base, 2
    while path.exists():
        path, n = base.with_name(f"{base.name}-{n}"), n + 1
    return path


# --------------------------------------------------------------------------- #
# align_vocal_take: a sung take onto REAPER's bars, phrase by phrase
# --------------------------------------------------------------------------- #

ALIGNED_SUFFIX = " aligned"
EXTRA_BARS = 4  # bar times fetched past the last sung bar, for a tail that rings on
STILL_OFF_S = 0.15  # an aligned window further off than this is worth a listen
DRIFT_WARN_PCT = 1.0  # render_sketch(measure_drift) warns past this tempo error

Separator = Callable[[Path], tuple[Path, str | None]]
PitchTracker = Callable[[np.ndarray, int], np.ndarray]


def _separate_vocal(path: Path) -> tuple[Path, str | None]:
    """The vocal stem of a whole file (``separate_region``, cached), and its model."""
    from orpheus_mcp.tools.reference import separate_region

    stem = separate_region(str(path), "vocals")
    return Path(stem.stem_path), stem.model_id


def _sketch_meta(path: Path) -> dict | None:
    """render_sketch's sketch.json for this WAV, when ``path`` is one of its takes."""
    meta_path = path.parent / META_NAME
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return meta if isinstance(meta, dict) and meta.get("wav") == path.name else None


def _load_sheet(sheet: LeadSheet | dict | None, sheet_path: str | Path | None) -> LeadSheet:
    if sheet is not None and sheet_path is not None:
        raise ValueError("give lead_sheet or lead_sheet_path, not both")
    if sheet_path is not None:
        p = Path(sheet_path)
        if not p.is_file():
            raise ValueError(f"no lead sheet file at {p}")
        return LeadSheet.model_validate(json.loads(p.read_text(encoding="utf-8")))
    if sheet is None:
        raise ValueError("give the lead_sheet the take sings (or lead_sheet_path to its JSON)")
    return sheet if isinstance(sheet, LeadSheet) else LeadSheet.model_validate(sheet)


@dataclass
class _TakeScore:
    """What a take sings: its file, its sketch.json (if a render_sketch take), the sheet, the
    chosen sections and the steady tempo of its score."""

    path: Path
    meta: dict | None
    sheet: LeadSheet
    settings: list[SectionSettings]
    first: int
    stop: int
    bpm: float
    melody: va.Melody
    warnings: list[str]


def _take_score(file: str | Path, sheet: LeadSheet | dict | None, *,
                lead_sheet_path: str | Path | None, sections: list[str] | None,
                score_bpm: float | None) -> _TakeScore:
    path = Path(file)
    if not path.is_file():
        raise ValueError(f"no audio file at {path}")
    meta = _sketch_meta(path)
    sheet = _load_sheet(sheet, lead_sheet_path)
    resolved, warnings = resolve_lead_sheet(sheet)
    settings = section_settings(resolved)
    wanted = sections if sections is not None else (meta or {}).get("sections")
    first, stop = _select(resolved.sections, wanted)
    if meta and sections is not None and [s.casefold() for s in sections] != [
            str(s).casefold() for s in meta.get("sections") or []]:
        warnings.append(f"this sketch sang {', '.join(meta.get('sections') or [])}; it is "
                        "lined up with the sections given instead, from their first bar")
    if meta and int(meta.get("start_bar") or 0) not in (0, settings[first].start_bar):
        warnings.append(f"the sketch was placed at bar {meta['start_bar']}, but the sheet puts "
                        f"{settings[first].name} at bar {settings[first].start_bar}")
    if score_bpm is not None:
        bpm = float(score_bpm)
    elif meta and meta.get("tempo_bpm"):
        bpm = float(round(float(meta["tempo_bpm"])))  # YuE2's Q: line
    else:
        bpm = float(settings[first].tempo_bpm)
    melody = va.written_melody(sheet, first, stop, bpm=bpm)
    return _TakeScore(path, meta, sheet, settings, first, stop, bpm, melody, warnings)


def _time_map(bridge, melody: va.Melody, settings: list[SectionSettings], first: int,
              stop: int, warnings: list[str], *,
              extra: int = EXTRA_BARS) -> tuple[va.ProjectTimeMap, dict[int, dict]]:
    """REAPER's bar lines from the first sung bar to ``extra`` bars past the last, in one round
    trip, with a warning wherever REAPER's meter differs from the sheet's. Also hands back
    REAPER's answer for each bar, the bar before the first sung one included (where an early
    note's MIDI starts)."""
    lines = list(range(melody.start_bar, melody.start_bar + melody.bars + extra + 1))
    bars = ([melody.start_bar - 1] if melody.start_bar > 1 else []) + lines
    got = bridge.batch([{"fn": "get_bar_time", "params": {"bar": bar}} for bar in bars])
    by_bar = {bar: r for bar, r in zip(bars, got, strict=True)}
    for st in settings[first:stop]:
        meter = by_bar[st.start_bar].get("meter")
        if meter and tuple(int(m) for m in meter) != tuple(st.meter):
            warnings.append(f"REAPER's meter at bar {st.start_bar} is {meter[0]}/{meter[1]} but "
                            f"{st.name} is in {st.meter[0]}/{st.meter[1]}: its bars land on "
                            "REAPER's bar lines with the beats spread evenly between them")
    tmap = va.ProjectTimeMap(
        [va.BarTime(bar, melody.quarters_at_bar(bar), float(by_bar[bar]["time_s"]),
                    float(by_bar[bar]["bpm"])) for bar in lines], bpm=melody.bpm)
    return tmap, by_bar


def _free_path(path: Path) -> Path:
    """``path``, or ``<stem> 2<suffix>`` and so on: an earlier aligned file may be on a REAPER
    track, and REAPER keeps its files open."""
    out, n = path, 2
    while out.exists():
        out, n = path.with_name(f"{path.stem} {n}{path.suffix}"), n + 1
    return out


def _window_out(drift: va.Drift, tmap: va.ProjectTimeMap, origin_s: float) -> dict:
    """An aligned take's 8 s windows: the worst confident one and where it is."""
    return {"windows": len(drift.windows), "confident_windows": len(drift.confident),
            "worst_lag_s": drift.worst.lag_s if drift.worst else None,
            "worst_at_bar": (tmap.bar_at(origin_s + drift.worst.centre_s)
                             if drift.worst else None),
            "median_abs_lag_s": (round(drift.median_abs_lag_s, 3)
                                 if drift.median_abs_lag_s is not None else None)}


def _take_out(drift: va.TakeDrift, warp: va.Warp, melody: va.Melody) -> dict:
    """A raw take against its score: the tempo it usually sang at, and how far ahead and
    behind it got (with the sheet's bar there)."""
    bpm, sung = melody.bpm, drift.sung_bpm
    return {"score_bpm": bpm, "sung_bpm": round(sung, 2) if sung is not None else None,
            "percent_fast": round((sung / bpm - 1.0) * 100.0, 1) if sung is not None else None,
            "early_s": drift.early_s,
            "early_at_bar": melody.bar_at(float(warp.score_of(drift.early_at_s))),
            "late_s": drift.late_s,
            "late_at_bar": melody.bar_at(float(warp.score_of(drift.late_at_s))),
            "worst_lag_s": drift.worst_s}


def align_vocal_take_impl(
    bridge, file: str | Path, sheet: LeadSheet | dict | None = None, *,
    lead_sheet_path: str | Path | None = None, sections: list[str] | None = None,
    vocal_stem: str | Path | None = None, separate: bool | None = None,
    score_bpm: float | None = None, keep_unwritten: bool = False,
    import_to_reaper: bool = False, separator: Separator | None = None,
    pitch_tracker: PitchTracker | None = None, midi: bool = False,
) -> dict:
    """REAPER's bar times first (a closed REAPER fails before the slow work), then the vocal
    (separated, or given), its pitch, the alignment, the aligned WAV and its JSON next to
    ``file``, and the import only when asked. With ``midi``, the notes the aligned take sang
    and how they differ from the written melody; a MIDI track only with the import."""
    aligned = _align_core(
        bridge, file, sheet, lead_sheet_path=lead_sheet_path, sections=sections,
        vocal_stem=vocal_stem, separate=separate, score_bpm=score_bpm,
        keep_unwritten=keep_unwritten, import_to_reaper=import_to_reaper, separator=separator,
        pitch_tracker=pitch_tracker)
    if midi:
        _sung_melody_out(bridge, aligned, write=import_to_reaper)
    return aligned.result


@dataclass
class _Aligned:
    result: dict  # what align_vocal_take returns
    alignment: va.Alignment
    tmap: va.ProjectTimeMap
    melody: va.Melody
    bar_times: dict[int, dict]  # REAPER's get_bar_time for each bar _time_map read
    prefix: str = ""  # the aligned vocal's track name starts with this


def _align_core(
    bridge, file: str | Path, sheet: LeadSheet | dict | None = None, *,
    lead_sheet_path: str | Path | None = None, sections: list[str] | None = None,
    vocal_stem: str | Path | None = None, separate: bool | None = None,
    score_bpm: float | None = None, keep_unwritten: bool = False,
    import_to_reaper: bool = False, separator: Separator | None = None,
    pitch_tracker: PitchTracker | None = None,
) -> _Aligned:
    import soundfile as sf

    score = _take_score(file, sheet, lead_sheet_path=lead_sheet_path, sections=sections,
                        score_bpm=score_bpm)
    path, meta, sheet, bpm, melody = score.path, score.meta, score.sheet, score.bpm, score.melody
    warnings = score.warnings
    if not melody.notes:
        raise ValueError("no melody in the chosen sections to line the take up with")
    tmap, bar_times = _time_map(bridge, melody, score.settings, score.first, score.stop, warnings)

    if vocal_stem is not None:
        stem, source, model = Path(vocal_stem), "given", None
        if not stem.is_file():
            raise ValueError(f"no vocal stem at {stem}")
    elif separate if separate is not None else meta is not None:
        try:
            stem, model = (separator or _separate_vocal)(path)
        except Exception as exc:  # any separation failure gets the way round it
            raise ValueError(f"couldn't separate the vocal ({exc}); pass vocal_stem (a "
                             "separated vocal of this take), or separate=False if the file "
                             "is already a vocal") from exc
        source = "separated"
    else:
        stem, source, model = path, "the file itself", None
    audio, sr = sf.read(str(stem), always_2d=True, dtype="float32")
    pitch = (pitch_tracker or va.pitch_track)(audio, sr)
    alignment = va.align_take(audio, sr, pitch, melody, tmap, keep_unwritten=keep_unwritten)
    if not alignment.placed:
        raise ValueError("found no singing near the written melody to place")

    anchor = float(tmap(0.0)[0])
    before = va.warp_drift(alignment.warp, pitch, va.PITCH_FPS, melody.notes, bpm)
    after = va.measure_drift(alignment.pitch, va.PITCH_FPS,
                             va.placed_notes(melody, tmap, alignment.start_s))
    out_wav = _free_path(path.with_name(f"{path.stem}{ALIGNED_SUFFIX}.wav"))
    sf.write(str(out_wav), alignment.audio.astype(np.float32), sr, subtype="FLOAT")
    sidecar = out_wav.with_suffix(".json")
    sidecar.write_text(json.dumps({
        "file": str(path), "vocal": str(stem), "vocal_source": source, "stem_model": model,
        "sections": [s.name for s in melody.sections], "start_bar": melody.start_bar,
        "score_bpm": bpm, "start_s": alignment.start_s, "sample_rate": sr,
        "pieces": [{"sung_s": [round(p.sung_start_s, 3), round(p.sung_end_s, 3)],
                    "placed_s": round(p.placed_s, 4), "move_s": round(p.move_s, 4),
                    "kept": p.kept, "why": p.why} for p in alignment.pieces],
        "drift_before": _take_out(before, alignment.warp, melody),
        "warp": [[round(float(s), 2), round(float(alignment.warp.score_of(s)), 3)]
                 for s in np.arange(0.0, float(alignment.warp.sung_s[-1]), 1.0)],
        "windows_after": [[w.centre_s, w.lag_s, w.in_tune] for w in after.windows],
    }, indent=1), encoding="utf-8")

    left_out = [p for p in alignment.pieces if not p.kept]
    for why in dict.fromkeys(p.why for p in left_out):
        these = [p for p in left_out if p.why == why]
        where = ", ".join(str(b) for b in sorted({tmap.bar_at(p.placed_s) for p in these}))
        warnings.append(f"{len(these)} piece(s) left out, {sum(p.length_s for p in these):.1f} s "
                        f"in all (around bar {where}): {why}; keep_unwritten=True keeps them")
    if after.worst is not None and abs(after.worst.lag_s) > STILL_OFF_S:
        warnings.append(f"around bar {tmap.bar_at(alignment.start_s + after.worst.centre_s)} the "
                        f"take still sits {after.worst.lag_s:+.2f} s from the melody (it may "
                        "sing other notes there); listen before you use it")

    moves = [p.move_s for p in alignment.placed]
    prefix = SKETCH_PREFIX if meta else ""
    result: dict = {
        "aligned_wav": str(out_wav), "pieces_json": str(sidecar),
        "start_s": alignment.start_s, "start_bar": melody.start_bar, "first_bar_s": anchor,
        "sections": [s.name for s in melody.sections],
        "score_bpm": bpm, "vocal": {"stem": str(stem), "source": source, "model_id": model},
        "pieces": len(alignment.placed), "left_out": len(left_out),
        "move_ms": [round(min(moves) * 1000), round(max(moves) * 1000)],
        "section_moves": va.section_moves(alignment, melody, tmap),
        "drift_before": _take_out(before, alignment.warp, melody),
        "drift_after": _window_out(after, tmap, alignment.start_s),
        "imported": False, "track": None, "track_guid": None, "import_error": None,
        "warnings": warnings,
    }
    if import_to_reaper:
        imported = bridge.call("import_audio_files", files=[str(out_wav)],
                               at_s=float(alignment.start_s), name_prefix=prefix)
        done = list(imported.get("imported") or [])
        if done:
            result.update(imported=True, track=f"{prefix}{out_wav.stem}",
                          track_guid=done[0].get("track_guid"))
        else:
            failed = list(imported.get("failed") or [])
            result["import_error"] = ("; ".join(str(f.get("error")) for f in failed)
                                      or "nothing was imported")
            warnings.append(f"the aligned vocal is written but REAPER did not import it "
                            f"({result['import_error']}); drag {out_wav} onto "
                            f"{alignment.start_s:.3f} s by hand")
    return _Aligned(result, alignment, tmap, melody, bar_times, prefix)


def part_drift(wav: Path, sheet: LeadSheet, part: ScorePart, *,
               separator: Separator | None = None,
               pitch_tracker: PitchTracker | None = None) -> dict:
    """How far one rendered part strayed from its score (the tempo it usually sang at, how
    far ahead and behind it got), measured on its separated vocal; no REAPER needed."""
    import soundfile as sf

    melody = va.written_melody(sheet, part.first, part.stop, bpm=float(round(part.tempo_bpm)))
    if not melody.notes:
        raise ValueError("no melody in this part to measure against")
    stem, _model = (separator or _separate_vocal)(wav)
    audio, sr = sf.read(str(stem), always_2d=True, dtype="float32")
    pitch = (pitch_tracker or va.pitch_track)(audio, sr)
    warp = va.warp_to_score(pitch, va.PITCH_FPS, melody.notes)
    return _take_out(va.warp_drift(warp, pitch, va.PITCH_FPS, melody.notes, melody.bpm), warp,
                     melody)


def _drift_warning(label: str, drift: dict) -> str | None:
    pct, worst = drift.get("percent_fast"), drift.get("worst_lag_s") or 0.0
    if (pct is None or abs(pct) < DRIFT_WARN_PCT) and abs(worst) < 0.25:
        return None
    pace = (f"sung at about {drift['sung_bpm']:g} BPM against the score's "
            f"{drift['score_bpm']:g} ({abs(pct):.1f}% {'fast' if pct > 0 else 'slow'})"
            if pct is not None else "sung off the score's tempo")
    return (f"{label} was {pace}, up to {abs(drift['early_s']):.1f} s early (bar "
            f"{drift['early_at_bar']}) and {drift['late_s']:.1f} s late (bar "
            f"{drift['late_at_bar']}): align_vocal_take puts it on the bars")


# --------------------------------------------------------------------------- #
# The sung melody as MIDI, against the written one (2026-10-28)
# --------------------------------------------------------------------------- #

MIDI_SYNTH = "ReaSynth"  # every REAPER has it, so the sung melody plays when unmuted
MIDI_COLOUR = "#FF5FAF"
MIDI_TRACK_SUFFIX = " · sung melody (MIDI)"
MAX_CHANGES = 50  # changes listed in align_vocal_take's result; its JSON has all of them


@dataclass
class _SungMelody:
    notes: list[tu.BeatNote]  # quarter notes after the first sung bar, by REAPER's own count
    diffs: list[tu.NoteDiff]  # project seconds
    rows: list[tu.SectionMatch]
    at_bar: int  # the bar the MIDI starts from
    midi: list[dict]  # the notes for insert_midi_notes, in beats from ``at_bar``
    cut: int  # notes before the project's first bar, which MIDI can't hold
    bar_q: dict[int, float]  # each read bar line in REAPER's quarters after the first sung bar
    beats: va.ProjectTimeMap  # project seconds -> those quarters


def _sung_melody(aligned: _Aligned) -> _SungMelody:
    """The notes the lined-up take sang (``take_unpack.sung_notes`` on the moved pitch track),
    on REAPER's own quarter notes (its ``qn`` at each bar line, which differ from the sheet's
    where REAPER's meter does), and note by note against the written melody there."""
    a, melody, times = aligned.alignment, aligned.melody, aligned.bar_times
    q0 = float(times[melody.start_bar]["qn"])
    bar_q = {bar: float(r["qn"]) - q0 for bar, r in sorted(times.items())}
    beats = va.ProjectTimeMap([va.BarTime(bar, bar_q[bar], float(r["time_s"]), float(r["bpm"]))
                               for bar, r in sorted(times.items())], bpm=melody.bpm)
    notes = tu.on_the_bars(tu.sung_notes(a.pitch, va.PITCH_FPS, a.audio, a.sr), a.start_s,
                           beats.quarters_at_time)

    on = aligned.tmap(np.array([n.start_s for n in melody.notes]))
    off = aligned.tmap(np.array([n.end_s for n in melody.notes]))
    written = [(next((s.name for s in melody.sections if s.start_s <= n.start_s < s.end_s),
                     melody.sections[-1].name), float(x), float(y), n.pitch)
               for n, x, y in zip(melody.notes, on, off, strict=True)]
    starts = aligned.tmap(np.array([s.start_s for s in melody.sections]))
    sections = [(s.name, float(t)) for s, t in zip(melody.sections, starts, strict=True)]
    diffs = tu.diff_to_written([(n.start_s, n.end_s, n.pitch) for n in notes], written, sections)
    rows = tu.section_counts(diffs, [s.name for s in melody.sections])

    at_bar, shift = melody.start_bar, 0.0
    if notes and min(n.start_beat for n in notes) < 0 and melody.start_bar - 1 in bar_q:
        at_bar, shift = melody.start_bar - 1, -bar_q[melody.start_bar - 1]
    midi, cut = [], 0
    for n in notes:
        start, end = n.start_beat + shift, n.start_beat + n.duration_beats + shift
        if end <= 0.0:
            cut += 1
            continue
        start = max(start, 0.0)
        midi.append({**n.as_midi(), "start_beat": round(start, 4),
                     "duration_beats": round(max(tu.MIN_BEATS, end - start), 4)})
    return _SungMelody(notes, diffs, rows, at_bar, midi, cut, bar_q, beats)


def _bar_beat(sung: _SungMelody, bar_times: dict[int, dict], time_s: float) -> tuple[int, float]:
    """REAPER's bar and beat at a project time, as its ruler counts them (beats from 1, in the
    bar's own beat unit: eighths in 6/8)."""
    q = float(sung.beats.quarters_at_time(time_s)[0])
    bars = sorted(sung.bar_q)
    k = max(0, int(np.searchsorted([sung.bar_q[b] for b in bars], q + 1e-6, side="right")) - 1)
    bar = bars[k]
    unit = int((bar_times[bar].get("meter") or [4, 4])[1])
    return bar, round((q - sung.bar_q[bar]) * unit / 4.0 + 1.0, 2)


def _row_out(row: tu.SectionMatch) -> dict:
    return {"section": row.section, "written_notes": row.written, "same_note": row.same,
            "changed": row.changed, "semitone_off": row.semitone_off,
            "octave_off": row.octave_off, "dropped": row.dropped, "added": row.added,
            "ornaments": row.ornaments, "same_share": round(row.same_share, 2)}


def _change_out(sung: _SungMelody, bar_times: dict[int, dict], d: tu.NoteDiff) -> dict:
    bar, beat = _bar_beat(sung, bar_times, d.start_s)
    out: dict = {"change": d.kind, "bar": bar, "beat": beat,
                 "written": tu.note_name(d.written) if d.written is not None else None,
                 "sung": tu.note_name(d.sung) if d.sung is not None else None}
    if d.kind == "changed":
        out["semitones"] = d.interval
    out["section"] = d.section
    return out


def _new_midi_track(bridge, name: str) -> str:
    """A new track for sung notes, with ReaSynth so they play when it's unmuted."""
    guid = str(bridge.call("create_track", name=name)["guid"])
    bridge.call("add_fx_by_name", track=guid, name=MIDI_SYNTH)
    return guid


def _sung_melody_out(bridge, aligned: _Aligned, *, write: bool) -> None:
    """``align_vocal_take(midi=True)``: the sung notes and how they differ from the written
    melody into the result and the pieces JSON (every note and change), and with ``write`` a
    new muted MIDI track under the aligned vocal."""
    res, warnings = aligned.result, aligned.result["warnings"]
    sung = _sung_melody(aligned)
    times = aligned.bar_times
    changes = [_change_out(sung, times, d) for d in sung.diffs
               if d.kind not in ("same", "ornament")]
    pitches = [n.pitch for n in sung.notes]
    out: dict = {"notes": len(sung.notes),
                 "range": ([tu.note_name(min(pitches)), tu.note_name(max(pitches))]
                           if pitches else None),
                 "at_bar": sung.at_bar, "changes": changes[:MAX_CHANGES],
                 "changes_total": len(changes), "imported": False, "track": None,
                 "track_guid": None, "import_error": None}
    res["sung_melody"] = out
    res["sung_vs_written"] = [_row_out(r) for r in sung.rows]

    sidecar = Path(res["pieces_json"])
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    data["sung_melody"] = {
        "at_bar": sung.at_bar,
        "notes": [{**n.as_midi(), "start_s": n.start_s, "end_s": n.end_s} for n in sung.notes],
        "changes": changes, "sung_vs_written": res["sung_vs_written"]}
    sidecar.write_text(json.dumps(data, indent=1), encoding="utf-8")

    if len(changes) > MAX_CHANGES:
        warnings.append(f"the take differs from the written melody in {len(changes)} places; "
                        f"the first {MAX_CHANGES} are listed, all are in {sidecar.name}")
    if sung.cut:
        warnings.append(f"{sung.cut} sung note(s) before the project's first bar can't go in "
                        "the MIDI")
    if not write:
        return
    if not sung.midi:
        warnings.append("no sung notes were found, so no MIDI track was made")
        return
    name = f"{aligned.prefix}{Path(res['aligned_wav']).stem}{MIDI_TRACK_SUFFIX}"
    try:
        guid = _new_midi_track(bridge, name)
        out.update(track=name, track_guid=guid)
        _write_notes(bridge, guid, sung.midi, at_bar=sung.at_bar)
        bridge.call("set_track_color", track=guid, color=MIDI_COLOUR)
        bridge.call("set_track_params", track=guid, mute=True)
    except Exception as exc:  # the notes are in the JSON either way
        out["import_error"] = str(exc)
        warnings.append(f"REAPER did not take the sung melody's MIDI ({exc}); every note is in "
                        f"{sidecar} under sung_melody")
    else:
        out["imported"] = True


# --------------------------------------------------------------------------- #
# unpack: a take as tracks the owner can see and edit (2026-10-28)
# --------------------------------------------------------------------------- #

UNPACK_STEMS = ("drums", "bass", "guitar", "piano", "other")  # beside the vocal, in this order
UNPACK_COLOURS = {"folder": "#8CE600", "vocal": "#FF2D95", "midi": MIDI_COLOUR, "raw": "#B6FF00",
                  "drums": "#FFB27A", "bass": "#C4A3FF", "guitar": "#FFD97A",
                  "piano": "#8CC8FF", "other": "#B8F5D8"}
EFFECT_COLOURS = {"wide": "#FF85C0", "filtered": "#FFE600"}
OTHER_STEM_COLOUR = "#D0D0D0"

StemSeparator = Callable[[Path], tuple[dict[str, Path], str | None]]


def _separate_stems(path: Path) -> tuple[dict[str, Path], str | None]:
    """Every stem of a whole take from the rank-1 vocal separator, in one pass (BS-Roformer-SW
    gives six on a free GPU), moved next to the take as ``stems/<take> - <stem>.flac``."""
    import shutil

    from orpheus_mcp.analysis import cachefs
    from orpheus_mcp.analysis.separation import separate_region as separate_core
    from orpheus_mcp.tools.reference import _resolve_separator_entry

    entry = _resolve_separator_entry("vocals", None)
    stems = separate_core(cachefs.decode(str(path)), entry, None)
    out_dir = path.parent / "stems"
    out_dir.mkdir(exist_ok=True)
    out: dict[str, Path] = {}
    for target, res in stems.items():
        src = Path(res.stem_path)
        dest = out_dir / f"{path.stem} - {target}{src.suffix}"
        shutil.move(str(src), str(dest))
        out[target] = dest
    if "vocals" not in out:
        raise ValueError(f"{entry.id} gave no vocal stem")
    return out, entry.id


def _name_picker(bridge) -> Callable[[str], str]:
    """A track name no track has yet: ``name``, else ``name (2)`` and so on (the bridge finds
    tracks by name, so two can't share one)."""
    taken = {t["name"] for t in bridge.call("list_tracks")}

    def free(name: str) -> str:
        out, n = name, 2
        while out in taken:
            out, n = f"{name} ({n})", n + 1
        taken.add(out)
        return out

    return free


def _written_by_section(melody: va.Melody) -> list[tuple[str, float, float, int]]:
    """The written notes as (section, start, end, pitch) in quarters after the first sung bar."""
    qps = melody.bpm / 60.0
    out = []
    for n in melody.notes:
        sec = next((s.name for s in melody.sections if s.start_s <= n.start_s < s.end_s),
                   melody.sections[-1].name)
        out.append((sec, n.start_s * qps, n.end_s * qps, n.pitch))
    return out


def _unpack_take(bridge, sheet: LeadSheet, label: str, track: dict, *,
                 stem_separator: StemSeparator | None, pitch_tracker: PitchTracker | None,
                 warnings: list[str]) -> dict:
    """One take's track, unpacked. Each part is separated once; its vocal goes on REAPER's bars
    (the one track left playing), the melody it sang becomes MIDI, regions mark where the voice's
    own effects change, and every stem that plays gets a track in YuE2's timing (where the raw
    take sits). Then the raw take is renamed, everything but the lined-up vocal is muted, and
    the lot goes in a folder."""
    import soundfile as sf

    free = _name_picker(bridge)
    names = {"vocal": free(f"{label} · vocal on the bars"),
             "midi": free(f"{label} · sung melody (MIDI)"),
             "raw": free(f"{label} · raw mix (YuE2)")}
    guids: dict[str, str] = {}
    played: set[str] = set()
    quiet: dict[str, float] = {}  # stems that never played: their peak dB
    effects: list[dict] = []
    compare: list[dict] = []
    parts: list[dict] = []
    model: str | None = None

    def place(role: str, wav: Path, at_s: float) -> None:
        params: dict = {"files": [str(wav)], "at_s": float(at_s)}
        if role in guids:
            params["track"] = guids[role]
        got = bridge.call("import_audio_files", **params)
        done = list(got.get("imported") or [])
        if not done:
            why = "; ".join(str(f.get("error")) for f in got.get("failed") or [])
            raise ValueError(f"REAPER did not import {wav.name} ({why or 'nothing imported'})")
        if role not in guids:
            guids[role] = done[0]["track_guid"]
            bridge.call("set_track_params", track=guids[role], name=names[role])

    for part in track["parts"]:
        wav = Path(part["wav"])
        stems, model = (stem_separator or _separate_stems)(wav)
        aligned = _align_core(bridge, wav, sheet, sections=part["sections"],
                              vocal_stem=stems["vocals"], pitch_tracker=pitch_tracker)
        res, a = aligned.result, aligned.alignment
        warnings += [f"{label}: {w}" for w in res["warnings"]]
        place("vocal", Path(res["aligned_wav"]), a.start_s)

        sung = _sung_melody(aligned)
        if "midi" not in guids:
            guids["midi"] = _new_midi_track(bridge, names["midi"])
        if sung.midi:
            _write_notes(bridge, guids["midi"], sung.midi, at_bar=sung.at_bar)
        if sung.cut:
            warnings.append(f"{label}: {sung.cut} sung note(s) before the project's first bar "
                            "can't go in the MIDI")
        compare += [_row_out(row) for row in sung.rows]

        for fx in tu.voice_effects(a.audio, a.sr, a.pitch, va.PITCH_FPS):
            s0, s1 = a.start_s + fx.start_s, a.start_s + fx.end_s
            bridge.call("add_region", name=f"{label}: {fx.label}", start_s=s0, end_s=s1,
                        color=EFFECT_COLOURS[fx.kind])
            effects.append({"kind": fx.kind, "label": fx.label, "start_s": round(s0, 2),
                            "end_s": round(s1, 2),
                            "bars": [aligned.tmap.bar_at(s0), aligned.tmap.bar_at(s1)]})

        band = [t for t in UNPACK_STEMS if t in stems]
        band += sorted(set(stems) - set(UNPACK_STEMS) - {"vocals"})
        for target in band:
            audio, sr = sf.read(str(stems[target]), always_2d=True, dtype="float32")
            level = tu.stem_level(audio, sr)
            if level.empty:
                quiet[target] = min(quiet.get(target, 0.0), level.peak_db)
                continue
            played.add(target)
            if target not in names:
                names[target] = free(f"{label} · {target} (YuE2 timing)")
            place(target, stems[target], float(part["start_s"]))
        parts.append({"sections": part["sections"], "aligned_wav": res["aligned_wav"],
                      "pieces": res["pieces"], "left_out": res["left_out"],
                      "drift_before": res["drift_before"], "drift_after": res["drift_after"],
                      "sung_notes": len(sung.midi)})

    guids["raw"] = track["track_guid"]
    bridge.call("set_track_params", track=guids["raw"], name=names["raw"])
    order = ["vocal", "midi", "raw"] + [t for t in list(UNPACK_STEMS) + sorted(played)
                                        if t in guids and t not in ("vocal", "midi", "raw")]
    order = list(dict.fromkeys(order))
    for role in order:
        bridge.call("set_track_params", track=guids[role], mute=role != "vocal")
        bridge.call("set_track_color", track=guids[role],
                    color=UNPACK_COLOURS.get(role, OTHER_STEM_COLOUR))
    folder = bridge.call("make_folder", name=free(f"{label} (YuE2)"),
                         tracks=[guids[r] for r in order], color=UNPACK_COLOURS["folder"])
    empty = sorted(t for t in quiet if t not in played)
    if empty:
        warnings.append(f"{label} has no {' or '.join(empty)} (those stems stay under "
                        f"{tu.EMPTY_PEAK_DB:g} dBFS), so they get no track")
    return {"folder": folder["name"], "folder_guid": folder["track_guid"],
            "tracks": {role: {"name": names[role], "track_guid": guids[role],
                              "muted": role != "vocal"} for role in order},
            "empty_stems": empty, "stem_model": model, "effects": effects,
            "sung_vs_written": compare, "parts": parts}


# --------------------------------------------------------------------------- #
# resing_section: one section re-sung in the take's voice and spliced in (2026-10-28)
# --------------------------------------------------------------------------- #

SOURCE_MARGIN_S = 0.15  # the take's own codes stop this far (score time) before the section
MIN_SOURCE_S = 1.0  # less of the take than this to continue from, and it's sung fresh


def _not_ready(resolved: LeadSheet, sec: LeadSheetSection, warnings: list[str]) -> list[str]:
    """Why a section's words would land on the wrong notes: its syllables spell other words
    than its lyrics (lines rewritten, notes not), or it has more or fewer syllables than notes."""
    from orpheus_mcp.notation import lyric_fit as lf

    problems = []
    if lf.syllable_words(sec.syllables or "") != [w for ln in sec.lyrics for w in lf.words(ln)]:
        problems.append("its syllables spell other words than its lyrics (the lines were "
                        "rewritten, the notes weren't): run fit_lyrics and put its melody and "
                        "syllables in the sheet first")
    problems += [w.split(": ", 1)[1] for w in warnings
                 if w.startswith(f"{sec.name}: ") and ("notes but" in w or "runs past" in w)]
    return problems


def _take_warp(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """A take's own warp (sung seconds, score seconds) from the aligned file's JSON beside it
    (render_sketch's unpack and align_vocal_take write one), when there is one."""
    for cand in sorted(path.parent.glob(f"{path.stem}{ALIGNED_SUFFIX}*.json"), reverse=True):
        try:
            data = json.loads(cand.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if Path(str(data.get("file", ""))).name == path.name and data.get("warp"):
            pairs = np.array(data["warp"], dtype=float)
            return pairs[:, 0], pairs[:, 1]
    return None


def resing_section_impl(
    bridge, sheet: LeadSheet, section: str, take: str | Path, *, vocal_track: str,
    midi_track: str | None = None, seed: int | None = None, check_fit: bool = True,
    install: yue2.Yue2Install | None = None, separator: Separator | None = None,
    pitch_tracker: PitchTracker | None = None,
) -> dict:
    """Checks first (the take, the section, its fit), then where the section starts in the
    take as sung, one continuation render, its vocal lined up, the splice into
    ``vocal_track``'s item (one undo step), and the sung MIDI updated for the section."""
    import soundfile as sf

    path = Path(take)
    meta = _sketch_meta(path)
    if meta is None:
        raise ValueError(f"{path} isn't a render_sketch take (no sketch.json beside it)")
    resolved, warnings = resolve_lead_sheet(sheet)
    settings = section_settings(resolved)
    names = [s.name for s in resolved.sections]
    sung = [str(s) for s in meta.get("sections") or []]
    target = next((n for n in sung if n.casefold() == section.casefold()), None)
    if target is None:
        raise ValueError(f"{path.name} sang {', '.join(sung)}, not {section}")
    if any(n not in names for n in sung):
        raise ValueError("the sheet has no section named "
                         + ", ".join(n for n in sung if n not in names))
    first, t_idx = names.index(sung[0]), names.index(target)
    sec = resolved.sections[t_idx]
    if not sec.melody_notes:
        raise ValueError(f"{target} has no melody to sing")
    if check_fit:
        problems = _not_ready(resolved, sec, warnings)
        if problems:
            raise ValueError(f"{target} isn't ready to sing: " + "; ".join(problems)
                             + " (check_fit=False sings it anyway)")
    score_parts = split_parts(resolved, first, t_idx + 1)
    if len(score_parts) != 1:
        raise ValueError(f"the sheet changes tempo between {sung[0]} and {target}, so the take "
                         "can't be continued across it; re-sing a section of one tempo")
    if not bridge.call("get_track_items", track=vocal_track)["items"]:
        raise ValueError(f"{vocal_track} has no items to splice into")

    replay = path.parent / str(meta.get("replay") or "")
    tokens, style = None, resolved.style
    if replay.is_file():
        data = json.loads(replay.read_text(encoding="utf-8"))
        tokens = str(data.get("semantic_tokens") or "") or None
        style = data.get("style") or style
    lm_seed = int(seed if seed is not None else meta.get("lm_seed") or 0)
    noise = int(meta.get("seed") or lm_seed)
    bpm = float(round(score_parts[0].tempo_bpm))

    melody = va.written_melody(sheet, first, t_idx + 1, bpm=bpm)
    span = next(s for s in melody.sections if s.name == target)
    first_note = min(n.start_s for n in melody.notes if span.start_s <= n.start_s < span.end_s)
    score_cut = max(0.0, min(span.start_s, first_note) - SOURCE_MARGIN_S)
    sung_cut = 0.0
    if t_idx > first and tokens:
        warp = _take_warp(path)
        if warp is None:  # the take has never been lined up: do it now (it writes the JSON)
            done = _align_core(bridge, path, sheet, sections=sung, separator=separator,
                               pitch_tracker=pitch_tracker)
            warp = (done.alignment.warp.sung_s,
                    done.alignment.warp.score_of(done.alignment.warp.sung_s))
        sung_cut = float(np.interp(score_cut, warp[1], warp[0]))
    continued = sung_cut >= MIN_SOURCE_S
    if not continued:
        warnings.append(f"{target} is the first thing {path.name} sang (or it has no replay "
                        "codes), so there's nothing of the take to continue from: it's sung "
                        "fresh with the take's seeds, and the voice may differ")

    part = _score(resolved, settings, score_parts[0], style, False, warnings)
    rest_s = span.end_s - (score_cut if continued else 0.0)
    request = yue2.build_request(
        style=style or "", lyrics=part.score.lyrics, abc=part.score.abc, cot=part.cot,
        duration=(sung_cut if continued else 0.0) + rest_s + TAIL_S, lm_seed=lm_seed,
        seed=noise, source_tokens=tokens if continued else None, source_start=0.0,
        source_end=sung_cut if continued else None)
    install = install or yue2.find_install()
    label = f"{target} re-sung"
    result = yue2.render(install, request, _new_dir(lm_seed), f"{_safe(label)} #{lm_seed}")
    (result.wav.parent / META_NAME).write_text(json.dumps({
        "label": label, "sections": names[first:t_idx + 1],
        "start_bar": settings[first].start_bar, "tempo_bpm": score_parts[0].tempo_bpm,
        "part": 1, "variation": 1, "lm_seed": result.lm_seed, "seed": result.seed,
        "wav": result.wav.name, "replay": result.replay.name if result.replay else None,
        "resung_from": str(path), "continued_from_s": round(sung_cut, 3) if continued else None,
    }, indent=2), encoding="utf-8")

    new = _align_core(bridge, result.wav, sheet, sections=names[first:t_idx + 1],
                      separator=separator, pitch_tracker=pitch_tracker)
    warnings += new.result["warnings"]
    st = settings[t_idx]
    start_s = float(new.tmap.time_at_quarters(new.melody.quarters_at_bar(st.start_bar))[0])
    end_s = float(new.tmap.time_at_quarters(
        new.melody.quarters_at_bar(st.start_bar + st.bars))[0])
    items = [it for it in bridge.call("get_track_items", track=vocal_track)["items"]
             if not it.get("midi") and it.get("file")]

    def overlap(it: dict) -> float:
        return min(end_s, it["position_s"] + it["length_s"]) - max(start_s, it["position_s"])

    item = max(items, key=overlap, default=None)
    if item is None or overlap(item) <= 0:
        raise ValueError(f"no audio item on {vocal_track} plays bars {st.start_bar}-"
                         f"{st.start_bar + st.bars - 1}; the re-sung take is at {result.wav}")
    old, old_sr = sf.read(str(item["file"]), always_2d=True, dtype="float64")
    fresh, sr = new.alignment.audio, new.alignment.sr
    if sr != old_sr:
        import librosa

        fresh = np.stack([librosa.resample(fresh[:, c], orig_sr=sr, target_sr=old_sr)
                          for c in range(fresh.shape[1])], axis=1)
    old_start = item["position_s"] - item.get("start_offset_s", 0.0)
    # the new section may ring on past where the old file stops (a last section): room for it
    need = int(np.ceil((max(end_s + tu.SPLICE_BEFORE_S,
                            new.alignment.start_s + len(fresh) / old_sr) - old_start) * old_sr))
    longer = need > len(old)
    if longer:
        old = np.concatenate([old, np.zeros((need - len(old), old.shape[1]))])
    spliced, cut_a, cut_b = tu.splice(old, fresh, old_sr, old_start_s=old_start,
                                      new_start_s=new.alignment.start_s, start_s=start_s,
                                      end_s=end_s)
    src = Path(str(item["file"]))
    out_wav = _free_path(src.with_name(f"{src.stem} - {_safe(target)} re-sung.wav"))
    sf.write(str(out_wav), spliced.astype(np.float32), old_sr, subtype="FLOAT")
    params: dict = {"track": vocal_track, "item_index": int(item["index"]), "file": str(out_wav)}
    if longer:
        params["length_s"] = len(spliced) / old_sr - item.get("start_offset_s", 0.0)
    swapped = bridge.call("replace_item_source", **params)

    # the sung melody between the cuts, on REAPER's own quarter notes (as the unpack writes it)
    sang = _sung_melody(new)
    qa, qb = (float(x) for x in sang.beats.quarters_at_time(np.array([cut_a, cut_b])))
    mine = [n for n in sang.notes if cut_a <= n.start_s < cut_b]
    rows = tu.section_counts([d for d in sang.diffs if d.section == target], [target])
    midi_written = None
    if midi_track:
        origin = float(new.bar_times[new.melody.start_bar]["qn"])
        old_notes = bridge.call("get_track_midi", track=midi_track).get("notes") or []
        keep = [{"pitch": int(n["pitch"]), "start_beat": float(n["start_beat"]),
                 "duration_beats": float(n["duration_beats"]),
                 "velocity": int(n.get("velocity") or 90)} for n in old_notes
                if not origin + qa <= float(n["start_beat"]) < origin + qb]
        add = [{**n.as_midi(), "start_beat": round(origin + n.start_beat, 4)} for n in mine]
        bridge.call("clear_track_midi", track=midi_track)
        _write_notes(bridge, midi_track, sorted(keep + add, key=lambda x: x["start_beat"]),
                     at_bar=1)
        midi_written = len(add)

    return {
        "section": target, "take": str(path), "continued": continued,
        "continued_from_s": round(sung_cut, 3) if continued else None,
        "render": {"wav": str(result.wav), "render_s": round(result.render_s, 2),
                   "audio_s": result.audio_s, "lm_seed": result.lm_seed, "seed": result.seed},
        "aligned_wav": new.result["aligned_wav"],
        "splice": {"track": vocal_track, "file": str(out_wav), "old_file": swapped["old_file"],
                   "cut_s": [cut_a, cut_b],
                   "cut_bars": [new.tmap.bar_at(cut_a), new.tmap.bar_at(cut_b)]},
        "sung_vs_written": [_row_out(r) for r in rows],
        "drift_after": new.result["drift_after"], "midi_notes_written": midi_written,
        "warnings": warnings,
    }


# --------------------------------------------------------------------------- #
# align_stem_take: a band stem onto REAPER's bars with stretch markers (2026-10-28)
# --------------------------------------------------------------------------- #

STEM_TIMINGS = ("auto", "vocal", "beats")
STRETCH_NAME = "stretch"  # '<take> stretch.json': the fit and every marker
SLOW_ROOM = 1.25  # bar times are read far enough to cover the take played this much slower
MIN_NOTES = 4  # sung notes the vocal needs before it can place a stem
BEAT_WORST_MS = 60.0  # a stretched beat further off than this is worth a listen
MOVED_WARN_S = 0.002  # REAPER moving a marker further than this on its own is reported
_AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg", ".aif", ".aiff")


def _take_stems(path: Path) -> dict[str, Path]:
    """The stems unpack (or an earlier run) separated from a take: ``stems/<take> - <stem>``."""
    folder = path.parent / "stems"
    if not folder.is_dir():
        return {}
    prefix = f"{path.stem} - "
    return {f.stem[len(prefix):]: f for f in sorted(folder.iterdir())
            if f.is_file() and f.name.startswith(prefix) and f.suffix.lower() in _AUDIO_EXTS}


def _stem_role(path: Path) -> str:
    """A stem file's role: what follows the last ' - ' in its name, else its name."""
    return path.stem.rsplit(" - ", 1)[-1].strip() or path.stem


def _take_label(path: Path, meta: dict | None) -> str:
    """'Take #<seed>' as unpack names a take (with its variation, and its part past the first),
    or the file's name for a take that isn't a sketch."""
    if not meta or meta.get("lm_seed") is None:
        return path.stem
    label = f"Take #{meta['lm_seed']}"
    if int(meta.get("variation") or 1) > 1:
        label += f" v{meta['variation']}"
    if int(meta.get("part") or 1) > 1:
        label += f" part {meta['part']}"
    return label


def _from_project_start(marks: list) -> tuple[list, float]:
    """Markers for a stem whose start would play before the project's: the source moment that
    plays at 0 s becomes the first marker and the take's start offset."""
    from orpheus_mcp.analysis import stem_stretch as ss

    src = float(np.interp(0.0, [m.pos_s for m in marks], [m.src_s for m in marks]))
    return [ss.Marker(round(src, 6), 0.0)] + [m for m in marks if m.pos_s > 0.0], src


def align_stem_take_impl(
    bridge, file: str | Path, sheet: LeadSheet | dict | None = None, *,
    lead_sheet_path: str | Path | None = None, sections: list[str] | None = None,
    stems: list[str] | None = None, vocal_stem: str | Path | None = None,
    timing: str = "auto", score_bpm: float | None = None,
    stem_separator: StemSeparator | None = None, pitch_tracker: PitchTracker | None = None,
) -> dict:
    """The sheet and REAPER's bar times first (a closed REAPER fails before the slow work),
    then the stems (separated once if the take has none yet), the vocal's notes and the onsets,
    one fit for every stem (they were rendered together, so they stay together), and per stem a
    new track at its first marker carrying its stretch markers; then one folder."""
    import soundfile as sf

    from orpheus_mcp.analysis import stem_stretch as ss
    from orpheus_mcp.analysis import take_unpack as tu

    if timing not in STEM_TIMINGS:
        raise ValueError(f"timing must be one of {', '.join(STEM_TIMINGS)}")
    if stems is not None and not stems:
        raise ValueError("name at least one stem, or leave stems out to stretch every stem")
    score = _take_score(file, sheet, lead_sheet_path=lead_sheet_path, sections=sections,
                        score_bpm=score_bpm)
    path, meta, melody, bpm, warnings = (score.path, score.meta, score.melody, score.bpm,
                                         score.warnings)
    if timing == "vocal" and not melody.notes:
        raise ValueError("timing='vocal' needs a melody in the chosen sections; "
                         "timing='beats' follows the take's beats instead")
    use_vocal = timing == "vocal" or (timing == "auto" and bool(melody.notes))
    files: dict[str, Path] = {}
    names: list[str] = []
    for entry in stems or []:
        p = Path(entry)
        if p.is_file():
            role, n = _stem_role(p), 2
            key = role
            while key in files:
                key, n = f"{role} {n}", n + 1
            files[key] = p
        elif "/" in entry or "\\" in entry or p.suffix.lower() in _AUDIO_EXTS:
            raise ValueError(f"no stem file at {p}")
        else:
            names.append(entry)
    if vocal_stem is not None and not Path(vocal_stem).is_file():
        raise ValueError(f"no vocal stem at {vocal_stem}")

    source_s = float(sf.info(str(path)).duration)
    extra = EXTRA_BARS
    while melody.quarters_at_bar(melody.start_bar + melody.bars + extra) < (
            source_s * bpm / 60.0 * SLOW_ROOM):
        extra += 1
    tmap, _ = _time_map(bridge, melody, score.settings, score.first, score.stop, warnings,
                        extra=extra)
    bar_q = np.array([melody.quarters_at_bar(b) for b in tmap.bars])
    unit_at: dict[int, float] = {}  # each bar's beat unit in quarters, by the sheet's meter
    for st in score.settings[score.first:score.stop]:
        for bar in range(st.start_bar, st.start_bar + st.bars):
            unit_at[bar] = 4.0 / st.meter[1]
    last_unit = 4.0 / score.settings[score.stop - 1].meter[1]
    grid = ss.BeatGrid(bar_q, np.array([unit_at.get(b, last_unit) for b in tmap.bars[:-1]]))

    have = _take_stems(path)
    separated, model = False, None
    if not have and (stems is None or names or (use_vocal and vocal_stem is None)):
        try:
            have, model = (stem_separator or _separate_stems)(path)
        except Exception as exc:  # any separation failure gets the way round it
            raise ValueError(f"couldn't separate the take's stems ({exc}); pass stems (this "
                             "take's stem files) and vocal_stem, or timing='beats'") from exc
        separated = True
    lookup = {k.casefold(): k for k in have}
    for name in names:
        found = lookup.get(name.casefold())
        if found is None:
            raise ValueError(f"no {name} stem for this take (it has: "
                             f"{', '.join(sorted(have)) or 'none'})")
        files[found] = have[found]
    if stems is None:
        order = [t for t in UNPACK_STEMS if t in have]
        files = {t: have[t] for t in order + sorted(set(have) - set(order) - {"vocals"})}
    if not files:
        raise ValueError("the take has no stems to stretch")

    playing: dict[str, tuple[Path, float]] = {}
    skipped: list[dict] = []
    for role, f in files.items():
        audio, sr = sf.read(str(f), always_2d=True, dtype="float32")
        level = tu.stem_level(audio, sr)
        if level.empty:
            skipped.append({"stem": role, "why": "silent" if level.peak_db <= -100.0
                            else f"empty (peaks at {level.peak_db:g} dBFS)"})
            continue
        playing[role] = (f, len(audio) / sr)
    if not playing:
        raise ValueError("every stem chosen is empty (under "
                         f"{tu.EMPTY_PEAK_DB:g} dBFS), so there is nothing to stretch")

    # the beats come from the drums when the take has some that play, else from the mix
    beat_from, beat_file = "the mix", path
    drums = files.get("drums") or have.get("drums")
    if drums is not None and ("drums" in playing or "drums" not in files):
        audio, sr = sf.read(str(drums), always_2d=True, dtype="float32")
        if not tu.stem_level(audio, sr).empty:
            beat_from, beat_file = "drums", drums
    audio_b, sr_b = sf.read(str(beat_file), always_2d=True, dtype="float32")
    envelope = ss.onset_envelope(audio_b, sr_b)
    onsets = ss.onset_times(envelope)
    beat_len = len(audio_b) / sr_b

    anchors = None
    if use_vocal:
        vstem = Path(vocal_stem) if vocal_stem is not None else have.get("vocals")
        if vstem is None:
            raise ValueError("no vocal for this take to follow; pass vocal_stem, or "
                             "timing='beats'")
        audio, sr = sf.read(str(vstem), always_2d=True, dtype="float32")
        pitch = (pitch_tracker or va.pitch_track)(audio, sr)
        anchors = ss.vocal_anchors(va.warp_to_score(pitch, va.PITCH_FPS, melody.notes), pitch,
                                   va.PITCH_FPS, melody)
        if len(anchors) < MIN_NOTES:
            if timing == "vocal":
                raise ValueError(f"the vocal sings only {len(anchors)} written notes clearly, "
                                 "too few to follow; try timing='beats'")
            warnings.append(f"the vocal sings only {len(anchors)} written notes clearly, so the "
                            "beats are counted from the take's start instead")
            anchors = None
    if anchors is None:
        warnings.append(f"with no melody to follow, the beats of {beat_from} are counted from "
                        f"the take's start as bar {melody.start_bar}'s first beat: listen to "
                        "the first bars")
    followed = ss.follow_take(
        bar_q, bpm=bpm, vocal=anchors, onsets=None if timing == "vocal" else onsets,
        beats=ss.beat_times(envelope, bpm) if anchors is None else None,
        envelope=ss.onset_envelope(audio_b, sr_b, low=True) if anchors is None else None,
        grid=grid)
    fit = followed.fit
    if use_vocal and anchors is not None and followed.timing == "vocal" and timing == "auto":
        warnings.append(f"too few of {beat_from}'s onsets fall on the beats, so the vocal alone "
                        "places the stems")

    free = _name_picker(bridge)
    label = _take_label(path, meta)
    out_stems: list[dict] = []
    record: list[dict] = []
    failed: list[str] = []
    check_marks = None
    for role, (f, length_s) in playing.items():
        marks = ss.stretch_markers(fit, tmap.time_at_quarters, length_s)
        offset = None
        if marks[0].pos_s < 0.0:
            marks, offset = _from_project_start(marks)
            warnings.append(f"the start of {role} would play before the project starts, so it "
                            f"is trimmed by {offset:.3f} s")
        name = free(f"{label} · {role} on the bars")
        got = bridge.call("import_audio_files", files=[str(f)], at_s=marks[0].pos_s)
        done = list(got.get("imported") or [])
        if not done:
            why = "; ".join(str(x.get("error")) for x in got.get("failed") or [])
            failed.append(f"{f.name}: {why or 'nothing imported'}")
            warnings.append(f"REAPER did not import {f.name} ({why or 'nothing imported'}), so "
                            f"{role} is left out")
            continue
        guid = done[0]["track_guid"]
        bridge.call("set_track_params", track=guid, name=name)
        bridge.call("set_track_color", track=guid,
                    color=UNPACK_COLOURS.get(role, OTHER_STEM_COLOUR))
        res = bridge.call("set_stretch_markers", track=guid, item=1,
                          markers=[{"src_s": m.src_s, "pos_s": m.pos_s} for m in marks],
                          position_s=marks[0].pos_s, length_s=marks[-1].pos_s - marks[0].pos_s,
                          start_offset_s=offset)
        moved = res.get("readback_moved_s")
        if res.get("refused") or moved is None or moved > MOVED_WARN_S:
            warnings.append(f"REAPER kept {res.get('stretch_markers')} of {len(marks)} stretch "
                            f"markers on {name} as asked (furthest moved: {moved} s); look at "
                            "the item before you use it")
        out_stems.append({"stem": role, "file": str(f), "track": name, "track_guid": guid,
                          "markers": int(res.get("markers_set") or 0),
                          "start_s": round(float(res["position_s"]), 4),
                          "length_s": round(float(res["length_s"]), 4)})
        record.append({"stem": role, "file": str(f), "track": name,
                       "markers": [[m.src_s, m.pos_s] for m in marks]})
        if f == beat_file:
            check_marks = marks
    if not out_stems:
        raise ValueError("REAPER imported none of the stems: " + "; ".join(failed))
    folder = None
    if len(out_stems) > 1:
        folder = bridge.call("make_folder", name=free(f"{label} · stems on the bars"),
                             tracks=[s["track_guid"] for s in out_stems],
                             color=UNPACK_COLOURS["folder"])["name"]

    if check_marks is None:  # the mix: where it would play stretched the same way
        check_marks = ss.stretch_markers(fit, tmap.time_at_quarters, beat_len)
    check = ss.check_beats(onsets, check_marks, tmap, grid=grid,
                           from_s=float(tmap.time_at_quarters(0.0)[0]),
                           to_s=float(tmap.time_at_quarters(melody.bar_quarters[-1])[0]))
    beats_after = {"from": beat_from, "beats": check.beats, "median_ms": check.median_ms,
                   "worst_ms": check.worst_ms,
                   "worst_at_bar": (tmap.bar_at(check.worst_at_s)
                                    if check.worst_at_s is not None else None),
                   "within_30ms": check.near_share}
    if check.worst_ms is not None and abs(check.worst_ms) > BEAT_WORST_MS:
        warnings.append(f"around bar {beats_after['worst_at_bar']} a beat of {beat_from} still "
                        f"sits {check.worst_ms:+.0f} ms off REAPER's beat (it may be a fill or "
                        "a push); listen there")
    d = ss.fit_drift(fit, bpm)
    drift_before = {
        "score_bpm": bpm, "sung_bpm": round(d.sung_bpm, 2) if d.sung_bpm else None,
        "percent_fast": round((d.sung_bpm / bpm - 1.0) * 100.0, 1) if d.sung_bpm else None,
        "early_s": d.early_s, "early_at_bar": tmap.bars[d.early_line],
        "late_s": d.late_s, "late_at_bar": tmap.bars[d.late_line]}

    sidecar = _free_path(path.with_name(f"{path.stem} {STRETCH_NAME}.json"))
    sidecar.write_text(json.dumps({
        "file": str(path), "sections": [s.name for s in melody.sections],
        "start_bar": melody.start_bar, "score_bpm": bpm, "timing": followed.timing,
        "sung_notes": followed.notes, "beats": followed.beats, "beats_from": beat_from,
        "bar_lines": [[bar, round(float(t), 4), round(float(p), 4)] for bar, t, p in zip(
            tmap.bars, fit.take_s, tmap.time_at_quarters(fit.quarters), strict=True)],
        "drift_before": drift_before, "beats_after": beats_after, "stems": record,
    }, indent=1), encoding="utf-8")
    return {
        "timing": followed.timing, "sung_notes": followed.notes, "beats": followed.beats,
        "beats_from": beat_from, "sections": [s.name for s in melody.sections],
        "start_bar": melody.start_bar, "score_bpm": bpm, "stems": out_stems,
        "skipped": skipped, "folder": folder, "drift_before": drift_before,
        "beats_after": beats_after, "stretch_json": str(sidecar), "separated": separated,
        "stem_model": model, "warnings": warnings,
    }


def register(mcp: FastMCP, *, include_stubs: bool = False) -> None:  # noqa: ARG001
    import importlib.util

    if importlib.util.find_spec("librosa") is not None:  # pitch tracking and DTW
        _register_align(mcp)
    if not yue2.nc_enabled("yue2"):
        return  # non-commercial weights: the owner opts in with ORPHEUS_NC_BACKENDS=yue2

    @mcp.tool(annotations=_DESTRUCTIVE)
    def render_sketch(
        lead_sheet: LeadSheet | None = None,
        sections: list[str] | None = None,
        style: str | None = None,
        seed: Annotated[int, Field(ge=0, lt=2**31)] | None = None,
        takes: Annotated[int, Field(ge=1, le=MAX_TAKES)] = 1,
        variations: Annotated[int, Field(ge=1, le=MAX_VARIATIONS)] = 1,
        steps: Annotated[int, Field(ge=1, le=200)] | None = None,
        guidance: Annotated[float, Field(gt=0, le=10)] | None = None,
        melody_sampling: YueSampling | None = None,
        sound_sampling: YueSampling | None = None,
        adapters: list[YueAdapter] | None = None,
        compose_melody: bool = False,
        replay_of: str | None = None,
        measure_drift: bool = False,
        unpack: bool = True,
    ) -> dict:
        """Sing a lead sheet with YuE2 (local, on the GPU) and put each take on a NEW REAPER
        track at the first chosen section's bar (bars count from 1 in sheet order, as
        arrange_lead_sheet lays them out). ``sections``: names of a contiguous run (any case);
        leave it out for the whole sheet. ``style`` overrides the sheet's style text. The same
        ``seed`` gives the same take.

        A YuE2 take is one stereo WAV with its band, melody and voice effects baked in, so by
        default (``unpack``) each take is then unpacked into a folder 'Take #<seed> (YuE2)':
        - '· vocal on the bars': the vocal separated and moved onto REAPER's bars phrase by
          phrase (YuE2 runs a few percent fast); the one track left playing;
        - '· sung melody (MIDI)': what the take actually sang, as notes on the bars (ReaSynth);
        - '· raw mix (YuE2)': the take as rendered;
        - '· <stem> (YuE2 timing)': drums, bass, guitar, piano, other, each only if it plays;
        - coloured regions where YuE2's voice turns wide (doubled, spread) or filtered (phone,
          radio).
        Everything but the lined-up vocal is muted, nothing is deleted. Each take gets
        ``unpacked``: its tracks, the stems that were empty, the effects with their bars, and
        ``sung_vs_written`` per section. It adds about two minutes per 4-minute take (one
        separation, one pitch track). ``unpack=False`` leaves the raw take alone, as before;
        a take whose tune YuE2 wrote (``compose_melody``) is never unpacked.

        Meter and key changes are sung inside one score. A YuE2 score has one tempo, so where
        the sheet changes tempo the take is sung in parts, each placed at its own bar on the
        take's track; a section that slows or speeds up (``ramp_to_bpm``) is sung steadily and
        ``warnings`` say how far it drifts.

        All of YuE2's request is available; defaults sing exactly as before:
        - ``takes`` (1-8): different performances, one track each (seeds seed, seed+1, ...).
        - ``variations`` (1-4): each performance re-sung under new acoustic noise from its
          replay, skipping YuE2's planning stages (quick); tracks end in 'v2', 'v3'.
        - ``steps`` (default 32): quality of the acoustic stage; more is slower.
        - ``guidance``: how closely YuE2 follows the lyrics and style (its own default if unset).
        - ``melody_sampling`` / ``sound_sampling``: temperature, top_p, top_k,
          repetition_penalty for the score stage and the sound stage: how adventurous.
        - ``adapters``: LoRA add-ons from yue2.cpp's adapters folder, each with a scale
          (see list_yue2_adapters).
        - ``compose_melody``: YuE2 writes its own tune to the sheet's lyrics and style; the
          result's ``planned_score`` is its score, which import_yue2_score (given the same
          style) turns into a lead sheet for arrange_lead_sheet. Its timing follows YuE2's
          plan, not the bars.

        The sheet's melody is concert pitch. YuE2 writes a male voice an octave above its
        sound, so for a style that names one the score is written an octave up and the voice
        sings the sheet's notes (``vocal_shift`` says by how much; the sheet's
        ``yue2_vocal_shift`` overrides).
        - ``replay_of``: an earlier sketch folder (``sketch_dir``) or its replay JSON, re-sung
          with a new ``seed`` and/or more ``steps`` onto a new track at the same bar; no
          lead_sheet needed.
        - ``measure_drift``: separate each take's vocal and measure how far it strayed from
          the score (YuE2 doesn't hold its tempo: often about 3% fast, seconds off by the end
          of a song). Each part gets ``drift`` (``sung_bpm``, ``percent_fast``, how far
          ``early``/``late`` and at which bar) and a warning when it is off; then
          align_vocal_take puts the take on the bars. Adds about a minute per 4-minute take.

        Each render takes roughly half its length on the RTX 3080, and there is one render per
        part x take x variation, so say how many before you start. It adds tracks, so ask the
        user first. YuE2's weights are CC BY-NC 4.0: sketches are for the owner's own writing,
        not for release. YuE2 often keeps playing past the last bar; that part then stops 4 s
        after it with a 2 s fade-out on the REAPER item (``ending`` says which). Returns the
        first take's track, WAV path (under ~/.orpheus/sketches), render time and seeds at the
        top, every take, variation and part under ``takes``, chord simplifications and
        warnings."""
        return render_sketch_impl(
            BridgeClient(), lead_sheet, sections=sections, style=style, seed=seed,
            takes=takes, variations=variations, steps=steps, guidance=guidance,
            melody_sampling=melody_sampling, sound_sampling=sound_sampling, adapters=adapters,
            compose_melody=compose_melody, replay_of=replay_of, measure_drift=measure_drift,
            unpack=unpack)

    @mcp.tool(annotations=_DESTRUCTIVE)
    def resing_section(
        lead_sheet: LeadSheet,
        section: str,
        take: str,
        vocal_track: str,
        midi_track: str | None = None,
        seed: Annotated[int, Field(ge=0, lt=2**31)] | None = None,
        check_fit: bool = True,
    ) -> dict:
        """Re-sing ONE section of an earlier take after its lyrics changed, in the take's own
        voice, and splice it into the vocal the project already plays. ``take``: the take's
        WAV (a render_sketch result's ``wav``, which has its sketch.json and replay beside it);
        ``vocal_track``: the track whose audio item holds that take's vocal on the bars (the
        unpacked '· vocal on the bars', or a lead vocal track with its own effects);
        ``midi_track``: the take's sung-melody MIDI track, updated for the section.

        The sheet must already carry the section's new lyrics, melody and syllables (run
        fit_lyrics and write its proposal in first, with the owner's yes); with ``check_fit``
        a section whose syllables don't spell its lyrics, or don't match its notes, is refused
        before any render. YuE2 then continues the take from just before the section (its own
        codes, so the same voice and sound) through the section's new words; the new vocal is
        separated, lined up on REAPER's bars, and spliced in at the quietest moment near each
        edge with 30 ms crossfades. The splice replaces the item's audio in one undo step
        (Ctrl+Z puts the old take back) and keeps the track's effects and fader. If the
        section is the first the take sang, there is nothing to continue from: it is sung
        fresh with the take's seeds, and the voice may differ (warned). About a minute or two,
        mostly the render of the take up to the section. Ask the user first."""
        return resing_section_impl(BridgeClient(), lead_sheet, section, take,
                                   vocal_track=vocal_track, midi_track=midi_track, seed=seed,
                                   check_fit=check_fit)

    @mcp.tool(annotations=_RO)
    def list_yue2_adapters() -> dict:
        """The LoRA add-ons render_sketch can stack (``adapters``): files in yue2.cpp's
        adapters folder. Read-only; Orpheus never downloads adapters."""
        return {"folder": str(yue2.adapters_dir()), "adapters": yue2.list_adapters()}


def _register_align(mcp: FastMCP) -> None:
    @mcp.tool(annotations=_DESTRUCTIVE)
    def align_vocal_take(
        file: str,
        lead_sheet: LeadSheet | None = None,
        lead_sheet_path: str | None = None,
        sections: list[str] | None = None,
        vocal_stem: str | None = None,
        separate: bool | None = None,
        score_bpm: Annotated[float, Field(gt=0, le=960)] | None = None,
        keep_unwritten: bool = False,
        import_to_reaper: bool = False,
        midi: bool = False,
    ) -> dict:
        """Put a sung take of a lead sheet on REAPER's bars, phrase by phrase. YuE2 doesn't
        hold its score's tempo (often about 3% fast, seconds off by the end of a song, and not
        always the same way), so one offset can't place a take. This maps the written melody
        onto the sung pitch, cuts the vocal at its breaths (long phrases at their quietest
        point, pieces of 2.5 s at most), and moves each piece whole, never stretched (12 ms
        fades), to where REAPER's own bars put it, so meter changes and tempo ramps come out
        right.

        - ``file``: a render_sketch WAV (its vocal is separated first; its sketch.json gives
          the sections, bar and the score's tempo) or a vocal stem of any sung take.
          ``vocal_stem``: a vocal already separated from ``file`` (skips separation);
          ``separate`` forces or skips separation for a file that isn't a sketch.
        - ``lead_sheet``, or ``lead_sheet_path`` (its JSON file): the sheet the take sings.
          ``sections``: a contiguous run (default: the sketch's own, else the whole sheet).
          ``score_bpm``: the steady tempo the take follows (default: the sketch's, else the
          first section's).
        - Pieces sung where the score has no melody (an ad-lib over instrumental bars) or that
          the score has no room for (a line sung twice) are left out unless
          ``keep_unwritten``; ``warnings`` say where.

        Writes '<file name> aligned.wav' and a JSON of every piece next to ``file``, starting
        at ``start_s`` (the first sung bar, or a little before for a pickup). Returns
        ``drift_before`` (the tempo the take usually sang at, how far ahead and behind it got,
        at which bars), ``drift_after`` (8 s windows of the aligned vocal against the melody:
        worst lag and where; about +-0.1 s is typical), and the median move per section.

        ``midi=True`` also reads the notes the lined-up take actually sang (a singer or YuE2
        sometimes changes the tune) and compares them with the written melody note by note:
        ``sung_vs_written`` per section (same note, changed (a semitone or an octave off among
        them), dropped: written but not sung, added: sung but not written, and ornaments:
        scoops, glides, fall-offs) and ``sung_melody.changes``, each changed, dropped or added
        note with REAPER's bar and beat and the written and sung note names (the first 50; the
        JSON has every note and change). A note sung up to 0.15 s early or late is the same
        note. With
        ``import_to_reaper`` the notes also go on a NEW MIDI track '<aligned file> · sung
        melody (MIDI)' under the vocal, on REAPER's bars and beats, muted, with ReaSynth so it
        plays when unmuted. Tell the user the changes by bar.

        Needs REAPER open: it reads bar times (read-only). Only ``import_to_reaper=True``
        changes the project: the aligned vocal goes on a NEW track at ``start_s``, one undo
        step, and with ``midi`` the sung melody on a second new track; ask the user first.
        Pitch tracking takes about a minute for a 4-minute take, plus separation for a
        sketch."""
        return align_vocal_take_impl(
            BridgeClient(), file, lead_sheet, lead_sheet_path=lead_sheet_path,
            sections=sections, vocal_stem=vocal_stem, separate=separate, score_bpm=score_bpm,
            keep_unwritten=keep_unwritten, import_to_reaper=import_to_reaper, midi=midi)

    @mcp.tool(annotations=_DESTRUCTIVE)
    def align_stem_take(
        file: str,
        lead_sheet: LeadSheet | None = None,
        lead_sheet_path: str | None = None,
        sections: list[str] | None = None,
        stems: list[str] | None = None,
        vocal_stem: str | None = None,
        timing: Literal["auto", "vocal", "beats"] = "auto",
        score_bpm: Annotated[float, Field(gt=0, le=960)] | None = None,
    ) -> dict:
        """Put a take's band stems (drums, bass, piano, guitar, other) on REAPER's bars with
        REAPER's own stretch markers. YuE2 doesn't hold its score's tempo (often about 3% fast,
        seconds off by the end of a song), and a band never pauses, so its stems can't be cut
        and moved like the vocal (align_vocal_take); they are stretched instead: a stretch
        marker on every bar line (and every beat of a bar where REAPER ramps), each at the
        moment of the take where that bar line was played, pitch kept. All the stems share one
        fit, so they stay together. The markers stay on the items, where they can be seen and
        dragged.

        - ``file``: a render_sketch WAV (its sketch.json gives the sections, bar and the score's
          tempo). Its stems are the ones unpack separated (``stems/<take> - drums.flac``...);
          a take with none is separated once (about a minute on the GPU).
        - ``stems``: which to stretch, by name ("drums", "piano") or as stem files; default
          every stem of the take but the vocal. Empty stems are skipped (``skipped``).
        - ``lead_sheet`` or ``lead_sheet_path``: the sheet the take sings. ``sections``: a
          contiguous run (default: the sketch's own). ``score_bpm``: the score's steady tempo.
        - ``timing``: where the bar lines were played. ``auto`` (default): found from the
          vocal's notes against the written melody (``vocal_stem``, default the take's own
          vocal stem; the vocal and the band were rendered together), then fine-tuned to the
          drums' onsets nearest each beat (or the mix's, with no drums); ``vocal``: the vocal
          alone; ``beats``: the beats alone, counted from the take's start as its first bar's
          first beat (for a short take with no melody: over a long take with breaks the count
          can slip by whole beats; listen to the first bars).

        Adds one NEW track per stem, '<Take #seed> · <stem> on the bars' (coloured by role, at
        the stem's first marker, playing), and with two or more a folder '<Take #seed> · stems
        on the bars'; nothing else is touched (the unpacked '(YuE2 timing)' tracks stay as they
        are). Each import, rename, colour, stretch and the folder is its own undo step. It
        changes the project, so ask the user first, and say which stems it will add. Writes
        '<file name> stretch.json' next to ``file`` (every bar line and marker).

        Returns per stem its track and marker count, ``drift_before`` (the tempo the take was
        played at by the fit, how far ahead and behind its bar lines got, at which bars), and
        ``beats_after``: the beats (of the drums, or the mix) played through the markers against
        REAPER's beats (median and worst in ms, the share within 30 ms, the worst bar). Needs
        REAPER open; pitch tracking takes about a minute for a 4-minute take."""
        return align_stem_take_impl(
            BridgeClient(), file, lead_sheet, lead_sheet_path=lead_sheet_path,
            sections=sections, stems=stems, vocal_stem=vocal_stem, timing=timing,
            score_bpm=score_bpm)
