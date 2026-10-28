"""Sung sketches (spec 2026-10-24 sketch; YuE2's full request, spec 2026-10-27 §4): a lead
sheet's sections go to YuE2 and each take lands on a new REAPER track at the first section's bar.
Registered only when ``ORPHEUS_NC_BACKENDS`` names ``yue2``, because YuE2's weights are CC BY-NC
4.0.

A YuE2 score has one tempo, so a sheet that changes tempo is sung in parts (one render each),
all placed on the take's one track. ``takes`` sings different performances (new tracks);
``variations`` re-sings each performance under new acoustic noise from its replay JSON."""

from __future__ import annotations

import json
import re
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated

from fastmcp import FastMCP
from pydantic import Field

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
    replay_of: str | Path | None = None,
) -> dict:
    """Scores checked, then REAPER's bar times (so a closed REAPER fails before the GPU runs),
    then one yue-synth render per part, take and variation, each imported time-locked."""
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
                parts_out.append(_part_out(p, result, import_error))
            if parts_out:
                tracks.append({"variation": j + 1, "seed": noise, "track": track_name,
                               "track_guid": track_guid, "parts": parts_out})
        out_takes.append({"lm_seed": lm_seed, "tracks": tracks})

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


def register(mcp: FastMCP, *, include_stubs: bool = False) -> None:  # noqa: ARG001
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
    ) -> dict:
        """Sing a lead sheet with YuE2 (local, on the GPU) and put each take on a NEW REAPER
        track named 'SKETCH (YuE2) <section> #<seed>' at the first chosen section's bar (bars
        count from 1 in sheet order, as arrange_lead_sheet lays them out). ``sections``: names
        of a contiguous run (any case); leave it out for the whole sheet. ``style`` overrides
        the sheet's style text. The same ``seed`` gives the same take.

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
            compose_melody=compose_melody, replay_of=replay_of)

    @mcp.tool(annotations=_RO)
    def list_yue2_adapters() -> dict:
        """The LoRA add-ons render_sketch can stack (``adapters``): files in yue2.cpp's
        adapters folder. Read-only; Orpheus never downloads adapters."""
        return {"folder": str(yue2.adapters_dir()), "adapters": yue2.list_adapters()}
