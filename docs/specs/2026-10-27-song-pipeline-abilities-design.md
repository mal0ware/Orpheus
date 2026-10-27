# Song-pipeline abilities: tempo and meter changes, full YuE2, fetching instruments and effects (design)

- **Date:** 2026-10-27
- **Status:** Asked for by the owner during the first end-to-end song test ("Attention, Please"),
  after the checkup found three gaps. Built on `feat/tempo-meter-yue2-instruments`.
- **Parents:** [`2026-10-24-lead-sheet-design.md`](2026-10-24-lead-sheet-design.md),
  [`2026-10-24-yue2-sketch-design.md`](2026-10-24-yue2-sketch-design.md),
  [`../pins/2026-10-yue2-backend.md`](../pins/2026-10-yue2-backend.md).

## 1. What changes for the owner

- A song can change tempo, meter and key at any section: a free-feeling intro, a 6/8 bridge, a
  key lift, an outro that slows down. Orpheus writes them into REAPER's tempo map, and YuE2 sings
  across them.
- `render_sketch` uses all of YuE2's request: several takes, re-singing a take you liked,
  quality, guidance, sampling, LoRA add-ons, and letting YuE2 write the tune itself.
- Orpheus finds instruments and effects a song asks for: installed plugins first, then free
  sample instruments it can download (only after the owner says yes), then effect recipes built
  from REAPER's own plugins and Orpheus's own JSFX.

## 2. Tempo and meter changes at any bar

The bridge could read REAPER's tempo map but only write one tempo and meter at time 0.

- **Bridge verb `set_tempo_map`** `{points, replace}`. Each point: `bar` (1-based, a bar line),
  optional `bpm`, optional `meter` `[num, den]`, optional `ramp` (the tempo glides from this
  point to the next point's tempo: REAPER's linear flag). `replace` (default true) deletes every
  existing tempo/time-signature marker first. Points are written in bar order by measure position
  (`SetTempoTimeSigMarker` with `timepos = -1`, `measurepos = bar - 1`, `beatpos = 0`), so each
  lands on its bar on the map as built so far. A missing `bpm` keeps the tempo in force at that
  bar; a missing `meter` inherits (0/0). Without a point at bar 1, bar 1 keeps the project's
  current tempo and meter. One undo block. Returns the resulting tempo map (the same shape
  `get_project_timeline` reports).
- **MCP tool `set_tempo_map(changes, replace=True)`** (destructive). `set_tempo` and
  `set_time_signature` stay as they are.
- verify live: measure-position placement on REAPER 7.83; deleting markers from the end; the
  linear flag ramping to the next marker.

## 3. Sections with their own meter, tempo and key

- `LeadSheetSection` gains optional `meter`, `tempo_bpm`, `ramp_to_bpm`, `key` and `mode`. An
  unset value carries over from the previous section; the first section falls back to the
  sheet's own. `section_settings(sheet)` gives each section's effective values and start bar.
- Resolving and realizing a section use its own meter (chart and tab bar lengths, drum grids).
- `tempo_map_for(sheet)` gives the points for `set_tempo_map`: one where the meter or tempo
  changes. A section with `ramp_to_bpm` gets a ramping point at its start and a point at the next
  section's start at `ramp_to_bpm`; if the next section sets a different tempo of its own, the
  ramp lands on that one and a warning says so. A ramp in the last section ends one bar after the
  song.
- `arrange_lead_sheet` writes the whole map with `set_tempo_map(replace=True)` instead of
  `set_tempo` + `set_time_signature`.
- **YuE2 export.** YuE2's dialect allows meter and key changes: `M:` / `K:` lines right after
  both `V:` lines of a group, identical in both voices. The export writes them at the first group
  of a section whose meter or key differs from the one before. `L:` is the finest grid any section
  needs. Tempo cannot change inside a score (`Q:` is header-only), so:
- **Parts split at tempo changes.** `render_sketch` cuts the chosen run into parts wherever the
  tempo changes (and after a ramping section); each part is its own score at its own tempo,
  rendered and placed at its own bar, all on the take's one `SKETCH (YuE2)` track
  (`import_audio_files` gains an optional `track`). A ramping section is sung at its part's
  tempo, and the result says how far it drifts by its end. `export_yue2_score` returns `parts`
  when the sheet changes tempo. ("Parts" because "takes" means different performances, below.)

## 4. YuE2's full request

`render_sketch` gains (all optional; the defaults render exactly as before):

| Parameter | YuE2 request | What it does |
|---|---|---|
| `takes` (1-8) | `lm_seed + i`, one CLI run after another | different performances, each on its own track |
| `variations` (1-4) | replay with `semantic_tokens`, `seed + j` | the same performance re-sung under new acoustic noise; skips the planning stages, so it is quick |
| `steps` (1-200) | `steps` | quality of the acoustic stage (default 32) |
| `guidance` | `cfg_scale` | how closely it follows the lyrics and style (default: YuE2's own) |
| `melody_sampling`, `sound_sampling` | `abc_sampling`, `semantic_sampling` | temperature, top-p, top-k: how adventurous each stage is |
| `adapters` | `adapters` + `--adapters <ORPHEUS_YUE2_DIR>/yue2.cpp/adapters` | LoRA add-ons, each with a strength; `list_yue2_adapters` lists them |
| `compose_melody` | `abc: ""`, `cot: "full"` | YuE2 writes its own tune to the owner's lyrics and style; its planned score is saved and returned so `import_yue2_score` can bring it into REAPER as MIDI. Timing follows YuE2's plan, not the bars, and the result says so |
| `replay_of` | `semantic_tokens` from an earlier sketch's replay JSON | re-render a take you liked with a new seed or more steps |

Takes run one after another rather than as a `lm_batch_size` batch: one render peaks at about
5.9 GB of the 3080's 10 GB, and a batch holds one KV set per song. Variations likewise re-render
the first render's replay JSON one at a time rather than as a `synth_batch_size` batch. Every
part, take and variation gets its own folder under `~/.orpheus/sketches` with its request, WAV,
replay JSON, log and a `sketch.json` saying what it was (sections, start bar, seeds), which
`replay_of` reads to place a re-sung take. Sampling overrides are merged over yue2.cpp's
documented presets (at the pinned commit), so a request never sends a half-filled preset.

Not in this step: starting from a recording (`source_tokens`) and transcription (SheetSage2);
both need GGUF files that are not downloaded.

## 5. Finding and fetching instruments and effects

- **Instrument library** `data/instrument_library.json`, pinned like the sound pack: GitHub repo,
  commit, and every file's path, size and hash. Only CC0, public-domain or similarly permissive
  sample libraries, played through REAPER's sampler (RS5k) from their SFZ, so there is no
  installer and no plugin rescan. Files land under `~/.orpheus/library/<id>/`.
- `find_instrument(query)` (read-only) ranks what fits: installed plugins, sound-pack and library
  instruments (installed, or fetchable with size and licence), and the free-plugin catalog
  (manual install, with its link).
- `fetch_instrument(id, confirm=False)` returns the name, source, size and licence until
  `confirm=True`, then downloads and verifies every file. Claude asks the owner before passing
  `confirm=True`, with those details.
- `load_library_instrument(track, id)` builds the RS5k zones; the selection ladder also uses
  installed library instruments.
- **Effect recipes:** named chains of REAPER's stock effects with calibrated settings (PA
  announcement, telephone, station hall, tape wobble, and more), `list_effect_recipes` and
  `apply_effect_recipe(track, recipe)`. Where stock effects can't do it, Orpheus ships small
  JSFX of its own (MIT, written here) and installs them into REAPER's `Effects/Orpheus` folder.

## 6. Tests

- Lua: `set_tempo_map` against a stub tempo map (replace, order, inherit, ramp, bar-1 keep).
- Fake bridge: `set_tempo_map` with tempo and meter changes; `get_bar_time` and every bar
  placement follow it.
- Lead sheet: per-section meter in charts, tabs, realization and drums; `tempo_map_for` (changes,
  ramps, ramp into a set tempo, last-section ramp); arrange end to end through the fake with a
  6/8 bridge and a key change.
- Export: `M:`/`K:` changes pass Orpheus's checker and the opt-in official one; mixed grids.
- Sketch: take splitting at tempo changes, placement of each take on one track, drift warnings,
  takes/variations/steps/guidance/sampling/adapters/compose/replay in the request, all through
  the fake CLI.
- Library and recipes: catalog shape, fetch with a fake fetcher (confirm gate, hash mismatch,
  kept files), zones, ranking, recipe application through the fake bridge.

## 7. Not in this step

Writing sheet changes back to the Google Sheet; installing VST plugins automatically (the
catalog links them); source-audio continuation and transcription.
