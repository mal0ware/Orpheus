# Orpheus — Development Log

A running record of what's built, what's verified, and where to pick up next. Newest entry first. This is the session-to-session handoff doc — read the top entry to resume.

---

## 2026-10-28 — `align_vocal_take(midi=True)`: what the take sang, on the bars, against the sheet

A singer or YuE2 sometimes changes the written tune, and the owner wants to see and edit what was
sung (the "never will" Db at bar 87 was one). `align_vocal_take(midi=True)` reads the notes off
the lined-up vocal and compares them with the written melody note by note. Built on
`feat/tempo-meter-yue2-instruments` after the re-sing work, not on the aligner's own branch:
the unpack (entry below) already turned the aligned pitch into notes (`take_unpack.sung_notes`,
the scratch `midi_take2.py` method) and wrote them to a ReaSynth track, so all three share one
path now.

- **`analysis/take_unpack.py`** (pure): `on_the_bars` puts sung notes in quarter notes after the
  first sung bar through any time map; `diff_to_written` judges every written note `same`,
  `changed` or `dropped` and every unexplained sung note `added` or `ornament`; `section_counts`
  and `compare_to_written` count them per section; `note_name` spells notes the owner's way
  (flats, C4 = 60). The rules: a written note is `same` when a sung note of its pitch overlaps
  30% of the shorter of the two, or starts within 0.15 s of it. Otherwise it is `dropped` when
  sung notes cover under 30% of it, else `changed` to the sung note overlapping it most. A sung
  note that is neither of those is an `ornament` when it is under 0.25 s and joined (30 ms) to an
  explained note, else `added` when it is 120 ms or longer.
- **Tuned on take 8602**, offline: the take and its sketch.json copied to a scratch folder, the
  cached BS-Roformer stem, real pYIN, and the fake bridge laid out from the song's
  `lead_sheet.json` (no live REAPER). The first version (overlap only, 30% coverage) read 82%
  same, with 76 changed and 60 added. 31 of the changed notes had their own pitch starting within
  0.2 s (a quick line sung a little early lands on its neighbours' notes), and nearly all the
  added ones were 120-240 ms scoops a step below into a note after a breath (the Final Chorus
  does it six times alike), glides, fall-offs and turns. A first tolerance (the note's own pitch
  anywhere within +-0.2 s of its span) put the Bridge at 84%, which let a line shifted by a
  whole eighth pass. Hence the onset rule. Sweeping it from 0 to 0.25 s moves the totals only
  from 88% to 91% and keeps the order of the sections. With 0.15 s, under a sixteenth at 86 BPM:
  **497 of 559 written notes sung, 45 changed, 17 dropped, 29 added, 45 ornaments**. Bridge 76%,
  Verse 2 81%, verse 1 89%, choruses 91-93%, Final Chorus and Outro 100%: the same order as the
  hand comparison below (bridge 50%, verses 68-79%, outro 90%, by the note at each written note's
  middle). The MIDI track came back with all 611 sung notes, starting in bar 4 for an early
  entry. Four changes are pYIN reading a low Eb2 (-17, -20 semitones) around Tag 1 at bar 26-27,
  where the aligner already says to listen.
- **`tools/sketch.py`**: `align_vocal_take(midi=True)` adds `sung_vs_written` (per section:
  `same_note`, `changed` with `semitone_off`/`octave_off`, `dropped`, `added`, `ornaments`,
  `same_share`) and `sung_melody` (`notes`, `range`, `changes`: each changed, dropped or added
  note with REAPER's bar and beat, the written and sung note and the section; 50 at most,
  `changes_total`). The pieces JSON gets every note (beats and
  project seconds) and every change. Only with `import_to_reaper` does a second new track appear:
  `<aligned file> · sung melody (MIDI)`, muted, ReaSynth, the unpack's MIDI pink, written through
  `compose._write_notes` in beats. It is several bridge calls, not one undo block.
- **MIDI counts REAPER's quarters, not the sheet's.** `_time_map` now also hands back REAPER's
  `get_bar_time` rows (its `qn` per bar, plus the bar before the first sung one, in the same
  batch), and the notes go through a time map built on those. Where REAPER's meter differs from
  the sheet's (a 6/8 bridge REAPER doesn't have, already warned about), the unpack's MIDI used to
  count the sheet's 3-quarter bars on REAPER's 4/4 ones, putting the bridge's notes a beat earlier
  for every bar in; now each note sounds within 30 ms of where the vocal sings it (a test that
  fails on the old counting). A note sung before the first bar used to be dropped from the MIDI;
  the MIDI now starts a bar early instead.
- **The unpack's `sung_vs_written` uses the same counts**, so both tools agree: its rows gain
  `changed`, `added` and `ornaments`, and `not_sung` is now `dropped`. A note is judged by the
  rules above rather than by the sung note at its middle. `resing_section` (8b66e94, rebased
  onto) goes through the same path too: the re-sung section's MIDI is written on REAPER's
  quarters (it counted the sheet's, like the unpack) and its `sung_vs_written` row is the same
  shape, for the notes the diff puts in that section.

Tests: the diff on hand-built cases (two breaths, legato repeats, a run with a scoop, coverage
under 30%, a quick line sung 140 ms early and one a whole note late, scoops, glides and
fall-offs against a note alone in a rest) and on a synthetic take whose pitch track sings two
notes a step up, leaves two out
and adds two in rests (`vocal_takes.sing_changed`); `on_the_bars` through a 6/8 bridge and a
ramp. Through the fake bridge: no import writes nothing (changes at the right bar and beat,
checked against the fake's own `bar_beat_at`); the import's muted MIDI track lands within 70 ms
of REAPER's grid (the aligner's 50 ms plus 10 ms pitch frames) and within 0.2 s in a 90 -> 70
BPM ramp; a REAPER without the 6/8 bridge; a pickup sung before bar 3.

---

## 2026-10-28 — `align_stem_take`: a take's band stems onto REAPER's bars with stretch markers

`align_vocal_take` cuts a vocal at its breaths and moves the pieces; drums, bass and piano never
pause, so they are stretched instead, by REAPER (branch `claude/exciting-mayer-08ccc6`, on
7054633).

- **Bridge: `set_stretch_markers`** on one audio item: `{src_s, pos_s}` pairs (seconds into the
  source, project seconds), both rising; optional `position_s` / `length_s` / `start_offset_s`
  first; old markers cleared (`keep` keeps them); `B_PPITCH` on, `B_LOOPSRC` off; one undo block;
  every marker read back (`readback_moved_s`, since REAPER constrains a marker to its
  neighbours). Refused before any change: markers that don't rise, past the source's end or before
  the item, a MIDI take, a playrate other than 1, over 4096 markers. Mirrored in the fake; 69 Lua
  checks (`test_stretch_handlers.lua`).
- **`analysis/stem_stretch.py`** fits where in the take each bar line was played (least squares,
  linear in quarters inside a bar, a penalty on the change of seconds per quarter between bars,
  Tukey reweighting), from anchors: the vocal's notes (the middle of each sung note against the
  middle of the written one; the DTW warp alone leaned 32 ms early on a 3%-fast take, because of
  its 50 ms frames), then the drums' onsets (or the mix's) snapped to the nearest beat of the
  meter (a quarter, an eighth in 6/8), twice. With no melody, the beats of librosa's tracker held
  near the score's tempo, counted in whole quarters from the take's start (a first beat within
  0.9 of a beat is the downbeat; a tracker on the off-beats is moved by the low band, where the
  kick is). Markers: every bar line, the stem's ends, and every quarter of a bar where REAPER's
  time isn't even (a ramp).
- **`align_stem_take`** (registered with `align_vocal_take`, librosa only): stems unpack separated
  (`stems/<take> - drums.flac`) or one separation; empty stems skipped; one fit for every stem;
  per stem a new track '<Take #seed> · <stem> on the bars' (role colour, playing) at its first
  marker; a folder for two or more; `<take> stretch.json`. Returns `drift_before` (the fit's
  tempo, how far ahead and behind) and `beats_after` (the beats played through the markers
  against REAPER's beats). `_take_score` and `_name_picker` are now shared with `_align_core`
  and unpack.

**Measured.** Synthetic (fake bridge): a take 3% fast, kicks within 12 ms of REAPER's beats
(vocal and drums: median -4.5 ms, the onsets' leftover lean), through a 6/8 bridge with kicks on
the dotted quarters (within 8 ms) and a 90 -> 70 BPM ramp; the vocal alone within 12 ms; beats
alone within 15 ms. Take 8602, offline against the sheet's tempo map: Chorus 1 (six stems on
disk) started 0.5 s late and ran 0.9% fast (`align_vocal_take` had moved its pieces -0.38 to
-0.57 s): vocal and drums put the drums' beats a median 5 ms off, 97% within 30 ms; the vocal
alone 34 ms, 38%; left in YuE2's timing, 48 ms. The full take (separated in a copy, 49 s): no
drums, so the mix's onsets; 4.0% fast, 4.0 s early by bar 52, 4.0 s late at bar 70 (the vocal
aligner: 4.2 s early at 54, 5.3 s late at 66). Beats a median 17 ms off, 70% within 30 ms;
choruses 15-22 ms; Verse 1 and the bridge about 35-43 ms, the same for every timing, because
the drumless verse's onsets are loose and the bridge's sit on no steady grid at all: YuE2 played
each 6/8 bar about as long as a 4/4 bar (64-66 BPM in quarters). There the bar lines come from
the vocal. Beats alone kept the onsets on beats but lost count by whole beats (it never saw the
4 s late at bar 70): it is for short takes with no melody.

**Live, REAPER 7.83**, in a new tab saved as the scratchpad's `stretch check.rpp` with the
song's tempo map (never the song itself). The installed bridge was 7054633's; this branch's
(that plus the verb) went in for the check, and the backup went back after it (hot reload both
ways). Rendered and measured:
- `srcpos` is seconds into the source file, start offset included (a take with a 1 s start
  offset played as that reading predicts). Pitch kept: a 440 Hz tone read 439.4 Hz inside a 10%
  stretch, 440.1 Hz at rate 1.
- Clicks land exactly at the markers and at rate 1. Inside a 4 s stretch of 10% they drift up to
  10 ms late mid-way (REAPER's time-stretch), back on time at the next marker.
- The tool on a copy of take 8602's Chorus 1: five stems, 12 markers each, a folder, no
  warnings; every marker read back as asked. The rendered drums: 31 beats, median 4.9 ms off
  REAPER's beats, 97% within 30 ms, worst 40 ms at bar 21 (the tool's own figure: 5.1 ms, 97%,
  34 ms).
- A slip of mine: a mistyped command ran the check script a second time; it opened one more
  scratch tab and saved its empty tempo map over `stretch check.rpp`, then stopped. REAPER has
  two scratch tabs open; the active one is the empty `stretch check.rpp`, and the owner's other
  tabs are as they were.

**Limits.** Inside a bar the stem keeps an even pace (exact in a steady bar; in a ramp, a marker
per beat keeps it within about 2 ms). Where YuE2 played off the written meter (8602's 6/8 bridge:
each bar as long as a 4/4 bar, its onsets on neither six eighths nor four beats) the stems land
on REAPER's bar lines but their beats can't match its grid. The onset lean is a few ms. Each
import, rename, colour, stretch and the folder is its own undo step.

---

## 2026-10-28 — `align_vocal_take`: a sung take onto REAPER's bars, phrase by phrase

The scratch aligner from the full-song vocal (below) is now a tool. `analysis/vocal_align.py` is
the pure part: the chosen sections' melody at one steady tempo (`written_melody`, from
`resolve_lead_sheet` / `section_settings`), a score-seconds -> project-seconds map through
REAPER's own bar lines (`ProjectTimeMap`, which follows a ramp inside a bar when the bar's length
says REAPER glides there), the DTW warp, the breath cuts, the placement and two drift measures.
`align_vocal_take` (in `tools/sketch.py`) reads every bar time in one batch, separates the vocal
when the file is a sketch (`separate_region`, cached), tracks its pitch (pYIN), and writes
`<sketch> aligned.wav` plus a JSON of every piece next to the sketch. It changes the project only
with `import_to_reaper=True`: one new track at the first sung bar, one undo step. It is
registered whenever librosa is installed, without the YuE2 opt-in, since it works on any sung
take of a lead sheet. `render_sketch(measure_drift=True)` reports each take's drift.

**What changed from the scratch version**, each found by testing it:
- **Each piece's move is refined in 10 ms steps** (+-0.15 s) by matching its sung pitch to the
  written melody, skipping each note's first 40 ms and last 20 ms as the drift check does. DTW's
  frames are 50 ms, so its moves came in 50 ms steps, and a synthetic take sung 3% fast had notes
  up to 89 ms off; now under 50 ms. On take 8602 the scratch check's mean |lag| went from
  53 ms to 39 ms (median 0). Matching the whole note, glide included, had pulled pieces about
  20 ms early.
- **A piece the score has no room for isn't piled up.** Where the take sings more than is written,
  DTW holds the score still and the scratch stacked every such piece on one instant (with the
  weaker htdemucs stem of 8602, four pieces at bar 63). A piece cut from the same phrase as the
  piece before keeps that piece's move (a note held on stays whole); a phrase of its own is left
  out. A piece that would cover over half of another phrase's placed piece is left out as a line
  sung twice (on 8602 that is one 140 ms breath at -48 dBFS).
- **Ad-libs where the score has no melody are left out** (more than 0.5 s from every written
  note), so silence stays silence. `keep_unwritten=True` keeps everything.
- **The "before" drift comes from the warp**, not +-3 s windows: take 8602 got 4.2 s ahead by bar
  54 and 5.3 s behind at bar 66 (where it also sings more than is written), beyond what the
  windows can see. The tempo it sang at is the median warp slope over 16 s stretches: **88.84 BPM
  against 86 (3.3% fast)**. The "after" check stays the windowed one, independent of the warp.
  Each window's lag is picked by how closely the written melody is sung (a written note over sung
  silence counts against it), from the middle of a run of equal fits, and a lag counts only where
  half the window's melody meets sung pitch. That stops the last window from settling on the
  final held note 2.6 s away.

**Take 8602, end to end** (the sketch copied to a temp folder; REAPER's bar times read, nothing
imported; 60 s with the stem cached): BS-Roformer stem, 134 pieces placed, moves from -4.4 to
+4.0 s. 55 of 56 windows are within 0.1 s, median lag -20 ms. The outlier is bar 27 (Tag 1's held
"please", in tune 0.57), where the scratch result was also +0.40 s and the two checks disagree on
the sign. The tool says to listen there.

**Limits.** A piece keeps its own pace inside it: in a steep ramp (the tests' 90 -> 70 BPM outro)
notes sit up to about 0.2 s off at a piece's edges while its middle lands. The htdemucs stem of
8602 (made while the GPU was busy) still reads about 3 s off over the bridge's last lines, whose
1.5-bar phrases repeat. The tool warns there; the BS-Roformer stem is clean. DTW holds a full
cost matrix (about 0.5 GB for a 4-minute take).

Tests: `tests/vocal_takes.py` sings synthetic takes (sine phrases with breaths, 3% fast or 2%
slow, ad-libs, a line sung twice) through the fake bridge's own tempo math. A 3%-fast take lands
within 50 ms of the grid, the 6/8 bridge and the ramp land on REAPER's bars, pieces are never
stretched, silence stays digital silence, and pYIN itself runs on a sung verse.

---

## 2026-10-28 — Project tabs: five open, the owner couldn't tell which was the song

Live checks (unpack, re-sing, and a side session's stem stretch, twice) had each opened a project
tab and left it there. The owner: "why are there 5 different project tabs ... i dont know what you
are testing." The bridge gained `list_project_tabs`, `close_project_tab` (refuses unsaved changes
unless `save`, an untitled tab always, so REAPER never stops on a prompt; the current tab stays
current) and `select_project_tab`; tools `list_project_tabs` and `close_project_tab`. The four
test tabs were closed (unpack check saved first), leaving "Attention, Please" (22 tracks, saved).
The instructions now say: check the tabs before working, run a live check in one scratch tab,
say what it tests, close it when done.

---

## 2026-10-28 — Re-sing one section (UX improvement 4)

The owner picked the re-sing next: lyrics will change a lot, and a whole-song re-sing costs four
minutes and may come back in another voice.

- **Same voice: yue2.cpp's continuation.** A request's `source_tokens` + `source_start`/
  `source_end` (seconds of a source take) makes YuE2 open with that stretch of the take and write
  on from there. The take's replay JSON already holds its codes. `build_request` passes them.
- **`notation/lyric_fit.py`** (pure): syllables (the sheet's own words as it splits them, others
  by spelling rules: 188 of 190 of the song's words right by rule alone), a spelling-based rhyme
  key (every rhyme pair in "Attention, Please" read right: eight/rotate, window/low, flowers/hour,
  break/make, near rhymes crowd/around, fine/time, isn't/listen, breath/left), the old lines'
  rhyme pairs (true rhymes claimed first), and a fit that splits the longest or merges the two
  shortest notes of a line, never its rhyme note. Tool: `fit_lyrics` (read-only).
- **`resing_section`**: refuses a section whose syllables don't spell its lyrics (before any
  render); finds where the section starts in the take as sung (the aligned JSON's warp beside the
  take, or aligns it), continues from 0.15 s of score before the section, aligns the new render,
  splices with `take_unpack.splice` (quietest 20 ms within 0.6 s outside / 0.4 s inside each
  edge, 30 ms equal-power crossfades; a last section extends the item), swaps the vocal item's
  audio (bridge `get_track_items`, `replace_item_source`: one undo block, the track's effects and
  fader kept), and rewrites the sung MIDI inside the cut. The first section the take sang has
  nothing to continue from: sung fresh with the take's seeds, and it says the voice may differ.
- **Live** (scratch tab `Orpheus scratch\resing check.rpp`): Pre-Chorus 1 + Chorus 1 sung (seed
  8602) and unpacked in 41 s; chorus line 3 rewritten "you never have to say hello" (12 syllables
  for 11 notes: fit split a dotted-quarter G3); Chorus 1 re-sung in 44 s continuing from 16.6 s of
  the take; transcription of the render: "you never have to say hello"; cuts at 51.8 s and 74.8 s
  (the chorus's edges), 84% of its notes as written, worst window 0.02 s off after lining up,
  49 MIDI notes rewritten. Not yet heard: whether the voice is the same to the ear.

---

## 2026-10-28 — render_sketch unpacks every take (UX improvement 1)

The owner picked the first improvement from `docs/ux/2026-10-28-attention-please-requests-and-ux.md`:
a take should arrive as things you can see and edit, not one WAV. The aligner session's
`align_vocal_take` (cherry-picked as 4a2bd4b; it had been rebased onto 2221ee8 and the branch had
moved one docs commit since) is the base.

- **Bridge:** `set_track_params(mute=...)` is the M button (no more -150 dB faders), and
  `make_folder` (tool: `group_tracks`) puts tracks in a new folder track right before the first of
  them, in the order given; a track that is or sits in a folder is refused (a folder's middle
  tracks have depth 0, so "in a folder" is worked out from the depths above it). One undo block,
  selection restored. 32 Lua checks in a new suite.
- **`analysis/take_unpack.py`** (pure): `sung_notes` (pitch track -> notes), `stem_level` (empty
  under -40 dBFS peak), `voice_effects` (wide: side/mid over 2x and 3 MADs above the take's usual
  for 1 s; filtered: a voice under 300 Hz with under 15% of the usual low energy for 0.8 s),
  `compare_to_written`. `ProjectTimeMap.quarters_at_time` maps project seconds back to quarters
  (ramps included) so the MIDI lands on REAPER's bars and beats.
- **`render_sketch(unpack=True)`**, the default: after all renders, per take track, one separation
  pass (all stems), the vocal lined up (`_align_core`, the aligner's body, now also handing back
  its alignment and time map), the sung MIDI on a ReaSynth track, effect regions, the stems that
  play, the raw take renamed, all coloured, everything but the lined-up vocal muted, in a folder
  `Take #<seed> (YuE2)`. A failure leaves the raw take and warns. `compose_melody` takes are never
  unpacked (no written melody to line up with).
- **Live** (a new scratch tab, `Documents\REAPER Media\Orpheus scratch\unpack check.rpp`, the
  song's tab untouched): Chorus 1 sung by YuE2 seed 8602 and unpacked in 34 s. It sang 1.2% fast
  and was 2 s late by bar 26; on the bars the worst window was 0.08 s off (median 0.02 s); 39 of
  44 written notes sung as written; the folder (`ISBUS 1 1` .. `ISBUS 2 -1` in the saved .rpp),
  colours and mutes as designed. That render had drums and guitar (the full take 2 had none).

---

## 2026-10-28 — Melody v2 and the full-song vocal: YuE2 sings a male voice an octave down

The owner approved mix v1 and asked for the whole song sung: the "window" chorus locked, the
v4 rhyme fixes kept, and a melody where rhyming lines land on the same beat. Melody v2 is in the
song's `lead_sheet.json` (v1 kept as `lead_sheet.v1.json`): every sung section from Verse 1 to
the Outro Tail, 559 notes, each rhyming pair on one rhythm (verse rhymes on beat 4, chorus
rhymes on beat 3 and held, the 6/8 bridge's last four lines shortened to 1.5 bars so its rhymes
fall on the third pulse of each phrase). One part from bar 5 to bar 90: the tail's 86 -> 70 BPM
glide is sung steadily and drifts 0.57 s, fixed in the stem afterwards.

**Two pipeline bugs found before rendering:**
- **YuE2 sings a male voice an octave under the score.** Checking how far sketch 8601 sat from the
  grid, its pitch was a steady 12 semitones under the sheet in every section, and a held G3 had its
  fundamental at 98 Hz (G2) with harmonics at 196/294/392/490 Hz. YuE2's own plan for an "intimate
  male voice" (spike run 1) is written at E4-E5. So YuE2's dialect writes a male voice an octave
  above its sound, as a tenor part sits in treble clef, and every male sketch so far was sung an
  octave low (8601's verse at G2-Eb3; the falsetto "please" never went up). `export_yue2` now
  writes the melody `vocal_shift` semitones up: 12 when the style names a male voice and no female
  one, `LeadSheet.yue2_vocal_shift` overrides; `import_yue2` / `import_yue2_score(style=...)` undo
  it, so a planned score lands at the pitch it's sung. The sidecar's pitches are the score's.
- **Words with no notes went to YuE2.** A score is sung note by note, but a section with lyrics and
  no melody (the PA Hold's announcement) still sent its words, which YuE2 would fit in somewhere and
  push the rest off their notes. `render_sketch` now leaves those words out (score mode only;
  `compose_melody` keeps every word) and says so.

**The takes** (seed 8601, rendered once the owner's game freed the GPU; 97-115 s each for
~230 s of audio, peak ~6 GB): take 1 (#8601) stopped by itself at 175 s, at the empty PA Hold,
so it has no final chorus or outro; take 2 (#8602) sang the whole song; take 3 (#8603,
`yue2_vocal_shift=0`) is 8601's low register, for comparison. The octave fix held: takes 1-2
sit 0 semitones off the sheet, take 3 the intended -12. The words came through (take 2: 0.88-0.99
word match per section against the lyrics, by Orpheus's own transcription).

**YuE2 doesn't hold its score's tempo.** Take 2 ran steadily ahead (about -30 ms per second,
~88.6 BPM against Q:86, 3 s early by 100 s), fell 3.7 s behind through the bridge and the PA
Hold, and caught up again; take 3 strayed up to 8.7 s. One offset can't place a take like that.
The scratch aligner (`align_v2.py`, a candidate Orpheus tool) maps the written melody onto the
sung pitch with DTW (50 ms frames, pitch class + voicing), cuts the stem at breaths (and long
phrases at their quietest point, pieces <= 2.5 s), and moves each piece to its bar on REAPER's
own timeline (the 6/8 bridge and the slowing tail included), no stretching. After it, every 8 s
window sits within about +-0.1 s (mostly +-40 ms), 75-95% of the sung pitch within a semitone of
the sheet; the bridge is looser (50-67%). YuE2 also ad-libbed over the PA Hold (take 3 at
-23 dBFS there), so bars 67-69 are silenced in the aligned stems.

**More bugs, found checking the takes:**
- **No track renaming.** The owner asked for clearer track names and Orpheus couldn't: now
  `set_track_params(name=...)` (one undo step; refuses blank, `master`, numbers, GUID shapes and
  duplicates, so name lookup stays unambiguous). The takes and the v1 leftovers are renamed.
- **No tool could colour a track.** The bridge had `set_track_color` (tested) but no MCP tool
  exposed it; `set_track_params(color="#RRGGBB")` now does. The song's tracks are colour-coded by
  role (vocal pink, PA yellow, keys blue, bass purple, drums orange, strings teal/mint, raw takes
  lime, v1 leftovers slate grey). The owner also asked for the whole song documented as a sheet
  to paste into Google Sheets: `Attention, Please - song doc (paste into Sheets).tsv` in the song
  folder, built from the lead sheet, REAPER's bar times and the live tracks.
- **A mix render could leave out an offline track.** REAPER took the Lead Vocal's media offline
  mid-session (the second time that day); its own render came out silent, but the mix render was
  loud enough to pass the silence check, just without its vocal (chorus 1 at -15.3 LUFS instead of
  -13.0). Both render handlers now set all media online (action 40101) before rendering.

**What's inside YuE2's WAV.** The owner pointed out that a sketch is one stereo file, so its
effects and parts can't be seen. Take 2 split with BS-Roformer-SW (one 42 s pass, all six stems)
onto silent, pastel-coloured "Take 2 stem" tracks in YuE2's own timing: vocals (94% of the song),
piano (86%), bass (59%), other (42%), and no drums or guitar at all (peaks -48 / -46 dBFS, so
those two are labelled empty). The sung line, from the lined-up Lead Vocal, is 624 MIDI notes on
"Take 2 sung melody (MIDI)". Against the 559 written notes it's the same note 90% of the time in
the outro, 84-88% in chorus 2 and the final chorus, 68-79% in verses and pre-choruses, and 50% in
the bridge, where YuE2 rewrote the most; the breathy falsetto tags don't track. Both tables are in
the song doc. Mix v2 is unchanged (chorus 1 re-rendered at -13.0 LUFS, same spectrum).

The guide track now carries the written v2 melody (559 notes, concert pitch) to compare with the
sung MIDI. In bar 87 YuE2 sang "nev-" on Db where the sheet had C; the owner liked it, so it's in
the sheet now (`lead_sheet.json` outro, and the guide). **The owner's requests, the reasons
behind them and a ranked list of UX improvements** are in
`docs/ux/2026-10-28-attention-please-requests-and-ux.md`; future sessions add to that log.
- **The default separator could be a dereverb model.** `_SEPARATOR_TASKS` included `dereverb`;
  with the GPU busy (ASR in the same process) the 7 GB vocal model was filtered out and the rank-1
  5 GB `dereverb/anvuew` got a mix, writing `(reverb)`/`(noreverb)` and no vocals. Dereverb
  cleans an isolated vocal, so it's out of the default lists (an explicit `model_id` still works;
  descriptors use `resolve_dereverb_entry`).
- **`transcribe_lyrics` said "no_vocals" for a fully sung take.** The T2 pre-flight reads the
  whole mix, and PANNs heard YuE2's singing at Singing 0.16 at most (threshold 0.30). A mix-level
  "absent" is now checked on the separated vocal stem, where `build_lyrics`' VAD gate decides; the
  lyrics cache meta gained `absent_check` so old "no_vocals" entries aren't served.
- Not fixed, noted: the separation gates fail these stems (mix consistency -17 dB on YuE2 audio;
  silence honesty uses the same tagger that misses singing), though pitch and words come through
  clean. The gates need calibrating on sung material.

**Mix v2** (`Mixes/Attention, Please - mix v2 (master).wav`): take 2, aligned, on a new "Lead
Vocal" track from bar 5 with the intimate_vocal chain (ratio dialed to 3.03:1) plus a -2.5 dB
high shelf at 7 kHz (the new voice, an octave up from 8601's, ran +11 dB over 8601's chorus at
5-10 kHz); take 3 aligned on "Lead Vocal alt (take 3, low octave)" with the same chain, at
-150 dB for A/B. The old 8601 vocal and the raw takes silenced, nothing deleted. Vocal -17.3 LUFS
alone in chorus 1; limiter threshold -4.45 dB. **Whole song -13.9 LUFS, -1.3 dBTP**; chorus 1
-13.0, final chorus -12.6, verses -15.1 / -13.5, bridge -14.1, outro -14.3.

Owed: the owner's ears on mix v2 and on take 2 against take 3's low register; the aligner as an
Orpheus tool (and `render_sketch` reporting how far a take drifted).

---

## 2026-10-28 — The lofi chorus, mixing and mastering "Attention, Please" (same branch)

The owner loved the cozy hip-hop/lofi beat YuE2 put under sketch 8601's chorus and asked for the
arrangement to nail it, and for a real mix and master. Done by measuring, not guessing:

- **8601's chorus, read from its stems** (drums and bass via 6stem/bsroformer-sw, other via
  htdemucs-ft): YuE2 sang at 87.2 BPM, not 86. Boom-bap drums, straight: kick on 1 and the and of 2,
  snare on 2 and 4, busier kicks every fourth bar, the chorus's last bar dropped, hats barely there.
  A deep sine-like sub (Eb1-C2, 95% of its energy under 94 Hz), one root a bar entering an eighth
  early, a half-step walk into the last bar. Dark keys (95% rolloff 3.5 kHz) comping about 4.5 hits
  a bar on add9 / maj7 / 6 voicings. The mix: centroid 1256 Hz, rolloff 8156 Hz.
- **Rebuilt to match:** drums (513 notes), a ReaSynth sine sub (56 long notes), chorus keys with
  that comping and those voicings (598 notes), rolled and humanized. **MT-PowerDrumKit renders
  silence in this project** (on channel 1 and 10), so the kit is cut from 8601's own drum stem:
  the cleanest isolated kick and snare, plus a rim and a hat derived from the snare
  (`Samples/` next to the project), loaded as RS5k zones ahead of the drum chain.
- **Every value set from the plug-in's display** (a name-based set-read-bisect loop), lofi chains on
  keys, drums, sub, strings, the clean 8601 vocal (now separable, see below) and the PA. Faders set
  by measured loudness per track; master: Express Bus Compressor (2:1, soft knee) -> ReaEQ (+1.5 dB
  shelf at 100 Hz, -2 dB at 350 Hz) -> ReaLimit (ceiling -1.4). **Chorus 1 mastered: -13.3 LUFS,
  -1.3 dBTP, centroid 1360 Hz, rolloff 8226 Hz** (8601: 1256 / 8156). Whole song -16.4 LUFS
  integrated, with a vocal only from bar 5 to 28 so far. `Mixes/Attention, Please - mix v1
  (master).wav`.

**Pipeline bugs found and fixed on the way:**
- **Vocal separation always failed:** `vocals/melroformer` (audio-separator, no
  `audio_separator_model`) ranked first and can't be run. `resolve()` now skips any
  audio-separator entry it can't load; vocals go to BS-Roformer-SW (22 s for 64 s).
- **`render_mix_region`** (new) renders the whole mix with the master chain; it ignores listening
  solos (the owner had soloed a silenced sketch, so the first mix render was silence) unless
  `respect_solos`. `master` (any case) is now a track name for effects.
- **A render over an existing file** made REAPER prompt (stalling the bridge two minutes) or write
  `-001.wav` while the old file was checked. The target is removed first now.
- **The silence check passed near-silent renders:** REAPER had taken the vocal and PA audio offline
  (fixed by `refresh_media`); such renders are ~-183 dBFS floats, not zeros. Silence is now
  "nothing above -100 dBFS".
- **The vocal recipe set ReaComp to 11.4:1 for 3:1:** the ratio slider isn't linear. Compressor
  ratios are now dialed in against the display.
- Also: earlier separation hangs were the GPU busy with a game, not Orpheus.

Owed: the new chorus lyrics ("window" set) and a melody pass on the verse rhymes, then a full-song
YuE2 vocal; the remaining mix decisions by ear (sub amount, hat level, reverb sizes).

---

## 2026-10-27 — Tempo and meter changes, YuE2's full request, fetching instruments (branch `feat/tempo-meter-yue2-instruments`)

The first end-to-end song test ("Attention, Please": E-flat piano pop at 86 BPM, a 6/8 bridge,
a final chorus up a step, an outro that slows to 70) found three gaps. Spec:
[`2026-10-27-song-pipeline-abilities-design.md`](specs/2026-10-27-song-pipeline-abilities-design.md).

- **Tempo and meter changes at any bar.** New bridge verb and tool `set_tempo_map` (points by
  measure position, in bar order, replace or add, ramps via REAPER's linear flag, one undo
  step). `import_audio_files` can put items on an existing track.
- **Sections with their own meter, tempo (`ramp_to_bpm`) and key.** `section_settings`,
  `tempo_map_for`; resolving, realizing and `arrange_lead_sheet` use each section's meter, and
  arrange writes the whole map. The YuE2 export writes `M:`/`K:` changes inside the score
  (YuE2's dialect allows them in both voices) on the finest grid any section needs.
- **Parts.** A YuE2 score has one tempo, so `split_parts` cuts at tempo changes and after a ramp;
  `export_yue2_score` returns `parts`, and `render_sketch` sings each part and places them all on
  the take's track. A ramp is sung steadily and its drift is reported.
- **YuE2's full request** in `render_sketch`: `takes`, `variations` (re-sung from the replay
  JSON), `steps`, `guidance`, `melody_sampling` / `sound_sampling` (merged over yue2.cpp's
  presets), `adapters` (+ `list_yue2_adapters`), `compose_melody` (YuE2 writes the tune,
  `planned_score` returned), `replay_of`. Defaults send exactly the old request.
- Tests: Lua tempo-map suite (69 checks) and import-onto-track checks; Python tests for the map,
  section changes and the full sketch through the fake bridge and fake CLI.

**Live checks, REAPER 7.83, in the owner's scratch `test.rpp`** (through a freshly started
server: this session's own Orpheus connection kept the old tools after `/mcp` reconnect):
- **`set_tempo_map`:** 6/8 from bar 9, 4/4 + ramp from bar 11, 70 BPM at bar 13. Bars 9, 10, 11
  at 20.870 / 22.826 / 24.783 s exactly; the 6/8 bars are 3 QN. **REAPER's ramp is linear in
  time** (bars 11-13: 5.926 s = 8 x 120 / (92 + 70); bar 12 read 81.74 BPM), not per beat: the
  drift estimate and the fake now use that.
- **YuE2 across a meter and key change:** the bridge line in 6/8 and the first final-chorus line in
  F, one score (`M:6/8` header, `M:4/4` + `K:F` in both voices), landed at bar 9 and ended on its
  own (10.0 s). `variations=2` re-sang the replay's 250 semantic tokens with the planning stage
  skipped. (The variation's NAR steps ran 7x slower because a game was holding the GPU.)
- **Instruments:** glockenspiel, soft upright piano and tubular bells fetched with the owner's yes
  (55 files, 30.4 MB, every hash checked). Glockenspiel (6 zones) and soft piano (30 zones)
  loaded and rendered audible. Levels: glockenspiel peaks -26 dBFS (raise it, as its note says);
  a four-note soft-piano chord at velocity 60 peaks +5 dBFS (turn it down).
- **Recipes:** `pa_announcement` added all six effects, nothing refused; the sketch then peaked
  +3.3 dBFS, so the chain needs an output trim in a mix. **A fresh JSFX can't be added by its
  desc** until REAPER indexes it: `JS:Orpheus/orpheus_tape_wobble.jsfx` works and reports
  `JS: Orpheus Tape Wobble`, so recipes now add Orpheus JSFX by path. Its sliders read back.
- **`render_track_region` timed out** on a 10 s region (the 2 s default wait; the WAV was written
  after): it now waits 15 s + 3x the region.

**Building the song (same day).** The owner locked song map v2. Orpheus made the project
itself: new bridge verbs and tools `new_project` (File: New project tab) and `save_project`
(Main_SaveProjectEx only writes a COPY, live: the tab stayed untitled, so the copy is then opened
in the tab with `noprompt:`), `remove_fx`, and formatted values in `get_fx_params`
(TrackFX_GetFormattedParamValue). `import_audio_files` takes `track`.
- **The PA recipe echoed far too much (owner, by ear).** Read back live, the maps had set ReaDelay
  to 316.7 ms for 95, Delay w/Tone Control's feedback to +4.6 dB for -9 (a runaway echo) and
  ReaEQ to 2935 Hz for 1800. Recipes now **dial each real-unit value in**: set, read what the
  plug-in shows, bisect the normalized value, and report any value it can't reach. The PA is now
  one faint 120 ms slap and a 1.8 s hall; on the sketch every value read back as intended.
- **"Attention, Please"** at `Documents/REAPER Media/Attention, Please/`: 89 bars, 4:01, tempo map
  72 -> 86 at bar 5, 6/8 bridge at 53, 4/4 at 67, glide to 70 over 88-89 (exact on the ruler).
  Soft upright piano (chords), sound-pack bass, MT-PowerDrumKit (side-stick clock in verse 1,
  eighths in verse 2, half-time choruses, the pre-chorus stop), cello and violin sections in the
  bridge and final chorus, the PA voice (Windows' Zira, through the PA recipe, peak -7.7 dBFS).
  The song's lead sheet lives next to the project as `lead_sheet.json`.
- **Melody draft 1** (verse 1 to tag 1, Eb3-Eb4, falsetto Bb4 tag; the chorus call is the same
  four-note chime every time) and two YuE2 takes at bar 5 (64 s and 68 s of audio, 29 s to render
  each, both ended on their own).

Still owed: the tape wobble and the stock JSFX maps (RBJ filters, Delay w/Tone Control, Zita
reverb) by ear; the cello's octave; a sketch in parts landing on one track (tempo jump, not a ramp).

---

## 2026-10-25 (later) — Live checks in REAPER 7.83, and the bridge starts by itself (branch `feat/bridge-autostart`)

**Live checks, owner at REAPER 7.83** (every one passed):
- **Bridge + heartbeat v2:** installed copy was from 07-31 and not running; after `install-bridge`
  the bridge came up, heartbeat v2 carries the project, 15–31 ms round trip.
- **Hand edits:** `project_changes` reported the owner's new track "Hand" and a meter change.
  (REAPER's ruler menu in an empty project changed the project's own meter, not bar 5; a one-off
  script set 4/4 + 3/4 from bar 5 instead.)
- **Meter-aware bars:** `get_bar_time` gave bar 5 at 8.0 s, bar 6 at 9.5 s, bar 7 at 11.0 s at 120
  BPM; a marker at bar 6 and a two-bar MIDI item from bar 5 sat exactly on REAPER's bar lines.
- **JSFX envelope range:** points at normalized 0 / 0.5 / 1 spanned the whole lane of
  `JS: Volume Adjustment`'s "Adjustment (dB)" (bottom, middle, top); read back the same.
- **Sound pack:** downloaded with the owner's yes (106 files, 24.5 MB, hashes checked). Piano 36
  zones, bass 13, guitar 48; every test note played and sounded right.
- **`arrange_lead_sheet`:** 8 bars at 92 BPM with chords, bass riff, melody and drums, section and
  lyric markers at bars 1 and 5; instruments were the owner's installed Vital and MT-PowerDrumKit.
- **`render_sketch` into REAPER:** the Chorus alone rendered in 7.1 s and landed at bar 5, beat 1
  (10.435 s), lined up by ear, with the 2 s fade at its end. This closes the round's done
  criterion: a sketch from an Orpheus-written score on a REAPER track.

**Owner request: start the bridge automatically.** They didn't remember how to start it.
`REAPER.exe -nonewinst <script>` was tried first and starts a script inside the open REAPER.
Owner chose the fullest option:
- `install-bridge` adds a marked block to REAPER's `Scripts/__startup.lua` (none existed here);
  `--no-autostart` and `remove-autostart` exist. The owner's own lines would be kept byte for byte.
- `orpheus-mcp start-bridge`, and the first bridge call or `get_connection_status` when REAPER is
  open but the bridge is off (30 s back-off; `ORPHEUS_AUTOSTART_BRIDGE=0` turns it off). Orpheus
  never opens REAPER.
- Bridge core: finds its own file from the chunk (under `__startup.lua` the action context names
  the startup script), and the newest copy wins through a session-only ExtState token.
- **Live:** after a REAPER restart the bridge was up with no clicks; `start-bridge` then said
  "already running"; a forced second copy took over and the first printed that it stopped.

**Numbers:** 1245 passed, 79 skipped; 7 Lua suites (470 checks); ruff and mypy clean.

**Follow-ups, done the same day (branch `fix/bridge-tempo-markers`):**
- Beats are rounded to a millionth in the bridge (and the fake, whose own float math gave
  `0.9999999999999964`), and a time REAPER reports as the very end of a bar becomes beat 1 of the
  next bar. Live: markers at bars 2, 6 and 9 read exactly beat 1.
- `set_time_signature` does **not** stack markers: checked live in an empty tab, seven calls in a
  row left exactly one tempo/time-signature marker at time 0 (REAPER replaces a marker at the same
  position). Nothing to fix; the code comment now says so.

---

## 2026-10-25 — Sung sketches through YuE2 (branch `feat/yue2-sketch`)

Spec: [`specs/2026-10-24-yue2-sketch-design.md`](specs/2026-10-24-yue2-sketch-design.md) (§5 has
what changed while building). Owner said "Build it" to the spec as written.
- **`backends/yue2.py`:** finds yue2.cpp and the two GGUF files under `ORPHEUS_YUE2_DIR`, builds the
  request (always the owner's score, explicit seeds, `wav24`), runs `yue-synth` once per sketch
  under the GPU semaphore, writes `request.json` apart from the output's stem (the replay-JSON
  trap), keeps the CLI log, and reads truncation, seeds and length from it. Tested against a fake
  CLI that prints the real binary's log lines; five deliberate mutations were each caught.
- **`get_bar_time`** bridge verb (handler, hot-reloads): a bar's time on REAPER's map plus the tempo
  and meter there. Asked before rendering, so a closed REAPER fails before the GPU runs.
- **`render_sketch`** (registered only with `ORPHEUS_NC_BACKENDS=yue2`): chosen sections (a
  contiguous run by name) → score check → render → a new time-locked `SKETCH (YuE2) <section>
  #<seed>` track at the section's bar. Warns when REAPER's tempo or meter differs from the sheet's.
- **First real renders on the 3080:** 24.8 s of audio in 8.7–11.9 s, 5.7–5.9 GB peak. YuE2 kept
  writing past the score (it ended on the dominant), so every render hit the length cap. **Owner
  decision:** a cut sketch gets a 2 s fade-out on the REAPER item (`import_audio_files` gained
  `fade_out_s`), reported as normal.
- **Bug found by the suite, fixed** (a146a61): heartbeat reads and stats on Windows could land
  mid-swap and fail (about 1 read in 100 against the fake), dropping the project block or calling
  REAPER "not running". Both retry briefly now.

**Numbers:** 1207 passed, 79 skipped (whole suite on the desktop); 6 Lua suites (458 checks); ruff
and mypy clean.

**Owed live (owner present):** one `render_sketch` into REAPER: the track lands on the section's
bar, the fade is there, and the take lines up by ear.

---

## 2026-10-24 (later) — Lead sheets, the owner's notation, YuE2 scores (branch `feat/lead-sheet`)

Spec: [`specs/2026-10-24-lead-sheet-design.md`](specs/2026-10-24-lead-sheet-design.md). Every
rule of the owner's notation was confirmed with them before code.
- **Readers** for chord charts (`|`, ` / ` split, `C/E` slash, `(xN)`, `E---` fill, `(stop)` and
  free text kept as notes) and bass tab (string+fret slots, `-` hold, silent bars).
- **LeadSheet** model; sections take the sheet as written; `resolve_lead_sheet` expands and warns.
  Melody notation gained dotted values. "Sing it to me" is on the roadmap.
- **YuE2 writer** (`export_yue2`), **checker** (`check_yue2_abc`, built test-first by a background
  agent, reviewed here) and **reader** (`import_yue2`). The writer spells accidentals so YuE2's
  by-letter rule and standard ABC agree; music21 re-reads our exports note for note. The opt-in
  cross-check against YuE's official `abc_tools.py` (pinned commit + sha256, never vendored)
  agrees on 76 scores and found one gap (trailing spaces), now fixed.
- **Owner decision:** the reader trusts the YuE2-rules parser, not music21, because YuE2's own
  scores use its accidental rule.
- **`arrange_lead_sheet`** lays a sheet into REAPER (meter-aware bars, pack-aware instruments,
  no re-loading on re-runs). Chord voicing goes through music21's chord symbols.

**Numbers:** 1136 passed, 78 skipped (`-m "not desktop and not gpu"`); 6 Lua suites; ruff and
mypy clean.

**Owed live:** arrange a real sheet section in REAPER and listen.

---

## 2026-10-24 — REAPER sync built (branch `feat/reaper-sync`)

The PC restarted at 16:56 ET on 10-23 just as this started; nothing was half-written (the
working tree was clean at the spec commit) and the suite re-ran green afterwards.

Spec: [`specs/2026-10-23-reaper-sync-design.md`](specs/2026-10-23-reaper-sync-design.md).
- **Meter-aware bars** (596d30c). `bar_start_qn` asks REAPER's map
  (`TimeMap2_beatsToTime(0, 0, bar - 1)` → `TimeMap2_timeToQN`); after a 4/4 → 3/4 change at
  bar 5, bar 6 is QN 19, not 20. `create_midi_item` counts each bar in its own meter. New items
  from `insert_midi_notes` still round their right edge by the first meter (cosmetic).
- **`get_project_timeline` / `project_changes`** (8047d87). Two read-only bridge verbs and tools.
  The diff matches tracks and items by GUID (a renamed track is the same track; the test for that
  caught a real bug in the first draft), reports one move per moved track using the longest
  common track order, and keeps one baseline snapshot per project on disk. Three deliberate
  mutations of the diff were each caught by its tests.
- **Heartbeat v2** (this branch). JSON content with the open project's identity, refreshed about
  once a second on `time_precise`; `get_connection_status` reports the project.

**Numbers:** 857 passed, 2 skipped; 6 Lua suites (444 checks); ruff and mypy clean.

**Owed live (owner present):** install-bridge plus one bridge re-run (heartbeat v2 is loop core);
check bars against the ruler around a meter change, marker order, the 0/0 inherited meter, beat
units on an x/8 meter; `project_changes` after hand edits; plus the JSFX envelope and sound-pack
checks carried from 10-23.

**Noticed, not fixed:** the hot-reload timer uses `os.clock()`, which is CPU time on macOS and
Linux (wall time on Windows, so it works here).

---

## 2026-10-23 (later) — Six bugs fixed, YuE2 is a GO, sound pack rebuilt (branch `fix/2026-10-bugs`)

**Bugs, each with a test that failed first:**
- **Request ids** (07a37fd). Every tool built a fresh `BridgeClient` counting from 1, and parallel
  read-only calls collided on `request_1.json`. On Windows all 16 threads of the new test died with
  `PermissionError` on the shared `.tmp` file. Ids now come from one lock-protected, clock-based
  allocator (microseconds, < 2**53, plain digits); a lupa test proves the real Lua bridge answers a
  16-digit id with the exact filename.
- **Lyric ASR crash** (6439da1). Reproduced: CUDA transcription aborts with exit 127 ("Could not
  locate cudnn_ops_infer64_8.dll"): ctranslate2 4.4, pinned below 4.5 by whisperx 3.3.1, wants
  cuDNN 8 while torch ships 9. `auto` now proves CUDA in a throwaway child once per process (about
  10 s) and falls back to CPU with a warning; `ORPHEUS_ASR_DEVICE=cpu|cuda` overrides. On this PC it
  resolves to CPU. GPU lyrics would need a whisperx upgrade (open question for the owner).
- **cp1252 decoding** (d4445c9). ffmpeg prints tags and paths as UTF-8; byte 0x9D killed the reader
  thread and returned `stderr=None`, which also crashed the ffmpeg-failure path and hid its
  message. audio-separator had the same mismatch. Both decode as UTF-8 with replacement now.
- **basic-pitch stdout** (0567a24, found while fixing the above). It inherited the server's stdout,
  which is the MCP JSON-RPC channel; its banner could corrupt the stream. Now captured.
- **JSFX envelope scale** (d9ac092). FX envelope points live in the parameter's native range
  (`TrackFX_GetParam` min..max); a JSFX slider's 0..100 turned normalized 1.0 into 0.01. Writes and
  reads now map through the range. Handler change, so hot reload delivers it. Still verify-live.
- **Section naming** (1c6008a). Re-ran the owned July song locally (lyrics kept out of the repo):
  327 words became 5 lines because Whisper gave 1 full stop, 26 commas and 3 pauses over 1 s, so
  repeats could not match. Soft breaks at commas and breaths (> 0.5 s, lines of 3+ words) and a
  12-word cap give 49 lines and verse 1 / chorus 1 / verse 2 / chorus 2, lining up with the
  audio-measured choruses. The song's ending still splits into short alternating pieces.
- **`add_vst_path_and_rescan`** (c9aa7d1). The handler never existed, and the pack it served never
  worked (placeholder URLs and hashes; sfizz would have loaded silent). Replaced by the sound pack
  below; the dead bridge call is gone.

**YuE2 spike: GO** (e37311e, [`pins/2026-10-yue2-backend.md`](pins/2026-10-yue2-backend.md)).
yue2.cpp `8af0174` built with the VS 2022 tools and CUDA 13.2 in about 3 minutes; weights from
Serveurperso/YuE2-GGUF hash-verified. A 60 s song rendered in 28.8 s, peaking at 7.2 GB total VRAM
(about 5.2 GB above the desktop). A bring-your-own ABC score rendered correctly. The owner listened
and said go.

**Sound pack** (c9aa7d1). Three CC0 FreePats instruments (Spanish classical guitar, picked electric
bass YR, Upright Piano KW loud layer; 106 files, 24.5 MB), fetched per file from GitHub at pinned
commits and sha256-checked, read by a minimal SFZ parser and played through RS5k zones. Verified
end to end against the pinned copies; not yet rendered in REAPER.

**Numbers:** 825 passed, 2 skipped (`-m "not desktop and not gpu"`); 376 Lua checks; ruff and mypy
clean.

**Owed on live REAPER** (needs `orpheus-mcp install-bridge` once, then hot reload): a JSFX envelope
point reading back in slider units, and one note rendered through each sound-pack instrument.

---

## 2026-10-23 — Definition agreed, docs caught up, environment repaired (branch `feat/reference-analysis`)

**Definition.** Orpheus keeps Claude in sync with the owner's REAPER session, first and foremost
(the owner's words: "first and foremost REAPER synced, but it should be all of those"). Sync means
four things: REAPER is home base, Orpheus always knows the session, bars follow REAPER's tempo and
meter map, and the Google Sheet stays in step. On top of that it listens (project + owned audio),
explains, and works in the session, asking first and keeping every change undoable. It's built for
one songwriter-producer whose lyrics live in Google Sheets. Every decision is in [`specs/2026-10-23-orpheus-definition-design.md`](specs/2026-10-23-orpheus-definition-design.md):
Claude reads the sheet through the Drive connector (Orpheus never talks to Google); Orpheus will
parse the owner's chord-chart and bass-tab notation; lyric-engine folds into Orpheus as a
beat-map/OTIO export (the repo gets archived later, on a separate OK); non-commercial backends are
switched on per name with `ORPHEUS_NC_BACKENDS`; the Mac had no unpushed work.

**Done today:**
- `server.py` loads its MCP instructions from `data/instructions/00_core.md` (rewritten). Before,
  the hard-coded text pointed Claude at `recommend_changes`/`apply_changes`, stubs outside the
  default profile, and 00_core.md was loaded by nothing. `tests/test_server_instructions.py` fails
  if the instructions name a tool the default profile doesn't register.
- Matchering (GPL-3.0) removed from core dependencies. Nothing imported it. Re-lock dropped
  matchering, patsy and statsmodels; resampy left the environment with them (nothing uses it).
- README, architecture and roadmap rewritten to the definition. The README no longer implies the
  fifteen bridge-only verbs are MCP tools, and no longer says Orpheus "vendors" Matchering.

**Environment drift found and repaired.** The first full run today gave 12 failures and a native
crash on exit (code 139). The failures were order-dependent: each test passed alone. Cause: on
2026-07-30 18:38 the venv had been synced with `--extra analysis`, which swapped torch
2.6.0+cu124 for 2.13.0+cpu (left next to torchaudio 2.6.0+cu124, whose native library then failed
to load) and set setuptools to 83 (no `pkg_resources`, so faster-whisper failed to import). The
failing tests all died inside torch's own `__init__` (`partially initialized module 'torch' has
no attribute 'library'`); most likely an earlier, swallowed failed import of torchaudio left torch
half-loaded. The exact chain wasn't traced, because the repair made it moot. Fix: `uv sync --locked --extra separation --extra dev`
swapped three packages back (torch, setuptools, sympy) from uv's cache. Rule for this desktop:
always that sync; never `--extra analysis`. CONTRIBUTING now says so.

**Numbers (2026-10-23):** 787 tests collected; 768 passed, 2 skipped, 14 deselected (`-m "not
desktop and not gpu"`); 368 Lua handler checks pass; ruff and mypy clean. 54 tools in the default
profile (65 in `full`), 37 bridge verbs plus `__batch__`.

**Next** (spec §4): merge into `main` on the owner's OK, then the bug-fix branch (request ids,
ASR device guard, cp1252 reader, section naming, JSFX envelope scale, `add_vst_path_and_rescan`)
with the YuE2 test on the 3080 alongside it, then REAPER sync (timeline read, tempo/meter-map
bars, heartbeat v2, hand-edit detection), then the lead sheet and ABC, then sheet↔REAPER sync.

---

## 2026-07-25 → 08-01 — Live in REAPER 7.78, first real-music run, vocal session, fifteen new verbs

Recorded at the time in [`pins/2026-07-model-pins.md`](pins/2026-07-model-pins.md) and the
gitignored `.superpowers/sdd/progress-refanalysis.md`; summarised here.

**07-25, live smoke on REAPER 7.78.** All eight FX parameter maps read back from real plugin
instances: three had wrong indices (ReaEQ, ReaDelay, ReaXcomp) and Saturation's "mix" pointed at
bypass; all corrected and marked `live_verified` (63d362e). The WAV-32f render blob was wrong
(rendered 24-bit); the minimal blob renders float (88ad409). `render_track_region` rendered exact
durations and restored solos every time, and the silence check correctly refused a silent region.
Still open: no master-track addressing, so the master can't be rendered.

**07-25, first real-music run** on an owned 200 s mp4 (mp4 input added, e2444f7). Decode 0.5 s,
recon 21 s, PANNs timeline 4 s on GPU, SCNet-XL 4-stem 44 s (real-time factor 0.22), CPU Whisper +
alignment 170 s for 152 s of vocals; 327 words; `locate_lyric` found all three occurrences of the
hook at score 1.00. Calibration evidence: PANNs under-fires on a loud master (singing peaked 0.064
against a 0.30 threshold) and gate 1 read −14.2 dB where it passes at −20. Three new issues,
carried to 2026-10: production ASR auto-picks CUDA and aborts natively on this PC; a cp1252
`UnicodeDecodeError` in a subprocess reader thread; section naming merged everything into
"verse 1". The cuDNN probe added that day (88ee4af, a275f67, c7c9947) protects only pytest.

**07-26/27, stems into the project.** `import_audio_files` (3a8f57e, 67913de), live-verified 4/4
stems. A later `set_tempo` stretched them to "half speed" because items were on beat timebase;
fixed by pinning time base and play rate 1.0 on import (f4394e9, live-verified).
`clone_track_items` and `set_track_params` (27c317d) built a lead plus doubles and a harmony from
one take. ReaPitch and ReaTune were calibrated by rendering a test tone and measuring it: ReaPitch
shift is linear over ±18 semitones; ReaTune exposes only bypass/wet/delta, so pitch-correction
setup is a human step. Traps pinned: ReaEQ's high-pass band is settable but inert by default (use
the low shelf), and saturation after a high-cut regenerates the cut band, so band-limiting goes
last. New verbs `nudge_take_offset`, `clone_item_region`, `trim_track_items`, and **hot reload**
(ae3e694): the bridge re-reads its own file and swaps handlers live.

**07-30, analysis and tidy-up.** Automation-envelope verbs (bb0f6db), section-diff analysis of
repeated sections (450140c) with an honest "inconclusive" verdict when repetitions don't line up
(f8c62c0), `refresh_media` after replacing a file on disk (269a331; REAPER otherwise renders
silence from its header cache), Surge XT calibrated map (28fcffe), `move_track`, `rebuild_peaks`,
`set_track_color`, `rename_track`, `add_region`, `set/get_fx_preset`, `delete_track`, and UTF-8
IPC on the client side (bedbbce; an em dash crashed the cp1252 default). Vocal tuning was done
with a PSOLA pipeline run outside Orpheus (`uv run --with praat-parselmouth`); a natural
note-centre retune replaced an "autotune" first pass after the owner's feedback.

**07-30/31, rebuilding the band as MIDI.** 3045 transcribed notes (bass by pitch tracking, keys via
basic-pitch, drums by band-classified onsets) were written with `insert_midi_notes`, then refined:
bass re-segmented and verified against render metrics; drums re-transcribed in the two filtered
pre-choruses the first pass missed. `add_sampler_zones` (602a5d9, 528e55e, 786505d) builds
RS5k instruments from owned one-shots: mode 2 is required for pitch tracking, and an "obey note-off"
flag stops long samples. A PANNs listening check now judges every render, and it confirmed the
owner's complaints (one version heard as organ, another as synthesizer). The final guitar and bass
use FreePats CC0 samples. An envelope on a JSFX parameter landed at the wrong scale (1.0 arrived as
0.01), flagged VERIFY-LIVE and carried to 2026-10.

**Third-party text fetched.** On 07-30/31, guitar and bass tabs for the reference song were read
from Ultimate Guitar and UkuTabs to cross-check the transcriptions (98% agreement with the
measured bass). This was text only; no audio was fetched.

**08-01, stopped.** The owner had been hearing tuned vocals over the rebuilt MIDI band since the
first MIDI demo, so solo-render checks could never catch the gap with the record; every iteration
made a better karaoke band. The known-good mix was restored (reference instrumental up, MIDI band
muted and kept as an editable layer). **Lesson: MIDI rebuilt from a produced master is an editable
sketch, not a replacement. Say so before the experiment, not after six iterations.**

---

## 2026-07-24 — Reference Analysis Engine BUILT (Phases 0–12, branch `feat/reference-analysis`)

The whole engine designed in the 2026-07-22 spec is now implemented, on `feat/reference-analysis`,
against `docs/plans/2026-07-23-reference-analysis.md` (SDD-tracked task-by-task in the gitignored
`.superpowers/sdd/progress-refanalysis.md`). Twelve phases: **Phase 0** — packaging (conflict-
partitioned `[analysis]`/`[separation]` extras), `CacheFS` (decoded-PCM-hash keying, per-artifact
`meta.json` sidecars, LRU + pinning), the model registry with all 13 registry slots hash-pinned,
vendored MSST SCNet (GPU-verified), 24 committed audio fixtures (75.7 MB, `ci_sparse`/`ci_vocal`),
and both isolated envs (audio-separator's own uv env, D9; basic-pitch's ≤3.11 env). **Phase 1** —
`recon.py` (T1: LUFS, tempo/beat-grid/downbeat/meter + grid confidence, tuning offset, key +
alternates, sections, 8-band sketch) + `recon_reference`. **Phase 2** — `timeline.py` (PANNs SED),
`instrument_timeline` + the §3.1 exposure/absent pre-gate rules. **Phase 3** — the always-available
CPU chord baseline lane (`harmony.py`: template+Viterbi recognizer, extensions, bass-informed
slash/inversion, music21 theory) + `get_chords`. **Phase 4** — both separation engines
(audio-separator subprocess adapter + vendored MSST), §5 verification gates 1–3 (mix consistency,
bleed, silence honesty), `separate_region`. **Phase 5** — gate 4 (cross-model agreement) + the §6
R1–R6 escalation ladder, `verify_stem`, and full empirical calibration
(`data/calibrated_thresholds.json`, agreement fitted 0.997/J=0.76). **Phase 6** — `descriptors.py`
(§7 `SoundCharacter`: spectral/dynamics/harmonics/stereo/time-fx/pitch) + `characterize`.
**Phase 7** — the `render_track_region` bridge verb (§15.2), Lua data-chunk-aware silence scan.
**Phase 8** — the lyrics pipeline (VAD-gated faster-whisper ASR + whisperX alignment + line/section
assembly) + `transcribe_lyrics`/`locate_lyric` (§14.2's phonetic/masked-profanity fuzzy quote
resolver). **Phase 9** — the §13 chord MODEL lane (vendored BTC-ISMIR19; music-x-lab as a
no-engine skeleton, D12) engaging at T3. **Phase 10** — the 14-rule §15.3 descriptor→intent engine
(`data/intent_rules.json` + `analysis/intents.py`) + `compare_character`. **Phase 11** — the FX
apply verbs (`add_fx_by_name`/`set_fx_param`/`get_fx_params`) + ReaPlugs/JSFX param maps, and a
closed-loop convergence test that drives characterize→compare→apply→render→re-compare against the
fake bridge with a BLIND corrective Q. **Phase 12** — the §9 `analyze_reference` orchestrator (12.1:
answer envelope, question-class routing, the D15 T3→T4 tier-ceiling bump for `sound_at`/
`compare_track`) and, this task (12.2), the last build task: `data/vst_catalog.json` (§8.1's
instruments + effects tables transcribed, 26 entries — Valhalla's Supermassive/FreqEcho/
SpaceModulator and Voxengo SPAN/Youlean Loudness Meter split into per-plugin rows so intent
matching doesn't blur distinct effects together), `suggest_free_vst` (pure keyword lookup, zero
network calls, recommend-only), and `clear_analysis_cache` (wraps `CacheFS.clear`,
`destructiveHint`).

**Pins recorded:** engines (pin a, Phase 0 — all 13 registry slots hash-pinned; owned-mp3 timing
re-run still human-deferred, see below); the SED head (pin d, Phase 2 — resolved as an honest tie:
upstream `panns-inference` only ships `Cnn14_DecisionLevelMax` regardless of the head string
requested, so `DecisionLevelAtt` is recorded as that same engine, a documented scope limit, not a
fabricated distinction); calibration (Phase 5.3 — agreement gate fitted 0.997/J=0.76, five §16
constants live at their fallback values with provenance recorded, and the absent-fire guard TRIPPED
exactly as designed, refusing a fitted value that would have suppressed 24% of frames). Chord
ear-check (pin b) and lyrics ear-check (pin c) are **not** pinned — they need a human ear on owned
audio and are carried into the deferred checklist below.

**The 15 Deviations** (full table: `docs/plans/2026-07-23-reference-analysis.md`'s Deviations Log,
D1–D15; all deliberate, all reasoned there) — condensed: D1 reordered the spec's four pin
prerequisites to match when their slice deliverables actually exist. D2 split "gated stems" into
gates 1–3 (Phase 4, no second-model dependency) vs. the agreement gate + ladder (Phase 5). D3 gave
the tagger and the intent rule engine explicit module homes (`timeline.py`, `intents.py`) the spec's
module list never named. D4 renders test fixtures headlessly (MIDI → `sfizz_render` CLI + CC0
samples) instead of through a live REAPER, for CI-safety. D5 places FX-loop iteration/plateau
enforcement on Claude, not Orpheus (no session state to count against) — the two guard constants are
exported in tool docstrings, never silently enforced server-side. D6 lets the Phase-0 pin run swap a
404'd/broken registry slot for its documented alternate as a data change. D7 moves calibrated
thresholds into `data/calibrated_thresholds.json`, loaded as config overrides with a hash that busts
stale gate caches on re-calibration. D8 makes `ci_vocal`'s vocal lane deterministic Windows-SAPI TTS
reading known lines, so the lyrics accuracy bar is machine-checkable on any box. D9 (exec-discovered)
moved audio-separator into its own isolated env — every release transitively caps `fastmcp<3.4`,
incompatible with the MCP server's own floor. D10 (exec-discovered) split `BeatGrid.confidence`
(grid alignment) from an additive `meter_confidence` (3-vs-4 margin ratio) — one field was
overloaded for two signals. D11 (exec-discovered) scoped the ≥90% majmin baseline bar to
synthesized progressions and the fixture's chords STEM, not the dense full mix (~0.20, template
matching's honest ceiling there — the model lane's job). D12 (exec-discovered) recorded that
audio-separator cannot actually load BS-RoFormer ep17 (a false spec claim); it's marked
`engine_status:"no-engine"` and the 4-stem rank order became SCNet-XL (MSST) > htdemucs-ft
(audio-separator). D13 (exec-discovered) gave multi-target registry entries per-stem
`tagger_classes_by_target`, closing a bleed-gate blind spot where a union class list let vocal
energy read as clean on a drums stem. D14 (exec-discovered) shipped `verify_stem`'s contract as the
flat `GateSet` model instead of the spec's nested shape, for one shared shape across every §9 gate
surface. D15 (exec-discovered) has `_class_ceiling` permit a T3→T4 climb for `sound_at`/
`compare_track` — a literal `min(QUESTION_TIERS, max_tier)` would make the R3-complement escalation
rung the plan itself carries forward permanently unreachable.

**Carried, closed here:** Task 11.2's carry — §15.3 rule 1 (presence boost, ReaEQ bell) has no
encoded Q/bandwidth policy in `data/intent_rules.json`'s `apply` block. No data change: the Q Claude
sets on the actual `ReaEQ` band when applying the rule is Claude-side judgment, same as every
un-mapped third-party-plugin instruction — the rule table fixes the trigger, the shape, and the
center frequency; bandwidth is not part of the closed-form contract.

**Deferred to a human** (full detail in `.superpowers/sdd/progress-refanalysis.md`'s Deferred
section — gitignored, summarized here since nothing else records it): re-running the Phase-0 engine
pins against an OWNED mp3 with an actual ear-check on the resulting stems (timings/downloads are
already automated; only the listening is pending), plus an owned-audio spot-listen on the `ci_sparse`
fixture; the full desktop calibration run + a 6-song owned-audio ear panel to re-fit the §16 fallback
constants outside the fixture domain; live-REAPER render + FX smoke — specifically the ReaComp/
ReaXcomp param-ORDER warning carried since Task 11.1 (mapped as threshold/ratio/attack/release,
unverified against the real plugin), the `render_track_region` WAV-format blob, `I_FXEN` master-bypass
behavior, and real float-WAV header layout through the silence scan; the chord (pin b) and lyrics
(pin c) hand-check certifications against owned songs; and hardening `fetch-models`'s audio-separator
config-sidecar warm-up (Task 4.1's Important#1 carry — it currently fetches sidecars at first
separation, a cold-box §1.1 violation until pre-staged at install).

**Gate this session (Task 12.2 — the catalog/cache-admin/docs task closing Phase 12):**
`pytest -q -m "not desktop and not gpu"` → **684 passed, 2 skipped, 14 deselected** (was 655/2/14 at
Task 12.1; +29 for `data/vst_catalog.json` + `suggest_free_vst` + `clear_analysis_cache`);
`scripts/run_lua_tests.py` → **123 passed, 0 failed** (unchanged — this task touched no Lua); `ruff
check` clean; `mypy src` clean. Every build task in the plan is now complete; what remains is the
deferred-human list above plus the live end-to-end demo (12.3).

## 2026-07-22 — Reference Analysis Engine spec (docs-only session, off-site)

Hotel session, no code by design (home PC has local-only work in flight). Produced the full
design spec for the song-analyzer direction: **`docs/specs/2026-07-22-reference-analysis-design.md`**.
Read that top to bottom to resume — §12 is the exact next-session sequence (desktop
experiments → `writing-plans`). Highlights: local-only/free-only constraint set; staged
recon→route→separate→verify→escalate pipeline with reference-free quality gates; dual
inference engines (audio-separator + vendored MSST for SCNet — audio-separator lacks SCNet,
verified); RoFormer/SCNet-era model registry with checkpoint-availability verified per slot;
§13 harmony engine (complex chords first-class: BTC large-voca + music-x-lab ISMIR2019 +
bass-informed slash detection + in-house baseline; madmom excluded — no py3.12 install);
§14 lyric-anchored navigation ("after the line …" → faster-whisper + whisperX on the isolated
vocal stem, fuzzy `locate_lyric`); §15 closes every open question (calibration protocol,
render mechanics, the 14 launch FX-intent rules, VRAM guard). Spec survived four adversarial
verification passes (separation claims; chord/lyrics tooling; a design-logic/edge-case audit
that found 7 wrong-as-written behaviors — incl. the FX loop converging toward mp3 codec
artifacts, Whisper hallucinating lyrics on instrumentals, walking-bass false slash chords,
render-solo contamination — and ~19 unspecified policies; and a final implementer-coherence
audit that closed 6 patch contradictions, added normative tool contracts to §9, per-slice
acceptance bars to §12, and the §16 constants appendix). Status: authoritative; only the §12
empirical pins remain before writing-plans. **Not done here:** any code, any implementation
plan — that starts at the desktop per §12.

## 2026-07-18 — LIVE SMOKE PASS (REAPER 7.77, Slices 1+2)

First end-to-end run against a live REAPER. Bridge installed via `install-bridge` + run as a ReaScript action; `~/.orpheus_bridge` heartbeat confirmed (Lua falls back `HOME`→`USERPROFILE`, so it matches the Python default on Windows). Built a 5-section, 18-bar A-minor ballad (Intro/Verse/Chorus/Verse/Chorus) via `set_tempo` + `add_marker` + `_build_section` per section.

**Confirmed live:** connection (7.77/x64); `list_installed_fx` returned 252 plugins (`EnumInstalledFX` works live); tempo/4-4; 4 tracks (drums/chords/bass/lead); 5 section markers visible; **plays straight through all 18 bars with no drop-out** — each track has exactly ONE MIDI item spanning the whole song, so the multi-section item-length fix (`insert_midi_notes` D_LENGTH growth) is verified on real hardware. Drums audible. User verdict: "full pass."

**Open (quality, not correctness):** stock ReaSynth timbre + zero mixing/FX + algorithmic parts = "scaffold, not a produced record" (sounds basic/robotic). Next lever = instrument selection actually using the user's installed VSTs, then an effects/mixing layer (the deferred editing-parity slice). NOT a bug — the documented limit.

## 2026-07-18 — Slice 2: the songwriting system — full-song composer (tested against fake/lua; live smoke pending)

**Built the full-song composer** — the second "ask in words, get an editable, audible result" slice, this
time a whole sectioned song rather than one loop:

- `parse_melody` (`theory/melody.py`) — a compact melody notation (`"A4:q C5:q E5:h"`, `r:dur` for
  rests) into sequential note dicts; snaps into `key`/`mode` if given so a model-authored line stays
  in key without hand-computing scale degrees.
- `DRUM_PATTERNS` (`theory/patterns.py`) — named step-grid patterns (`backbeat`, `halftime`,
  `fourfloor`) resolved through the existing `parse_drum_grid`, so callers say "halftime" instead of
  spelling out a grid.
- `add_marker` — a new bridge verb + tool wrapping `AddProjectMarker2`, placing a named marker at a
  1-based bar.
- `create_melody` — thin tool wrapper writing a `parse_melody` line to a track.
- `_build_section` / `build_section` — lays one section (chords + bass + drums + optional melody) at
  a bar offset onto shared named tracks, reusing every Slice-1 helper (`resolve_progression`,
  `voice_lead`, `bassline_notes`, `parse_drum_grid`, `select_instrument`, `_write_notes`,
  `load_drumkit`). Takes an optional caller-owned `instruments_loaded` set so a multi-section caller
  loads each track's instrument at most once instead of once per section.
- `arrange_song` — the orchestrator: sets tempo, then walks a `sections` list (`{name, bars,
  progression, drums?, melody?}`), placing a marker + a full section per entry end-to-end, sharing
  one instrument inventory and one `instruments_loaded` set across all sections. One call, one
  audible multi-section song.
- `place_lyric_markers` — places model-authored lyric lines as markers (`lines[i]` at `at_bars[i]`);
  the tool docstring is explicit that lyrics must be original text, never a copyrighted song's.

**Mid-slice fix**: `add_instrument(kind="drumkit")` was not idempotent — every call stacked three more
`ReaSamplOmatic5000` instances onto the track instead of detecting an existing kit, unlike the
`kind="named"` path. `arrange_song` calling `_build_section` once per section would have piled up
duplicate drum voices on every section after the first. Fixed by probing with
`TrackFX_AddByName(..., false, 0)` (find-only) before adding, mirroring the named-instrument path;
regression-tested at the Lua-handler, fake-bridge, and tool level (`e3a7422`).

**Tested:** unit tests (`parse_melody` tokens/rests/key-snapping, `DRUM_PATTERNS` resolution) +
`FakeReaperBridge` contract tests for `add_marker`/`create_melody`/`build_section`/`arrange_song`/
`place_lyric_markers` + the lupa-driven Lua handler suite exercising `add_marker` and the idempotent
drumkit probe against a stubbed `reaper`. Also added `tests/test_registry.py::test_arrange_in_default_not_explain`
and `test_arrange_in_full_profile`, confirming the `arrange` category (wired into `default` in Task 3)
is present in `default`/`full` and absent from `explain`. Full gate run this session: **`pytest -q` →
186 passed, 2 skipped**; **`scripts/run_lua_tests.py` → 50 passed, 0 failed**; **`ruff check .` → clean**
(one `B905 zip() without strict=` finding in `tools/arrange.py`, fixed by adding `strict=True`, itself
already guarded by an explicit length check); **`mypy src` → clean, 37 source files**.

### Pending live verification (explicitly not done — do not read the above as a live pass)

The live-REAPER smoke test for this slice is the user's next step, not run here. Live-only unknowns
introduced by this slice:

- `AddProjectMarker2(proj, isrgn, pos, rgnend, name, wantidx, color)` — the Lua assumes this exact
  signature and return shape (created marker index) per the REAPER 7.x ReaScript docs; the fake and
  the lua-stub tests do not depend on the real API, so this is genuinely unconfirmed until a live
  `add_marker` call is made and the marker is eyeballed in the timeline.
- Whether an `arrange_song` call actually produces an audible, correctly-sectioned song end-to-end in
  a real project — placement, tempo, and note content are all asserted programmatically; nobody has
  pressed play and listened yet.

Carried forward from the compose-core slice (still open, unrelated to this slice's changes):
`EnumInstalledFX` return shape, `ReaSamplOmatic5000`'s `FILE0`/note-range param indices, the
`MIDI_DeleteNote` descending-delete idiom in `clear_track_midi`, and the sound pack's placeholder
`sha256: "<PIN_BEFORE_SHIP>"` checksums.

**Rejected during this slice:** finding or downloading a reference song the user does not own, to use
as a melodic/lyrical reference or fixture — this was considered and explicitly rejected on copyright
grounds; Orpheus does not fetch or embed audio it has no rights to. **Audio stem ingestion remains
deferred to Slice 4** (`reference-ingest`, tracked in `docs/roadmap.md`), and is scoped, when built, to
audio files the user legally owns — no scraping, no un-owned reference tracks.

---

## 2026-07-18 — Compose-core slice: NL → audible section (tested against fake/lua; live smoke pending)

**Built the M4 compose slice** — the first "ask in words, get an editable, audible section" path. Four
atomic compose tools plus one orchestrator:

- `create_chord_progression` — writes a voice-led chord progression as MIDI (Roman numerals with a
  `key`, or absolute chord symbols), auto-loads ReaSynth so it's audible on drop.
- `create_bassline` — follows the same chord notation, `style` root/root_fifth/octave, bass-register
  ReaSynth.
- `create_drum_pattern` — parses a `kick:`/`snare:`/`hat:` step grid into hits and loads the stock
  3-voice kit.
- `humanize_pass` — seeded timing/velocity jitter + optional swing; reads a track's notes, transforms
  them, and replaces them in place (deterministic given the same `seed` — asserted by a dedicated
  same-seed-same-output test).
- `compose_section(genre, bars, key)` — the orchestrator: sets tempo from the genre profile, creates
  `drums`/`chords`/`bass` tracks, writes a one-bar backbeat + a voice-led progression (repeated to
  cover `bars`) + a root-note bassline, and loads the best available instrument per role. One call,
  one audible section.

**Three new bridge verbs** (`src/orpheus_mcp/bridge/lua/orpheus_bridge.lua`) back the above:
`list_installed_fx` (wraps `EnumInstalledFX`, read-only, capped at 20000), `add_instrument`
(`kind="named"` idempotently adds an FX by name; `kind="drumkit"` adds three `ReaSamplOmatic5000`
instances, one per sample, each pinned to its GM note via `FILE0` + normalized param indices 3/4),
and `clear_track_midi` (descending `MIDI_DeleteNote` loop + `MIDI_Sort`, added specifically so
`humanize_pass` can replace notes rather than duplicate them).

**Instrument selection** (`src/orpheus_mcp/instruments.py`) is a deterministic ladder:
explicit override → the user's own installed instruments (curated per-role allowlist —
Vital/Surge XT/Pianoteq/Kontakt for keys, similar for bass, MT-PowerDrumKit/Battery/EZdrummer/
Superior Drummer/Kontakt for drums — substring-matched against `list_installed_fx`) → the optional
consent-gated sound pack → stock fallback (ReaSynth for melodic roles, 3× `ReaSamplOmatic5000` for
drums). `compose_section` calls `list_installed_fx` once up front and threads the inventory through
all three role picks, so composing prefers what the user already has installed before ever touching
stock or the pack.

**Drum one-shots** (`src/orpheus_mcp/drumkit.py`) are stdlib-synthesized (kick/snare/hat, plain
`math`/`wave`/`struct`, no external deps) unless bundled CC0 WAVs are present in `data/drumkit/` —
license-clean either way, no download required to compose.

**`install_sound_pack`** (`src/orpheus_mcp/soundpack.py`) is consent-gated and never runs
automatically: it downloads pinned artifacts (one BSD-2-Clause sfizz build, one CC0 SFZ patch),
verifies each against a pinned sha256, and raises on any mismatch before writing anything.

**Tested:** pure unit tests (theory/chords, patterns, instruments ladder, drumkit synthesis,
soundpack checksum logic) + `FakeReaperBridge` contract tests for all three new verbs and all five
compose tools + the lupa-driven Lua handler suite exercising the same verbs against a stubbed
`reaper`. Full suite: **167 passed, 2 skipped**; Lua suite: **44 passed**; `ruff check .` and `mypy`
both clean. No real REAPER was launched for this slice.

### Pending live verification (explicitly not done — do not read the above as a live pass)

The following are proven only against the fake bridge / stubbed Lua and are flagged in the bridge
source as "verify live" — none of this has been run against real REAPER yet:

- `EnumInstalledFX` return shape — the Lua assumes `(retval, name, ident)` per the REAPER 7.x
  ReaScript docs; unconfirmed against an actual installed-plugin list. Fallback path (reading
  `reaper-vstplugins*.ini`) is unimplemented if this doesn't hold.
- `ReaSamplOmatic5000`'s `FILE0` config-parm name and the note-range param indices (3 = min, 4 = max,
  normalized `n/127`) — copied from the Task 6 research note, not yet confirmed against a live RS5k
  instance.
- The `MIDI_DeleteNote` descending-delete idiom in `clear_track_midi` — correct against the fake and
  the Lua stub, unverified against real `MIDI_CountEvts`/`MIDI_DeleteNote` semantics.
- Actual audible playback of `compose_section("lofi")` — tempo range, track creation, and note
  content are all asserted programmatically; nobody has pressed play and listened yet.

Also still a placeholder: the sound pack's `PACK` entries in `soundpack.py` carry
`sha256: "<PIN_BEFORE_SHIP>"` — the real pinned checksums are not filled in, so `install_sound_pack`
cannot succeed against the real URLs yet. Pinning the checksums, running the live-REAPER smoke test,
and correcting any of the constants above if live behavior differs are the user's next steps (Task
15, steps 1–3 in `.superpowers/sdd/task-15-brief.md`).

---

## 2026-07-15 — LIVE SMOKE PASS (M0 + M1) + M2 exercised against real REAPER

First-ever contact with live REAPER, and everything held:

- Launched REAPER 7.77/x64 with the bridge script as a command-line
  argument (`reaper.exe -nosplash <path>\orpheus_bridge.lua`) — no manual
  action-list step needed; the defer loop and heartbeat came up on their own.
- `get_connection_status` -> `{ok: true, reaper_version: '7.77/x64'}`.
- M1 roundtrip: `create_track` returned a stable GUID; `create_midi_item` +
  `insert_midi_notes` wrote a C4-E4-G4 arpeggio in beats; `get_track_midi`
  read it back at exactly beats 0.0 / 1.0 / 2.0 with durations and
  velocities preserved. The beats<->PPQ math agrees with
  `tests/fake_reaper.py` on real REAPER.
- M2 live: `analyze_harmony` on the read-back notes detected C major
  (confidence 0.81) and correctly declined Roman numerals on monophonic
  material; `analyze_groove` read "hard-quantized, machine-flat dynamics" —
  the honest description of a programmatic insert.

The queued 5-minute task below is done; kept for the manual-run steps.

---

## ▶ NEXT SESSION — resume here

**Where things stand:** the Windows Desktop PC is fully set up (deps synced, tests green, bridge script installed into `%APPDATA%\REAPER\Scripts\orpheus\`, REAPER 7.73 detected at `C:\Program Files\REAPER (x64)`). M0 **and the M1 core** (tracks, transport, PPQ-correct MIDI write/read/transpose) are merged and verified against the behavioural REAPER fake. The one thing no machine has done yet: run the handlers against **live REAPER**.

### ⏱ Your 5-minute task: the in-REAPER smoke test (M0 + M1)

1. Open REAPER. **Actions → Show action list → "ReaScript: Run…" → `orpheus_bridge.lua`**
   (it's in `%APPDATA%\REAPER\Scripts\orpheus\`; the installed copy already includes the M1 handlers).
   Console should print: `Orpheus bridge listening in: C:\Users\mal0s\.orpheus_bridge`.
2. M0 check — in a terminal at the repo root:
   ```powershell
   uv run python -c "from orpheus_mcp.bridge.client import BridgeClient; print(BridgeClient().call('get_connection_status'))"
   ```
   Expect `reaper_version: '7.73/win64'`. A clean `BridgeTimeout` (not a hang) means the .lua isn't running.
3. M1 check — insert a C-E-G arpeggio and read it back:
   ```powershell
   uv run python -c "from orpheus_mcp.bridge.client import BridgeClient; c = BridgeClient(); g = c.call('create_track', name='Orpheus M1 smoke')['guid']; c.call('insert_midi_notes', track=g, notes=[{'pitch': 60, 'start_beat': 0.0, 'duration_beats': 1.0, 'velocity': 100}, {'pitch': 64, 'start_beat': 1.0, 'duration_beats': 1.0, 'velocity': 100}, {'pitch': 67, 'start_beat': 2.0, 'duration_beats': 2.0, 'velocity': 100}], at_bar=1); print(c.call('get_track_midi', track=g))"
   ```
   Expect: a new "Orpheus M1 smoke" track appears with a 1-bar MIDI item; the printed notes read back at beats 0.0 / 1.0 / 2.0; open the item and eyeball C4–E4–G4 in the piano roll.
4. Jot the result (pass/fail + REAPER version) in a new dev-log entry. If anything is off, the beats↔PPQ math in `orpheus_bridge.lua` vs `tests/fake_reaper.py` is the first place to diff.

### ⏭ After the smoke: what's next
- **M1 leftovers** (deliberately deferred): FX/mix verbs (`set_track_volume_pan`, `add_fx_by_name`, `set_fx_param`, `get_fx_params` — need the installed-plugin inventory + name→index resolution), `quantize_notes`, `render` tools.
- **M2** — the ANALYZE brain (see [`roadmap.md`](roadmap.md)).
- Optional: install a `lua` interpreter to un-skip the 2 lua-gated tests (`winget install DEVCOM.Lua` or similar); they run the real `orpheus_bridge.lua` handlers against a stubbed `reaper`.

---

## 2026-07-14 — Windows machine bring-up + M1 merged ✅ (branch `maint/2026-07-14`)

First session on the Windows Desktop PC (the primary REAPER machine). Executed the resume checklist minus the GUI steps, merged the M1 branch, and staged everything for the in-REAPER smoke.

- **`uv sync --extra dev` was broken on this machine**: a fresh resolution picked `numpy 2.5`, which forced the resolver to backtrack `numba` to 0.53.1 / `llvmlite` 0.36 (source-only, requires Python <3.10) — the build failed on Python 3.12. Fixed with `[tool.uv] constraint-dependencies = ["numba>=0.60", "llvmlite>=0.43"]` in `pyproject.toml`; committed the repo's first `uv.lock` (now pins numba 0.66 / llvmlite 0.48 / numpy 2.4.6, all wheels).
- **Merged `origin/claude/m1`** (M1 construction core, commit `829bfe0`) into `maint/2026-07-14` after a full-diff review. Clean merge; nothing trimmed. The 2026-06-12 entry below describes what it contains.
- **Fixed a Windows CLI crash**: `orpheus-mcp install-bridge` copied the script fine, then died with `UnicodeEncodeError` printing "✓/→" to a cp1252 console. Output now degrades via `sys.stdout.reconfigure(errors="replace")`; regression test in `tests/test_cli.py` (simulates a strict cp1252 stdout).
- **REAPER 7.73 confirmed installed** (`C:\Program Files\REAPER (x64)\reaper.exe`, registry + resource dir checked) — *not launched*. Bridge script installed via `uv run orpheus-mcp install-bridge` and verified byte-identical to the repo copy (M1 handlers included).
- **Fixed a live-REAPER-only bug in the merged M1 Lua** (found by API review, locked in test-first): `first_take` called `reaper.GetTrackMediaItem(0, tr, 0)`, but the ReaScript signature is `GetTrackMediaItem(tr, itemidx)` — no project arg (unlike `GetTrack`). Every test passed because the stub in `test_m1_handlers.lua` mirrored the wrong signature; against real REAPER, `insert_midi_notes`/`get_track_midi`/`transpose_notes` on a track that already has an item would have thrown. Corrected the stub first (suite went red: `insert_midi_notes ok (got false)`), then the bridge (green). Re-ran `install-bridge` afterwards, so the `%APPDATA%` copy includes the fix.

**Verified on this machine:** `uv run pytest -q` → **47 passed, 2 skipped** (the 2 lua-gated tests auto-skip — no standalone `lua` interpreter installed here); `uv run ruff check .` → clean. The MIDI round-trip gate (`tests/test_midi_roundtrip.py`) passes as a hard requirement (no longer xfail). The Lua-side M1 handler suite **was** executed here despite the missing interpreter — in-process under Lua 5.4 via `uv run --with lupa python <runner>` → **33 passed, 0 failed**. **Not verified:** anything against live REAPER — that's the 5-minute task at the top.

## 2026-06-12 — M1: construction core ✅

**Built + verified the construction core** — the APPLY verbs and the load-bearing MIDI primitive.

- `bridge/lua/orpheus_bridge.lua` — added static-dispatch handlers: `get_project_info`, `list_tracks`, `set_tempo`, `set_time_signature`, `play_stop_record`, `create_track`, `create_midi_item`, `insert_midi_notes`, `get_track_midi`, `transpose_notes`. The beats↔PPQ math lives here (project QN ↔ take PPQ via `MIDI_GetPPQPosFromProjQN`/`MIDI_GetProjQNFromPPQPos`); `at_bar` resolves the bar→QN offset from the project time signature. Tracks addressed by GUID/index/name (never live pointers); notes inserted with `noSortIn=true` then a single `MIDI_Sort`; per-call note cap enforced.
- `tools/project.py`, `tools/transport.py`, `tools/tracks.py`, `tools/midi.py` — thin FastMCP wrappers over the bridge, beats-in/typed-out. MIDI writes + transport + track creation carry `destructiveHint`; the project reads carry `readOnlyHint`.
- `tests/fake_reaper.py` — extracted `FakeReaperBridge` (wire-protocol harness) + added `FakeReaperProject` and `make_handlers`: a behavioural REAPER fake (tracks/items/takes/tempo/meter + the same 960-PPQ/QN math) that is the executable spec for the Lua handlers.
- `tests/test_midi_roundtrip.py` — flipped from xfail to a real gate: note-in-beats round-trip incl. fractional offsets, bar-relative `at_bar`, and transpose.
- `tests/test_m1_tools.py` — bridge-contract tests + end-to-end tests through an in-memory MCP `Client`.
- `tests/lua/test_m1_handlers.lua` — self-contained (no shell) Lua-side handler suite; `tests/test_bridge_integration.py` runs it through a real lua interpreter (auto-skips without one).
- `tests/lua/run_bridge.lua` — made cross-platform (separator-agnostic path, `dir /b` vs `ls -1`, portable sleep) so the Windows resume machine runs the lua tests too.

**Verified:** `pytest` 48 passed with a lua interpreter (46 + 2 lua-gated tests; the 2 auto-skip without lua). 33 Lua-side assertions green. `ruff check .` clean. No real REAPER launched. **Still TODO in M1's broader scope:** the FX/mix verbs (`set_track_volume_pan`, `add_fx_by_name`, `set_fx_param`, `get_fx_params`) and `quantize_notes` + `render` tools — they remain stubs.

## 2026-06-07 — M0: the REAPER bridge ✅ (commit `8bd4495`)

**Built + verified the file-IPC bridge** — the foundation everything stands on.

- `src/orpheus_mcp/bridge/client.py` — `BridgeClient`: atomic writes (temp→`os.replace`), heartbeat liveness, timeout (clean `BridgeTimeout`, no hangs), sequential request ids, `batch()` composites.
- `src/orpheus_mcp/bridge/lua/orpheus_bridge.lua` — persistent `reaper.defer()` poll loop, **static** dispatch (no `loadstring`), embedded pure-Lua JSON, atomic writes, `EnumerateFiles` cache invalidation (`fileindex=-1`), integer-id filenames (a `1.0` would've broken the rendezvous), `__batch__`.
- `src/orpheus_mcp/install.py` + `orpheus-mcp install-bridge` — per-OS REAPER resource-dir discovery.
- `tools/bridge_status.py` — `get_connection_status` round-trips a live ping (version + latency).
- Default bridge dir moved to `~/.orpheus_bridge` (was a temp dir → could differ between REAPER and the server and silently break).

**Verified:** 12 client + 8 installer Python tests, 19 Lua-side assertions, and a cross-language integration test (real `BridgeClient` ↔ a real `lua` subprocess running the actual bridge). ruff clean. Built test-first.

**Not done (later milestones):** all music logic. The Lua handler table has exactly one entry (`get_connection_status`); analysis/compose/recommend/apply are M1–M3 stubs.

## 2026-06-07 — Initial scaffold (commit `872fe96`)

Repo created from the frontier research: full architecture, `docs/frontier-analysis.md`, professional package skeleton (~30 tools as documented stubs), implemented + tested music-theory core, MIT license, CI. See [`roadmap.md`](roadmap.md) for the M0–M6 plan.
