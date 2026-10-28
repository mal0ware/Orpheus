# "Attention, Please": what the owner asked for, why, and what the pipeline should learn

The first end-to-end song made with Orpheus, Claude and REAPER (2026-10-27/28). This file is
the owner's requests in order, the need behind each one, and what it says about the pipeline,
then the friction we hit and the improvements that would remove it. Future sessions should add to
the log rather than start a new one. The song's own state is in `docs/dev-log.md` (2026-10-28
entries) and in the song folder's sheet (`Attention, Please - song doc (paste into Sheets).tsv`).

## The owner's requests, and why

"Why" is the need behind the words, as it showed in the work; the owner's words are quoted short.

### Writing the song (Oct 27)

| # | Asked | Why | For the pipeline |
|---|---|---|---|
| 1 | Test the pipeline by making a real song end to end: "a yearning JVKE type vibe", a sunlit station, a boy lost or a lover kept apart by a busy life; "everything in the song that happens has a double meaning"; Arctic Monkeys-style detail, "focus on something small and particular" | A real song with a clear emotional brief is the only honest test of the system | The brief (feeling, picture, story, double meaning) is the spec every later decision is checked against; keep it with the song |
| 2 | "a different central image for the chorus" | The first hook didn't carry the idea | Offer alternatives, not one answer |
| 3 | "attention please, but change it up a bit": it's a literal PA call *and* "more of an ask" for her time | The hook has to hold both meanings at once | Double meaning is a hard constraint on every lyric line |
| 4 | "a complicated ahh chorus to sing" | Singability beats cleverness | Check lyrics for singability before melody work |
| 5 | Call and response: "Attention please" repeated, each line answering it | A simple, repeatable hook | Structure ideas come from the owner; turn them into a form quickly |
| 6 | Critique the lyrics "adversarially" as a professional | Wants honesty, not praise | Critique against craft standards, plainly |
| 8 | A final read: first impression, the picture, is it familiar, easy to understand, does it resonate, what makes it memorable; then what's next | A listener's view before spending effort on production | A listener check is a gate before production |

### Giving Orpheus the abilities (Oct 27)

| # | Asked | Why | For the pipeline |
|---|---|---|---|
| 9 | "give YuE2 full capabilities"; fetch "niche instruments and effects on its own"; "turn singing on"; the lead sheet is mine to write; work out meter and tempo changes and "run it by me" | Wants the machine to do the legwork and the owner to make the musical calls | Autonomy on plumbing, collaboration on music: propose, explain, wait for a yes on musical decisions |
| 10 | "make the changes to orpheus. give it those abilities." | Capabilities belong in the product, not in one session | Fix the tool, not just the song |
| 11, 19 | "continue" (after restarts) | Keep momentum across session restarts | Long work must survive a restart with its context |
| 12-13 | Approved `install-bridge`, reconnected, "live-check the new abilities, then... start building" | Verify before building on it | Live checks before real work |
| 14 | Live checks "in test.rpp, it's a scratch project"; approved three downloads by name, size, licence and source | Never risk the real project; downloads are a conscious choice | Test in scratch; ask for downloads with name, size, licence, source |

### Sound and arrangement (Oct 27-28)

| # | Asked | Why | For the pipeline |
|---|---|---|---|
| 15 | "fetch what you need"; the train effect on sketch 2701 is "echoing wayy too much"; "PA voice effects would be cool"; a violin and cello | Judges by ear; wants the story's sounds (the PA) in the song | Effects must be set from what they sound like (the display), and ear feedback must map to a parameter |
| 16 | "seriously change the melody"; lines that don't rhyme "throw the whole thing off" ("Ive been here since 8"); YuE2 "can only do so much if the lyrics straight up dont rhyme" | Rhyme is what makes an AI singer sound natural | True rhymes, landing on the same beat in each pair |
| 17 | Keep the window rhyme ("a really nice bouncy melody"); "I can wait" twice "is really terrible" | Protect what works; no lazy repetition | Keep what the owner likes when revising; never fix by repeating a line |
| 18 | Make the chorus "the cozy hip hop lofi type beat in sketch 8601"; "not mixed/mastered at all"; the effects "arent tuned properly to fit the song" | A favourite moment from an AI sketch is the target | A reference from a sketch has to be analysed and rebuilt as editable parts; mixing is part of done |

### Singing and mixing (Oct 28)

| # | Asked | Why | For the pipeline |
|---|---|---|---|
| 20 | "Good, re-sing it" | Approved mix v1; hear the new lyrics sung | Re-sing must keep everything else in place |
| 21 | "use da gpu" | Waiting is frustrating; the game had closed | Notice when the GPU frees and get on with it; say what is being waited for |
| 22 | Rename tracks "so its more clear which ones you are talking about" | Couldn't map my messages onto the project | Names must say what a track is, which take, and whether it's in the mix |
| 23 | "Keep take 2" | Chose by ear | Present takes as choices with the facts that matter |

### Seeing what's there (Oct 28)

| # | Asked | Why | For the pipeline |
|---|---|---|---|
| 24 | Colour-code tracks "into vibrant bright colors"; "not enough is being documented"; the whole song as something to paste into Google Sheets "just like this"; lyrics will change a lot; "not enough is being seen" because YuE2 renders one WAV with "a lot of stuff going on", like "the cool voice effects that cut in out of nowhere"; loved the outro's "never will" chord | Wants to *see* the song: every part, every choice, in the owner's own format, before rewriting | Documentation and visibility are features, not extras; AI output must be unpacked into editable tracks and MIDI |
| 25 | "Yes, split it" (stems + sung MIDI) | See what YuE2 actually played and sang | Unpack every take by default |
| 26 | "Yes, update it" (written melody on the guide) | Compare written against sung | Written and sung side by side, on the same pitch and bars |
| 27 | "Yes write it in" (YuE2's Db on "nev-"); "take notes of what im asking you to do and why"; UX improvements | Keep a moment the AI improved; make the process itself better | Moments the owner likes must flow back into the sheet; keep this log |

## What the owner keeps asking for

1. **Ear first.** Decisions are made by listening ("echoing wayy too much", "keep take 2").
   Measurements support them; they don't replace them, and when they disagree the ear wins.
2. **See everything, edit everything.** Tracks, MIDI, stems, docs. A WAV that hides parts and
   effects is a problem in itself (#24-26).
3. **Keep the good accidents.** The 8601 beat, the window melody, the "never will" chord, YuE2's
   Db: the owner picks favourites from AI output and wants them kept and reproducible (#17, #18,
   #24, #27).
4. **The machine does the legwork, the owner makes the calls** (#9, #14): fetching, fixing,
   mixing to targets; but lyrics, melody, structure and takes are proposed and approved.
5. **Clarity in the owner's terms.** Track names, colours, bar numbers, a Google Sheet laid out
   like the owner's own (#22, #24).
6. **Lyrics iterate, and must sing.** True rhymes, singable lines, no lazy repeats, protect what
   works (#2-#5, #16-#17).
7. **Momentum.** "continue", "use da gpu": waiting and restarts cost the owner; work should keep
   moving and say what it is waiting for.
8. **Safety as habit.** A scratch project for tests, downloads named with size and licence (#14).

## Friction we hit

| Friction | Where it came from | Cost to the owner |
|---|---|---|
| YuE2's take is one stereo WAV | the model's output | can't see or edit its effects, band or melody (#24) |
| Takes were an octave low (until fixed), drift ~3%, ad-lib over silence | YuE2's dialect and timing | wrong register, vocal off the bars, junk under the PA |
| Unpacking a take took many hand-built steps: separate, align, silence the PA hold, mix, stems, MIDI, compare | no single tool | hours of my scripting, none of it reusable from the owner's side |
| Track names like "SKETCH (YuE2) Verse 1 to Outro Tail #8602" | `render_sketch` naming | the owner couldn't follow my messages (#22) |
| "Silent" meant -150 dB, not muted | no mute in the tools | unclear which tracks are off; raising one means guessing a level |
| Problems found only by measuring afterwards (octave, drift, offline media, `no_vocals`, dereverb) | no checks before or after a render | wrong results that look right |
| GPU blocked by a game; renders of 2-8 minutes each, chained by hand | shared desktop GPU | waiting with no progress shown (#21) |
| Every lyric change means a full re-sing, in a different voice | whole-song renders, new seed per take | slow rewrite loop; the voice the owner liked can change |
| Documentation only when asked | no doc tool | "not enough is being documented" (#24) |
| Two session restarts | long sessions | context had to be rebuilt; preferences could be lost |
| Long, technical messages | me | harder to act on quickly |

## Improvements, in order

### First: unpack, keep, re-sing a part

1. **Done (ef4af9c): one call that sings and unpacks a take.** `render_sketch` (with `align_vocal_take`, now on
   branch `claude/elated-maxwell-7f6f61`) should, by default, leave the take as: the vocal lined
   up on the bars (audible); stems in YuE2's timing; the sung melody as MIDI; markers where YuE2's
   voice effects change; words over empty sections silenced; all named, coloured and grouped in a
   folder per take, everything but the lead vocal muted. Fixes #22, #24-26 and the hand-chaining.
2. **A song document tool.** The Sheets-style document (`make_doc.py` today) as an Orpheus tool,
   regenerated after every change, and the owner's edits read back from their Google Sheet into
   the lead sheet (the README's "Sheet and REAPER in step"). Fixes #24 and makes the lyric rewrite
   happen where the owner already works.
3. **"Keep this."** Lift a moment from a take into the sheet: the sung notes, the chords YuE2
   played, or a groove, for a bar range (`adopt_from_take`). Done by hand for the Db on "nev-"
   (#27) and for the 8601 beat (#18).
4. **Done (8b66e94): re-sing one section** (`fit_lyrics`, then `resing_section`, continuing the take from its own codes). Change a section's words, check syllables and the rhyme's beat against
   the melody before rendering, re-sing just that section in the same voice (YuE2's replay or a
   fixed seed), line it up and splice it in at phrase boundaries. Turns the rewrite loop from a
   whole-song job into a section-sized one.

### Next: a project the owner can read at a glance

5. **Project hygiene by default.** Every track Orpheus makes is named by role, take and status
   ("Take 2 - vocal (on the bars)"), coloured by role, grouped in a folder per take; `mute` in
   `set_track_params` so "off" means muted, not -150 dB; a versioned project save before each big
   pass (mix v1, mix v2) so the owner can go back.
6. **Checks before long jobs.** Before a render: is the GPU busy (a game) and when will it free,
   is all media online, are there solos, is there disk space. Wait and say so, rather than fail.
7. **Progress you can see.** Long jobs report stage and time left; messages lead with what to
   listen to (bars, track names) and keep the technical detail below.
8. **Easy A/B.** Alternate takes on level-matched muted tracks, and short preview renders of the
   section in question, so a choice like #23 takes a minute.

### Later

9. **A song notebook** in the song folder: the brief, this log, decisions and the keep list, read
   at the start of every session, so a restart loses nothing.
10. **Separation checks that trust sung music.** The tagger misses AI singing in dense mixes;
    the separation gates fail good stems on YuE2 audio. Calibrate them on sung material.
11. **References as a tool.** "Make the chorus like sketch 8601" (#18) was done with scratch
    scripts (stems, groove, voicings, spectrum match); make it `match_reference(section, sketch)`.

## What changes right away, without new code

- New tracks get names that say what they are, which take and whether they're in the mix, plus
  bright role colours, from the first time they're created.
- The song document is regenerated after every change, not only when asked.
- Messages start with what changed and what to listen to, by bar and track name.
- When the owner likes a moment, it goes on the keep list and into the sheet if it isn't there.
