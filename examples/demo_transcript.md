# Orpheus demo session (offline, fake REAPER)

Written by `python examples/demo_session.py`; `tests/test_e2e_session.py` regenerates
it and fails if it differs. The server is the real one, started as `orpheus-mcp` and
spoken to over stdio by FastMCP's client. REAPER is not: the server's requests are
answered by `tests/fake_reaper.py`, which keeps the project in memory and does the
bridge's beats, ticks and bar math. Temporary paths show as `<workdir>`.

## Connecting

- The server sent its instructions on connect: "# Orpheus — operating instructions"
- This session uses 23 of the server's tools:

| Tool | Marked as |
|---|---|
| `add_fx_by_name` | changes the project |
| `add_marker` | changes the project |
| `apply_effect_recipe` | changes the project |
| `create_bassline` | changes the project |
| `create_chord_progression` | changes the project |
| `create_drum_pattern` | changes the project |
| `create_melody` | changes the project |
| `create_track` | changes the project |
| `get_connection_status` | read-only |
| `get_fx_params` | read-only |
| `get_project_timeline` | read-only |
| `get_track_midi` | read-only |
| `group_tracks` | changes the project |
| `humanize_pass` | changes the project |
| `list_tracks` | read-only |
| `new_project` | changes the project |
| `place_lyric_markers` | changes the project |
| `project_changes` | read-only |
| `render_mix_region` | changes the project |
| `save_project` | changes the project |
| `set_fx_param` | changes the project |
| `set_tempo_map` | changes the project |
| `set_track_params` | changes the project |

## The session

### 1. Is REAPER there?

Every session starts by checking the bridge answers.

`get_connection_status` {}

```json
{
 "bridge_dir": "<workdir>/bridge",
 "connected": true,
 "reaper_version": "7.0/fake"
}
```

### 2. A scratch tab

Work in a new, empty project so nothing of the owner's changes.

`new_project` {}

```json
{
 "opened": true,
 "project_name": "",
 "project_path": ""
}
```

### 3. Tempo and meter

86 BPM in 4/4, slowing from bar 5 to 70 BPM at bar 9.

`set_tempo_map` {"changes": [{"bar": 1, "bpm": 86, "meter": [4, 4]}, {"bar": 5, "ramp": true}, {"bar": 9, "bpm": 70}]}

```json
{
 "replaced": true,
 "tempo_map": [
  {
   "bar": 1,
   "beat": 1.0,
   "bpm": 86.0,
   "linear": false,
   "meter": [
    4,
    4
   ],
   "qn": 0.0,
   "time_s": 0.0
  },
  {
   "bar": 5,
   "beat": 1.0,
   "bpm": 86.0,
   "linear": true,
   "meter": [
    4,
    4
   ],
   "qn": 16.0,
   "time_s": 11.1628
  },
  {
   "bar": 9,
   "beat": 1.0,
   "bpm": 70.0,
   "linear": false,
   "meter": [
    4,
    4
   ],
   "qn": 32.0,
   "time_s": 23.4705
  }
 ]
}
```

### 4. Keys track

`create_track` {"name": "Keys"}

```json
{
 "guid": "{ORPHEUS-0001}",
 "index": 1,
 "name": "Keys"
}
```

### 5. Chords

i-VI-III-VII in A minor, one chord a bar.

`create_chord_progression` {"track": "Keys", "chords": "i-VI-III-VII", "key": "A", "mode": "minor"}

```json
{
 "chords_written": 4,
 "notes_written": 12,
 "track": "Keys"
}
```

### 6. Bass track

`create_track` {"name": "Bass"}

```json
{
 "guid": "{ORPHEUS-0002}",
 "index": 2,
 "name": "Bass"
}
```

### 7. Bass line

Roots and fifths under the same chords.

`create_bassline` {"track": "Bass", "chords": "i-VI-III-VII", "key": "A", "mode": "minor", "style": "root_fifth"}

```json
{
 "notes_written": 8,
 "track": "Bass"
}
```

### 8. Drums track

`create_track` {"name": "Drums"}

```json
{
 "guid": "{ORPHEUS-0003}",
 "index": 3,
 "name": "Drums"
}
```

### 9. Drum pattern

One bar of kick, snare and hats.

`create_drum_pattern` {"track": "Drums", "pattern": "kick:  x.....x...x.....\nsnare: ....x.......x...\nhat:   x.x.x.x.x.x.x.x."}

```json
{
 "hits_written": 13,
 "track": "Drums"
}
```

### 10. Lead track

`create_track` {"name": "Lead"}

```json
{
 "guid": "{ORPHEUS-0004}",
 "index": 4,
 "name": "Lead"
}
```

### 11. Melody

A four-bar line, kept in A minor.

`create_melody` {"track": "Lead", "notation": "A4:q C5:q E5:h D5:q C5:q B4:h C5:q E5:q G5:h E5:h. r:q", "key": "A", "mode": "minor"}

```json
{
 "notes_written": 10,
 "track": "Lead"
}
```

### 12. Read the melody back

Notes come back in the beats they were written in.

`get_track_midi` {"track": "Lead"}

```json
{
 "notes": [
  {
   "duration_beats": 1.0,
   "pitch": 69,
   "start_beat": 0.0,
   "velocity": 90
  },
  {
   "duration_beats": 1.0,
   "pitch": 72,
   "start_beat": 1.0,
   "velocity": 90
  },
  {
   "duration_beats": 2.0,
   "pitch": 76,
   "start_beat": 2.0,
   "velocity": 90
  },
  {
   "duration_beats": 1.0,
   "pitch": 74,
   "start_beat": 4.0,
   "velocity": 90
  },
  {
   "duration_beats": 1.0,
   "pitch": 72,
   "start_beat": 5.0,
   "velocity": 90
  },
  {
   "duration_beats": 2.0,
   "pitch": 71,
   "start_beat": 6.0,
   "velocity": 90
  },
  "... 4 more"
 ],
 "track": "{ORPHEUS-0004}"
}
```

### 13. A track that isn't there

A failed call comes back as an error with the reason.

`get_track_midi` {"track": "Strings"} **(error)**

```json
"Error calling tool 'get_track_midi': no track named 'Strings'"
```

### 14. Loosen the drums

Seeded timing and velocity drift, so it can be repeated.

`humanize_pass` {"track": "Drums", "timing_ms": 8, "velocity_jitter": 5, "seed": 7}

```json
{
 "humanized": 13,
 "track": "Drums"
}
```

### 15. Section markers

`add_marker` {"name": "Verse", "bar": 1}

```json
{
 "bar": 1,
 "index": 1,
 "name": "Verse"
}
```

`add_marker` {"name": "Slowdown", "bar": 5}

```json
{
 "bar": 5,
 "index": 2,
 "name": "Slowdown"
}
```

### 16. A lyric line

Placed as a marker at bar 3.

`place_lyric_markers` {"lines": ["the window holds the last light"], "at_bars": [3]}

```json
{
 "placed": 1
}
```

### 17. EQ on the keys

`add_fx_by_name` {"track": "Keys", "name": "ReaEQ"}

```json
{
 "already_present": false,
 "fx_index": 0,
 "track": "{ORPHEUS-0001}"
}
```

### 18. Cut 3 dB

Set in dB; the param map turns it into REAPER's 0..1 knob.

`set_fx_param` {"track": "Keys", "fx_index": 0, "param": "gain", "value": -3}

```json
{
 "applied": true,
 "fx_index": 0,
 "fx_name": "ReaEQ",
 "normalized": 0.4375,
 "param": "gain",
 "track": "Keys",
 "unit": "db",
 "value": -3.0
}
```

### 19. Read the EQ back

`get_fx_params` {"track": "Keys", "fx_index": 0}

```json
{
 "fx_name": "ReaEQ",
 "params": [
  {
   "index": 0,
   "name": "param0",
   "value": 0.0
  },
  {
   "index": 1,
   "name": "param1",
   "value": 0.0
  },
  {
   "index": 2,
   "name": "param2",
   "value": 0.0
  },
  {
   "index": 3,
   "mapped_name": "freq",
   "name": "param3",
   "unit": "hz",
   "value": 0.0,
   "value_native": 20.0
  },
  {
   "index": 4,
   "mapped_name": "gain",
   "name": "param4",
   "unit": "db",
   "value": 0.4375,
   "value_native": -3.0
  }
 ]
}
```

### 20. Phone voice on the lead

`apply_effect_recipe` {"track": "Lead", "recipe": "telephone"}

```json
{
 "applied": true,
 "effects": [
  {
   "already_present": false,
   "fx": "RBJ Highpass/Lowpass Filters",
   "fx_index": 0,
   "fx_name": "RBJ Highpass/Lowpass Filters",
   "params": [
    {
     "index": 0,
     "live_verified": false,
     "matched": false,
     "normalized": 0.4,
     "param": "low_cut",
     "shown": null,
     "unit": "hz",
     "value": 400
    },
    {
     "index": 1,
     "live_verified": false,
     "matched": false,
     "normalized": 0.0952,
     "param": "high_cut",
     "shown": null,
     "unit": "hz",
     "value": 3000
    }
   ]
  },
  {
   "already_present": false,
   "fx": "ReaEQ",
   "fx_index": 1,
   "fx_name": "ReaEQ",
   "params": [
    {
     "index": 3,
     "live_verified": true,
     "matched": false,
     "normalized": 0.625,
     "param": "freq",
     "shown": null,
     "unit": "hz",
     "value": 1500
    },
    {
     "index": 4,
     "live_verified": true,
     "matched": false,
     "normalized": 0.625,
     "param": "gain",
     "shown": null,
     "unit": "db",
     "value": 6
    },
    {
     "index": 5,
     "live_verified": true,
     "matched": false,
     "normalized": 0.2308,
     "param": "q",
     "shown": null,
     "unit": "oct",
     "value": 1.0
    }
   ]
  },
  {
   "already_present": false,
   "fx": "Saturation",
   "fx_index": 2,
   "fx_name": "Saturation",
   "params": [
    {
     "index": 0,
     "live_verified": true,
     "matched": false,
     "normalized": 0.45,
     "param": "drive",
     "shown": null,
     "unit": "pct",
     "value": 45
    },
    {
     "index": 2,
     "live_verified": true,
     "matched": false,
     "normalized": 1.0,
     "param": "mix",
     "shown": null,
     "unit": "ratio",
     "value": 1.0
    }
   ]
  },
  {
   "already_present": false,
   "fx": "ReaComp",
   "fx_index": 3,
   "fx_name": "ReaComp",
   "params": [
    {
     "index": 0,
     "live_verified": true,
     "matched": false,
     "normalized": 0.5,
     "param": "threshold",
     "shown": null,
     "unit": "db",
     "value": -24
    },
    {
     "index": 1,
     "live_verified": true,
     "matched": false,
     "normalized": 0.2632,
     "param": "ratio",
     "shown": null,
     "unit": "ratio",
     "value": 6
    },
    {
     "index": 2,
     "live_verified": true,
     "matched": false,
     "normalized": 0.004,
     "param": "attack",
     "shown": null,
     "unit": "ms",
     "value": 2
    },
    {
     "index": 3,
     "live_verified": true,
     "matched": false,
     "normalized": 0.014,
     "param": "release",
     "shown": null,
     "unit": "ms",
     "value": 80
    }
   ]
  }
 ],
 "not_applied": [],
 "notes": [
  "Set from slider ranges read from the plug-in files, not yet checked live: RBJ Highpass/Lowpass Filters. Listen, and adjust by ear.",
  "These are separate changes in REAPER, not one undo step: to back the recipe out, remove the effects it added."
 ],
 "recipe": "telephone",
 "track": "Lead"
}
```

### 21. Bass level and colour

`set_track_params` {"track": "Bass", "volume_db": -4.5, "color": "#3366CC"}

```json
{
 "color": "#3366CC",
 "mute": false,
 "name": "Bass",
 "pan": 0.0,
 "track_guid": "{ORPHEUS-0002}",
 "volume_db": -4.5
}
```

### 22. Fold the band

Keys, bass and drums in one folder.

`group_tracks` {"name": "Band", "tracks": ["Keys", "Bass", "Drums"], "color": "#884422"}

```json
{
 "children": [
  "{ORPHEUS-0001}",
  "{ORPHEUS-0002}",
  "{ORPHEUS-0003}"
 ],
 "index": 1,
 "name": "Band",
 "track_guid": "{ORPHEUS-0005}"
}
```

### 23. Look at the tracks

`list_tracks` {}

```json
[
 {
  "fx_chain": [],
  "guid": "{ORPHEUS-0005}",
  "index": 1,
  "mute": false,
  "name": "Band",
  "notes": [],
  "num_items": 0,
  "pan": 0.0,
  "role": "other",
  "solo": false,
  "volume_db": 0.0
 },
 {
  "fx_chain": [
   {
    "bypassed": false,
    "name": "VSTi: ReaSynth (Cockos)",
    "params": {}
   },
   {
    "bypassed": false,
    "name": "VST: ReaEQ (Cockos)",
    "params": {}
   }
  ],
  "guid": "{ORPHEUS-0001}",
  "index": 2,
  "mute": false,
  "name": "Keys",
  "notes": [],
  "num_items": 1,
  "pan": 0.0,
  "role": "other",
  "solo": false,
  "volume_db": 0.0
 },
 {
  "fx_chain": [
   {
    "bypassed": false,
    "name": "VSTi: ReaSynth (Cockos)",
    "params": {}
   }
  ],
  "guid": "{ORPHEUS-0002}",
  "index": 3,
  "mute": false,
  "name": "Bass",
  "notes": [],
  "num_items": 1,
  "pan": 0.0,
  "role": "other",
  "solo": false,
  "volume_db": -4.5
 },
 {
  "fx_chain": [
   {
    "bypassed": false,
    "name": "VSTi: ReaSamplOmatic5000 (Cockos)",
    "params": {}
   },
   {
    "bypassed": false,
    "name": "VSTi: ReaSamplOmatic5000 (Cockos)",
    "params": {}
   },
   {
    "bypassed": false,
    "name": "VSTi: ReaSamplOmatic5000 (Cockos)",
    "params": {}
   }
  ],
  "guid": "{ORPHEUS-0003}",
  "index": 4,
  "mute": false,
  "name": "Drums",
  "notes": [],
  "num_items": 1,
  "pan": 0.0,
  "role": "other",
  "solo": false,
  "volume_db": 0.0
 },
 {
  "fx_chain": [
   {
    "bypassed": false,
    "name": "VSTi: ReaSynth (Cockos)",
    "params": {}
   },
   {
    "bypassed": false,
    "name": "JS: RBJ Highpass/Lowpass Filters",
    "params": {}
   },
   {
    "bypassed": false,
    "name": "VST: ReaEQ (Cockos)",
    "params": {}
   },
   {
    "bypassed": false,
    "name": "JS: Saturation",
    "params": {}
   },
   {
    "bypassed": false,
    "name": "VST: ReaComp (Cockos)",
    "params": {}
   }
  ],
  "guid": "{ORPHEUS-0004}",
  "index": 5,
  "mute": false,
  "name": "Lead",
  "notes": [],
  "num_items": 1,
  "pan": 0.0,
  "role": "other",
  "solo": false,
  "volume_db": 0.0
 }
]
```

### 24. Look at the timeline

Tempo map and markers on REAPER's bars.

`get_project_timeline` {}

```json
{
 "markers": [
  {
   "bar": 1,
   "beat": 1.0,
   "color": null,
   "index": 1,
   "name": "Verse",
   "time_s": 0.0
  },
  {
   "bar": 3,
   "beat": 1.0,
   "color": null,
   "index": 3,
   "name": "the window holds the last light",
   "time_s": 5.5814
  },
  {
   "bar": 5,
   "beat": 1.0,
   "color": null,
   "index": 2,
   "name": "Slowdown",
   "time_s": 11.1628
  }
 ],
 "project": {
  "length_s": 11.1628,
  "name": "",
  "path": "",
  "state_change_count": 40
 },
 "regions": [],
 "tempo_map": [
  {
   "bar": 1,
   "beat": 1.0,
   "bpm": 86.0,
   "linear": false,
   "meter": [
    4,
    4
   ],
   "qn": 0.0,
   "time_s": 0.0
  },
  {
   "bar": 5,
   "beat": 1.0,
   "bpm": 86.0,
   "linear": true,
   "meter": [
    4,
    4
   ],
   "qn": 16.0,
   "time_s": 11.1628
  },
  {
   "bar": 9,
   "beat": 1.0,
   "bpm": 70.0,
   "linear": false,
   "meter": [
    4,
    4
   ],
   "qn": 32.0,
   "time_s": 23.4705
  }
 ],
 "transport": {
  "cursor_s": 0.0,
  "paused": false,
  "play_position_s": 0.0,
  "playing": false,
  "recording": false
 },
 "truncated": false
}
```

### 25. Start watching for edits

The first check records a baseline.

`project_changes` {}

```json
{
 "baseline_recorded": true,
 "changes": [],
 "note": "First check of this project: baseline recorded. Later checks report what changed since the previous one.",
 "previous_state_change_count": null,
 "project": {
  "length_s": 11.1628,
  "name": "",
  "path": "",
  "state_change_count": 40
 },
 "truncated": false
}
```

### 26. The owner mutes the lead

Stands in for a hand edit in REAPER.

`set_track_params` {"track": "Lead", "mute": true}

```json
{
 "mute": true,
 "name": "Lead",
 "pan": 0.0,
 "track_guid": "{ORPHEUS-0004}",
 "volume_db": 0.0
}
```

### 27. What changed?

`project_changes` {}

```json
{
 "baseline_recorded": false,
 "changes": [
  {
   "after": true,
   "bar": null,
   "beat": null,
   "before": false,
   "kind": "track_mute",
   "summary": "Track 'Lead' muted.",
   "track": "Lead"
  }
 ],
 "note": null,
 "previous_state_change_count": 40,
 "project": {
  "length_s": 11.1628,
  "name": "",
  "path": "",
  "state_change_count": 41
 },
 "truncated": false
}
```

### 28. Bounce the mix

Seconds 0 to 6, master chain on.

`render_mix_region` {"start_s": 0, "end_s": 6}

```json
{
 "end_s": 6.0,
 "master_fx": true,
 "path": "<workdir>/cache/renders/mix_master_0-6000.wav",
 "sr": 48000,
 "start_s": 0.0
}
```

### 29. Save

`save_project` {"path": "<workdir>/songs/demo.rpp"}

```json
{
 "project_name": "demo.rpp",
 "project_path": "<workdir>/songs/demo.rpp",
 "saved": true
}
```

## The fake REAPER project afterwards

| Track | Folder | Volume | Mute | Colour | Instruments | Effects | Notes |
|---|---|---|---|---|---|---|---|
| Band | opens | 0.0 dB |  | #884422 |  |  | 0 |
| Keys |  | 0.0 dB |  |  | ReaSynth | ReaEQ | 12 |
| Bass |  | -4.5 dB |  | #3366CC | ReaSynth |  | 8 |
| Drums | last in | 0.0 dB |  |  | ReaSamplOmatic5000 |  | 13 |
| Lead |  | 0.0 dB | yes |  | ReaSynth | RBJ Highpass/Lowpass Filters, ReaEQ, Saturation, ReaComp | 10 |

Tempo map: bar 1 at 86 BPM 4/4; bar 5 at 86 BPM 4/4 (ramp); bar 9 at 70 BPM 4/4

Markers: 'Verse' at bar 1; 'Slowdown' at bar 5; 'the window holds the last light' at bar 3

## What this does not show

- That it sounds right. The fake keeps notes and effect settings; it plays nothing,
  and its render is a test tone, not the mix.
- That the plug-ins show these values. The fake has no plug-in displays, so effect
  recipes keep the param map's first guess instead of dialling in against REAPER.
- REAPER's own behaviour: the Lua bridge is checked separately against a stubbed
  REAPER API (`scripts/run_lua_tests.py`), and against the real thing only by hand.
