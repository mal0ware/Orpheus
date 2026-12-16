--[[
  orpheus_bridge.lua — the in-REAPER half of the Orpheus bridge.

  Run this once per REAPER session (Actions -> Show action list -> Run ReaScript, or a
  toolbar button). It installs a persistent background poll loop via reaper.defer() that:

    1. Touches a heartbeat lock-file so the Python side knows REAPER is alive.
    2. Scans <bridge_dir> for request_N.json (cache-invalidated listing).
    3. Dispatches the requested function through a STATIC table (no loadstring/eval).
    4. Writes response_N.json ATOMICALLY (tmp then rename) and deletes the request.

  Hardening (docs/architecture.md): static dispatch, atomic writes, EnumerateFiles cache
  invalidation, per-call work bounded, stable GUID/index identity (never live pointers).

  Testable: set _G.ORPHEUS_NO_AUTORUN = true before loading to get the module table back
  without starting the defer loop (see tests/lua/test_bridge.lua).
--]]

local M = {}

-- --------------------------------------------------------------------------- --
-- Minimal JSON (encode/decode) — REAPER's Lua ships no JSON library.
-- --------------------------------------------------------------------------- --

local json = {}

local ESCAPES = { ['"'] = '\\"', ['\\'] = '\\\\', ['\n'] = '\\n', ['\r'] = '\\r',
                  ['\t'] = '\\t', ['\b'] = '\\b', ['\f'] = '\\f' }

local function encode_str(s)
  return '"' .. s:gsub('[%z\1-\31\\"]', function(c)
    return ESCAPES[c] or string.format('\\u%04x', c:byte())
  end) .. '"'
end

local function is_array(t)
  local n = 0
  for k in pairs(t) do
    if type(k) ~= "number" then return false end
    n = n + 1
  end
  return n == #t
end

local function encode_value(v)
  local tv = type(v)
  if v == nil or v == json.null then
    return "null"
  elseif tv == "boolean" then
    return tostring(v)
  elseif tv == "number" then
    if math.type and math.type(v) == "integer" then return string.format("%d", v) end
    return string.format("%.14g", v)
  elseif tv == "string" then
    return encode_str(v)
  elseif tv == "table" then
    local parts = {}
    if next(v) == nil then return "{}" end  -- empty table -> object
    if is_array(v) then
      for i = 1, #v do parts[i] = encode_value(v[i]) end
      return "[" .. table.concat(parts, ",") .. "]"
    end
    for k, val in pairs(v) do
      parts[#parts + 1] = encode_str(tostring(k)) .. ":" .. encode_value(val)
    end
    return "{" .. table.concat(parts, ",") .. "}"
  end
  error("cannot encode type: " .. tv)
end

json.null = setmetatable({}, { __tostring = function() return "null" end })
function json.encode(v) return encode_value(v) end

-- Recursive-descent decoder.
local decode_value  -- forward decl

local function skip_ws(s, i)
  local _, j = s:find("^[ \t\r\n]*", i)
  return (j or i - 1) + 1
end

local function decode_str(s, i)
  i = i + 1  -- skip opening quote
  local buf = {}
  while i <= #s do
    local c = s:sub(i, i)
    if c == '"' then
      return table.concat(buf), i + 1
    elseif c == "\\" then
      local e = s:sub(i + 1, i + 1)
      local map = { ['"'] = '"', ["\\"] = "\\", ["/"] = "/", n = "\n", r = "\r",
                    t = "\t", b = "\b", f = "\f" }
      if e == "u" then
        local hex = s:sub(i + 2, i + 5)
        buf[#buf + 1] = utf8 and utf8.char(tonumber(hex, 16)) or string.char(tonumber(hex, 16) % 256)
        i = i + 6
      else
        buf[#buf + 1] = map[e] or e
        i = i + 2
      end
    else
      buf[#buf + 1] = c
      i = i + 1
    end
  end
  error("unterminated string")
end

local function decode_object(s, i)
  local obj, first = {}, true
  i = skip_ws(s, i + 1)
  if s:sub(i, i) == "}" then return obj, i + 1 end
  while true do
    i = skip_ws(s, i)
    local key; key, i = decode_str(s, i)
    i = skip_ws(s, i)
    assert(s:sub(i, i) == ":", "expected ':'")
    i = skip_ws(s, i + 1)
    local val; val, i = decode_value(s, i)
    obj[key] = val
    i = skip_ws(s, i)
    local c = s:sub(i, i)
    if c == "}" then return obj, i + 1 end
    assert(c == ",", "expected ',' or '}'")
    i = i + 1
    first = first
  end
end

local function decode_array(s, i)
  local arr = {}
  i = skip_ws(s, i + 1)
  if s:sub(i, i) == "]" then return arr, i + 1 end
  while true do
    local val; val, i = decode_value(s, skip_ws(s, i))
    arr[#arr + 1] = val
    i = skip_ws(s, i)
    local c = s:sub(i, i)
    if c == "]" then return arr, i + 1 end
    assert(c == ",", "expected ',' or ']'")
    i = i + 1
  end
end

decode_value = function(s, i)
  i = skip_ws(s, i)
  local c = s:sub(i, i)
  if c == "{" then return decode_object(s, i)
  elseif c == "[" then return decode_array(s, i)
  elseif c == '"' then return decode_str(s, i)
  elseif c == "t" then return true, i + 4
  elseif c == "f" then return false, i + 5
  elseif c == "n" then return json.null, i + 4
  else
    local num = s:match("^%-?%d+%.?%d*[eE]?[%+%-]?%d*", i)
    assert(num and num ~= "", "unexpected char at " .. i .. ": " .. c)
    return tonumber(num), i + #num
  end
end

function json.decode(s) local v = decode_value(s, 1); return v end

M.json = json

-- --------------------------------------------------------------------------- --
-- Paths
-- --------------------------------------------------------------------------- --

local SEP = package.config:sub(1, 1)

local function default_bridge_dir()
  -- Stable across processes (REAPER and the Python server) — unlike $TMPDIR.
  local home = os.getenv("HOME") or os.getenv("USERPROFILE") or "."
  return home .. SEP .. ".orpheus_bridge"
end

local function resolve_bridge_dir()
  local ext = reaper.GetExtState("orpheus", "bridge_dir")
  if ext and ext ~= "" then return ext end
  local env = os.getenv("REAPER_MCP_BRIDGE_DIR")
  if env and env ~= "" then return env end
  return default_bridge_dir()
end

local BRIDGE_DIR = resolve_bridge_dir()
M.bridge_dir = BRIDGE_DIR

local function path(name) return BRIDGE_DIR .. SEP .. name end

local function id_to_filename(id)
  -- Integer id MUST format as "1", never "1.0", or Python's response poll never matches.
  if math.type and math.type(id) == "integer" then return string.format("%d", id) end
  return string.format("%.0f", id)
end

-- --------------------------------------------------------------------------- --
-- IO helpers
-- --------------------------------------------------------------------------- --

local function write_atomic(p, text)
  local tmp = p .. ".tmp"
  local f, err = io.open(tmp, "w")
  if not f then return false, err end
  f:write(text)
  f:close()
  os.remove(p)        -- Windows os.rename fails if target exists
  return os.rename(tmp, p)
end
M.write_atomic = write_atomic

local function read_file(p)
  local f = io.open(p, "r")
  if not f then return nil end
  local s = f:read("*a")
  f:close()
  return s
end

-- Heartbeat v2 (spec 2026-10-23 REAPER sync §2.4). Python reads liveness from the file's
-- modification time, so it is rewritten every tick; the CONTENT is JSON carrying the open
-- project's identity, recomputed about once a second (wall clock via time_precise, not
-- os.clock, which is CPU time on macOS/Linux). Python still accepts the old bare-integer form.
-- This is loop core: hot reload does not swap it, so changing it needs one manual re-run.
local HEARTBEAT_REFRESH_S = 1.0
local heartbeat_content, heartbeat_at = nil, nil

local function wall_clock()
  return reaper.time_precise and reaper.time_precise() or os.clock()
end

local function heartbeat_payload()
  local _, proj_path = reaper.EnumProjects(-1)
  local state = reaper.GetPlayState and reaper.GetPlayState() or 0
  return json.encode({
    v = 2,
    t = os.time(),
    reaper_version = reaper.GetAppVersion(),
    project_name = reaper.GetProjectName and reaper.GetProjectName(0) or "",
    project_path = proj_path or "",
    playing = (state & 1) == 1,
    state_change_count = reaper.GetProjectStateChangeCount and
      reaper.GetProjectStateChangeCount(0) or nil,
  })
end

local function touch_heartbeat()
  local now = wall_clock()
  if heartbeat_content == nil or now - heartbeat_at >= HEARTBEAT_REFRESH_S then
    local ok, payload = pcall(heartbeat_payload)
    heartbeat_content = ok and payload or tostring(os.time())
    heartbeat_at = now
  end
  write_atomic(path("heartbeat.lock"), heartbeat_content)
end
M.touch_heartbeat = touch_heartbeat

local function ensure_dir()
  if reaper and reaper.RecursiveCreateDirectory then
    reaper.RecursiveCreateDirectory(BRIDGE_DIR, 0)
  end
end

-- --------------------------------------------------------------------------- --
-- Dispatch — STATIC table, no eval. Composite helpers live here so one request =
-- one musical intent. M0 ships the heartbeat/health handler; M1+ add the rest.
-- --------------------------------------------------------------------------- --

local HANDLERS = {}

HANDLERS.get_connection_status = function(_)
  return {
    ok = true,
    reaper_version = reaper.GetAppVersion and reaper.GetAppVersion() or "unknown",
    bridge_dir = BRIDGE_DIR,
  }
end

-- --------------------------------------------------------------------------- --
-- REAPER helpers — stable identity (GUID/index, never live pointers) and the
-- beats <-> PPQ math. THE INVARIANT: the model speaks beats; every tick/PPQ
-- conversion happens HERE, inside the bridge, never in the Python tools.
-- --------------------------------------------------------------------------- --

-- Resolve a track from a stable reference: a "{GUID}" string, a 1-based index
-- ("3"), or an exact track name. Returns the MediaTrack* (a transient pointer we
-- only ever use within this single call) or nil + an error message.
local function resolve_track(ref)
  if ref == nil or ref == "" then return nil, "no track reference given" end
  ref = tostring(ref)
  -- "master" (any case) is the master track, so effects and mastering can go on it
  -- (2026-10-28, mixing "Attention, Please"). REAPER calls it MASTER; a regular track can't be.
  if ref:lower() == "master" and reaper.GetMasterTrack then return reaper.GetMasterTrack(0) end
  local count = reaper.CountTracks(0)
  -- GUID form: "{...}"
  if ref:sub(1, 1) == "{" then
    for i = 0, count - 1 do
      local tr = reaper.GetTrack(0, i)
      if reaper.GetTrackGUID(tr) == ref then return tr end
    end
    return nil, "no track with GUID " .. ref
  end
  -- 1-based numeric index
  local idx = tonumber(ref)
  if idx and math.floor(idx) == idx then
    local tr = reaper.GetTrack(0, idx - 1)
    if tr then return tr end
    return nil, "track index out of range: " .. ref
  end
  -- exact name match
  for i = 0, count - 1 do
    local tr = reaper.GetTrack(0, i)
    local _, name = reaper.GetTrackName(tr)
    if name == ref then return tr end
  end
  return nil, "no track named '" .. ref .. "'"
end

-- The effective time signature at the project start as (numerator, denominator).
-- TimeMap_GetTimeSigAtTime returns BOTH (unlike GetProjectTimeSignature2, which only
-- yields bpm + the numerator); we need the denominator for the bar<->QN math.
local function project_time_sig()
  local num, den = reaper.TimeMap_GetTimeSigAtTime(0, 0.0)
  num = (num and num > 0) and num or 4
  den = (den and den > 0) and den or 4
  return num, den
end

-- Project quarter-notes per bar from the (numerator/denominator) time signature.
-- A "beat" in Orpheus is one quarter note; a bar is numerator * (4/denominator) QN.
local function qn_per_bar()
  local num, den = project_time_sig()
  return num * (4.0 / den)
end

-- The project quarter-note position where bar `bar` (1-based) begins, on REAPER's own
-- tempo/meter map: TimeMap2_beatsToTime with `measures` = bar - 1 (0-based) lands on the bar
-- line even after time-signature changes (spec 2026-10-23 REAPER sync §2.2). The old
-- single-meter formula is the fallback where the map API is missing.
local function bar_start_qn(bar)
  bar = (bar and bar >= 1) and math.floor(bar) or 1
  if reaper.TimeMap2_beatsToTime and reaper.TimeMap2_timeToQN then
    return reaper.TimeMap2_timeToQN(0, reaper.TimeMap2_beatsToTime(0, 0, bar - 1))
  end
  return (bar - 1) * qn_per_bar()
end

-- The active take of a track's first MIDI item, or nil. Stable by track ref.
local function first_take(tr)
  -- NB: GetTrackMediaItem(tr, itemidx) takes NO project arg (unlike GetTrack).
  local item = reaper.GetTrackMediaItem(tr, 0)
  if not item then return nil end
  return reaper.GetActiveTake(item)
end

-- Each call is bounded so REAPER's single-threaded audio path never stalls.
local MAX_NOTES = 512

HANDLERS.get_project_info = function(_)
  local num, den = project_time_sig()
  return {
    tempo = reaper.Master_GetTempo(),
    time_signature = { num, den },
    length = reaper.GetProjectLength(0),
    num_tracks = reaper.CountTracks(0),
    playing = (reaper.GetPlayState() & 1) == 1,
  }
end

HANDLERS.list_tracks = function(_)
  local out = {}
  for i = 0, reaper.CountTracks(0) - 1 do
    local tr = reaper.GetTrack(0, i)
    local _, name = reaper.GetTrackName(tr)
    local vol = reaper.GetMediaTrackInfo_Value(tr, "D_VOL")
    local pan = reaper.GetMediaTrackInfo_Value(tr, "D_PAN")
    -- D_VOL is a linear gain; the model wants dB. 0 gain -> -inf, clamp to -150.
    local vol_db = (vol > 0) and (20.0 * math.log(vol, 10)) or -150.0
    -- the track's FX chain by name, in order (instruments too: they live in the same chain)
    local fx = {}
    for f = 0, reaper.TrackFX_GetCount(tr) - 1 do
      local _, fx_name = reaper.TrackFX_GetFXName(tr, f, "")
      fx[#fx + 1] = fx_name or ""
    end
    out[#out + 1] = {
      index = i + 1,
      guid = reaper.GetTrackGUID(tr),
      name = name or "",
      volume_db = vol_db,
      pan = pan,
      mute = reaper.GetMediaTrackInfo_Value(tr, "B_MUTE") == 1,
      solo = reaper.GetMediaTrackInfo_Value(tr, "I_SOLO") ~= 0,
      num_items = reaper.CountTrackMediaItems(tr),
      fx = fx,
    }
  end
  return out
end

HANDLERS.set_tempo = function(p)
  reaper.SetCurrentBPM(0, p.bpm, true)
  return { tempo = reaper.Master_GetTempo() }
end

HANDLERS.set_time_signature = function(p)
  -- Set the time signature at the project start via a tempo/timesig marker.
  -- SetTempoTimeSigMarker(proj, ptidx, timepos, measurepos, beatpos, bpm, num, den, linear)
  -- ptidx -1 asks for a new marker, but REAPER replaces one already at time 0: checked live on
  -- REAPER 7.83 (2026-10-25), seven calls in a row left exactly one marker.
  reaper.SetTempoTimeSigMarker(0, -1, 0.0, -1, -1, reaper.Master_GetTempo(),
    p.numerator, p.denominator, false)
  local num, den = project_time_sig()
  return { time_signature = { num, den } }
end

HANDLERS.play_stop_record = function(p)
  -- Transport via the documented Main action IDs (1007 play, 1016 stop, 1013 record).
  local ids = { play = 1007, stop = 1016, record = 1013 }
  local id = ids[p.command]
  if not id then error("unknown transport command: " .. tostring(p.command)) end
  reaper.Main_OnCommand(id, 0)
  return { command = p.command, play_state = reaper.GetPlayState() }
end

HANDLERS.create_track = function(p)
  local count = reaper.CountTracks(0)
  local at = p.index and (p.index - 1) or count   -- 1-based in, 0-based insert
  if at < 0 then at = 0 elseif at > count then at = count end
  reaper.InsertTrackAtIndex(at, true)
  local tr = reaper.GetTrack(0, at)
  if p.name and p.name ~= "" then
    reaper.GetSetMediaTrackInfo_String(tr, "P_NAME", p.name, true)
  end
  return {
    guid = reaper.GetTrackGUID(tr),
    index = at + 1,
    name = p.name or "",
  }
end

-- Create an empty MIDI item over [start_bar, start_bar+length_bars) and return a
-- stable handle: the owning track GUID + the item index on that track.
HANDLERS.create_midi_item = function(p)
  local tr, err = resolve_track(p.track)
  if not tr then error(err) end
  local start_bar = p.start_bar or 1
  local start_qn = bar_start_qn(start_bar)
  local end_qn = bar_start_qn(start_bar + (p.length_bars or 1))   -- meter-map aware
  local start_t = reaper.TimeMap2_QNToTime(0, start_qn)
  local end_t = reaper.TimeMap2_QNToTime(0, end_qn)
  local item = reaper.CreateNewMIDIItemInProj(tr, start_t, end_t, false)
  local take = reaper.GetActiveTake(item)
  return {
    track = reaper.GetTrackGUID(tr),
    item_index = reaper.GetMediaItemInfo_Value(item, "IP_ITEMNUMBER"),
    start_bar = p.start_bar or 1,
    length_bars = p.length_bars or 1,
    start_qn = start_qn,
  }
end

-- THE load-bearing primitive. Notes arrive in BEATS; this converts beats -> the
-- take's PPQ via the project tempo/QN map and writes them in one batched, sorted
-- pass. If the track has no MIDI item yet, one is created to span the notes.
HANDLERS.insert_midi_notes = function(p)
  local tr, err = resolve_track(p.track)
  if not tr then error(err) end
  local notes = p.notes or {}
  if #notes > MAX_NOTES then
    error("too many notes in one call: " .. #notes .. " > " .. MAX_NOTES)
  end
  local at_bar = p.at_bar or 1
  local base_qn = bar_start_qn(at_bar)   -- beat 0 of the notes == start of at_bar

  -- Hoisted so BOTH branches below (no-take / take-exists) can see it: a shared track
  -- gets one item across multiple calls (e.g. arrange_song writing section 2 at a
  -- higher at_bar), and that item must cover every call's notes, not just the first.
  local max_end_beat = 0.0
  for _, n in ipairs(notes) do
    local e = n.start_beat + n.duration_beats
    if e > max_end_beat then max_end_beat = e end
  end

  local take = first_take(tr)
  if not take then
    -- Span an item large enough for the notes (rounded up to whole bars).
    local qnpb = qn_per_bar()
    local bars = math.max(1, math.ceil(max_end_beat / qnpb))
    local start_t = reaper.TimeMap2_QNToTime(0, base_qn)
    local end_t = reaper.TimeMap2_QNToTime(0, base_qn + bars * qnpb)
    local item = reaper.CreateNewMIDIItemInProj(tr, start_t, end_t, false)
    take = reaper.GetActiveTake(item)
  else
    -- The item already exists (a prior call on this same track created it) — grow it
    -- if this call's notes reach past its current right edge. Without this, notes
    -- inserted beyond the item's end exist in the MIDI take but REAPER won't play them.
    -- NOTE (verify live): confirm this D_LENGTH resize behavior in the live smoke.
    local item = reaper.GetMediaItemTake_Item(take)
    local item_pos = reaper.GetMediaItemInfo_Value(item, "D_POSITION")
    local item_len = reaper.GetMediaItemInfo_Value(item, "D_LENGTH")
    local needed_end_t = reaper.TimeMap2_QNToTime(0, base_qn + max_end_beat)
    if needed_end_t > item_pos + item_len then
      reaper.SetMediaItemInfo_Value(item, "D_LENGTH", needed_end_t - item_pos)
    end
  end

  for _, n in ipairs(notes) do
    -- beats -> project QN -> take PPQ. One quarter note == one beat.
    local start_ppq = reaper.MIDI_GetPPQPosFromProjQN(take, base_qn + n.start_beat)
    local end_ppq = reaper.MIDI_GetPPQPosFromProjQN(take,
      base_qn + n.start_beat + n.duration_beats)
    reaper.MIDI_InsertNote(take, false, false, start_ppq, end_ppq,
      n.channel or 0, n.pitch, n.velocity or 96, true)  -- noSortIn=true; sort once below
  end
  reaper.MIDI_Sort(take)
  return { track = reaper.GetTrackGUID(tr), inserted = #notes, at_bar = at_bar }
end

-- Read a take's notes back in BEATS (the inverse of insert_midi_notes' math), so
-- a note written at beat B reads back at beat B. base_qn anchors beat 0 to at_bar.
HANDLERS.get_track_midi = function(p)
  local tr, err = resolve_track(p.track)
  if not tr then error(err) end
  local take = first_take(tr)
  if not take then return { track = reaper.GetTrackGUID(tr), notes = {} } end
  local base_qn = bar_start_qn(p.at_bar or 1)
  local _, note_count = reaper.MIDI_CountEvts(take)
  local notes = {}
  for i = 0, note_count - 1 do
    local _, _, _, start_ppq, end_ppq, chan, pitch, vel = reaper.MIDI_GetNote(take, i)
    local start_qn = reaper.MIDI_GetProjQNFromPPQPos(take, start_ppq)
    local end_qn = reaper.MIDI_GetProjQNFromPPQPos(take, end_ppq)
    notes[#notes + 1] = {
      pitch = pitch,
      start_beat = start_qn - base_qn,
      duration_beats = end_qn - start_qn,
      velocity = vel,
      channel = chan,
    }
  end
  return { track = reaper.GetTrackGUID(tr), notes = notes }
end

HANDLERS.transpose_notes = function(p)
  local tr, err = resolve_track(p.track)
  if not tr then error(err) end
  local take = first_take(tr)
  if not take then error("track has no MIDI take to transpose") end
  local semis = p.semitones or 0
  local _, note_count = reaper.MIDI_CountEvts(take)
  local moved = 0
  for i = 0, note_count - 1 do
    local _, sel, muted, sppq, eppq, chan, pitch, vel = reaper.MIDI_GetNote(take, i)
    local np = pitch + semis
    if np >= 0 and np <= 127 then
      reaper.MIDI_SetNote(take, i, sel, muted, sppq, eppq, chan, np, vel, true)
      moved = moved + 1
    end
  end
  reaper.MIDI_Sort(take)
  return { track = reaper.GetTrackGUID(tr), transposed = moved, semitones = semis }
end

-- Delete every note in a track's first take (so humanize can rewrite in place).
HANDLERS.clear_track_midi = function(p)
  local tr, err = resolve_track(p.track)
  if not tr then error(err) end
  local take = first_take(tr)
  if not take then return { track = reaper.GetTrackGUID(tr), cleared = 0 } end
  local _, note_count = reaper.MIDI_CountEvts(take)
  for i = note_count - 1, 0, -1 do
    reaper.MIDI_DeleteNote(take, i)
  end
  reaper.MIDI_Sort(take)
  return { track = reaper.GetTrackGUID(tr), cleared = note_count }
end

-- Enumerate installed FX/instruments. EnumInstalledFX(index) -> ret, name, ident.
-- Read-only; installs nothing. Cached by REAPER internally.
HANDLERS.list_installed_fx = function(_)
  local out = {}
  local i = 0
  while true do
    local ok, name = reaper.EnumInstalledFX(i)
    if not ok then break end
    out[#out + 1] = name
    i = i + 1
    if i > 20000 then break end  -- hard safety cap
  end
  return { fx = out }
end
-- NOTE (verify live): reaper.EnumInstalledFX returns (retval, name, ident) in REAPER 7.x.
-- If unavailable on the target build, fall back to reading reaper-vstplugins*.ini.
-- The fake + Lua-stub tests do not depend on the real API; the live smoke (Task 15) confirms it.

-- Load an instrument on a track. kind="named" adds one FX by name (idempotent);
-- kind="drumkit" adds one ReaSamplOmatic5000 per sample, note-filtered to its GM note.
HANDLERS.add_instrument = function(p)
  local tr, err = resolve_track(p.track)
  if not tr then error(err) end

  if p.kind == "drumkit" then
    -- idempotent: don't stack duplicate voices if a kit is already on this track.
    local existing = reaper.TrackFX_AddByName(tr, "ReaSamplOmatic5000", false, 0)  -- 0 = find only
    if existing >= 0 then
      return { track = reaper.GetTrackGUID(tr), loaded = "drumkit", already_present = true }
    end
    local GM = { kick = 36, snare = 38, hat = 42 }
    for voice, file in pairs(p.samples or {}) do
      local fx = reaper.TrackFX_AddByName(tr, "ReaSamplOmatic5000", false, -1)
      if fx >= 0 then
        -- Load the sample and pin it to one MIDI note. NOTE (verify live): the config
        -- parm for the sample file is "FILE0"; note-range params are indices 3 (min) and
        -- 4 (max) as 0..1 normalized pitch (n/127). Confirm on REAPER 7.x in Task 15.
        reaper.TrackFX_SetNamedConfigParm(tr, fx, "FILE0", file)
        local n = GM[voice] or 36
        reaper.TrackFX_SetParamNormalized(tr, fx, 3, n / 127.0)
        reaper.TrackFX_SetParamNormalized(tr, fx, 4, n / 127.0)
      end
    end
    return { track = reaper.GetTrackGUID(tr), loaded = "drumkit", already_present = false }
  end

  -- named synth: idempotent (don't stack duplicates).
  local existing = reaper.TrackFX_AddByName(tr, p.name, false, 0)  -- 0 = find only
  if existing >= 0 then
    return { track = reaper.GetTrackGUID(tr), loaded = p.name, already_present = true }
  end
  local added = reaper.TrackFX_AddByName(tr, p.name, false, -1)  -- -1 = add
  if added < 0 then error("could not add instrument: " .. tostring(p.name)) end
  return { track = reaper.GetTrackGUID(tr), loaded = p.name, already_present = false }
end

-- --------------------------------------------------------------------------- --
-- FX verbs (§8 step 3, Task 11.1) — add_fx_by_name / set_fx_param / get_fx_params.
-- Locked contracts (docs/plans/2026-07-23-reference-analysis.md Task 11.1): unit/range
-- mapping lives PYTHON-side (tools/mix.py + data/fx_param_maps.json); these handlers only
-- speak REAPER's native 0..1 normalized param space.
-- --------------------------------------------------------------------------- --

-- Add an FX to a track BY NAME, probe-first (idempotent) — the exact same
-- find-then-add pattern as add_instrument's drumkit fix above, generalized to any FX.
HANDLERS.add_fx_by_name = function(p)
  local tr, err = resolve_track(p.track)
  if not tr then error(err) end
  local existing = reaper.TrackFX_AddByName(tr, p.name, false, 0)  -- 0 = find only
  if existing >= 0 then
    return { track = reaper.GetTrackGUID(tr), fx_index = existing, already_present = true }
  end
  local added = reaper.TrackFX_AddByName(tr, p.name, false, -1)  -- -1 = add
  if added < 0 then error("could not add fx: " .. tostring(p.name)) end
  return { track = reaper.GetTrackGUID(tr), fx_index = added, already_present = false }
end

-- Set one FX param, NORMALIZED 0..1 (REAPER native). All dB/Hz/ms/ratio translation
-- happens python-side, via data/fx_param_maps.json — this handler never sees real units.
-- remove_fx (2026-10-27): take an effect off a track ("too much echo, take it off").
HANDLERS.remove_fx = function(p)
  local tr, terr = resolve_track(p.track)
  if not tr then error(terr) end
  local idx = tonumber(p.fx_index)
  local n = reaper.TrackFX_GetCount(tr)
  if not idx or idx < 0 or idx >= n then
    error(string.format("remove_fx: no effect at index %s (the track has %d)", tostring(p.fx_index), n), 0)
  end
  local _, name = reaper.TrackFX_GetFXName(tr, idx, "")
  if not reaper.TrackFX_Delete(tr, idx) then error("remove_fx: REAPER refused to remove " .. tostring(name), 0) end
  return { track = reaper.GetTrackGUID(tr), removed = name or "", fx_count = reaper.TrackFX_GetCount(tr) }
end

HANDLERS.set_fx_param = function(p)
  local tr, err = resolve_track(p.track)
  if not tr then error(err) end
  local ok = reaper.TrackFX_SetParamNormalized(tr, p.fx_index, p.param_index, p.value)
  if ok == false then
    error("could not set fx " .. tostring(p.fx_index) .. " param " .. tostring(p.param_index))
  end
  return { ok = true }
end

-- Read back an FX's full param list, NORMALIZED 0..1 — name + value only; the
-- unit/min/max/native-value mapping is applied python-side against the param map.
HANDLERS.get_fx_params = function(p)
  local tr, err = resolve_track(p.track)
  if not tr then error(err) end
  local _, fx_name = reaper.TrackFX_GetFXName(tr, p.fx_index, "")
  local n = reaper.TrackFX_GetNumParams(tr, p.fx_index)
  local params = {}
  for i = 0, n - 1 do
    local _, pname = reaper.TrackFX_GetParamName(tr, p.fx_index, i, "")
    local val = reaper.TrackFX_GetParamNormalized(tr, p.fx_index, i)
    -- the value as REAPER shows it ("-9.0 dB", "420 ms"), so a recipe's mapping from real
    -- units to normalized can be checked against the plug-in itself (spec 2026-10-27 §5)
    local formatted = nil
    if reaper.TrackFX_GetFormattedParamValue then
      local okf, txt = reaper.TrackFX_GetFormattedParamValue(tr, p.fx_index, i, "")
      if okf and txt and txt ~= "" then formatted = txt end
    end
    params[#params + 1] = { index = i, name = pname, value = val, formatted = formatted }
  end
  return { fx_name = fx_name or "", params = params }
end

-- new_project_tab / save_project (2026-10-27, the first end-to-end song): a song gets its own
-- project without the owner clicking. Opening a tab makes it the current project, so every
-- later call lands there; nothing in the other tabs changes.
HANDLERS.new_project_tab = function(_)
  reaper.Main_OnCommand(40859, 0)   -- File: New project tab
  local _, path = reaper.EnumProjects(-1)
  return { opened = true, project_path = path or "",
           project_name = reaper.GetProjectName and reaper.GetProjectName(0) or "" }
end

HANDLERS.save_project = function(p)
  local path = p.path
  if path ~= nil and path ~= json.null and tostring(path) ~= "" then
    path = tostring(path)
    -- error(), not err(): this handler sits above err's definition
    if not path:lower():match("%.rpp$") then error("save_project: the path must end in .rpp", 0) end
    local dir = path:match("^(.*)[/\\][^/\\]+$")
    if dir and reaper.RecursiveCreateDirectory then reaper.RecursiveCreateDirectory(dir, 0) end
    -- Main_SaveProjectEx writes a COPY (live, REAPER 7.83, 2026-10-27: the file appeared but the
    -- tab stayed untitled), so open that file in this tab to make it the project's own file.
    reaper.Main_SaveProjectEx(0, path, 0)
    local _, now = reaper.EnumProjects(-1)
    local function same(a, b) return tostring(a):gsub("\\", "/"):lower() == tostring(b):gsub("\\", "/"):lower() end
    if not same(now or "", path) then
      reaper.Main_openProject("noprompt:" .. path)
      local _, after = reaper.EnumProjects(-1)
      if not same(after or "", path) then
        error("save_project: saved " .. path .. " but REAPER did not open it in this tab", 0)
      end
    end
  else
    reaper.Main_SaveProject(0, false)
  end
  local _, saved = reaper.EnumProjects(-1)
  return { saved = true, project_path = saved or "",
           project_name = reaper.GetProjectName and reaper.GetProjectName(0) or "" }
end

-- Project tabs (2026-10-28: live checks had opened five tabs and the owner couldn't tell which
-- was the song). Every open tab, 1-based, with its file, whether it has unsaved changes and
-- how many tracks; the current one marked.
local function project_tabs()
  local current = reaper.EnumProjects(-1)
  local tabs, i = {}, 0
  while true do
    local proj, path = reaper.EnumProjects(i)
    if not proj then break end
    tabs[#tabs + 1] = {
      index = i + 1, path = path or "",
      name = reaper.GetProjectName and reaper.GetProjectName(proj, "") or "",
      current = proj == current,
      unsaved = reaper.IsProjectDirty ~= nil and reaper.IsProjectDirty(proj) ~= 0,
      tracks = reaper.CountTracks(proj),
    }
    i = i + 1
  end
  return tabs
end

HANDLERS.list_project_tabs = function(_)
  return { tabs = project_tabs() }
end

-- close_project_tab — close one tab by its 1-based index. A tab with unsaved changes is refused
-- unless save=true (an untitled one always: there is no file to save it to), so nothing is lost
-- and REAPER never stops on a save prompt. The tab that was current stays current.
HANDLERS.close_project_tab = function(p)
  local idx = math.floor(tonumber(p.index) or 0)
  local proj, path = reaper.EnumProjects(idx - 1)
  if not proj then error("close_project_tab: no project tab " .. idx, 0) end
  local unsaved = reaper.IsProjectDirty ~= nil and reaper.IsProjectDirty(proj) ~= 0
  if unsaved and (path or "") == "" then
    error("close_project_tab: tab " .. idx .. " is untitled and has unsaved changes; save it "
          .. "to a file first", 0)
  end
  if unsaved and p.save ~= true then
    error("close_project_tab: tab " .. idx .. " has unsaved changes; save=true saves them first",
          0)
  end
  local previous = reaper.EnumProjects(-1)
  reaper.SelectProjectInstance(proj)
  if unsaved then reaper.Main_SaveProject(proj, false) end
  reaper.Main_OnCommand(40860, 0)   -- File: Close current project tab
  if previous ~= proj then reaper.SelectProjectInstance(previous) end
  return { closed = path or "", saved = unsaved, tabs = project_tabs() }
end

-- select_project_tab — make one tab (1-based) the current project.
HANDLERS.select_project_tab = function(p)
  local idx = math.floor(tonumber(p.index) or 0)
  local proj = reaper.EnumProjects(idx - 1)
  if not proj then error("select_project_tab: no project tab " .. idx, 0) end
  reaper.SelectProjectInstance(proj)
  return { tabs = project_tabs() }
end

-- Place a named project marker at the start of a bar.
HANDLERS.add_marker = function(p)
  -- NOTE (verify live): AddProjectMarker2(proj, isrgn, pos, rgnend, name, wantidx, color)
  -- returns the created marker index on REAPER 7.x. The fake + lua-stub tests do not
  -- depend on the real API; confirmed by the live smoke.
  local qn = bar_start_qn(p.bar or 1)
  local pos = reaper.TimeMap2_QNToTime(0, qn)
  local idx = reaper.AddProjectMarker2(0, false, pos, 0, p.name or "", -1, 0)
  return { name = p.name or "", bar = p.bar or 1, index = idx }
end

-- --------------------------------------------------------------------------- --
-- render_track_region (§15.2) — the "bridge verb" that bounces ONE track's region
-- to a WAV for the audio analyzer. It mutates GLOBAL project state (render settings,
-- every track's solo, master-FX enable) and MUST leave every bit of it exactly as it
-- found it. The §15.2 failure this guards against: corrupting the user's render
-- settings or solo states permanently. Hence: a non-reentrant bridge-side mutex, a
-- FULL snapshot before any mutation, and restore in BOTH the success and error paths.
-- --------------------------------------------------------------------------- --

-- Bridge-side, non-reentrant. A render is a long, global-state-mutating operation;
-- a second render arriving mid-flight must be refused, never interleaved. Cleared in
-- EVERY path by the handler below (the pcall's `false` assignment runs unconditionally).
local RENDER_MUTEX_HELD = false

-- The last full snapshot taken by snapshot_render_state(). Held at module scope (not just
-- in the handler's pcall closure) so restore_render_state_best_effort() — invoked from the
-- error path OUTSIDE that closure, where the closure's `snap` local is invisible — can
-- still find it. Consumed (set nil) by a restore so a later best-effort restore no-ops
-- rather than re-applying a stale snapshot.
local LAST_RENDER_SNAPSHOT = nil

-- Signal a handler-level error through the static dispatcher. dispatch() pcalls each
-- handler and reports a raise as { ok = false, error = <msg> }; err() raises at level 0
-- so the clean message (matched by the Python tests, e.g. "render busy"/"silent") is not
-- prefixed with this file:line.
local function err(msg) error(msg, 0) end

-- Numeric + string RENDER_* project keys we snapshot and restore. Numeric keys go through
-- GetSetProjectInfo; string keys (paths, the format blob) through GetSetProjectInfo_String.
-- The set covers every field set_render_target() touches PLUS the custom-bounds positions,
-- so nothing the user configured leaks out of a render.
local RENDER_NUM_KEYS = {
  "RENDER_SRATE", "RENDER_CHANNELS", "RENDER_SETTINGS", "RENDER_BOUNDSFLAG",
  "RENDER_TAILFLAG", "RENDER_TAILMS", "RENDER_ADDTOPROJ", "RENDER_STARTPOS", "RENDER_ENDPOS",
}
local RENDER_STR_KEYS = { "RENDER_FILE", "RENDER_PATTERN", "RENDER_FORMAT" }

-- WAV, 32-bit float. RENDER_FORMAT is a base64 "evaw" (='wave' reversed) config blob; the
-- bytes below encode the WAV sink at 32-bit float.
-- NOTE (verify live, Task 11): this base64 MUST be confirmed by copying it out of a real
-- REAPER "WAV / 32 bit FP" render preset (Preferences never exposes the raw blob) — the
-- fake + lua-stub tests do NOT decode it (they only prove it is snapshotted/restored and
-- that a .wav is produced), so a wrong blob here would pass CI yet render the wrong depth.
local WAV_32F_RENDER_FORMAT = "ZXZhdyAAAAA="  -- 'evaw' + depth byte 32: REAPER's minimal
-- WAV config, depth 32 == 32-bit FP. LIVE-VERIFIED 7.78 (the previous 36-byte blob was a
-- fabricated guess that rendered PCM_24 -- caught by the 2026-07-25 live smoke).

-- The project's audio sample rate. NOTE (verify live, Task 11): PROJECT_SRATE only reflects
-- a project-forced rate when PROJECT_SRATE_USE is on; otherwise REAPER renders at the audio
-- device rate. We fall back to 44100 so a render never requests srate 0.
local function get_project_srate()
  local sr = reaper.GetSetProjectInfo(0, "PROJECT_SRATE", 0, false)
  if not sr or sr <= 0 then sr = 44100 end
  return math.floor(sr)
end

-- Master-FX enable toggle. I_FXEN on the master track is REAPER's master-FX-chain bypass
-- (0 = bypassed, !0 = active). NOTE (verify live, Task 11): confirm on the target build that
-- I_FXEN on GetMasterTrack bypasses the master chain for the render (vs. only the UI).
local function set_master_fx_bypass(bypass)
  local master = reaper.GetMasterTrack(0)
  reaper.SetMediaTrackInfo_Value(master, "I_FXEN", bypass and 0 or 1)
end

-- Snapshot EVERYTHING a render mutates: the RENDER_* keys, every track's I_SOLO, the master
-- I_FXEN, and the current time selection (which render bounds=time-sel will overwrite).
local function snapshot_render_state()
  local snap = { num = {}, str = {}, solos = {}, master_fxen = nil, loop_s = nil, loop_e = nil }
  for _, k in ipairs(RENDER_NUM_KEYS) do
    snap.num[k] = reaper.GetSetProjectInfo(0, k, 0, false)
  end
  for _, k in ipairs(RENDER_STR_KEYS) do
    local _, v = reaper.GetSetProjectInfo_String(0, k, "", false)
    snap.str[k] = v
  end
  for i = 0, reaper.CountTracks(0) - 1 do
    snap.solos[i] = reaper.GetMediaTrackInfo_Value(reaper.GetTrack(0, i), "I_SOLO")
  end
  snap.master_fxen = reaper.GetMediaTrackInfo_Value(reaper.GetMasterTrack(0), "I_FXEN")
  local s, e = reaper.GetSet_LoopTimeRange(false, false, 0, 0, false)  -- isLoop=false => time selection
  snap.loop_s, snap.loop_e = s, e
  LAST_RENDER_SNAPSHOT = snap
  return snap
end

-- Restore a snapshot field-for-field. Nil-safe (a nil snap — e.g. an error before the
-- snapshot was taken — is a no-op) and idempotent; consumes LAST_RENDER_SNAPSHOT so a
-- follow-up best-effort restore does not re-apply a now-stale snapshot.
local function restore_render_state(snap)
  if not snap then return end
  for _, k in ipairs(RENDER_NUM_KEYS) do
    if snap.num[k] ~= nil then reaper.GetSetProjectInfo(0, k, snap.num[k], true) end
  end
  for _, k in ipairs(RENDER_STR_KEYS) do
    if snap.str[k] ~= nil then reaper.GetSetProjectInfo_String(0, k, snap.str[k], true) end
  end
  for i = 0, reaper.CountTracks(0) - 1 do
    if snap.solos[i] ~= nil then
      reaper.SetMediaTrackInfo_Value(reaper.GetTrack(0, i), "I_SOLO", snap.solos[i])
    end
  end
  if snap.master_fxen ~= nil then
    reaper.SetMediaTrackInfo_Value(reaper.GetMasterTrack(0), "I_FXEN", snap.master_fxen)
  end
  if snap.loop_s ~= nil then
    reaper.GetSet_LoopTimeRange(true, false, snap.loop_s, snap.loop_e, false)
  end
  LAST_RENDER_SNAPSHOT = nil
end

-- Error-path restore: never raises (wrapped in pcall) — a failure here must not mask the
-- original render error the caller needs to see.
local function restore_render_state_best_effort()
  pcall(restore_render_state, LAST_RENDER_SNAPSHOT)
end

-- Point the render at out_dir/basename.wav, 32-bit-float WAV, project sample rate, master-mix
-- source, bounds = the time selection we set in step 5.
local function set_render_target(out_dir, basename)
  reaper.GetSetProjectInfo_String(0, "RENDER_FILE", out_dir, true)
  reaper.GetSetProjectInfo_String(0, "RENDER_PATTERN", basename, true)
  reaper.GetSetProjectInfo_String(0, "RENDER_FORMAT", WAV_32F_RENDER_FORMAT, true)
  reaper.GetSetProjectInfo(0, "RENDER_SRATE", get_project_srate(), true)
  reaper.GetSetProjectInfo(0, "RENDER_CHANNELS", 2, true)
  reaper.GetSetProjectInfo(0, "RENDER_SETTINGS", 0, true)    -- 0 = master mix (no stems)
  reaper.GetSetProjectInfo(0, "RENDER_BOUNDSFLAG", 2, true)  -- 2 = time selection
  reaper.GetSetProjectInfo(0, "RENDER_TAILFLAG", 0, true)    -- no render tail
  reaper.GetSetProjectInfo(0, "RENDER_ADDTOPROJ", 0, true)   -- do NOT import the result into the project
end

-- An existing file at the render target makes REAPER ask before overwriting (a modal dialog
-- that stalls the bridge) or write "<name>-001.wav" while we read the old file (live, REAPER
-- 7.83, 2026-10-28: a silent old render was checked instead of the new one). So the old file
-- goes first; if it can't be removed, the render is refused rather than half-done.
local function clear_render_target(path)
  local f = io.open(path, "rb")
  if not f then return end
  f:close()
  local ok, why = os.remove(path)
  if not ok then error("render target exists and can't be replaced: " .. tostring(why), 0) end
end

-- Step 7: the render must have produced a real, non-silent file. Digital silence
-- (all-zero samples) is the tell-tale of a render that captured nothing — the exact
-- symptom of a botched solo/routing setup, which is why §15.2 demands this assertion.
--
-- Data-chunk-aware, NOT a fixed 44-byte header skip: a canonical 16-byte-fmt PCM WAV
-- happens to put "data" right at byte 45, but REAPER's real 32-bit-float render carries
-- an extra "fact" chunk (and often a larger fmt chunk) BEFORE "data", pushing the payload
-- further out. A fixed skip would then scan into tail bytes of the header/fact chunk as
-- if it were audio — which could read a genuinely silent render as non-silent and defeat
-- this exact assertion. So we scan for the "data" marker itself, read its 4-byte
-- little-endian size, and only inspect that declared payload.
-- verify live: confirm this chunk walk against a real REAPER "WAV / 32 bit FP" render —
-- the fake/lupa tests exercise the parser logic but never touch a real REAPER file.
local function assert_rendered_nonsilent(path)
  local f = io.open(path, "rb")
  if not f then err("render produced no file: " .. path) end
  local data = f:read("*a")
  f:close()
  if not data or #data == 0 then err("render produced an empty file: " .. path) end
  -- Search from byte 13 — past the fixed 12-byte "RIFF"<size>"WAVE" preamble — so we don't
  -- match a stray "data" substring inside that fixed region (there isn't one, but be precise).
  local marker_pos = data:find("data", 13, true)
  if not marker_pos then
    err("unrecognized WAV layout (no 'data' chunk found): " .. path)
  end
  local size_pos = marker_pos + 4
  local b1, b2, b3, b4 = data:byte(size_pos, size_pos + 3)
  if not (b1 and b2 and b3 and b4) then
    err("unrecognized WAV layout (truncated 'data' chunk size): " .. path)
  end
  local data_size = b1 + b2 * 256 + b3 * 65536 + b4 * 16777216
  local payload_start = size_pos + 4
  local payload = data:sub(payload_start, payload_start + data_size - 1)
  if #payload == 0 then err("render is silent (no audio payload): " .. path) end
  -- Renders are 32-bit float (set_render_target). Offline media renders as values around
  -- -183 dBFS, not exact zeros (live, REAPER 7.83, 2026-10-28), so "any nonzero byte" let a
  -- silent render through: a sample must reach -100 dBFS to count as sound.
  local FLOOR = 1e-5
  if string.unpack then
    for i = 1, #payload - 3, 4 do
      local v = string.unpack("<f", payload, i)
      if v > FLOOR or v < -FLOOR then return end
    end
    err("render is silent (nothing above -100 dBFS): " .. path)
  end
  for i = 1, #payload do   -- no string.unpack (old Lua): fall back to the byte scan
    if payload:byte(i) ~= 0 then return end
  end
  err("render is silent (digital silence): " .. path)
end

-- §15.2 steps 1–8, in the locked order. See the module header for why each guard exists.
HANDLERS.render_track_region = function(p)
  if RENDER_MUTEX_HELD then return err("render busy") end          -- §15.2 serialization
  RENDER_MUTEX_HELD = true
  local ok, result = pcall(function()
    if reaper.GetPlayState() ~= 0 then error("transport is playing/recording", 0) end  -- step 1
    local snap = snapshot_render_state()   -- RENDER_* via GetSetProjectInfo(+_String), ALL track I_SOLO, master FX bypass
    local tr, rerr = resolve_track(p.track)                         -- fail BEFORE any state mutation below
    if not tr then error(rerr, 0) end
    for i = 0, reaper.CountTracks(0) - 1 do                         -- step 3: clear ALL solos first
      reaper.SetMediaTrackInfo_Value(reaper.GetTrack(0, i), "I_SOLO", 0)
    end
    reaper.SetMediaTrackInfo_Value(tr, "I_SOLO", 2)                 -- SIP (§15.2: keeps sends, deliberate)
    set_master_fx_bypass(true)                                      -- step 4
    reaper.GetSet_LoopTimeRange(true, false, p.start_s, p.end_s, false)  -- step 5 (seconds; caller converted via project tempo map)
    set_render_target(p.out_dir, p.basename)                        -- step 6: RENDER_FILE=dir, RENDER_PATTERN=basename,
                                                                    --   WAV 32f, RENDER_SRATE=project, source=master, bounds=time sel
    local path = p.out_dir .. "/" .. p.basename .. ".wav"
    clear_render_target(path)                                       -- never let REAPER prompt or write "-001"
    reaper.Main_OnCommand(40101, 0)                                 -- all media online (see render_mix_region)
    reaper.Main_OnCommand(42230, 0)                                 -- step 6: render using most recent settings (NEVER 40015)
    assert_rendered_nonsilent(path)                                 -- step 7: exists, non-empty, not digital silence
    restore_render_state(snap)                                      -- step 8
    return { path = path, start_s = p.start_s, end_s = p.end_s, sr = get_project_srate() }
  end)
  RENDER_MUTEX_HELD = false
  if not ok then pcall(restore_render_state_best_effort); return err(result) end   -- restore in error path too (§15.2)
  return result
end

-- --------------------------------------------------------------------------- --
-- import_audio_files — the OPT-IN local-audio import verb: the programmatic
-- equivalent of dragging files the USER owns onto the timeline (motivating case:
-- laying Orpheus-separated stems onto tracks for A/B).
--
-- Boundary (§1 "owned audio only" / §14.3): this handler inserts exactly the paths the
-- Python tool was given — it never discovers, fetches, or embeds anything on its own. Its
-- callers: the import_audio_files tool (files the user names) and render_sketch (the YuE2
-- sketch Orpheus just rendered from the owner's own lead sheet).
--
-- The WHOLE import is ONE undo block: one Ctrl+Z removes every track/item it created
-- (the README's product promise). A per-file failure is RECORDED, never silent: the
-- structured result reports {imported, failed} and the undo block is still closed
-- properly, so the project is never left half-imported with the block hanging open.
-- --------------------------------------------------------------------------- --

-- "C:\stems\vocals.wav" / "/stems/vocals.wav" -> "vocals". Handles both separators
-- because a REAPER session on Windows happily accepts either in a path.
-- render_mix_region (2026-10-28, mixing "Attention, Please"): the whole mix as heard — every
-- track, solos and mutes left as the owner has them, and the master chain ON by default so the
-- mastering is in the file. Same mutex, snapshot/restore and silence check as the track render.
HANDLERS.render_mix_region = function(p)
  if RENDER_MUTEX_HELD then return err("render busy") end
  RENDER_MUTEX_HELD = true
  local ok, result = pcall(function()
    if reaper.GetPlayState() ~= 0 then error("transport is playing/recording", 0) end
    local snap = snapshot_render_state()   -- includes every track's solo, restored below
    -- Solos are a listening choice, not the mix (live, 2026-10-28: the owner had soloed a
    -- silenced sketch and the mix rendered as silence), so they're cleared for the render
    -- unless respect_solos. Mutes always count.
    if p.respect_solos ~= true then
      for i = 0, reaper.CountTracks(0) - 1 do
        reaper.SetMediaTrackInfo_Value(reaper.GetTrack(0, i), "I_SOLO", 0)
      end
    end
    set_master_fx_bypass(p.master_fx == false)
    reaper.GetSet_LoopTimeRange(true, false, p.start_s, p.end_s, false)
    set_render_target(p.out_dir, p.basename)
    local path = p.out_dir .. "/" .. p.basename .. ".wav"
    clear_render_target(path)
    -- All media online first ("Item: Set all media online"): REAPER takes items offline while
    -- the project is open (live, 2026-10-28, twice: the Lead Vocal went offline and a mix render
    -- came out without it, loud enough that the silence check couldn't notice).
    reaper.Main_OnCommand(40101, 0)
    reaper.Main_OnCommand(42230, 0)   -- render using most recent settings (NEVER 40015)
    assert_rendered_nonsilent(path)
    restore_render_state(snap)
    return { path = path, start_s = p.start_s, end_s = p.end_s, sr = get_project_srate(),
             master_fx = p.master_fx ~= false, respect_solos = p.respect_solos == true }
  end)
  RENDER_MUTEX_HELD = false
  if not ok then pcall(restore_render_state_best_effort); return err(result) end
  return result
end

local function basename_sans_ext(p)
  local base = tostring(p):match("([^/\\]+)$") or tostring(p)
  return (base:gsub("%.[^%.]+$", ""))   -- parens: drop gsub's replacement count
end

-- Import ONE file as a new appended track carrying one media item at at_s. Raises (via
-- err) on ANY failure so the caller records it under `failed` and continues with the
-- remaining files — a nil/zero-length source is a reported error, never a silent skip.
local function import_one_audio_file(file, at_s, prefix, fade_out_s, dest_tr)
  -- Create + validate the source BEFORE touching the project, so an unreadable path
  -- leaves NO stray empty track behind (same "fail before any state mutation" rule
  -- render_track_region follows). Note this reorders the create-track/create-source
  -- steps relative to a naive drag-and-drop recipe, deliberately.
  local src = reaper.PCM_Source_CreateFromFile(file)
  if not src then err("could not open audio file: " .. tostring(file)) end
  -- verify live: GetMediaSourceLength(src) returns (length, lengthIsQN). For a PCM/audio
  -- source the units are SECONDS and lengthIsQN is false; only MIDI sources report QN.
  -- If a live source ever reports lengthIsQN=true here, D_LENGTH would need
  -- TimeMap2_QNToTime conversion instead of the raw value. The stub cannot prove this.
  local len, len_is_qn = reaper.GetMediaSourceLength(src)
  if len_is_qn then
    if reaper.PCM_Source_Destroy then reaper.PCM_Source_Destroy(src) end
    err("source reports musical (QN) length — unsupported for audio import: " .. tostring(file))
  end
  if not len or len <= 0 then
    if reaper.PCM_Source_Destroy then reaper.PCM_Source_Destroy(src) end
    err("audio file is empty or not a readable audio source: " .. tostring(file))
  end

  -- dest_tr (spec 2026-10-27 §3): an existing track to put the item on, so the takes of a
  -- sketch that splits at tempo changes share one track. That track is never renamed or deleted.
  local tr, created = dest_tr, false
  if not tr then
    local count = reaper.CountTracks(0)
    reaper.InsertTrackAtIndex(count, true)   -- append at the end
    tr = reaper.GetTrack(0, count)
    if not tr then
      if reaper.PCM_Source_Destroy then reaper.PCM_Source_Destroy(src) end
      err("could not create a track for: " .. tostring(file))
    end
    created = true
  end
  local name = tostring(prefix or "") .. basename_sans_ext(file)
  if created then reaper.GetSetMediaTrackInfo_String(tr, "P_NAME", name, true) end

  local item = reaper.AddMediaItemToTrack(tr)
  if not item then
    -- The track we just created is still empty and would otherwise be stranded (§ "no
    -- empty track for a failed file" invariant) — and src is still ours to release since
    -- SetMediaItemTake_Source below is what hands ownership to a take.
    if reaper.PCM_Source_Destroy then reaper.PCM_Source_Destroy(src) end
    if created and reaper.DeleteTrack then reaper.DeleteTrack(tr) end
    err("could not create a media item for: " .. tostring(file))
  end
  local take = reaper.AddTakeToMediaItem(item)
  if not take then
    if reaper.PCM_Source_Destroy then reaper.PCM_Source_Destroy(src) end
    if created and reaper.DeleteTrack then reaper.DeleteTrack(tr) end
    if not created and reaper.DeleteTrackMediaItem then reaper.DeleteTrackMediaItem(tr, item) end
    err("could not create a take for: " .. tostring(file))
  end
  -- The take takes OWNERSHIP of src from here on — do not PCM_Source_Destroy it below.
  reaper.SetMediaItemTake_Source(take, src)
  reaper.SetMediaItemInfo_Value(item, "D_POSITION", at_s)
  reaper.SetMediaItemInfo_Value(item, "D_LENGTH", len)
  -- Optional fade-out (render_sketch: YuE2 keeps playing past the score, so the sketch's cut
  -- end is faded; owner decision 2026-10-25). Never longer than the item; none unless asked.
  if fade_out_s and fade_out_s > 0 then
    reaper.SetMediaItemInfo_Value(item, "D_FADEOUTLEN", math.min(fade_out_s, len))
  end
  -- Pin the item to TIME base (0 = time; -1 would be project default — that was the bug:
  -- a beats-timebase item warps under a later set_tempo). Imported reference audio must
  -- never tempo-warp; a later set_tempo stretched real stems at half speed (live incident
  -- 2026-07-25). verify live: 0=time per the ReaScript docs for C_BEATATTACHMODE.
  reaper.SetMediaItemInfo_Value(item, "C_BEATATTACHMODE", 0)
  -- Belt-and-suspenders against the same class of bug: an imported reference take must
  -- always play back at its native rate, never inherit a project/take playrate that would
  -- also stretch it under a tempo change.
  reaper.SetMediaItemTakeInfo_Value(take, "D_PLAYRATE", 1.0)
  -- verify live: the take-name setter is GetSetMediaItemTakeInfo_String(take, "P_NAME",
  -- name, true) on REAPER 7.x. The stub only proves we call it with those arguments; if
  -- the live build ignores it, the item will still be correct but unnamed.
  reaper.GetSetMediaItemTakeInfo_String(take, "P_NAME", name, true)

  return { file = tostring(file), track_guid = reaper.GetTrackGUID(tr), length_s = len }
end

HANDLERS.import_audio_files = function(p)
  local files = p.files or {}
  if #files == 0 then err("import_audio_files: no files given") end
  local at_s = tonumber(p.at_s) or 0.0
  local prefix = p.name_prefix or ""
  local fade_out_s = tonumber(p.fade_out_s)
  local dest_tr = nil
  if p.track ~= nil and p.track ~= json.null then
    local tr, terr = resolve_track(p.track)
    if not tr then err("import_audio_files: " .. tostring(terr)) end
    dest_tr = tr
  end
  local desc = string.format("Orpheus: import %d audio files", #files)

  -- verify live: Undo_BeginBlock/Undo_EndBlock(desc, -1) nesting. The bridge dispatches
  -- from a defer() tick, so this block may open inside whatever undo scope REAPER is in;
  -- the live smoke must confirm ONE Ctrl+Z reverses the whole import (all N tracks and
  -- items) rather than one track at a time. -1 == "all undo flags" (full state capture).
  reaper.Undo_BeginBlock()
  local imported, failed = {}, {}
  -- The loop runs inside a pcall so NO raise — expected or not — can escape with the
  -- undo block still open. Per-file failures are caught one level in and recorded.
  local ok_all, loop_err = pcall(function()
    for _, file in ipairs(files) do
      local one_ok, one = pcall(import_one_audio_file, file, at_s, prefix, fade_out_s, dest_tr)
      if one_ok then
        imported[#imported + 1] = one
      else
        failed[#failed + 1] = { file = tostring(file), error = tostring(one) }
      end
    end
    reaper.UpdateArrange()   -- ONCE, after every file (not per item)
  end)
  reaper.Undo_EndBlock(desc, -1)
  if not ok_all then err(tostring(loop_err)) end

  return { imported = imported, failed = failed }
end

-- --------------------------------------------------------------------------- --
-- clone_track_items — clone every AUDIO item on a source track onto ONE new
-- appended track (motivating case: artificial double-tracking — clone the user's
-- recorded take, then detune/nudge/pan the clone). Each clone re-opens the SAME
-- source file the original take plays; nothing is copied on disk and nothing is
-- fetched — the §1 owned-audio boundary import_audio_files draws applies here too.
--
-- Same promises as import_audio_files: the WHOLE clone is ONE undo block; a
-- per-item failure is RECORDED under `failed`, never silent; and every created
-- item is pinned to TIME base at native playrate (the f4394e9 tempo-immunity fix —
-- a clone of reference audio must never warp under a later set_tempo either).
-- MIDI takes are not errors: they are counted under `skipped_midi` and left alone
-- (the verb's contract is audio items only).
-- --------------------------------------------------------------------------- --

-- Clone ONE audio item onto dest_tr. Raises (via err) on ANY failure so the caller
-- records it under `failed` and continues with the remaining items.
local function clone_one_item(src_item, src_take, dest_tr, offset_s, take_vol)
  if not src_take then err("item has no active take") end
  local src = reaper.GetMediaItemTake_Source(src_take)
  if not src then err("take has no PCM source") end
  local filename = reaper.GetMediaSourceFileName(src, "")
  if not filename or filename == "" then
    err("source has no filename (in-project/section source)")
  end
  local new_src = reaper.PCM_Source_CreateFromFile(filename)
  if not new_src then err("could not re-open source file: " .. tostring(filename)) end
  local item = reaper.AddMediaItemToTrack(dest_tr)
  if not item then
    -- new_src is still ours to release — SetMediaItemTake_Source below is what
    -- hands ownership to a take (same rule as import_one_audio_file).
    if reaper.PCM_Source_Destroy then reaper.PCM_Source_Destroy(new_src) end
    err("could not create a media item on the clone track")
  end
  local take = reaper.AddTakeToMediaItem(item)
  if not take then
    if reaper.PCM_Source_Destroy then reaper.PCM_Source_Destroy(new_src) end
    err("could not create a take on the clone track")
  end
  -- The take takes OWNERSHIP of new_src from here on.
  reaper.SetMediaItemTake_Source(take, new_src)
  reaper.SetMediaItemInfo_Value(item, "D_POSITION",
    reaper.GetMediaItemInfo_Value(src_item, "D_POSITION") + offset_s)
  reaper.SetMediaItemInfo_Value(item, "D_LENGTH",
    reaper.GetMediaItemInfo_Value(src_item, "D_LENGTH"))
  reaper.SetMediaItemTakeInfo_Value(take, "D_STARTOFFS",
    reaper.GetMediaItemTakeInfo_Value(src_take, "D_STARTOFFS"))
  -- Tempo-immunity pins (f4394e9): TIME base + native rate, same as imported items.
  reaper.SetMediaItemInfo_Value(item, "C_BEATATTACHMODE", 0)
  reaper.SetMediaItemTakeInfo_Value(take, "D_PLAYRATE", 1.0)
  reaper.SetMediaItemTakeInfo_Value(take, "D_VOL", take_vol)
end

HANDLERS.clone_track_items = function(p)
  local tr, rerr = resolve_track(p.src_track)
  if not tr then err(rerr) end
  local new_name = p.new_track_name
  if not new_name or new_name == "" then
    err("clone_track_items: new_track_name is required")
  end
  local n = reaper.CountTrackMediaItems(tr)
  if n == 0 then err("no items to clone on track: " .. tostring(p.src_track)) end
  local offset_s = tonumber(p.offset_s) or 0.0
  local take_vol = 10.0 ^ ((tonumber(p.item_volume_db) or 0.0) / 20.0)
  local desc = string.format("Orpheus: clone %d items to %s", n, tostring(new_name))

  reaper.Undo_BeginBlock()
  local dest = nil
  local cloned, skipped_midi, failed = 0, 0, {}
  -- Same shape as import_audio_files: the loop runs inside a pcall so NO raise can
  -- escape with the undo block still open; per-item failures are caught one level in.
  local ok_all, loop_err = pcall(function()
    local count = reaper.CountTracks(0)
    reaper.InsertTrackAtIndex(count, true)   -- ONE new track, appended at the end
    dest = reaper.GetTrack(0, count)
    if not dest then error("could not create the clone track: " .. tostring(new_name), 0) end
    reaper.GetSetMediaTrackInfo_String(dest, "P_NAME", new_name, true)
    for i = 0, n - 1 do
      local src_item = reaper.GetTrackMediaItem(tr, i)
      local src_take = reaper.GetActiveTake(src_item)
      if src_take and reaper.TakeIsMIDI(src_take) then
        skipped_midi = skipped_midi + 1
      else
        local one_ok, one = pcall(clone_one_item, src_item, src_take, dest, offset_s, take_vol)
        if one_ok then
          cloned = cloned + 1
        else
          failed[#failed + 1] = { item_index = i + 1, error = tostring(one) }
        end
      end
    end
    reaper.UpdateArrange()   -- ONCE, after every item (not per clone)
  end)
  reaper.Undo_EndBlock(desc, -1)
  if not ok_all then err(tostring(loop_err)) end

  return {
    track_guid = reaper.GetTrackGUID(dest),
    track_name = tostring(new_name),
    cloned = cloned,
    skipped_midi = skipped_midi,
    failed = failed,
  }
end

-- set_track_params — set a track's fader volume (dB) and/or pan (-1..1, clamped),
-- then read BOTH back so the result reports what the track now actually holds.
HANDLERS.set_track_params = function(p)
  local tr, rerr = resolve_track(p.track)
  if not tr then err(rerr) end
  -- name: rename the track (2026-10-28, so a project full of takes says which is which). Refused
  -- when the bridge could no longer tell it apart by name: blank, "master", a number, a GUID
  -- shape, or another track's name. One undo block.
  if p.name ~= nil then
    local new = tostring(p.name):match("^%s*(.-)%s*$")
    if new == "" then err("set_track_params: name must not be blank") end
    if new:lower() == "master" then err("set_track_params: 'master' names the master track") end
    if tonumber(new) or new:sub(1, 1) == "{" then
      err("set_track_params: a name can't be a number or start with '{' (those address tracks "
          .. "by index and GUID)")
    end
    if tr == (reaper.GetMasterTrack and reaper.GetMasterTrack(0)) then
      err("set_track_params: the master track can't be renamed")
    end
    local other = resolve_track(new)
    if other and other ~= tr then err("set_track_params: another track is named '" .. new .. "'") end
    reaper.Undo_BeginBlock()
    reaper.GetSetMediaTrackInfo_String(tr, "P_NAME", new, true)
    reaper.Undo_EndBlock("Orpheus: rename track to " .. new, -1)
  end
  -- mute: the track's M button (2026-10-28: "off" had meant a -150 dB fader, so turning a track
  -- back on meant guessing a level).
  if p.mute ~= nil then
    reaper.SetMediaTrackInfo_Value(tr, "B_MUTE", (p.mute == true or p.mute == 1) and 1 or 0)
  end
  local vdb = tonumber(p.volume_db)
  if p.volume_db ~= nil and vdb then
    reaper.SetMediaTrackInfo_Value(tr, "D_VOL", 10.0 ^ (vdb / 20.0))
  end
  local pan = tonumber(p.pan)
  if p.pan ~= nil and pan then
    if pan < -1.0 then pan = -1.0 elseif pan > 1.0 then pan = 1.0 end
    reaper.SetMediaTrackInfo_Value(tr, "D_PAN", pan)
  end
  -- D_VOL is a linear gain; 0 -> -inf dB, clamped to -150 (the same floor list_tracks
  -- uses) so the JSON result never carries a non-finite number.
  local vol = reaper.GetMediaTrackInfo_Value(tr, "D_VOL")
  local vol_db = (vol and vol > 0) and (20.0 * math.log(vol, 10)) or -150.0
  local _, name_now = reaper.GetTrackName(tr)
  return {
    track_guid = reaper.GetTrackGUID(tr),
    name = name_now,
    volume_db = vol_db,
    pan = reaper.GetMediaTrackInfo_Value(tr, "D_PAN"),
    mute = reaper.GetMediaTrackInfo_Value(tr, "B_MUTE") == 1,
  }
end

-- trim_track_items — clip every AUDIO item on a track to the window [start_s, end_s]
-- (either bound optional; motivating case: cutting the main vocal stack's tail so a
-- cloned, differently-processed copy — e.g. a telephone-EQ ending — can take over).
-- A left trim advances D_POSITION and D_STARTOFFS together so the surviving audio
-- keeps playing at the same timeline moment. An item that falls ENTIRELY outside the
-- window cannot be deleted by this verb (no delete by design) — it is collapsed to
-- 1 ms at the window edge and COUNTED under `collapsed`, never silently skipped.
-- MIDI takes are counted and untouched. ONE undo block.
HANDLERS.trim_track_items = function(p)
  local tr, rerr = resolve_track(p.track)
  if not tr then err(rerr) end
  local w0 = tonumber(p.start_s)
  local w1 = tonumber(p.end_s)
  if w0 == nil and w1 == nil then
    err("trim_track_items: at least one of start_s / end_s is required")
  end
  if w0 and w1 and w1 <= w0 then err("trim_track_items: end_s must be > start_s") end
  local n = reaper.CountTrackMediaItems(tr)
  if n == 0 then err("no items to trim on track: " .. tostring(p.track)) end

  reaper.Undo_BeginBlock()
  local trimmed, skipped_midi, collapsed, untouched = 0, 0, 0, 0
  local ok_all, loop_err = pcall(function()
    for i = 0, n - 1 do
      local item = reaper.GetTrackMediaItem(tr, i)
      local take = reaper.GetActiveTake(item)
      if take and reaper.TakeIsMIDI(take) then
        skipped_midi = skipped_midi + 1
      elseif take then
        local pos = reaper.GetMediaItemInfo_Value(item, "D_POSITION")
        local len = reaper.GetMediaItemInfo_Value(item, "D_LENGTH")
        local lo = w0 or pos
        local hi = w1 or (pos + len)
        local new_pos = math.max(pos, lo)
        local new_end = math.min(pos + len, hi)
        if new_end <= new_pos then
          -- Entirely outside: collapse to 1 ms at the nearest window edge.
          local edge = (pos + len <= lo) and lo or hi
          reaper.SetMediaItemInfo_Value(item, "D_POSITION", edge)
          reaper.SetMediaItemInfo_Value(item, "D_LENGTH", 0.001)
          collapsed = collapsed + 1
        elseif new_pos == pos and new_end == pos + len then
          untouched = untouched + 1
        else
          if new_pos > pos then
            local offs = reaper.GetMediaItemTakeInfo_Value(take, "D_STARTOFFS")
            reaper.SetMediaItemTakeInfo_Value(take, "D_STARTOFFS", offs + (new_pos - pos))
            reaper.SetMediaItemInfo_Value(item, "D_POSITION", new_pos)
          end
          reaper.SetMediaItemInfo_Value(item, "D_LENGTH", new_end - new_pos)
          trimmed = trimmed + 1
        end
      end
    end
    reaper.UpdateArrange()
  end)
  reaper.Undo_EndBlock(string.format("Orpheus: trim items to [%s, %s]",
    w0 and string.format("%.2f", w0) or "-", w1 and string.format("%.2f", w1) or "-"), -1)
  if not ok_all then err(tostring(loop_err)) end
  return {
    track_guid = reaper.GetTrackGUID(tr),
    trimmed = trimmed,
    untouched = untouched,
    collapsed = collapsed,
    skipped_midi = skipped_midi,
  }
end

-- --------------------------------------------------------------------------- --
-- Automation envelopes — set_envelope_points / get_envelope_points (motivating
-- case: risers, filter sweeps, fade automation — the "small stuff" a static FX
-- chain cannot express). Value semantics at the wire: volume points arrive in dB
-- (converted to the envelope's native scale via the Scale*EnvelopeMode API pair),
-- pan points in -1..1, FX-param points NORMALIZED 0..1 (unit translation stays
-- python-side, the exact same split set_fx_param uses).
-- --------------------------------------------------------------------------- --

local MAX_ENV_POINTS = 512

-- Resolve an envelope spec to (env, kind, desc). kind is "volume"/"pan"/"fx".
-- spec: the string "volume" or "pan", or a table {fx_index, param_index}.
-- create_fx: passed to GetFXEnvelope (get=false so a read never creates).
local function resolve_envelope(tr, spec, create_fx)
  if spec == "volume" or spec == "pan" then
    local name = spec == "volume" and "Volume" or "Pan"
    local env = reaper.GetTrackEnvelopeByName(tr, name)
    if not env and reaper.GetTrackEnvelopeByChunkName then
      -- verify live: chunk names for the track volume/pan envelopes on REAPER 7.x.
      -- GetTrackEnvelopeByName only finds VISIBLE envelopes; the chunk route can find
      -- one that exists but is hidden. Neither CREATES a volume/pan envelope.
      env = reaper.GetTrackEnvelopeByChunkName(tr, spec == "volume" and "VOLENV2" or "PANENV2")
    end
    return env, spec, spec
  end
  if type(spec) == "table" and spec.fx_index ~= nil and spec.param_index ~= nil then
    local fi = math.floor(tonumber(spec.fx_index) or -1)
    local pi = math.floor(tonumber(spec.param_index) or -1)
    if fi < 0 or pi < 0 then return nil, nil, nil end
    local env = reaper.GetFXEnvelope(tr, fi, pi, create_fx and true or false)
    return env, "fx", string.format("fx %d param %d", fi, pi)
  end
  return nil, nil, nil
end

-- FX envelopes store the parameter's NATIVE value, in TrackFX_GetParam's [min, max]: 0..1
-- for most VSTs, but a JSFX slider keeps its own range (0..100, 20..20000 Hz, ...). The wire
-- speaks normalized 0..1 (like set_fx_param), so map in and out. Writing normalized values raw
-- was the 2026-07-31 live bug: 1.0 on a 0..100 JSFX slider landed as 0.01 of the range.
-- verify live: confirm on REAPER 7.x that a JSFX slider envelope point reads back in slider units.
local function fx_env_range(tr, spec)
  local fi = math.floor(tonumber(spec.fx_index) or 0)
  local pi = math.floor(tonumber(spec.param_index) or 0)
  local _, lo, hi = reaper.TrackFX_GetParam(tr, fi, pi)
  lo, hi = tonumber(lo) or 0.0, tonumber(hi) or 1.0
  if hi <= lo then lo, hi = 0.0, 1.0 end   -- degenerate range: treat as plain 0..1
  return lo, hi
end

-- dB -> the volume envelope's native scale (fader scaling aware), and back.
local function vol_db_to_native(env, db)
  local mode = reaper.GetEnvelopeScalingMode(env)
  return reaper.ScaleToEnvelopeMode(mode, 10.0 ^ (db / 20.0))
end

local function vol_native_to_db(env, native)
  local mode = reaper.GetEnvelopeScalingMode(env)
  local linear = reaper.ScaleFromEnvelopeMode(mode, native)
  -- Same -150 dB floor set_track_params uses: the JSON result never carries -inf.
  return (linear and linear > 0) and (20.0 * math.log(linear, 10)) or -150.0
end

HANDLERS.set_envelope_points = function(p)
  local tr, rerr = resolve_track(p.track)
  if not tr then err(rerr) end
  local points = p.points
  if type(points) ~= "table" or #points == 0 then
    err("set_envelope_points: points is required and must be non-empty")
  end
  if #points > MAX_ENV_POINTS then
    err("too many envelope points in one call: " .. #points .. " > " .. MAX_ENV_POINTS)
  end
  local env, kind, desc = resolve_envelope(tr, p.envelope, true)
  if not kind then
    err("set_envelope_points: envelope must be 'volume', 'pan', or {fx_index, param_index}")
  end
  if not env then
    -- No API-side way to CREATE a track volume/pan envelope without touching the
    -- user's selection state — the human path is explicit instead of a silent no-op.
    err(desc .. " envelope not visible on track: " .. tostring(p.track) ..
      " — open it once in REAPER (track envelopes button, enable " .. desc .. " trim/read)")
  end
  local clear = p.clear
  if clear == nil then clear = true end
  local fx_lo, fx_hi = 0.0, 1.0
  if kind == "fx" then fx_lo, fx_hi = fx_env_range(tr, p.envelope) end

  reaper.Undo_BeginBlock()
  local inserted = 0
  local ok_all, loop_err = pcall(function()
    if clear then
      local tmin, tmax = math.huge, -math.huge
      for _, pt in ipairs(points) do
        local t = tonumber(pt.time_s) or 0.0
        if t < tmin then tmin = t end
        if t > tmax then tmax = t end
      end
      -- verify live: DeleteEnvelopePointRange treats the range as [start, end); the
      -- epsilon makes a pre-existing point at exactly tmax get replaced, not doubled.
      reaper.DeleteEnvelopePointRange(env, tmin, tmax + 1e-6)
    end
    for _, pt in ipairs(points) do
      local t = tonumber(pt.time_s) or 0.0
      local v = tonumber(pt.value) or 0.0
      if kind == "volume" then
        v = vol_db_to_native(env, v)
      elseif kind == "pan" then
        -- verify live: caller semantics match set_track_params' D_PAN (-1 left, +1
        -- right); confirm the pan ENVELOPE stores the same sign on REAPER 7.x.
        if v < -1.0 then v = -1.0 elseif v > 1.0 then v = 1.0 end
      else
        if v < 0.0 then v = 0.0 elseif v > 1.0 then v = 1.0 end
        v = fx_lo + v * (fx_hi - fx_lo)   -- normalized -> the parameter's native range
      end
      reaper.InsertEnvelopePoint(env, t, v, 0, 0, false, true)   -- noSortIn=true
      inserted = inserted + 1
    end
    reaper.Envelope_SortPoints(env)
  end)
  reaper.Undo_EndBlock(string.format("Orpheus: set %d envelope points (%s)", #points, desc), -1)
  if not ok_all then err(tostring(loop_err)) end
  return {
    track_guid = reaper.GetTrackGUID(tr),
    envelope = desc,
    inserted = inserted,
    cleared = clear and true or false,
  }
end

HANDLERS.get_envelope_points = function(p)
  local tr, rerr = resolve_track(p.track)
  if not tr then err(rerr) end
  local env, kind, desc = resolve_envelope(tr, p.envelope, false)
  if not kind then
    err("get_envelope_points: envelope must be 'volume', 'pan', or {fx_index, param_index}")
  end
  local points = {}
  if env then
    local fx_lo, fx_hi = 0.0, 1.0
    if kind == "fx" then fx_lo, fx_hi = fx_env_range(tr, p.envelope) end
    local n = reaper.CountEnvelopePoints(env)
    for i = 0, n - 1 do
      local ok, t, v = reaper.GetEnvelopePoint(env, i)
      if ok then
        if kind == "volume" then v = vol_native_to_db(env, v)
        elseif kind == "fx" then v = (v - fx_lo) / (fx_hi - fx_lo) end   -- native -> 0..1
        points[#points + 1] = { time_s = t, value = v }
      end
    end
  end
  -- A missing envelope reads as EMPTY, never an error — "no automation" is a normal
  -- answer for the analysis loop, unlike a write that would silently go nowhere.
  return { track_guid = reaper.GetTrackGUID(tr), envelope = desc, points = points }
end

-- clone_item_region — clone a TIME REGION of a track's audio onto ONE new appended
-- track at a chosen destination position (motivating case: re-arranging pieces of a
-- recorded take — e.g. layering a background chant sung in section N over the lyrics
-- sung in section N+1). Region semantics: the FIRST audio item overlapping
-- [src_start_s, src_end_s) is windowed — the region is clipped to that item's bounds,
-- the clip's take start-offset advances by the in-item skip, and the new item lands at
-- dest_s shifted by the same clip amount, so source audio at src time T plays at
-- exactly dest_s + (T - src_start_s). Same promises as clone_track_items: re-opens the
-- take's own source file (owned-audio boundary), ONE undo block, f4394e9 tempo pins.
HANDLERS.clone_item_region = function(p)
  local tr, rerr = resolve_track(p.src_track)
  if not tr then err(rerr) end
  local new_name = p.new_track_name
  if not new_name or new_name == "" then err("clone_item_region: new_track_name is required") end
  local s0 = tonumber(p.src_start_s)
  local s1 = tonumber(p.src_end_s)
  local dest = tonumber(p.dest_s)
  if not (s0 and s1 and dest) then
    err("clone_item_region: src_start_s, src_end_s and dest_s are required")
  end
  if s1 <= s0 then err("clone_item_region: src_end_s must be > src_start_s") end
  local take_vol = 10.0 ^ ((tonumber(p.item_volume_db) or 0.0) / 20.0)

  -- Find the first AUDIO item overlapping the region.
  local src_item, src_take = nil, nil
  for i = 0, reaper.CountTrackMediaItems(tr) - 1 do
    local it = reaper.GetTrackMediaItem(tr, i)
    local tk = reaper.GetActiveTake(it)
    if tk and not reaper.TakeIsMIDI(tk) then
      local pos = reaper.GetMediaItemInfo_Value(it, "D_POSITION")
      local len = reaper.GetMediaItemInfo_Value(it, "D_LENGTH")
      if pos < s1 and (pos + len) > s0 then src_item, src_take = it, tk; break end
    end
  end
  if not src_item then
    err(string.format("no audio item overlaps [%.3f, %.3f) on track: %s",
      s0, s1, tostring(p.src_track)))
  end

  local pos = reaper.GetMediaItemInfo_Value(src_item, "D_POSITION")
  local len = reaper.GetMediaItemInfo_Value(src_item, "D_LENGTH")
  local clip0 = math.max(s0, pos)
  local clip1 = math.min(s1, pos + len)
  local src = reaper.GetMediaItemTake_Source(src_take)
  if not src then err("take has no PCM source") end
  local filename = reaper.GetMediaSourceFileName(src, "")
  if not filename or filename == "" then
    err("source has no filename (in-project/section source)")
  end

  reaper.Undo_BeginBlock()
  local result = nil
  local ok_all, loop_err = pcall(function()
    local new_src = reaper.PCM_Source_CreateFromFile(filename)
    if not new_src then error("could not re-open source file: " .. tostring(filename), 0) end
    local count = reaper.CountTracks(0)
    reaper.InsertTrackAtIndex(count, true)
    local dtr = reaper.GetTrack(0, count)
    if not dtr then
      if reaper.PCM_Source_Destroy then reaper.PCM_Source_Destroy(new_src) end
      error("could not create the clone track: " .. tostring(new_name), 0)
    end
    reaper.GetSetMediaTrackInfo_String(dtr, "P_NAME", new_name, true)
    local item = reaper.AddMediaItemToTrack(dtr)
    if not item then
      if reaper.PCM_Source_Destroy then reaper.PCM_Source_Destroy(new_src) end
      error("could not create a media item on the clone track", 0)
    end
    local take = reaper.AddTakeToMediaItem(item)
    if not take then
      if reaper.PCM_Source_Destroy then reaper.PCM_Source_Destroy(new_src) end
      error("could not create a take on the clone track", 0)
    end
    reaper.SetMediaItemTake_Source(take, new_src)   -- take owns new_src from here
    reaper.SetMediaItemInfo_Value(item, "D_POSITION", dest + (clip0 - s0))
    reaper.SetMediaItemInfo_Value(item, "D_LENGTH", clip1 - clip0)
    reaper.SetMediaItemTakeInfo_Value(take, "D_STARTOFFS",
      reaper.GetMediaItemTakeInfo_Value(src_take, "D_STARTOFFS") + (clip0 - pos))
    reaper.SetMediaItemInfo_Value(item, "C_BEATATTACHMODE", 0)   -- f4394e9 pins
    reaper.SetMediaItemTakeInfo_Value(take, "D_PLAYRATE", 1.0)
    reaper.SetMediaItemTakeInfo_Value(take, "D_VOL", take_vol)
    reaper.UpdateArrange()
    result = {
      track_guid = reaper.GetTrackGUID(dtr),
      track_name = tostring(new_name),
      cloned_start_s = clip0,
      cloned_end_s = clip1,
      dest_s = dest + (clip0 - s0),
      length_s = clip1 - clip0,
    }
  end)
  reaper.Undo_EndBlock(string.format("Orpheus: clone region [%.2f-%.2f] to %.2f on %s",
    s0, s1, dest, tostring(new_name)), -1)
  if not ok_all then err(tostring(loop_err)) end
  return result
end

-- nudge_take_offset — slide the AUDIO inside every audio item on a track by adding
-- delta_s to each active take's D_STARTOFFS, WITHOUT moving the items themselves
-- (motivating case: record-latency sync repair — the take plays delta_s earlier while
-- item positions, and therefore deliberate ADT offsets between clone tracks, stay put).
-- positive delta_s = audio plays EARLIER on the timeline. A resulting negative
-- start-offset is clamped to 0 and COUNTED, never silent; MIDI takes are counted and
-- left alone (audio-only contract, same as clone_track_items). ONE undo block.
HANDLERS.nudge_take_offset = function(p)
  local tr, rerr = resolve_track(p.track)
  if not tr then err(rerr) end
  local delta = tonumber(p.delta_s)
  if delta == nil then err("nudge_take_offset: delta_s is required") end
  local n = reaper.CountTrackMediaItems(tr)
  if n == 0 then err("no items to nudge on track: " .. tostring(p.track)) end

  reaper.Undo_BeginBlock()
  local nudged, skipped_midi, clamped = 0, 0, 0
  local ok_all, loop_err = pcall(function()
    for i = 0, n - 1 do
      local item = reaper.GetTrackMediaItem(tr, i)
      local take = reaper.GetActiveTake(item)
      if take and reaper.TakeIsMIDI(take) then
        skipped_midi = skipped_midi + 1
      elseif take then
        local cur = reaper.GetMediaItemTakeInfo_Value(take, "D_STARTOFFS")
        local new_offs = cur + delta
        if new_offs < 0 then new_offs = 0; clamped = clamped + 1 end
        reaper.SetMediaItemTakeInfo_Value(take, "D_STARTOFFS", new_offs)
        nudged = nudged + 1
      end
    end
    reaper.UpdateArrange()
  end)
  reaper.Undo_EndBlock(string.format("Orpheus: nudge take offset %+.3fs", delta), -1)
  if not ok_all then err(tostring(loop_err)) end
  return {
    track_guid = reaper.GetTrackGUID(tr),
    nudged = nudged,
    skipped_midi = skipped_midi,
    clamped = clamped,
    delta_s = delta,
  }
end

-- add_sampler_zones — build a MULTISAMPLED instrument from user-owned one-shots: one
-- ReaSamplOmatic5000 per zone, each pinned to a note range with semitone pitch-tracking
-- anchored at the zone's root (the sampled note). RS5K live layout (2026-07-31 dump):
-- 3/4 note range start/end (n/127), 5/6 pitch@start/end — normalized over -80..+80 st
-- (semis+80)/160, verify-live: empirically confirmed by pitch-measured renders.
-- Motivating case: slicing real instrument plucks out of the user's own stems and
-- playing MIDI through them (owned-audio sampling, zero external content).
HANDLERS.add_sampler_zones = function(p)
  local tr, rerr = resolve_track(p.track)
  if not tr then err(rerr) end
  local zones = p.zones
  if type(zones) ~= "table" or #zones == 0 then
    err("add_sampler_zones: zones is required and must be non-empty")
  end
  if #zones > 32 then err("too many zones: " .. #zones .. " > 32") end
  reaper.Undo_BeginBlock()
  local added, failed = 0, {}
  local ok_all, loop_err = pcall(function()
    for i, z in ipairs(zones) do
      local file = z.file
      local lo = math.floor(tonumber(z.note_lo) or -1)
      local hi = math.floor(tonumber(z.note_hi) or -1)
      local root = math.floor(tonumber(z.root) or -1)
      if not file or lo < 0 or hi > 127 or hi < lo or root < 0 then
        failed[#failed + 1] = { zone = i, error = "invalid zone spec" }
      else
        local fx = reaper.TrackFX_AddByName(tr, "ReaSamplOmatic5000", false, -1)
        if fx < 0 then
          failed[#failed + 1] = { zone = i, error = "could not add ReaSamplOmatic5000" }
        else
          reaper.TrackFX_SetNamedConfigParm(tr, fx, "FILE0", file)
          reaper.TrackFX_SetNamedConfigParm(tr, fx, "DONE", "")
          -- pitch tracking requires the semitone-shifted note mode; plain "Sample"
          -- trigger mode ignores the pitch@start/end params entirely (live 2026-07-31)
          reaper.TrackFX_SetNamedConfigParm(tr, fx, "MODE", tostring(z.mode or 2))
          reaper.TrackFX_SetParamNormalized(tr, fx, 3, lo / 127.0)
          reaper.TrackFX_SetParamNormalized(tr, fx, 4, hi / 127.0)
          reaper.TrackFX_SetParamNormalized(tr, fx, 5, ((lo - root) + 80) / 160.0)
          reaper.TrackFX_SetParamNormalized(tr, fx, 6, ((hi - root) + 80) / 160.0)
          -- one-shot for short percussive one-shots; obey note-offs for long
          -- sampled notes (a 4 s guitar sample must stop when the note does)
          reaper.TrackFX_SetParamNormalized(tr, fx, 11, z.obey and 1.0 or 0.0)
          added = added + 1
        end
      end
    end
  end)
  reaper.Undo_EndBlock(string.format("Orpheus: add %d sampler zones", added), -1)
  if not ok_all then err(tostring(loop_err)) end
  return { track_guid = reaper.GetTrackGUID(tr), zones_added = added, failed = failed }
end

-- REAPER sync reads (spec 2026-10-23 REAPER sync §2.1/§2.3): get_project_timeline (where
-- are we: identity, transport, tempo/meter map, markers, regions) and get_project_snapshot
-- (everything project_changes diffs). Read-only. Bars and beats are 1-based and come from
-- REAPER's own TimeMap2_timeToBeats, so they match the ruler; beats are in the meter's beat
-- unit, as the ruler shows them.
-- verify live: EnumProjectMarkers3 order, GetTempoTimeSigMarker's 0/0 "inherit" meter, and
-- TimeMap2_timeToBeats beat units on an x/8 meter.
-- --------------------------------------------------------------------------- --

local MAX_SYNC_MARKERS = 1024
local MAX_SNAPSHOT_ITEMS_PER_TRACK = 512
local MAX_SNAPSHOT_ITEMS = 4096

-- Beats are rounded to a millionth: live REAPER 7.83 reported a marker on a bar line as beat
-- 1.00000000001. A time REAPER reports as the very end of the previous bar (beats rounding up
-- to the bar's beat count) is beat 1 of the next bar, never a beat the bar doesn't have.
local function bar_beat_at(t)
  if reaper.TimeMap2_timeToBeats then
    local beats, measures, per_bar = reaper.TimeMap2_timeToBeats(0, t)
    local bar = math.floor(tonumber(measures) or 0) + 1
    local beat = math.floor((tonumber(beats) or 0) * 1e6 + 0.5) / 1e6
    per_bar = tonumber(per_bar)
    if per_bar and per_bar > 0 and beat >= per_bar then bar, beat = bar + 1, 0.0 end
    return bar, beat + 1
  end
  return nil, nil
end

local function native_color_hex(c)
  c = math.floor(tonumber(c) or 0)
  if c & 0x1000000 == 0 or not reaper.ColorFromNative then return nil end   -- theme default
  local r, g, b = reaper.ColorFromNative(c & 0xFFFFFF)
  return string.format("#%02X%02X%02X", r, g, b)
end

local function project_identity()
  local _, path = reaper.EnumProjects(-1)
  return {
    name = reaper.GetProjectName and reaper.GetProjectName(0) or "",
    path = path or "",
    length_s = reaper.GetProjectLength(0),
    state_change_count = reaper.GetProjectStateChangeCount and
      reaper.GetProjectStateChangeCount(0) or nil,
  }
end

local function read_tempo_map()
  local out = {}
  local num, den = project_time_sig()
  local n = reaper.CountTempoTimeSigMarkers and reaper.CountTempoTimeSigMarkers(0) or 0
  for i = 0, n - 1 do
    local ok, t, _, _, bpm, tn, td, linear = reaper.GetTempoTimeSigMarker(0, i)
    if ok then
      if tn and tn > 0 and td and td > 0 then num, den = tn, td end   -- 0/0 inherits
      local bar, beat = bar_beat_at(t)
      out[#out + 1] = {
        time_s = t, bar = bar, beat = beat,
        qn = reaper.TimeMap2_timeToQN and reaper.TimeMap2_timeToQN(0, t) or nil,
        bpm = bpm, meter = { num, den }, linear = linear and true or false,
      }
    end
  end
  if #out == 0 or out[1].time_s > 1e-9 then
    -- the project's own tempo and meter at time 0, so the map is never empty
    local tn0, td0, bpm0 = reaper.TimeMap_GetTimeSigAtTime(0, 0.0)
    table.insert(out, 1, {
      time_s = 0.0, bar = 1, beat = 1.0, qn = 0.0, bpm = bpm0 or reaper.Master_GetTempo(),
      meter = { (tn0 and tn0 > 0) and tn0 or 4, (td0 and td0 > 0) and td0 or 4 },
      linear = false,
    })
  end
  return out
end

local function read_markers_regions()
  local markers, regions, truncated, i = {}, {}, false, 0
  while true do
    local idx, isrgn, pos, rgnend, name, num, color = reaper.EnumProjectMarkers3(0, i)
    if not idx or idx == 0 then break end
    if #markers + #regions >= MAX_SYNC_MARKERS then truncated = true; break end
    if isrgn then
      local sb, sbeat = bar_beat_at(pos)
      local eb, ebeat = bar_beat_at(rgnend)
      regions[#regions + 1] = {
        index = num, name = name or "", start_s = pos, end_s = rgnend,
        start_bar = sb, start_beat = sbeat, end_bar = eb, end_beat = ebeat,
        color = native_color_hex(color),
      }
    else
      local bar, beat = bar_beat_at(pos)
      markers[#markers + 1] = {
        index = num, name = name or "", time_s = pos, bar = bar, beat = beat,
        color = native_color_hex(color),
      }
    end
    i = i + 1
  end
  return markers, regions, truncated
end

HANDLERS.get_project_timeline = function(_)
  local state = reaper.GetPlayState()
  local markers, regions, truncated = read_markers_regions()
  return {
    project = project_identity(),
    transport = {
      playing = (state & 1) == 1, paused = (state & 2) == 2, recording = (state & 4) == 4,
      cursor_s = reaper.GetCursorPosition(), play_position_s = reaper.GetPlayPosition(),
    },
    tempo_map = read_tempo_map(),
    markers = markers,
    regions = regions,
    truncated = truncated,
  }
end

-- get_bar_time (spec 2026-10-24 sketch §3.5): where a bar starts on REAPER's own tempo/meter
-- map, with the tempo and meter in force there, so a rendered sketch lands on the section's bar
-- and Python can warn when the project's tempo differs from the sheet's. Read-only.
HANDLERS.get_bar_time = function(p)
  local bar = tonumber(p.bar)
  if not bar or bar < 1 then err("get_bar_time: bar must be 1 or more") end
  bar = math.floor(bar)
  local qn = bar_start_qn(bar)
  local t = reaper.TimeMap2_QNToTime(0, qn)
  local num, den, bpm = reaper.TimeMap_GetTimeSigAtTime(0, t)
  return {
    bar = bar, time_s = t, qn = qn, bpm = bpm,
    meter = { (num and num > 0) and num or 4, (den and den > 0) and den or 4 },
  }
end

-- set_tempo_map (spec 2026-10-27 §2): tempo and time-signature changes at bar lines, so a song
-- can have a 6/8 bridge, a slower intro or an outro that slows down. Points are written in bar
-- order by MEASURE position (timepos -1, measurepos bar-1, beatpos 0), so each lands on its bar
-- on the map as built so far. A point without bpm keeps the tempo in force at its bar; a point
-- without a meter inherits (0/0). ramp = REAPER's linear flag: the tempo glides from this point
-- to the next one. replace (default) deletes every existing marker first, keeping bar 1's tempo
-- and meter unless a point at bar 1 sets them. One undo block.
-- verify live: measure-position placement, deleting markers from the end, the linear ramp.
local MAX_TEMPO_POINTS = 256
local METER_DENOMINATORS = { [1] = true, [2] = true, [4] = true, [8] = true, [16] = true,
  [32] = true, [64] = true }

local function tempo_points(raw)
  if type(raw) ~= "table" then err("set_tempo_map: points must be a list") end
  if #raw > MAX_TEMPO_POINTS then
    err(string.format("set_tempo_map: at most %d points per call, got %d", MAX_TEMPO_POINTS, #raw))
  end
  local list = {}
  for i, pt in ipairs(raw) do
    local bar = tonumber(pt.bar)
    if not bar or bar < 1 or bar ~= math.floor(bar) then
      err(string.format("set_tempo_map: point %d needs a whole bar of 1 or more", i))
    end
    local bpm = nil
    if pt.bpm ~= nil and pt.bpm ~= json.null then
      bpm = tonumber(pt.bpm)
      if not bpm or bpm <= 0 or bpm > 960 then
        err(string.format("set_tempo_map: point %d (bar %d) has a bad bpm", i, bar))
      end
    end
    local num, den = 0, 0
    if pt.meter ~= nil and pt.meter ~= json.null then
      num, den = tonumber(pt.meter[1]), tonumber(pt.meter[2])
      if not num or num < 1 or num > 32 or num ~= math.floor(num) or not METER_DENOMINATORS[den] then
        err(string.format("set_tempo_map: point %d (bar %d) has a bad meter", i, bar))
      end
    end
    list[#list + 1] = { bar = bar, bpm = bpm, num = num, den = den, ramp = pt.ramp == true }
  end
  table.sort(list, function(a, b) return a.bar < b.bar end)
  for i = 2, #list do
    if list[i].bar == list[i - 1].bar then
      err(string.format("set_tempo_map: two points at bar %d; merge them into one", list[i].bar))
    end
  end
  return list
end

HANDLERS.set_tempo_map = function(p)
  local list = tempo_points(p.points or {})
  local replace = p.replace ~= false
  -- bar 1's tempo and meter before anything is removed
  local num0, den0, bpm0 = reaper.TimeMap_GetTimeSigAtTime(0, 0.0)
  num0 = (num0 and num0 > 0) and num0 or 4
  den0 = (den0 and den0 > 0) and den0 or 4
  bpm0 = bpm0 or reaper.Master_GetTempo()

  reaper.Undo_BeginBlock()
  local ok, e = pcall(function()
    if replace then
      for i = reaper.CountTempoTimeSigMarkers(0) - 1, 0, -1 do
        reaper.DeleteTempoTimeSigMarker(0, i)
      end
      if not (list[1] and list[1].bar == 1) then
        reaper.SetTempoTimeSigMarker(0, -1, 0.0, -1, -1, bpm0, num0, den0, false)
      end
    end
    for _, pt in ipairs(list) do
      if pt.bar == 1 then
        -- bar 1 by time 0, like set_time_signature: a full meter, never 0/0
        local n = pt.num > 0 and pt.num or num0
        local d = pt.den > 0 and pt.den or den0
        reaper.SetTempoTimeSigMarker(0, -1, 0.0, -1, -1, pt.bpm or bpm0, n, d, pt.ramp)
      else
        local bpm = pt.bpm
        if not bpm then
          local _, _, here = reaper.TimeMap_GetTimeSigAtTime(0, reaper.TimeMap2_beatsToTime(0, 0, pt.bar - 1))
          bpm = here or bpm0
        end
        reaper.SetTempoTimeSigMarker(0, -1, -1, pt.bar - 1, 0, bpm, pt.num, pt.den, pt.ramp)
      end
    end
    if reaper.UpdateTimeline then reaper.UpdateTimeline() end
  end)
  reaper.Undo_EndBlock("Orpheus: set tempo map", -1)
  if not ok then err(tostring(e)) end
  return { tempo_map = read_tempo_map() }
end

HANDLERS.get_project_snapshot = function(_)
  local tracks, total, truncated = {}, 0, false
  for i = 0, reaper.CountTracks(0) - 1 do
    local tr = reaper.GetTrack(0, i)
    local _, name = reaper.GetTrackName(tr, "")
    local vol = reaper.GetMediaTrackInfo_Value(tr, "D_VOL")
    local items = {}
    for j = 0, reaper.CountTrackMediaItems(tr) - 1 do
      if #items >= MAX_SNAPSHOT_ITEMS_PER_TRACK or total >= MAX_SNAPSHOT_ITEMS then
        truncated = true
        break
      end
      local item = reaper.GetTrackMediaItem(tr, j)
      local _, iguid = reaper.GetSetMediaItemInfo_String(item, "GUID", "", false)
      local pos = reaper.GetMediaItemInfo_Value(item, "D_POSITION")
      local bar, beat = bar_beat_at(pos)
      local entry = {
        guid = iguid, position_s = pos, length_s = reaper.GetMediaItemInfo_Value(item, "D_LENGTH"),
        bar = bar, beat = beat, kind = "empty",
      }
      local take = reaper.GetActiveTake(item)
      if take then
        if reaper.TakeIsMIDI(take) then
          entry.kind = "midi"
          local hok, h = reaper.MIDI_GetHash(take, false, "")
          if hok then entry.midi_hash = h end
        else
          entry.kind = "audio"
          local src = reaper.GetMediaItemTake_Source(take)
          if src then entry.source = reaper.GetMediaSourceFileName(src, "") end
        end
      end
      items[#items + 1] = entry
      total = total + 1
    end
    tracks[#tracks + 1] = {
      guid = reaper.GetTrackGUID(tr), index = i + 1, name = name or "",
      mute = reaper.GetMediaTrackInfo_Value(tr, "B_MUTE") == 1,
      solo = reaper.GetMediaTrackInfo_Value(tr, "I_SOLO") ~= 0,
      volume_db = (vol and vol > 0) and (20.0 * math.log(vol, 10)) or -150.0,
      pan = reaper.GetMediaTrackInfo_Value(tr, "D_PAN"),
      fx_count = reaper.TrackFX_GetCount(tr),
      items = items,
    }
  end
  local markers, regions, mtrunc = read_markers_regions()
  return {
    project = project_identity(),
    tempo_map = read_tempo_map(),
    markers = markers,
    regions = regions,
    tracks = tracks,
    truncated = truncated or mtrunc,
  }
end

-- delete_track — remove a track from the project (user-mandated 2026-07-30; the
-- original no-delete design stance was overridden by explicit request). Resolves by
-- name/GUID/index like every verb; the result echoes what was deleted so the caller
-- can log it. One undo block — a deletion must be one Ctrl+Z away from recovery.
HANDLERS.delete_track = function(p)
  local tr, rerr = resolve_track(p.track)
  if not tr then err(rerr) end
  local guid = reaper.GetTrackGUID(tr)
  local _, name = reaper.GetTrackName(tr, "")
  reaper.Undo_BeginBlock()
  reaper.DeleteTrack(tr)
  reaper.Undo_EndBlock("Orpheus: delete track " .. tostring(name), -1)
  if reaper.TrackList_AdjustWindows then reaper.TrackList_AdjustWindows(false) end
  return { deleted = true, name = name, track_guid = guid }
end

-- set_fx_preset / get_fx_preset — select a plugin's FACTORY PRESET by index and read
-- back the active preset name + total count. The preset list is the fastest route to
-- musical sounds on instrument VSTs (TAL-NoiseMaker ships ~256 host-visible programs;
-- param-by-param sound design cannot compete for breadth).
HANDLERS.set_fx_preset = function(p)
  local tr, rerr = resolve_track(p.track)
  if not tr then err(rerr) end
  local fx = math.floor(tonumber(p.fx_index) or -1)
  local idx = math.floor(tonumber(p.preset_index) or -1)
  if fx < 0 or idx < 0 then err("set_fx_preset: fx_index and preset_index required (0-based)") end
  local ok = reaper.TrackFX_SetPresetByIndex(tr, fx, idx)
  if not ok then err("could not set preset " .. idx .. " on fx " .. fx) end
  local _, name = reaper.TrackFX_GetPreset(tr, fx, "")
  return { track_guid = reaper.GetTrackGUID(tr), preset_index = idx, preset_name = name or "" }
end

HANDLERS.get_fx_preset = function(p)
  local tr, rerr = resolve_track(p.track)
  if not tr then err(rerr) end
  local fx = math.floor(tonumber(p.fx_index) or -1)
  if fx < 0 then err("get_fx_preset: fx_index required") end
  local idx, count = reaper.TrackFX_GetPresetIndex(tr, fx)
  local _, name = reaper.TrackFX_GetPreset(tr, fx, "")
  return { preset_index = idx, preset_count = count, preset_name = name or "" }
end

-- rename_track — set a track's name (project labeling).
HANDLERS.rename_track = function(p)
  local tr, rerr = resolve_track(p.track)
  if not tr then err(rerr) end
  local name = p.new_name
  if not name or name == "" then err("rename_track: new_name is required") end
  reaper.GetSetMediaTrackInfo_String(tr, "P_NAME", name, true)
  return { track_guid = reaper.GetTrackGUID(tr), name = name }
end

-- add_region — a NAMED, optionally colored REGION spanning [start_s, end_s]: the visual
-- section dividers (chorus/verse/...) point markers cannot express. Seconds, not bars —
-- section boundaries come from audio analysis, which speaks time.
HANDLERS.add_region = function(p)
  local s0 = tonumber(p.start_s)
  local s1 = tonumber(p.end_s)
  if not (s0 and s1) or s1 <= s0 then
    err("add_region: start_s and end_s required, end_s > start_s")
  end
  local color = 0
  if p.color then
    local hexs = tostring(p.color):gsub("^#", "")
    if not hexs:match("^%x%x%x%x%x%x$") then
      err("add_region: color must be '#RRGGBB' (got: " .. tostring(p.color) .. ")")
    end
    color = reaper.ColorToNative(tonumber(hexs:sub(1, 2), 16), tonumber(hexs:sub(3, 4), 16),
      tonumber(hexs:sub(5, 6), 16)) | 0x1000000
  end
  local idx = reaper.AddProjectMarker2(0, true, s0, s1, p.name or "", -1, color)
  return { name = p.name or "", start_s = s0, end_s = s1, index = idx }
end

-- set_track_color — custom track color from "#RRGGBB" (project organization's visual
-- half: group the active stack / reference / retired tiers by color theme).
HANDLERS.set_track_color = function(p)
  local tr, rerr = resolve_track(p.track)
  if not tr then err(rerr) end
  local hexs = tostring(p.color or ""):gsub("^#", "")
  if not hexs:match("^%x%x%x%x%x%x$") then
    err("set_track_color: color must be '#RRGGBB' (got: " .. tostring(p.color) .. ")")
  end
  local r = tonumber(hexs:sub(1, 2), 16)
  local g = tonumber(hexs:sub(3, 4), 16)
  local b = tonumber(hexs:sub(5, 6), 16)
  reaper.SetMediaTrackInfo_Value(tr, "I_CUSTOMCOLOR", reaper.ColorToNative(r, g, b) | 0x1000000)
  if reaper.TrackList_AdjustWindows then reaper.TrackList_AdjustWindows(false) end
  return { track_guid = reaper.GetTrackGUID(tr), color = "#" .. hexs:upper() }
end

-- get_track_items — a track's items: position, length, and for audio the take's start offset
-- and source file (2026-10-28: re-singing a section splices into the vocal a track plays).
HANDLERS.get_track_items = function(p)
  local tr, rerr = resolve_track(p.track)
  if not tr then err(rerr) end
  local items = {}
  for i = 0, reaper.CountTrackMediaItems(tr) - 1 do
    local item = reaper.GetTrackMediaItem(tr, i)
    local take = reaper.GetActiveTake(item)
    local midi = take ~= nil and reaper.TakeIsMIDI(take) == true
    local entry = { index = i, midi = midi,
                    position_s = reaper.GetMediaItemInfo_Value(item, "D_POSITION"),
                    length_s = reaper.GetMediaItemInfo_Value(item, "D_LENGTH") }
    if take and not midi then
      local src = reaper.GetMediaItemTake_Source(take)
      entry.file = src and reaper.GetMediaSourceFileName(src, "") or ""
      entry.start_offset_s = reaper.GetMediaItemTakeInfo_Value(take, "D_STARTOFFS")
    end
    items[#items + 1] = entry
  end
  return { track_guid = reaper.GetTrackGUID(tr), items = items }
end

-- replace_item_source — point one audio item's take at another file (a spliced vocal),
-- keeping the item on its track, so the track's effects and fader still apply; position,
-- length and start offset move only when given. One undo block: Ctrl+Z puts the old file back.
HANDLERS.replace_item_source = function(p)
  local tr, rerr = resolve_track(p.track)
  if not tr then err(rerr) end
  local idx = math.floor(tonumber(p.item_index) or 0)
  local item = reaper.GetTrackMediaItem(tr, idx)
  if not item then err("replace_item_source: no item " .. idx .. " on that track") end
  local take = reaper.GetActiveTake(item)
  if not take or reaper.TakeIsMIDI(take) then
    err("replace_item_source: item " .. idx .. " is not an audio item")
  end
  local src = reaper.PCM_Source_CreateFromFile(tostring(p.file or ""))
  if not src then err("replace_item_source: REAPER can't open " .. tostring(p.file)) end
  local old = reaper.GetMediaItemTake_Source(take)
  local old_file = old and reaper.GetMediaSourceFileName(old, "") or ""
  reaper.Undo_BeginBlock()
  reaper.SetMediaItemTake_Source(take, src)   -- the take owns src from here
  if p.position_s ~= nil then
    reaper.SetMediaItemInfo_Value(item, "D_POSITION", tonumber(p.position_s))
  end
  if p.length_s ~= nil then
    reaper.SetMediaItemInfo_Value(item, "D_LENGTH", tonumber(p.length_s))
  end
  if p.start_offset_s ~= nil then
    reaper.SetMediaItemTakeInfo_Value(take, "D_STARTOFFS", tonumber(p.start_offset_s))
  end
  if old and reaper.PCM_Source_Destroy then reaper.PCM_Source_Destroy(old) end
  reaper.UpdateArrange()
  local _, name = reaper.GetTrackName(tr)
  reaper.Undo_EndBlock("Orpheus: new audio on " .. name, -1)
  return { track_guid = reaper.GetTrackGUID(tr), item_index = idx, old_file = old_file,
           new_file = tostring(p.file),
           position_s = reaper.GetMediaItemInfo_Value(item, "D_POSITION"),
           length_s = reaper.GetMediaItemInfo_Value(item, "D_LENGTH") }
end

local function track_index(tr)   -- 0-based, nil when not in the project
  for i = 0, reaper.CountTracks(0) - 1 do
    if reaper.GetTrack(0, i) == tr then return i end
  end
  return nil
end

-- true when `tr` is a folder or sits inside one: its own depth is non-zero, or the depths of
-- the tracks above it leave a folder open (a folder's middle tracks have depth 0)
local function in_folder(tr)
  local open = 0
  for i = 0, reaper.CountTracks(0) - 1 do
    local t = reaper.GetTrack(0, i)
    if t == tr then return open > 0 or reaper.GetMediaTrackInfo_Value(t, "I_FOLDERDEPTH") ~= 0 end
    open = open + reaper.GetMediaTrackInfo_Value(t, "I_FOLDERDEPTH")
  end
  return false
end

-- make_folder — group tracks under a new folder track (2026-10-28: an unpacked YuE2 take is
-- half a dozen tracks, and a folder per take keeps the project readable). The folder track goes
-- right before the first listed track (in project order), the listed tracks follow it in the
-- order given, the folder opens on the new track and closes on the last one. A track that is a
-- folder or already inside one is refused rather than re-nested. One undo block; the track
-- selection is restored.
HANDLERS.make_folder = function(p)
  local refs = p.tracks
  if type(refs) ~= "table" or #refs == 0 then
    err("make_folder: tracks must list at least one track")
  end
  local name = tostring(p.name or ""):match("^%s*(.-)%s*$")
  if name == "" then err("make_folder: name must not be blank") end
  if name:lower() == "master" or tonumber(name) or name:sub(1, 1) == "{" then
    err("make_folder: '" .. name .. "' can't name a track (master, a number or a GUID shape)")
  end
  if resolve_track(name) then err("make_folder: another track is named '" .. name .. "'") end
  local hexs = nil
  if p.color ~= nil then
    hexs = tostring(p.color):gsub("^#", "")
    if not hexs:match("^%x%x%x%x%x%x$") then
      err("make_folder: color must be '#RRGGBB' (got: " .. tostring(p.color) .. ")")
    end
  end
  local master = reaper.GetMasterTrack and reaper.GetMasterTrack(0)
  local kids, seen, first = {}, {}, nil
  for _, ref in ipairs(refs) do
    local tr, rerr = resolve_track(ref)
    if not tr then err(rerr) end
    if tr == master then err("make_folder: the master track can't go in a folder") end
    if seen[tr] then err("make_folder: a track is listed twice") end
    if in_folder(tr) then
      local _, n = reaper.GetTrackName(tr)
      err("make_folder: '" .. n .. "' is already part of a folder")
    end
    seen[tr] = true
    kids[#kids + 1] = tr
    local i = track_index(tr)
    if first == nil or i < first then first = i end
  end

  reaper.Undo_BeginBlock()
  local sel = {}
  for i = 0, reaper.CountTracks(0) - 1 do
    local t = reaper.GetTrack(0, i)
    sel[#sel + 1] = { t, reaper.GetMediaTrackInfo_Value(t, "I_SELECTED") }
  end
  reaper.InsertTrackAtIndex(first, true)
  local parent = reaper.GetTrack(0, first)
  reaper.GetSetMediaTrackInfo_String(parent, "P_NAME", name, true)
  if hexs then
    reaper.SetMediaTrackInfo_Value(parent, "I_CUSTOMCOLOR", reaper.ColorToNative(
      tonumber(hexs:sub(1, 2), 16), tonumber(hexs:sub(3, 4), 16), tonumber(hexs:sub(5, 6), 16))
      | 0x1000000)
  end
  for k, tr in ipairs(kids) do   -- each child to just after the ones already placed
    reaper.SetOnlyTrackSelected(tr)
    reaper.ReorderSelectedTracks(track_index(parent) + k, 0)
  end
  for _, pair in ipairs(sel) do
    reaper.SetMediaTrackInfo_Value(pair[1], "I_SELECTED", pair[2])
  end
  reaper.SetMediaTrackInfo_Value(parent, "I_SELECTED", 0)
  reaper.SetMediaTrackInfo_Value(parent, "I_FOLDERDEPTH", 1)
  for k, tr in ipairs(kids) do
    reaper.SetMediaTrackInfo_Value(tr, "I_FOLDERDEPTH", k == #kids and -1 or 0)
  end
  reaper.Undo_EndBlock("Orpheus: folder " .. name, -1)
  if reaper.TrackList_AdjustWindows then reaper.TrackList_AdjustWindows(false) end
  local children = {}
  for _, tr in ipairs(kids) do children[#children + 1] = reaper.GetTrackGUID(tr) end
  return { track_guid = reaper.GetTrackGUID(parent), name = name, index = track_index(parent) + 1,
           children = children }
end

-- move_track — move one track to a 1-based position (project organization: group the
-- active stack on top, reference material below, retired scratch at the bottom).
-- ReorderSelectedTracks needs a selection, so the CURRENT selection is snapshotted and
-- restored — the user's selection state must survive a programmatic reorder.
HANDLERS.move_track = function(p)
  local tr, rerr = resolve_track(p.track)
  if not tr then err(rerr) end
  local count = reaper.CountTracks(0)
  local to = math.floor(tonumber(p.to_index) or 0)
  if to < 1 or to > count then err("move_track: to_index out of range 1.." .. count) end
  local sel = {}
  for i = 0, count - 1 do
    local t = reaper.GetTrack(0, i)
    sel[#sel + 1] = { t, reaper.GetMediaTrackInfo_Value(t, "I_SELECTED") }
  end
  reaper.SetOnlyTrackSelected(tr)
  reaper.ReorderSelectedTracks(to - 1, 0)   -- 0-based "move before this index"
  for _, pair in ipairs(sel) do
    reaper.SetMediaTrackInfo_Value(pair[1], "I_SELECTED", pair[2])
  end
  if reaper.TrackList_AdjustWindows then reaper.TrackList_AdjustWindows(false) end
  local new_index = -1
  for i = 0, reaper.CountTracks(0) - 1 do
    if reaper.GetTrack(0, i) == tr then new_index = i + 1; break end
  end
  return { track_guid = reaper.GetTrackGUID(tr), new_index = new_index }
end

-- rebuild_peaks — rebuild the waveform-peak caches for ALL items (REAPER draws items
-- from .reapeaks summary files; replacing a media file's CONTENT in place leaves the
-- cache describing the old audio, so items render blank until re-peaked — the visual
-- sibling of the refresh_media header trap below). Uses the select-all/rebuild/unselect
-- action trio; item selection is not restorable state we track, so it ends deselected.
HANDLERS.rebuild_peaks = function(_)
  reaper.Main_OnCommand(40182, 0)   -- select all items
  reaper.Main_OnCommand(40441, 0)   -- rebuild peaks for selected items
  reaper.Main_OnCommand(40289, 0)   -- unselect all items
  reaper.UpdateArrange()
  return { rebuilt = true }
end

-- refresh_media — force every media source to close and re-open (REAPER's own
-- "Item: Set all media offline" (40100) then "online" (40101) action pair). Needed
-- after a media FILE is replaced on disk while the project has it open: REAPER's
-- PCM sources cache the parsed header (bit depth, data offset) and a changed file
-- silently misreads until re-opened (live incident 2026-07-30: tuned-vocal swap
-- rendered digital silence until refreshed). Touches no selection/render state.
HANDLERS.refresh_media = function(_)
  reaper.Main_OnCommand(40100, 0)   -- all media offline
  reaper.Main_OnCommand(40101, 0)   -- all media online (re-opens every source)
  reaper.UpdateArrange()
  return { refreshed = true }
end

-- set_stretch_markers — play an audio item's source at chosen project times with REAPER's own
-- stretch markers (2026-10-28, align_stem_take: a YuE2 stem runs a few percent off its score, and
-- drums or a piano never pause, so it can't be cut into pieces like a vocal). `markers` are
-- { src_s, pos_s } pairs: seconds into the source file, and the project second that moment
-- should play at; both must rise. `item` is the track's 1-based item (default 1). Optional
-- `position_s` / `length_s` move and resize the item and `start_offset_s` sets its take's start
-- offset, first. The take's old markers go (keep = true keeps them), it keeps its pitch
-- (B_PPITCH; preserve_pitch = false turns that off) and the item stops looping its source.
-- REAPER constrains a marker to its neighbours, so the result reads every marker back and says
-- how far the furthest moved. One undo block. Audio takes at playrate 1 only.
local MAX_STRETCH_MARKERS = 4096

HANDLERS.set_stretch_markers = function(p)
  local tr, rerr = resolve_track(p.track)
  if not tr then err(rerr) end
  local n_items = reaper.CountTrackMediaItems(tr)
  local idx = math.floor(tonumber(p.item) or 1)
  if idx < 1 or idx > n_items then
    err(string.format("set_stretch_markers: no item %d on the track (it has %d)", idx, n_items))
  end
  local item = reaper.GetTrackMediaItem(tr, idx - 1)
  local take = reaper.GetActiveTake(item)
  if not take then err("set_stretch_markers: the item has no take") end
  if reaper.TakeIsMIDI(take) then err("set_stretch_markers: a MIDI take can't be stretched") end
  local rate = reaper.GetMediaItemTakeInfo_Value(take, "D_PLAYRATE")
  if math.abs(rate - 1.0) > 1e-9 then
    err(string.format("set_stretch_markers: the take plays at rate %g; only rate 1 is supported",
      rate))
  end
  local marks = p.markers
  if type(marks) ~= "table" or #marks == 0 then err("set_stretch_markers: markers is required") end
  if #marks > MAX_STRETCH_MARKERS then
    err(string.format("set_stretch_markers: too many markers (%d, at most %d)", #marks,
      MAX_STRETCH_MARKERS))
  end
  local src_len = nil
  local source = reaper.GetMediaItemTake_Source(take)
  if source then
    local len, is_qn = reaper.GetMediaSourceLength(source)
    if len and len > 0 and not is_qn then src_len = len end
  end
  local asked = {}
  for i, m in ipairs(marks) do
    local s, q = tonumber(m.src_s), tonumber(m.pos_s)
    if not s or not q then err("set_stretch_markers: marker " .. i .. " needs src_s and pos_s") end
    if s < 0 then err("set_stretch_markers: marker " .. i .. " is before the source's start") end
    if src_len and s > src_len + 1e-3 then
      err(string.format("set_stretch_markers: marker %d is past the source's end (%.3f s > %.3f s)",
        i, s, src_len))
    end
    if i > 1 and (s <= asked[i - 1].src or q <= asked[i - 1].pos) then
      err("set_stretch_markers: markers must rise in both src_s and pos_s (marker " .. i .. ")")
    end
    asked[i] = { src = s, pos = q }
  end
  local position = tonumber(p.position_s)
  local length = tonumber(p.length_s)
  local start_offset = tonumber(p.start_offset_s)
  if length and length <= 0 then err("set_stretch_markers: length_s must be above 0") end
  if start_offset and start_offset < 0 then err("set_stretch_markers: start_offset_s must be 0 or more") end
  local item_pos = position or reaper.GetMediaItemInfo_Value(item, "D_POSITION")
  if asked[1].pos < item_pos - 1e-6 then
    err(string.format("set_stretch_markers: the first marker (%.3f s) is before the item's start "
      .. "(%.3f s)", asked[1].pos, item_pos))
  end
  local _, track_name = reaper.GetTrackName(tr)

  reaper.Undo_BeginBlock()
  local set, refused = 0, {}
  local ok_all, loop_err = pcall(function()
    if position then reaper.SetMediaItemInfo_Value(item, "D_POSITION", position) end
    if length then reaper.SetMediaItemInfo_Value(item, "D_LENGTH", length) end
    if start_offset then reaper.SetMediaItemTakeInfo_Value(take, "D_STARTOFFS", start_offset) end
    reaper.SetMediaItemInfo_Value(item, "B_LOOPSRC", 0)
    reaper.SetMediaItemTakeInfo_Value(take, "B_PPITCH", p.preserve_pitch == false and 0 or 1)
    if p.keep ~= true then
      local have = reaper.GetTakeNumStretchMarkers(take)
      if have > 0 then reaper.DeleteTakeStretchMarkers(take, 0, have) end
    end
    -- verify live: pos is seconds from the item's start (rate 1) and srcpos the source position
    -- (start offset included) per the API text; the live check (2026-10-28) reads them back.
    for i, m in ipairs(asked) do
      local r = reaper.SetTakeStretchMarker(take, -1, m.pos - item_pos, m.src)
      if r and r >= 0 then set = set + 1 else refused[#refused + 1] = i end
    end
    reaper.UpdateArrange()
  end)
  reaper.Undo_EndBlock(string.format("Orpheus: %d stretch markers on %s", set, track_name), -1)
  if not ok_all then err(tostring(loop_err)) end

  local count = reaper.GetTakeNumStretchMarkers(take)
  local back = {}
  for i = 0, count - 1 do
    local _, pos, srcpos = reaper.GetTakeStretchMarker(take, i)
    back[#back + 1] = { src = srcpos, pos = item_pos + pos }
  end
  table.sort(back, function(a, b) return a.pos < b.pos end)
  local moved = nil
  if #back == #asked and #refused == 0 then
    moved = 0.0
    for i, m in ipairs(asked) do
      moved = math.max(moved, math.abs(back[i].src - m.src), math.abs(back[i].pos - m.pos))
    end
  end
  local first, last = back[1], back[#back]
  return {
    track_guid = reaper.GetTrackGUID(tr),
    item = idx,
    markers_set = set,
    refused = refused,
    stretch_markers = count,
    readback_moved_s = moved,
    first = first and { src_s = first.src, pos_s = first.pos } or json.null,
    last = last and { src_s = last.src, pos_s = last.pos } or json.null,
    position_s = reaper.GetMediaItemInfo_Value(item, "D_POSITION"),
    length_s = reaper.GetMediaItemInfo_Value(item, "D_LENGTH"),
    start_offset_s = reaper.GetMediaItemTakeInfo_Value(take, "D_STARTOFFS"),
    preserve_pitch = reaper.GetMediaItemTakeInfo_Value(take, "B_PPITCH") == 1,
  }
end

local function dispatch(fn, params)
  if fn == "__batch__" then
    local results = {}
    for idx, c in ipairs(params.calls) do
      local r = dispatch(c.fn, c.params or {})
      if not r.ok then return r end
      results[idx] = r.result
    end
    return { ok = true, result = results }
  end
  local handler = HANDLERS[fn]
  if not handler then return { ok = false, error = "unknown fn: " .. tostring(fn) } end
  local ok, res = pcall(handler, params or {})
  if ok then return { ok = true, result = res } end
  return { ok = false, error = tostring(res) }
end
M.dispatch = dispatch
M.handlers = HANDLERS

local function handle_request(name)
  local raw = read_file(path(name))
  if not raw then return end
  local ok, req = pcall(json.decode, raw)
  if not ok or type(req) ~= "table" or req.id == nil then
    os.remove(path(name))
    return
  end
  local result = dispatch(req.fn, req.params or {})
  write_atomic(path("response_" .. id_to_filename(req.id) .. ".json"), json.encode(result))
  os.remove(path(name))
end
M.handle_request = handle_request

local function scan_requests()
  reaper.EnumerateFiles(BRIDGE_DIR, -1)  -- invalidate REAPER's directory cache
  local i, names = 0, {}
  while true do
    local name = reaper.EnumerateFiles(BRIDGE_DIR, i)
    if not name then break end
    if name:match("^request_%d+%.json$") then names[#names + 1] = name end
    i = i + 1
  end
  return names
end

-- --------------------------------------------------------------------------- --
-- Hot reload — the bridge watches its OWN installed file and swaps in updated
-- HANDLERS without the user re-running the action. `orpheus-mcp install-bridge`
-- overwrites the script file; within a couple of seconds the running loop notices
-- the content changed, loads the new file (with ORPHEUS_NO_AUTORUN so the new copy
-- does NOT start a second defer loop), and mutates the LIVE HANDLERS table in
-- place — dispatch() closes over that same table, so new/changed verbs take effect
-- immediately. The loop/tick/heartbeat core itself is NOT hot-swapped (changes to
-- it still need one manual re-run; handler changes — the common case — never do).
-- A broken new file is REPORTED to the console and the old handlers keep serving.
-- --------------------------------------------------------------------------- --

-- Swap the live handler table's contents for another module's handlers, in place.
-- Exposed on M so tests can drive the swap without the file-watch glue.
local function swap_handlers(new_handlers)
  for k in pairs(HANDLERS) do HANDLERS[k] = nil end
  for k, v in pairs(new_handlers) do HANDLERS[k] = v end
end
M.swap_handlers = swap_handlers

local SELF_PATH = nil          -- resolved at autostart (resolve_self_path)
local SELF_CONTENT = nil       -- last-loaded file content (change detector)
local RELOAD_CHECK_EVERY_S = 2.0
local last_reload_check = 0.0

local function read_self()
  if not SELF_PATH then return nil end
  local f = io.open(SELF_PATH, "rb")
  if not f then return nil end
  local content = f:read("*a")
  f:close()
  return content
end

local function check_hot_reload()
  local now = os.clock()
  if now - last_reload_check < RELOAD_CHECK_EVERY_S then return end
  last_reload_check = now
  local content = read_self()
  if not content or content == SELF_CONTENT then return end
  SELF_CONTENT = content   -- consume the change even if the load fails (no retry storm)
  local chunk, cerr = load(content, "@" .. tostring(SELF_PATH))
  if not chunk then
    if reaper.ShowConsoleMsg then
      reaper.ShowConsoleMsg("Orpheus bridge: hot-reload PARSE error (old verbs still live): "
        .. tostring(cerr) .. "\n")
    end
    return
  end
  local saved = _G.ORPHEUS_NO_AUTORUN
  _G.ORPHEUS_NO_AUTORUN = true   -- the new copy must NOT start its own defer loop
  local ok, new_M = pcall(chunk)
  _G.ORPHEUS_NO_AUTORUN = saved
  if ok and type(new_M) == "table" and type(new_M.handlers) == "table" then
    swap_handlers(new_M.handlers)
    if reaper.ShowConsoleMsg then
      reaper.ShowConsoleMsg("Orpheus bridge: hot-reloaded updated handlers.\n")
    end
  elseif reaper.ShowConsoleMsg then
    reaper.ShowConsoleMsg("Orpheus bridge: hot-reload RUN error (old verbs still live): "
      .. tostring(new_M) .. "\n")
  end
end

local function tick()
  touch_heartbeat()
  check_hot_reload()
  for _, name in ipairs(scan_requests()) do
    pcall(handle_request, name)
  end
end
M.tick = tick

-- This file's own path, for the hot-reload watcher. The chunk's source names it whether REAPER
-- ran the bridge as an action, from the command line, or from __startup.lua via dofile; the
-- action context is only a fallback, because under __startup.lua it names the startup script.
local function resolve_self_path()
  local info = debug and debug.getinfo and debug.getinfo(1, "S")
  local src = info and info.source
  if type(src) == "string" and src:sub(1, 1) == "@" and #src > 1 then return src:sub(2) end
  if reaper.get_action_context then
    local ok, _, script_path = pcall(reaper.get_action_context)
    if ok and type(script_path) == "string" and script_path ~= ""
        and not script_path:find("__startup", 1, true) then
      return script_path
    end
  end
  return nil
end
M.resolve_self_path = resolve_self_path

-- One running copy at a time (auto-start, 2026-10-25). Each started copy writes a fresh token
-- to a session-only ExtState; a copy whose token has been replaced stops at its next tick. So
-- __startup.lua, `orpheus-mcp start-bridge` and a manual run can never handle a request twice:
-- the newest copy wins.
local INSTANCE_KEY = "bridge_instance"
local my_instance = nil

local function claim_instance()
  local t = reaper.time_precise and reaper.time_precise() or os.time()
  my_instance = string.format("%.6f-%d", t, math.random(1, 1000000000))
  reaper.SetExtState("orpheus", INSTANCE_KEY, my_instance, false)
  return my_instance
end
M.claim_instance = claim_instance

local function owns_instance()
  return my_instance == nil or reaper.GetExtState("orpheus", INSTANCE_KEY) == my_instance
end

local function loop()
  if not owns_instance() then
    if reaper.ShowConsoleMsg then
      reaper.ShowConsoleMsg("Orpheus bridge: a newer copy started, so this one stopped.\n")
    end
    return
  end
  tick()
  reaper.defer(loop)
end
M.loop = loop

-- --------------------------------------------------------------------------- --
-- Autostart (skipped in tests)
-- --------------------------------------------------------------------------- --

if not _G.ORPHEUS_NO_AUTORUN then
  ensure_dir()
  claim_instance()
  -- Our own installed path for the hot-reload watcher; unresolved, the watcher stays disarmed.
  SELF_PATH = resolve_self_path()
  if SELF_PATH then SELF_CONTENT = read_self() end
  if reaper and reaper.ShowConsoleMsg then
    reaper.ShowConsoleMsg("Orpheus bridge listening in: " .. BRIDGE_DIR ..
      (SELF_PATH and " (hot-reload armed)" or "") .. "\n")
  end
  loop()
end

return M
