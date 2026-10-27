-- Lua-side tests for set_tempo_map (spec 2026-10-27 §2): tempo and time-signature changes at
-- bar lines. Run: lua tests/lua/test_tempo_map_handlers.lua (or scripts/run_lua_tests.py).
--
-- The stub keeps REAPER's tempo/time-signature markers as a list. Time runs at a fixed 120 BPM
-- (the stub only has to place markers on the right bars; tempo maths is REAPER's), while the
-- meters of the markers decide where each bar starts.

local passed, failed = 0, 0
local function ok(cond, msg)
  if cond then passed = passed + 1
  else failed = failed + 1; io.stderr:write("FAIL: " .. tostring(msg) .. "\n") end
end
local function eq(a, b, msg)
  ok(a == b, (msg or "") .. " (got " .. tostring(a) .. ", want " .. tostring(b) .. ")")
end
local function approx(a, b, msg, tol)
  ok(a ~= nil and math.abs(a - b) < (tol or 1e-6),
    (msg or "") .. " (got " .. tostring(a) .. ", want " .. tostring(b) .. ")")
end

local BPS = 2.0  -- quarter notes per second at the stub's fixed 120 BPM
local TMPDIR = (os.getenv("TEMP") or os.getenv("TMPDIR") or "/tmp"):gsub("\\", "/")
local st = {}

local function reset(markers)
  st = { markers = markers or {}, calls = {}, deleted = {}, undo = {}, fail_on_set = false }
end

-- meter in force at a bar (1-based): the last marker at or before that bar with a real meter
local function meter_at_bar(bar)
  local num, den = 4, 4
  for _, m in ipairs(st.markers) do
    if m.bar <= bar and m.num > 0 then num, den = m.num, m.den end
  end
  return num, den
end
local function bar_start_qn(bar)
  local qn = 0
  for b = 1, bar - 1 do
    local num, den = meter_at_bar(b)
    qn = qn + num * 4 / den
  end
  return qn
end
local function bar_at_qn(qn)
  local bar = 1
  while bar_start_qn(bar + 1) <= qn + 1e-9 do bar = bar + 1 end
  return bar
end
local function sort_markers()
  table.sort(st.markers, function(a, b) return a.t < b.t end)
end

reaper = {
  GetExtState = function(_, b) if b == "bridge_dir" then return TMPDIR end return "" end,
  time_precise = function() return 0 end,
  GetAppVersion = function() return "7.0/luatest" end,
  RecursiveCreateDirectory = function() end,
  ShowConsoleMsg = function() end,
  defer = function() end,
  EnumerateFiles = function() return nil end,

  Master_GetTempo = function() return 100.0 end,
  Undo_BeginBlock = function() st.undo[#st.undo + 1] = "begin" end,
  Undo_EndBlock = function(desc) st.undo[#st.undo + 1] = "end:" .. tostring(desc) end,
  UpdateTimeline = function() st.updated = true end,

  CountTempoTimeSigMarkers = function() return #st.markers end,
  GetTempoTimeSigMarker = function(_, i)
    local m = st.markers[i + 1]
    if not m then return false end
    return true, m.t, m.bar - 1, 0, m.bpm, m.num, m.den, m.linear
  end,
  DeleteTempoTimeSigMarker = function(_, i)
    st.deleted[#st.deleted + 1] = i
    table.remove(st.markers, i + 1)
    return true
  end,
  -- SetTempoTimeSigMarker(proj, ptidx, timepos, measurepos, beatpos, bpm, num, den, linear)
  SetTempoTimeSigMarker = function(_, idx, timepos, measurepos, beatpos, bpm, num, den, linear)
    if st.fail_on_set then error("stub: marker refused") end
    st.calls[#st.calls + 1] = { idx = idx, timepos = timepos, measurepos = measurepos,
      beatpos = beatpos, bpm = bpm, num = num, den = den, linear = linear }
    local bar, t
    if timepos >= 0 then
      t = timepos; bar = bar_at_qn(timepos * BPS)
    else
      bar = measurepos + 1; t = bar_start_qn(bar) / BPS
    end
    for _, m in ipairs(st.markers) do   -- REAPER replaces a marker already at that position
      if math.abs(m.t - t) < 1e-9 then
        m.bpm, m.num, m.den, m.linear = bpm, num, den, linear
        return true
      end
    end
    st.markers[#st.markers + 1] = { t = t, bar = bar, bpm = bpm, num = num, den = den,
      linear = linear }
    sort_markers()
    return true
  end,
  -- the meter of the bar holding t, and the bpm of the last marker at or before t
  TimeMap_GetTimeSigAtTime = function(_, t)
    local num, den = meter_at_bar(bar_at_qn((t or 0) * BPS))
    local bpm = 120.0
    for _, m in ipairs(st.markers) do if m.t <= (t or 0) + 1e-9 then bpm = m.bpm end end
    return num, den, bpm
  end,
  TimeMap2_QNToTime = function(_, qn) return qn / BPS end,
  TimeMap2_timeToQN = function(_, t) return t * BPS end,
  TimeMap2_beatsToTime = function(_, tpos, measures)
    return (bar_start_qn((measures or 0) + 1) + (tpos or 0)) / BPS
  end,
  TimeMap2_timeToBeats = function(_, t)
    local qn = t * BPS
    local bar = bar_at_qn(qn)
    local num, den = meter_at_bar(bar)
    return (qn - bar_start_qn(bar)) * den / 4, bar - 1, num, qn, den
  end,
}

local here = (arg and arg[0] or ""):match("^(.*[/\\])") or "./"
_G.ORPHEUS_NO_AUTORUN = true
local M = assert(loadfile(here .. "../../src/orpheus_mcp/bridge/lua/orpheus_bridge.lua"))()
local function call(fn, params) return M.dispatch(fn, params or {}) end

-- 1. Replace: the old markers go (deleted from the end), the points are written in bar order,
-- bar 1 by time 0 and every other bar by measure position.
reset({
  { t = 0.0, bar = 1, bpm = 120.0, num = 4, den = 4, linear = false },
  { t = 8.0, bar = 5, bpm = 90.0, num = 3, den = 4, linear = false },
})
local r = call("set_tempo_map", { points = {
  { bar = 65, bpm = 70 },
  { bar = 37, meter = { 6, 8 } },
  { bar = 1, bpm = 86, meter = { 4, 4 } },
  { bar = 61, bpm = 86, ramp = true },
  { bar = 51, bpm = 86, meter = { 4, 4 } },
} })
eq(r.ok, true, "set_tempo_map ok: " .. tostring(r.error))
eq(#st.deleted, 2, "both old markers deleted")
eq(st.deleted[1], 1, "deleted from the end: index 1 first")
eq(st.deleted[2], 0, "then index 0")
eq(#st.calls, 5, "one marker per point")
eq(st.calls[1].timepos, 0.0, "bar 1 goes by time 0")
eq(st.calls[1].measurepos, -1, "bar 1: no measure position")
approx(st.calls[1].bpm, 86, "bar 1 tempo")
eq(st.calls[1].num, 4, "bar 1 meter numerator")
eq(st.calls[2].timepos, -1, "bar 37 goes by measure position")
eq(st.calls[2].measurepos, 36, "bar 37 = measure 36 (0-based)")
eq(st.calls[2].beatpos, 0, "on the bar line")
approx(st.calls[2].bpm, 86, "no bpm: keeps the tempo in force at bar 37")
eq(st.calls[2].num, 6, "6/8 numerator")
eq(st.calls[2].den, 8, "6/8 denominator")
eq(st.calls[3].measurepos, 50, "bar 51 next, in bar order")
eq(st.calls[4].measurepos, 60, "bar 61")
eq(st.calls[4].linear, true, "the ramp sets REAPER's linear flag")
eq(st.calls[4].num, 0, "no meter: inherits (0/0)")
eq(st.calls[5].measurepos, 64, "bar 65")
approx(st.calls[5].bpm, 70, "the ramp's target tempo")
eq(st.calls[5].linear, false, "a plain point is not a ramp")
eq(st.undo[1], "begin", "undo block opened")
eq(st.undo[2], "end:Orpheus: set tempo map", "and closed")
eq(st.updated, true, "timeline redrawn")

local map = r.result.tempo_map
eq(#map, 5, "the returned map has the five markers")
eq(map[2].bar, 37, "6/8 change reported at bar 37")
eq(map[2].meter[1], 6, "reported meter 6/8")
eq(map[3].bar, 51, "back to 4/4 at bar 51 (6/8 bars are shorter)")
eq(map[4].linear, true, "ramp reported")
eq(map[5].meter[1], 4, "0/0 inherits the 4/4 before it")

-- 2. Without a point at bar 1, bar 1 keeps the tempo and meter it had.
reset({ { t = 0.0, bar = 1, bpm = 92.0, num = 3, den = 4, linear = false } })
r = call("set_tempo_map", { points = { { bar = 9, bpm = 120 } } })
eq(r.ok, true, "map without bar 1 ok")
eq(#st.calls, 2, "bar 1 rewritten, then bar 9")
approx(st.calls[1].bpm, 92.0, "bar 1 keeps 92 BPM")
eq(st.calls[1].num, 3, "bar 1 keeps 3/4")
eq(st.calls[1].timepos, 0.0, "kept by time 0")
eq(st.calls[2].measurepos, 8, "bar 9")

-- 3. replace=false adds points and deletes nothing.
reset({ { t = 0.0, bar = 1, bpm = 92.0, num = 4, den = 4, linear = false } })
r = call("set_tempo_map", { points = { { bar = 5, meter = { 7, 8 } } }, replace = false })
eq(r.ok, true, "additive map ok")
eq(#st.deleted, 0, "nothing deleted")
eq(#st.calls, 1, "only the new point is written")
eq(#st.markers, 2, "old marker kept, new one added")

-- 4. A bar-1 point without a meter keeps bar 1's meter (never 0/0 at the start).
reset({ { t = 0.0, bar = 1, bpm = 92.0, num = 6, den = 8, linear = false } })
r = call("set_tempo_map", { points = { { bar = 1, bpm = 80 } } })
eq(r.ok, true, "bar-1 tempo only ok")
eq(st.calls[1].num, 6, "bar 1 meter kept: numerator")
eq(st.calls[1].den, 8, "bar 1 meter kept: denominator")

-- 5. Bad input is refused before anything changes (no undo block, no deletion).
local function refused(points, what)
  reset({ { t = 0.0, bar = 1, bpm = 92.0, num = 4, den = 4, linear = false } })
  local res = call("set_tempo_map", { points = points })
  eq(res.ok, false, what .. " is refused")
  eq(#st.deleted, 0, what .. ": nothing deleted")
  eq(#st.undo, 0, what .. ": no undo block")
  return res
end
refused({ { bar = 0, bpm = 90 } }, "bar 0")
refused({ { bar = 2.5, bpm = 90 } }, "a fractional bar")
refused({ { bar = 3, bpm = -1 } }, "a negative tempo")
refused({ { bar = 3, meter = { 4, 3 } } }, "a denominator that isn't a power of two")
refused({ { bar = 3, meter = { 0, 4 } } }, "a zero numerator")
local dup = refused({ { bar = 3, bpm = 90 }, { bar = 3, meter = { 3, 4 } } }, "two points at one bar")
ok(tostring(dup.error):find("bar 3", 1, true), "the error names the bar: " .. tostring(dup.error))
local many = {}
for i = 1, 257 do many[i] = { bar = i, bpm = 90 } end
refused(many, "more than 256 points")

-- 6. A failure while writing still closes the undo block and reports the error.
reset({ { t = 0.0, bar = 1, bpm = 92.0, num = 4, den = 4, linear = false } })
st.fail_on_set = true
r = call("set_tempo_map", { points = { { bar = 1, bpm = 80 } } })
eq(r.ok, false, "a refused marker fails the call")
ok(tostring(r.error):find("marker refused", 1, true), "the error says why: " .. tostring(r.error))
eq(st.undo[#st.undo], "end:Orpheus: set tempo map", "undo block closed after the failure")

print(string.format("lua tempo map handlers: %d passed, %d failed", passed, failed))
os.exit(failed == 0 and 0 or 1)
