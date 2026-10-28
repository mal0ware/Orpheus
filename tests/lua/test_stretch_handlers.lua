-- Lua-side tests for set_stretch_markers in orpheus_bridge.lua (2026-10-28, align_stem_take):
-- a take's source played at chosen project times by REAPER's own stretch markers.
-- Run: lua tests/lua/test_stretch_handlers.lua  (also driven in-process via lupa by
-- scripts/run_lua_tests.py).
--
-- Self-contained: stubs the `reaper` global with tracks, audio and MIDI items, takes with a
-- source length, playrate, start offset, B_PPITCH, and a stretch-marker list kept in position
-- order. The Python half is tests/test_stem_align_tool.py against the behavioural fake; both
-- must agree on the checks, the result shape and the one undo block.

local passed, failed_count = 0, 0
local function ok(cond, msg)
  if cond then passed = passed + 1
  else failed_count = failed_count + 1; io.stderr:write("FAIL: " .. tostring(msg) .. "\n") end
end
local function eq(a, b, msg)
  ok(a == b, (msg or "") .. " (got " .. tostring(a) .. ", want " .. tostring(b) .. ")")
end
local function approx(a, b, msg, tol)
  tol = tol or 1e-9
  ok(type(a) == "number" and math.abs(a - b) < tol,
    (msg or "") .. " (got " .. tostring(a) .. ", want " .. tostring(b) .. ")")
end

-- --------------------------------------------------------------------------- --
-- In-memory REAPER stub
-- --------------------------------------------------------------------------- --

local proj = {
  tracks = {},
  undo_begins = 0, undo_ends = 0, undo_descs = {},
  update_arrange_calls = 0,
  refuse_at = nil,      -- SetTakeStretchMarker returns -1 for the marker at this position
  nudge_src = 0.0,      -- REAPER "constrains" every marker's srcpos by this much
}

local function new_track(name)
  local tr = { guid = string.format("{LUASTRETCH-%02d}", #proj.tracks + 1), name = name,
               items = {} }
  proj.tracks[#proj.tracks + 1] = tr
  return tr
end

local function add_item(tr, opts)
  opts = opts or {}
  local take = { is_midi = opts.midi == true, rate = opts.rate or 1.0,
                 startoffs = opts.startoffs or 0.0, ppitch = 0,
                 source = { len = opts.src_len or 10.0 }, markers = {} }
  local item = { pos = opts.pos or 2.0, len = opts.len or 10.0, loop = 1, take = take }
  tr.items[#tr.items + 1] = item
  return item
end

reaper = {
  GetExtState = function() return "" end,
  GetAppVersion = function() return "7.0/luatest" end,
  RecursiveCreateDirectory = function() end,
  ShowConsoleMsg = function() end,
  defer = function() end,
  EnumerateFiles = function() return nil end,

  CountTracks = function() return #proj.tracks end,
  GetTrack = function(_, i) return proj.tracks[i + 1] end,
  GetTrackGUID = function(tr) return tr.guid end,
  GetTrackName = function(tr) return true, tr.name end,

  CountTrackMediaItems = function(tr) return #tr.items end,
  GetTrackMediaItem = function(tr, i) return tr.items[i + 1] end,
  GetActiveTake = function(item) return item.take end,
  TakeIsMIDI = function(take) return take.is_midi end,
  GetMediaItemTake_Source = function(take) return take.source end,
  GetMediaSourceLength = function(src) return src.len, false end,

  GetMediaItemInfo_Value = function(item, key)
    if key == "D_POSITION" then return item.pos end
    if key == "D_LENGTH" then return item.len end
    if key == "B_LOOPSRC" then return item.loop end
    return 0
  end,
  SetMediaItemInfo_Value = function(item, key, v)
    if key == "D_POSITION" then item.pos = v
    elseif key == "D_LENGTH" then item.len = v
    elseif key == "B_LOOPSRC" then item.loop = v end
    return true
  end,
  GetMediaItemTakeInfo_Value = function(take, key)
    if key == "D_PLAYRATE" then return take.rate end
    if key == "D_STARTOFFS" then return take.startoffs end
    if key == "B_PPITCH" then return take.ppitch end
    return 0
  end,
  SetMediaItemTakeInfo_Value = function(take, key, v)
    if key == "D_PLAYRATE" then take.rate = v
    elseif key == "D_STARTOFFS" then take.startoffs = v
    elseif key == "B_PPITCH" then take.ppitch = v end
    return true
  end,

  GetTakeNumStretchMarkers = function(take) return #take.markers end,
  DeleteTakeStretchMarkers = function(take, idx, count)
    count = count or 1
    for _ = 1, count do table.remove(take.markers, idx + 1) end
    return count
  end,
  SetTakeStretchMarker = function(take, idx, pos, srcpos)
    if idx >= 0 then error("the bridge only adds markers") end
    if proj.refuse_at and math.abs(pos - proj.refuse_at) < 1e-9 then return -1 end
    for _, m in ipairs(take.markers) do
      if math.abs(m.pos - pos) < 1e-12 then return -1 end   -- one marker per position
    end
    take.markers[#take.markers + 1] = { pos = pos, src = (srcpos or pos) + proj.nudge_src }
    table.sort(take.markers, function(a, b) return a.pos < b.pos end)
    for i, m in ipairs(take.markers) do if m.pos == pos then return i - 1 end end
    return -1
  end,
  GetTakeStretchMarker = function(take, idx)
    local m = take.markers[idx + 1]
    if not m then return -1, 0, 0 end
    return idx, m.pos, m.src
  end,

  UpdateArrange = function() proj.update_arrange_calls = proj.update_arrange_calls + 1 end,
  Undo_BeginBlock = function() proj.undo_begins = proj.undo_begins + 1 end,
  Undo_EndBlock = function(desc, flags)
    proj.undo_ends = proj.undo_ends + 1
    proj.undo_descs[#proj.undo_descs + 1] = { desc = desc, flags = flags }
  end,
}

_G.ORPHEUS_NO_AUTORUN = true
local here = arg[0]:match("(.*[/\\])") or "./"
local M = assert(loadfile(here .. "../../src/orpheus_mcp/bridge/lua/orpheus_bridge.lua"))()

local function call(fn, params) return M.dispatch(fn, params or {}) end

local function reset()
  proj.tracks = {}
  proj.undo_begins, proj.undo_ends, proj.undo_descs = 0, 0, {}
  proj.update_arrange_calls = 0
  proj.refuse_at, proj.nudge_src = nil, 0.0
end

-- --------------------------------------------------------------------------- --
-- 1. A stem played 3% faster than the bars: markers at the source's start, middle and end,
--    the item moved and resized to fit, old markers cleared, pitch kept, no looping, one undo
--    block, and every marker read back where it was asked for.
-- --------------------------------------------------------------------------- --
reset()
local tr = new_track("Take #5 · drums on the bars")
local item = add_item(tr, { pos = 2.0, len = 10.0, src_len = 10.0 })
item.take.markers = { { pos = 1.0, src = 1.0 } }   -- an old marker, to be cleared
local r = call("set_stretch_markers", {
  track = "Take #5 · drums on the bars",
  markers = { { src_s = 0.0, pos_s = 2.5 }, { src_s = 5.0, pos_s = 7.65 },
              { src_s = 10.0, pos_s = 12.8 } },
  position_s = 2.5, length_s = 10.3,
})
eq(r.ok, true, "set_stretch_markers ok")
eq(r.result.markers_set, 3, "three markers set")
eq(r.result.stretch_markers, 3, "the old marker is gone: three on the take")
eq(#r.result.refused, 0, "none refused")
approx(r.result.readback_moved_s, 0.0, "every marker read back as asked")
approx(item.pos, 2.5, "item moved to position_s")
approx(item.len, 10.3, "item resized to length_s")
approx(item.take.markers[1].pos, 0.0, "first marker at the item's start (item time)")
approx(item.take.markers[2].pos, 5.15, "middle marker in item time", 1e-9)
approx(item.take.markers[3].src, 10.0, "last marker at the source's end")
eq(item.take.ppitch, 1, "pitch kept (B_PPITCH)")
eq(item.loop, 0, "the item no longer loops its source")
approx(r.result.first.pos_s, 2.5, "first read back in project time")
approx(r.result.last.pos_s, 12.8, "last read back in project time")
approx(r.result.last.src_s, 10.0, "last source position read back")
approx(r.result.position_s, 2.5, "result position")
approx(r.result.length_s, 10.3, "result length")
eq(r.result.preserve_pitch, true, "result says pitch is kept")
eq(r.result.item, 1, "the first item")
eq(r.result.track_guid, tr.guid, "result names the track")
eq(proj.undo_begins, 1, "one undo block opened")
eq(proj.undo_ends, 1, "one undo block closed")
eq(proj.undo_descs[1].desc, "Orpheus: 3 stretch markers on Take #5 · drums on the bars",
  "undo description")
eq(proj.undo_descs[1].flags, -1, "Undo_EndBlock flags -1")
eq(proj.update_arrange_calls, 1, "UpdateArrange once")

-- --------------------------------------------------------------------------- --
-- 2. Without position_s the item stays put and markers are placed relative to it; keep = true
--    keeps old markers; preserve_pitch = false; start_offset_s; item picks the second item.
-- --------------------------------------------------------------------------- --
reset()
local tr2 = new_track("keys")
add_item(tr2, { pos = 0.0 })
local second = add_item(tr2, { pos = 20.0, src_len = 4.0 })
second.take.markers = { { pos = 3.0, src = 3.0 } }
local r2 = call("set_stretch_markers", { track = tr2.guid, item = 2,
  markers = { { src_s = 0.5, pos_s = 20.0 }, { src_s = 2.0, pos_s = 21.4 } },
  keep = true, preserve_pitch = false, start_offset_s = 0.5 })
eq(r2.ok, true, "second item ok")
eq(r2.result.item, 2, "item 2")
eq(r2.result.stretch_markers, 3, "kept the old marker beside the two new")
eq(r2.result.readback_moved_s, nil, "no like-for-like readback with kept markers")
approx(second.pos, 20.0, "item not moved")
approx(second.take.markers[2].pos, 1.4, "relative to the item's own start")
approx(second.take.startoffs, 0.5, "start offset set")
eq(second.take.ppitch, 0, "preserve_pitch = false")
approx(r2.result.start_offset_s, 0.5, "result start offset")

-- --------------------------------------------------------------------------- --
-- 3. REAPER moving or refusing a marker is reported, never hidden.
-- --------------------------------------------------------------------------- --
reset()
local tr3 = new_track("bass")
add_item(tr3, { pos = 0.0 })
proj.nudge_src = 0.004
local r3 = call("set_stretch_markers", { track = "bass",
  markers = { { src_s = 0.0, pos_s = 0.0 }, { src_s = 4.0, pos_s = 4.2 } } })
eq(r3.ok, true, "nudged ok")
approx(r3.result.readback_moved_s, 0.004, "the furthest move is reported", 1e-9)
reset()
local tr3b = new_track("bass")
add_item(tr3b, { pos = 0.0 })
proj.refuse_at = 4.2
local r3b = call("set_stretch_markers", { track = "bass",
  markers = { { src_s = 0.0, pos_s = 0.0 }, { src_s = 4.0, pos_s = 4.2 } } })
eq(r3b.ok, true, "refused marker still ok")
eq(r3b.result.markers_set, 1, "one set")
eq(#r3b.result.refused, 1, "one refused")
eq(r3b.result.refused[1], 2, "the second marker is named")
eq(r3b.result.readback_moved_s, nil, "no readback comparison when one was refused")
eq(proj.undo_ends, 1, "the undo block still closed")

-- --------------------------------------------------------------------------- --
-- 4. Refused before anything changes: markers that don't rise, past the source, before the
--    item, no markers, a MIDI take, a stretched playrate, a missing item.
-- --------------------------------------------------------------------------- --
reset()
local tr4 = new_track("guard")
local it4 = add_item(tr4, { pos = 1.0, src_len = 5.0 })
local function refused(params, want, msg)
  params.track = "guard"
  local res = call("set_stretch_markers", params)
  eq(res.ok, false, msg .. " is refused")
  ok(tostring(res.error):find(want, 1, true), msg .. " says why (got " .. tostring(res.error) .. ")")
end
refused({ markers = { { src_s = 0.0, pos_s = 1.0 }, { src_s = 0.0, pos_s = 2.0 } } },
  "must rise", "a source position that doesn't rise")
refused({ markers = { { src_s = 0.0, pos_s = 2.0 }, { src_s = 1.0, pos_s = 1.5 } } },
  "must rise", "a project position that doesn't rise")
refused({ markers = { { src_s = 0.0, pos_s = 1.0 }, { src_s = 6.0, pos_s = 7.0 } } },
  "past the source's end", "a marker past the source")
refused({ markers = { { src_s = -0.5, pos_s = 1.0 } } }, "before the source's start",
  "a negative source position")
refused({ markers = { { src_s = 0.0, pos_s = 0.5 } } }, "before the item's start",
  "a marker before the item")
refused({ markers = {} }, "markers is required", "no markers")
refused({ markers = { { src_s = 0.0 } } }, "needs src_s and pos_s", "a half marker")
refused({ item = 3, markers = { { src_s = 0.0, pos_s = 1.0 } } }, "no item 3",
  "a missing item")
refused({ markers = { { src_s = 0.0, pos_s = 1.0 } }, length_s = 0 }, "length_s",
  "a zero length")
it4.take.rate = 1.03
refused({ markers = { { src_s = 0.0, pos_s = 1.0 } } }, "only rate 1", "a stretched take")
it4.take.rate = 1.0
it4.take.is_midi = true
refused({ markers = { { src_s = 0.0, pos_s = 1.0 } } }, "MIDI take", "a MIDI take")
local big = {}
for i = 1, 4097 do big[i] = { src_s = i * 0.001, pos_s = 1.0 + i * 0.001 } end
it4.take.is_midi = false
refused({ markers = big }, "too many markers", "4097 markers")
eq(proj.undo_begins, 0, "no undo block for a refused call")
eq(#it4.take.markers, 0, "nothing set by a refused call")
approx(it4.pos, 1.0, "item untouched by a refused call")

print(string.format("lua stretch handlers: %d passed, %d failed", passed, failed_count))
os.exit(failed_count == 0 and 0 or 1)
