-- Lua-side tests for project organisation in orpheus_bridge.lua (2026-10-28): set_track_params'
-- mute, and make_folder (group tracks under a new folder track, in order, one undo block, the
-- selection restored). Run by scripts/run_lua_tests.py.

local passed, failed = 0, 0
local function ok(cond, msg)
  if cond then passed = passed + 1 else failed = failed + 1; print("FAIL: " .. msg) end
end
local function eq(a, b, msg) ok(a == b, msg .. " (got " .. tostring(a) .. ", want " .. tostring(b) .. ")") end

local proj = { tracks = {}, guid_seq = 0, undo_begins = 0, undo_descs = {} }

local function next_guid()
  proj.guid_seq = proj.guid_seq + 1
  return string.format("{LUAORG-%04d}", proj.guid_seq)
end

local function new_track(name)
  local tr = { guid = next_guid(), name = name or "", info = {} }
  proj.tracks[#proj.tracks + 1] = tr
  return tr
end

local function names()
  local out = {}
  for _, t in ipairs(proj.tracks) do out[#out + 1] = t.name end
  return table.concat(out, ",")
end

local function depths()
  local out = {}
  for _, t in ipairs(proj.tracks) do out[#out + 1] = tostring(t.info.I_FOLDERDEPTH or 0) end
  return table.concat(out, ",")
end

reaper = {
  GetExtState = function() return "" end,
  GetAppVersion = function() return "7.0/luatest" end,
  RecursiveCreateDirectory = function() end,
  ShowConsoleMsg = function() end,
  defer = function() end,
  EnumerateFiles = function() return nil end,
  CountTracks = function(p) if type(p) == "table" and p.ntracks then return p.ntracks end
    return #proj.tracks end,
  GetTrack = function(_, i) return proj.tracks[i + 1] end,
  GetTrackGUID = function(tr) return tr.guid end,
  GetTrackName = function(tr) return true, tr.name end,
  InsertTrackAtIndex = function(idx)
    table.insert(proj.tracks, idx + 1, { guid = next_guid(), name = "", info = {} })
  end,
  GetSetMediaTrackInfo_String = function(tr, key, val, set)
    if key == "P_NAME" and set then tr.name = val end
    return true, tr.name
  end,
  SetMediaTrackInfo_Value = function(tr, key, val) tr.info[key] = val; return true end,
  GetMediaTrackInfo_Value = function(tr, key)
    if key == "D_VOL" then return tr.info.D_VOL or 1.0 end
    return tr.info[key] or 0
  end,
  SetOnlyTrackSelected = function(tr)
    for _, t in ipairs(proj.tracks) do t.info.I_SELECTED = 0 end
    tr.info.I_SELECTED = 1
  end,
  -- REAPER's rule: the selected tracks move, in order, to before index `before` (0-based, counted
  -- in the list as it was before the move).
  ReorderSelectedTracks = function(before, _make_prev_folder)
    local moving, staying, insert_at = {}, {}, 0
    for i, t in ipairs(proj.tracks) do
      if (t.info.I_SELECTED or 0) == 1 then moving[#moving + 1] = t
      else
        staying[#staying + 1] = t
        if i - 1 < before then insert_at = insert_at + 1 end
      end
    end
    for k, t in ipairs(moving) do table.insert(staying, insert_at + k, t) end
    proj.tracks = staying
    return true
  end,
  ColorToNative = function(r, g, b) return r | (g << 8) | (b << 16) end,
  -- project tabs: proj.tabs is the open projects in order, proj.current the current one
  EnumProjects = function(i)
    local t = (i == -1) and proj.current or proj.tabs[i + 1]
    if not t then return nil end
    return t, t.path
  end,
  GetProjectName = function(t) return (t.path:match("[^/]+$") or "") end,
  IsProjectDirty = function(t) return t.dirty and 1 or 0 end,
  SelectProjectInstance = function(t) proj.current = t end,
  Main_SaveProject = function(t) t.dirty = false; proj.saves = (proj.saves or 0) + 1 end,
  Main_OnCommand = function(id)
    if id == 40860 then   -- close the current tab; REAPER moves to a neighbour
      for k, t in ipairs(proj.tabs) do
        if t == proj.current then
          table.remove(proj.tabs, k)
          proj.current = proj.tabs[math.min(k, #proj.tabs)]
          break
        end
      end
    end
  end,
  Undo_BeginBlock = function() proj.undo_begins = proj.undo_begins + 1 end,
  Undo_EndBlock = function(desc) proj.undo_descs[#proj.undo_descs + 1] = desc end,
}

_G.ORPHEUS_NO_AUTORUN = true
local here = arg[0]:match("(.*[/\\])") or "./"
local M = assert(loadfile(here .. "../../src/orpheus_mcp/bridge/lua/orpheus_bridge.lua"))()
local function call(fn, params) return M.dispatch(fn, params or {}) end

local function reset()
  proj.tracks, proj.guid_seq, proj.undo_begins, proj.undo_descs = {}, 0, 0, {}
end

-- 1. mute sets the M button and reads it back; leaving it out leaves it alone.
reset()
local vox = new_track("vox")
local r1 = call("set_track_params", { track = "vox", mute = true })
eq(r1.ok, true, "mute ok")
eq(vox.info.B_MUTE, 1, "B_MUTE set")
eq(r1.result.mute, true, "result reads mute back")
eq(call("set_track_params", { track = "vox" }).result.mute, true, "a read-back keeps it muted")
eq(call("set_track_params", { track = "vox", mute = false }).result.mute, false, "unmute")
eq(vox.info.B_MUTE, 0, "B_MUTE cleared")

-- 2. make_folder: the folder goes before the first listed track; the listed tracks follow it in
--    the order given (others keep their places); depths open and close the folder.
reset()
new_track("Chords"); new_track("Bass")
local raw = new_track("raw"); new_track("other"); local voc = new_track("vocal")
local midi = new_track("midi")
voc.info.I_SELECTED = 1   -- the owner's selection
local r2 = call("make_folder", { name = "Take #8602 (YuE2)", tracks = { voc.guid, "raw", midi.guid },
                                 color = "#8CE600" })
eq(r2.ok, true, "make_folder ok: " .. tostring(r2.error))
eq(names(), "Chords,Bass,Take #8602 (YuE2),vocal,raw,midi,other", "order: folder, then the kids in the given order")
eq(depths(), "0,0,1,0,0,-1,0", "folder depths open on the folder and close on the last kid")
eq(r2.result.index, 3, "result: the folder's 1-based index")
eq(#r2.result.children, 3, "result lists the children")
eq(r2.result.children[1], voc.guid, "children in the order given")
eq(proj.tracks[3].info.I_CUSTOMCOLOR, (0x8C | (0xE6 << 8) | (0x00 << 16)) | 0x1000000, "folder coloured")
eq(voc.info.I_SELECTED, 1, "the owner's selection is restored")
eq(raw.info.I_SELECTED, 0, "tracks the owner hadn't selected stay unselected")
eq(proj.undo_begins, 1, "one undo block")
eq(proj.undo_descs[1], "Orpheus: folder Take #8602 (YuE2)", "undo label")

-- 3. refusals change nothing.
local before = names()
for _, bad in ipairs({
  { name = "x", tracks = {} },
  { name = "", tracks = { "Chords" } },
  { name = "master", tracks = { "Chords" } },
  { name = "Bass", tracks = { "Chords" } },                    -- a name already taken
  { name = "y", tracks = { "Chords", "Chords" } },             -- listed twice
  { name = "y", tracks = { "vocal" } },                        -- inside a folder (depth 0)
  { name = "y", tracks = { "midi" } },                         -- the folder's last track
  { name = "y", tracks = { "Take #8602 (YuE2)" } },            -- a folder itself
  { name = "y", tracks = { "nope" } },
  { name = "y", tracks = { "Chords" }, color = "green" },
}) do
  local r = call("make_folder", bad)
  eq(r.ok, false, "refused: " .. tostring(bad.name) .. " / " .. tostring(bad.tracks[1]))
end
eq(names(), before, "refusals leave the track list alone")
eq(proj.undo_begins, 1, "refusals open no undo block")

-- 4. a single track becomes a folder of one (opens and closes on it).
reset()
local solo = new_track("solo")
local r4 = call("make_folder", { name = "One", tracks = { "solo" } })
eq(r4.ok, true, "folder of one ok")
eq(depths(), "1,-1", "a folder of one")
eq(proj.tracks[2], solo, "the track follows its folder")

-- 5. project tabs: listed in order with their file, unsaved state and track count; closing one
--    keeps the current tab current; unsaved changes are saved only when asked, and an untitled
--    tab with changes is never closed.
local song = { path = "C:/Songs/Attention, Please.rpp", ntracks = 22 }
local check = { path = "C:/scratch/unpack check.rpp", ntracks = 9, dirty = true }
local other = { path = "C:/scratch/resing check.rpp", ntracks = 7 }
local untitled = { path = "", ntracks = 1, dirty = true }
proj.tabs, proj.current = { song, check, other, untitled }, song
local r5 = call("list_project_tabs", {})
eq(r5.ok, true, "list_project_tabs ok")
eq(#r5.result.tabs, 4, "every tab listed")
eq(r5.result.tabs[1].current, true, "the current tab is marked")
eq(r5.result.tabs[1].tracks, 22, "each tab's track count")
eq(r5.result.tabs[2].unsaved, true, "unsaved changes shown")
eq(r5.result.tabs[1].name, "Attention, Please.rpp", "tab names")
eq(call("close_project_tab", { index = 2 }).ok, false, "unsaved changes: refused without save")
eq(#proj.tabs, 4, "the refused tab stays open")
local r5b = call("close_project_tab", { index = 2, save = true })
eq(r5b.ok, true, "closed with save=true: " .. tostring(r5b.error))
eq(r5b.result.saved, true, "it was saved first")
eq(check.dirty, false, "its changes are on disk")
eq(#proj.tabs, 3, "one tab fewer")
eq(proj.current, song, "the song stays the current tab")
eq(call("close_project_tab", { index = 3, save = true }).ok, false,
   "an untitled tab with changes is never closed")
eq(call("close_project_tab", { index = 9 }).ok, false, "no such tab")
eq(call("close_project_tab", { index = 2 }).ok, true, "a saved tab closes")
eq(#proj.tabs, 2, "two left: the song and the untitled one")
eq(call("select_project_tab", { index = 2 }).ok, true, "select a tab")
eq(proj.current, untitled, "it is current")

print(string.format("lua track org handlers: %d passed, %d failed", passed, failed))
if failed > 0 then os.exit(1) end
