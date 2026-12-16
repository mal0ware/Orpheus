"""A scripted Orpheus session, run offline against the fake REAPER.

    python examples/demo_session.py            # rewrites examples/demo_transcript.md
    python examples/demo_session.py --check    # exits 1 if the transcript would change

It starts the real server the way an MCP client does (``orpheus-mcp`` over stdio, in its own
process) and drives it with FastMCP's client: list the tools, then lay out a short idea in a
fresh project (tempo map, chords, bass, drums, a melody, markers, an EQ, an effect recipe,
levels and a folder), look at it, notice a hand edit, bounce the mix and save.

There is no REAPER here. The server's requests go to ``tests/fake_reaper.py``, the behavioural
fake the test suite uses: it keeps tracks, notes, effects, markers and the tempo map in memory,
does the same beats/PPQ and bar/time math as the Lua bridge, and writes a stand-in WAV for a
render. ``tests/test_e2e_session.py`` runs this same session, checks the fake's state after it
and compares the transcript with the committed one. What only a real REAPER can show (that it
sounds right, that the plug-ins show these values) is listed at the end of the transcript.

Everything the server writes goes into a temporary folder: its home, cache, temp files,
REAPER resource folder and the bridge folder. Nothing touches a real REAPER install.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
TRANSCRIPT = REPO / "examples" / "demo_transcript.md"

if str(REPO / "tests") not in sys.path:  # the fake REAPER lives with the tests
    sys.path.insert(0, str(REPO / "tests"))

from fake_reaper import (  # noqa: E402
    FakeReaperBridge,
    FakeReaperProject,
    make_handlers,
    with_fx_param_names,
)

# Four bars of A minor, written the way Claude would send them.
CHORDS = "i-VI-III-VII"
MELODY = "A4:q C5:q E5:h D5:q C5:q B4:h C5:q E5:q G5:h E5:h. r:q"
DRUMS = ("kick:  x.....x...x.....\n"
         "snare: ....x.......x...\n"
         "hat:   x.x.x.x.x.x.x.x.")


@dataclass
class Step:
    title: str
    why: str
    tool: str
    args: dict[str, Any] = field(default_factory=dict)


def session_steps(workdir: Path) -> list[Step]:
    """The session, in order. ``workdir`` only places the saved project file."""
    return [
        Step("Is REAPER there?", "Every session starts by checking the bridge answers.",
             "get_connection_status"),
        Step("A scratch tab", "Work in a new, empty project so nothing of the owner's changes.",
             "new_project"),
        Step("Tempo and meter", "86 BPM in 4/4, slowing from bar 5 to 70 BPM at bar 9.",
             "set_tempo_map", {"changes": [{"bar": 1, "bpm": 86, "meter": [4, 4]},
                                           {"bar": 5, "ramp": True},
                                           {"bar": 9, "bpm": 70}]}),
        Step("Keys track", "", "create_track", {"name": "Keys"}),
        Step("Chords", f"{CHORDS} in A minor, one chord a bar.", "create_chord_progression",
             {"track": "Keys", "chords": CHORDS, "key": "A", "mode": "minor"}),
        Step("Bass track", "", "create_track", {"name": "Bass"}),
        Step("Bass line", "Roots and fifths under the same chords.", "create_bassline",
             {"track": "Bass", "chords": CHORDS, "key": "A", "mode": "minor",
              "style": "root_fifth"}),
        Step("Drums track", "", "create_track", {"name": "Drums"}),
        Step("Drum pattern", "One bar of kick, snare and hats.", "create_drum_pattern",
             {"track": "Drums", "pattern": DRUMS}),
        Step("Lead track", "", "create_track", {"name": "Lead"}),
        Step("Melody", "A four-bar line, kept in A minor.", "create_melody",
             {"track": "Lead", "notation": MELODY, "key": "A", "mode": "minor"}),
        Step("Read the melody back", "Notes come back in the beats they were written in.",
             "get_track_midi", {"track": "Lead"}),
        Step("A track that isn't there", "A failed call comes back as an error with the reason.",
             "get_track_midi", {"track": "Strings"}),
        Step("Loosen the drums", "Seeded timing and velocity drift, so it can be repeated.",
             "humanize_pass", {"track": "Drums", "timing_ms": 8, "velocity_jitter": 5,
                               "seed": 7}),
        Step("Section markers", "", "add_marker", {"name": "Verse", "bar": 1}),
        Step("", "", "add_marker", {"name": "Slowdown", "bar": 5}),
        Step("A lyric line", "Placed as a marker at bar 3.", "place_lyric_markers",
             {"lines": ["the window holds the last light"], "at_bars": [3]}),
        Step("EQ on the keys", "", "add_fx_by_name", {"track": "Keys", "name": "ReaEQ"}),
        Step("Cut 3 dB", "Set in dB; the param map turns it into REAPER's 0..1 knob.",
             "set_fx_param", {"track": "Keys", "fx_index": 0, "param": "gain", "value": -3}),
        Step("Read the EQ back", "", "get_fx_params", {"track": "Keys", "fx_index": 0}),
        Step("Phone voice on the lead", "", "apply_effect_recipe",
             {"track": "Lead", "recipe": "telephone"}),
        Step("Bass level and colour", "", "set_track_params",
             {"track": "Bass", "volume_db": -4.5, "color": "#3366CC"}),
        Step("Fold the band", "Keys, bass and drums in one folder.", "group_tracks",
             {"name": "Band", "tracks": ["Keys", "Bass", "Drums"], "color": "#884422"}),
        Step("Look at the tracks", "", "list_tracks"),
        Step("Look at the timeline", "Tempo map and markers on REAPER's bars.",
             "get_project_timeline"),
        Step("Start watching for edits", "The first check records a baseline.",
             "project_changes"),
        Step("The owner mutes the lead", "Stands in for a hand edit in REAPER.",
             "set_track_params", {"track": "Lead", "mute": True}),
        Step("What changed?", "", "project_changes"),
        Step("Bounce the mix", "Seconds 0 to 6, master chain on.", "render_mix_region",
             {"start_s": 0, "end_s": 6}),
        Step("Save", "", "save_project", {"path": str(workdir / "songs" / "demo.rpp")}),
    ]


@dataclass
class Call:
    step: Step
    result: Any
    is_error: bool


@dataclass
class SessionRun:
    project: FakeReaperProject
    workdir: Path
    instructions: str
    tools: list[Any]
    calls: list[Call]

    def result(self, tool: str, nth: int = 0) -> Any:
        """The ``nth`` result of ``tool`` in this run."""
        return [c.result for c in self.calls if c.step.tool == tool][nth]


def server_env(workdir: Path) -> dict[str, str]:
    """The server's environment: this checkout's code, and every folder it could write to
    inside ``workdir`` (its home and temp too, so a missed setting still can't reach the
    owner's real ones). The bridge never autostarts, so no REAPER is ever launched."""
    dirs = {name: workdir / name for name in (
        "bridge", "home", "appdata", "tmp", "cache", "soundpack", "library", "reaper_resource",
        "yue2", "sketches")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("ORPHEUS_", "REAPER_MCP_"))}
    src = str(REPO / "src")
    env.update({
        "PYTHONPATH": os.pathsep.join(p for p in (src, env.get("PYTHONPATH")) if p),
        "PYTHONIOENCODING": "utf-8",
        "HOME": str(dirs["home"]), "USERPROFILE": str(dirs["home"]),
        "APPDATA": str(dirs["appdata"]), "LOCALAPPDATA": str(dirs["appdata"]),
        "TEMP": str(dirs["tmp"]), "TMP": str(dirs["tmp"]), "TMPDIR": str(dirs["tmp"]),
        "REAPER_MCP_BRIDGE_DIR": str(dirs["bridge"]),
        "ORPHEUS_AUTOSTART_BRIDGE": "0",
        "ORPHEUS_REAPER_EXE": str(workdir / "no-reaper-here.exe"),
        "ORPHEUS_TOOLSET": "default",
        "ORPHEUS_CACHE_DIR": str(dirs["cache"]),
        "ORPHEUS_SOUNDPACK_DIR": str(dirs["soundpack"]),
        "ORPHEUS_LIBRARY_DIR": str(dirs["library"]),
        "ORPHEUS_REAPER_RESOURCE_DIR": str(dirs["reaper_resource"]),
        "ORPHEUS_YUE2_DIR": str(dirs["yue2"]),
        "ORPHEUS_SKETCH_DIR": str(dirs["sketches"]),
        "FASTMCP_CHECK_FOR_UPDATES": "off",  # FastMCP's start-up banner asks PyPI otherwise
    })
    return env


def _payload(res: Any) -> Any:
    """A tool result as plain JSON: the structured content, unwrapped when FastMCP wrapped a
    non-object return in ``{"result": ...}``; the text when there is none (an error)."""
    data = res.structured_content
    if data is None:
        return "\n".join(getattr(c, "text", "") for c in res.content)
    if isinstance(data, dict) and set(data) == {"result"}:
        return data["result"]
    return data


async def run_session(workdir: Path) -> SessionRun:
    """Start the fake REAPER and the real server over stdio, and run the session."""
    from fastmcp import Client
    from fastmcp.client.transports import StdioTransport

    workdir = Path(workdir)
    project = FakeReaperProject(tempo=120.0)
    env = server_env(workdir)
    transport = StdioTransport(
        command=sys.executable,
        args=["-c", "from orpheus_mcp.server import main; main()"],  # the orpheus-mcp script
        env=env, cwd=str(workdir), keep_alive=False,
        log_file=workdir / "server.log",
    )
    calls: list[Call] = []
    handlers = with_fx_param_names(make_handlers(project))  # plug-ins report real param names
    with FakeReaperBridge(Path(env["REAPER_MCP_BRIDGE_DIR"]), handlers):
        async with Client(transport, timeout=120) as client:
            init = client.initialize_result
            instructions = (init.instructions if init else None) or ""
            tools = await client.list_tools()
            for step in session_steps(workdir):
                res = await client.call_tool(step.tool, step.args, raise_on_error=False)
                calls.append(Call(step, _payload(res), bool(res.is_error)))
    return SessionRun(project, workdir, instructions, tools, calls)


# --------------------------------------------------------------------------- #
# The transcript
# --------------------------------------------------------------------------- #

_ITEM_GUID = re.compile(r"\{ITEM-\d+\}")


def _scrub(value: Any, workdir: Path) -> Any:
    """Make a result the same on every machine and run: the temp folder becomes <workdir>,
    item GUIDs (a process-wide counter in the fake) become {ITEM}, floats are rounded."""
    if isinstance(value, dict):
        return {k: _scrub(v, workdir) for k, v in value.items() if k != "latency_ms"}
    if isinstance(value, list):
        return [_scrub(v, workdir) for v in value]
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, str):
        out = value
        for form in {str(workdir), str(workdir.resolve()), workdir.as_posix(),
                     workdir.resolve().as_posix()}:
            out = out.replace(form, "<workdir>")
        if "<workdir>" in out:  # one path style on every OS
            out = out.replace("\\", "/")
        return _ITEM_GUID.sub("{ITEM}", out)
    return value


def _shorten(value: Any, keep: int = 6) -> Any:
    """Long lists cut to their first few entries plus a count, so the transcript reads."""
    if isinstance(value, dict):
        return {k: _shorten(v, keep) for k, v in value.items()}
    if isinstance(value, list):
        head = [_shorten(v, keep) for v in value[:keep]]
        if len(value) > keep:
            head.append(f"... {len(value) - keep} more")
        return head
    return value


def _hint(tool: Any) -> str:
    ann = tool.annotations
    if ann is not None and ann.readOnlyHint:
        return "read-only"
    if ann is not None and ann.destructiveHint:
        return "changes the project"
    return "-"


def _state_summary(project: FakeReaperProject) -> list[str]:
    lines = ["| Track | Folder | Volume | Mute | Colour | Instruments | Effects | Notes |",
             "|---|---|---|---|---|---|---|---|"]
    for tr in project.tracks:
        notes = sum(len(t.notes) for t in tr.takes)
        folder = {1: "opens", -1: "last in", 0: ""}.get(tr.folder_depth, str(tr.folder_depth))
        lines.append(
            f"| {tr.name} | {folder} | {tr.volume_db:.1f} dB | {'yes' if tr.mute else ''} | "
            f"{getattr(tr, 'color', '') or ''} | {', '.join(sorted(set(tr.fx)))} | "
            f"{', '.join(f.name for f in tr.fx_chain)} | {notes} |")
    lines += ["", "Tempo map: " + "; ".join(
        f"bar {p['bar']} at {p['bpm']:g} BPM {p['num']}/{p['den']}"
        + (" (ramp)" if p.get("ramp") else "") for p in _tempo_rows(project)),
        "", "Markers: " + "; ".join(f"{m['name']!r} at bar {m['bar']}"
                                    for m in project.markers if "bar" in m)]
    return lines


def _tempo_rows(project: FakeReaperProject) -> list[dict]:
    return [{"bar": p["bar"], "bpm": p["bpm"], "num": p["meter"][0], "den": p["meter"][1],
             "ramp": p["linear"]} for p in project.tempo_map()]


def render_transcript(run: SessionRun) -> str:
    used = {c.step.tool for c in run.calls}
    by_name = {t.name: t for t in run.tools}
    out = [
        "# Orpheus demo session (offline, fake REAPER)",
        "",
        "Written by `python examples/demo_session.py`; `tests/test_e2e_session.py` regenerates",
        "it and fails if it differs. The server is the real one, started as `orpheus-mcp` and",
        "spoken to over stdio by FastMCP's client. REAPER is not: the server's requests are",
        "answered by `tests/fake_reaper.py`, which keeps the project in memory and does the",
        "bridge's beats, ticks and bar math. Temporary paths show as `<workdir>`.",
        "",
        "## Connecting",
        "",
        f"- The server sent its instructions on connect: \"{run.instructions.splitlines()[0]}\""
        if run.instructions else "- The server sent no instructions.",
        f"- This session uses {len(used)} of the server's tools:",
        "",
        "| Tool | Marked as |",
        "|---|---|",
    ]
    out += [f"| `{name}` | {_hint(by_name[name])} |" for name in sorted(used)]
    out += ["", "## The session", ""]
    n = 0
    for call in run.calls:
        step = call.step
        if step.title:
            n += 1
            out += [f"### {n}. {step.title}", ""]
            if step.why:
                out += [step.why, ""]
        args = json.dumps(_scrub(step.args, run.workdir), ensure_ascii=False)
        result = json.dumps(_shorten(_scrub(call.result, run.workdir)), indent=1,
                            ensure_ascii=False, sort_keys=True)
        out += [f"`{step.tool}` {args}" + (" **(error)**" if call.is_error else ""),
                "", "```json", result, "```", ""]
    out += ["## The fake REAPER project afterwards", ""]
    out += _state_summary(run.project)
    out += [
        "",
        "## What this does not show",
        "",
        "- That it sounds right. The fake keeps notes and effect settings; it plays nothing,",
        "  and its render is a test tone, not the mix.",
        "- That the plug-ins show these values. The fake has no plug-in displays, so effect",
        "  recipes keep the param map's first guess instead of dialling in against REAPER.",
        "- REAPER's own behaviour: the Lua bridge is checked separately against a stubbed",
        "  REAPER API (`scripts/run_lua_tests.py`), and against the real thing only by hand.",
        "",
    ]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    with tempfile.TemporaryDirectory(prefix="orpheus-demo-") as tmp:
        run = asyncio.run(run_session(Path(tmp)))
        text = render_transcript(run)
    if "--check" in argv:
        same = TRANSCRIPT.is_file() and TRANSCRIPT.read_text(encoding="utf-8") == text
        print("transcript is up to date" if same else "transcript differs: run without --check")
        return 0 if same else 1
    TRANSCRIPT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {TRANSCRIPT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
