"""Tempo / meter / playback — table-stakes construction verbs. Tempo is the easiest,
highest-confidence style dimension."""

from __future__ import annotations

from typing import Annotated

from fastmcp import FastMCP
from pydantic import Field

from orpheus_mcp.bridge import BridgeClient
from orpheus_mcp.models import TempoChange

_TRANSPORT_COMMANDS = ("play", "stop", "record")


def tempo_points(changes: list[TempoChange]) -> list[dict]:
    """The bridge's set_tempo_map points: only the fields each change sets."""
    out = []
    for c in changes:
        pt: dict = {"bar": c.bar}
        if c.bpm is not None:
            pt["bpm"] = float(c.bpm)
        if c.meter is not None:
            pt["meter"] = [int(c.meter[0]), int(c.meter[1])]
        if c.ramp:
            pt["ramp"] = True
        out.append(pt)
    return out


def set_tempo_map_impl(bridge, changes: list[TempoChange], replace: bool = True) -> dict:
    bars = [c.bar for c in changes]
    dupes = sorted({b for b in bars if bars.count(b) > 1})
    if dupes:
        raise ValueError(f"two changes at bar {dupes[0]}: merge them into one (tempo and meter "
                         "can share a change)")
    result = bridge.call("set_tempo_map", points=tempo_points(changes), replace=replace)
    return {"tempo_map": result.get("tempo_map", []), "replaced": replace}


def register(mcp: FastMCP, *, include_stubs: bool = False) -> None:  # noqa: ARG001 - uniform signature
    @mcp.tool(annotations={"destructiveHint": True})
    def set_tempo(bpm: Annotated[float, Field(gt=0, le=400)]) -> dict:
        """Set the project tempo in BPM (downstream: seconds_per_beat = 60 / bpm)."""
        result = BridgeClient().call("set_tempo", bpm=bpm)
        return {"tempo_bpm": result.get("tempo", bpm)}

    @mcp.tool(annotations={"destructiveHint": True})
    def set_time_signature(
        numerator: Annotated[int, Field(ge=1, le=32)], denominator: int = 4
    ) -> dict:
        """Set the project time signature."""
        result = BridgeClient().call(
            "set_time_signature", numerator=numerator, denominator=denominator
        )
        ts = result.get("time_signature") or [numerator, denominator]
        return {"time_signature": [int(ts[0]), int(ts[1])]}

    @mcp.tool(annotations={"destructiveHint": True})
    def set_tempo_map(changes: list[TempoChange], replace: bool = True) -> dict:
        """Write tempo and time-signature changes at bar lines: e.g. 4/4 at 86 BPM from bar 1,
        6/8 from bar 37, back to 4/4 at bar 51, and a slow-down from bar 61 (``ramp``: the tempo
        glides to the next change's) to 70 BPM at bar 65. A change without ``bpm`` keeps the
        tempo there; without ``meter`` keeps the meter. ``replace`` (default) clears REAPER's
        existing tempo map first, keeping bar 1's tempo and meter unless a change at bar 1 sets
        them; ``replace=False`` adds to it. One undo step. Returns the map as REAPER now has it,
        with each change's bar, time, tempo and meter. Ask the user first: it moves every bar
        after the first change in time."""
        return set_tempo_map_impl(BridgeClient(), changes, replace)

    @mcp.tool(annotations={"destructiveHint": True})
    def play_stop_record(command: str) -> dict:
        """Transport control: 'play' | 'stop' | 'record', via Main_OnCommand action IDs."""
        cmd = command.strip().lower()
        if cmd not in _TRANSPORT_COMMANDS:
            raise ValueError(
                f"command must be one of {_TRANSPORT_COMMANDS}, got {command!r}"
            )
        result = BridgeClient().call("play_stop_record", command=cmd)
        return {"command": cmd, "play_state": result.get("play_state")}
