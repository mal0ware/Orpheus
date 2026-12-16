"""Every way of starting the server over stdio answers, including a tool that loads scipy.

``orpheus-mcp`` (``main()``), ``python -m orpheus_mcp.server`` and ``fastmcp run fastmcp.json``
each start the stdio transport. On Windows the first tool that loaded scipy's Fortran BLAS used
to hang forever under stdio (server._move_stdin_off_the_std_handle), so where librosa is
installed each start also runs ``recon_reference`` on a short click track, with a timeout.
"""

from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from examples import demo_session as demo

REPO = Path(__file__).resolve().parents[1]
_HAS_LIBROSA = importlib.util.find_spec("librosa") is not None

ENTRYPOINTS = {
    "orpheus-mcp": ["-c", "from orpheus_mcp.server import main; main()"],
    "python -m": ["-m", "orpheus_mcp.server"],
    "fastmcp run": ["-c", "from fastmcp.cli import app; app()", "run",
                    str(REPO / "fastmcp.json"), "--skip-env", "--no-banner"],
}


def _clicks(path: Path, bpm: float = 120.0, seconds: float = 8.0, sr: int = 22050) -> str:
    y = np.zeros(int(seconds * sr))
    t = np.arange(int(0.03 * sr)) / sr
    hit = np.sin(2 * np.pi * 1000 * t) * np.exp(-t * 150)
    for at in np.arange(0.0, seconds - 0.05, 60.0 / bpm):
        i = int(at * sr)
        y[i:i + len(hit)] += hit
    sf.write(str(path), y.astype(np.float32), sr)
    return str(path)


async def _start(workdir: Path, args: list[str], wav: str | None):
    from fastmcp import Client
    from fastmcp.client.transports import StdioTransport

    env = demo.server_env(workdir)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    transport = StdioTransport(command=sys.executable, args=args, env=env, cwd=str(REPO),
                               keep_alive=False, log_file=workdir / "server.log")
    async with Client(transport, timeout=90) as client:
        names = {t.name for t in await client.list_tools()}
        recon = None
        if wav is not None:
            res = await client.call_tool("recon_reference", {"file": wav})
            recon = res.structured_content
    return names, recon


@pytest.mark.parametrize("how", list(ENTRYPOINTS))
def test_the_server_answers_over_stdio(how, tmp_path):
    wav = _clicks(tmp_path / "clicks.wav") if _HAS_LIBROSA else None
    names, recon = asyncio.run(_start(tmp_path, ENTRYPOINTS[how], wav))
    assert {"get_connection_status", "create_track", "list_tracks"} <= names
    assert len(names) >= 60
    if recon is not None:
        assert recon["tempo_bpm"] == pytest.approx(120.0, abs=2.0)
