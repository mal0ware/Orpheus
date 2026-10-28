"""YuE2 through yue2.cpp's ``yue-synth`` CLI, one process per sketch (spec 2026-10-24 sketch §3).

YuE2's weights are CC BY-NC 4.0, so nothing here runs unless ``ORPHEUS_NC_BACKENDS`` names
``yue2``. The binary and the weights live outside the repo, under ``ORPHEUS_YUE2_DIR``
(default ``~/.orpheus/yue2``); the owner builds and downloads them
(docs/pins/2026-10-yue2-backend.md).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from orpheus_mcp.analysis import model_registry

NC_ENV = "ORPHEUS_NC_BACKENDS"
DIR_ENV = "ORPHEUS_YUE2_DIR"
SKETCH_DIR_ENV = "ORPHEUS_SKETCH_DIR"
EXE_NAME = "yue-synth.exe" if sys.platform == "win32" else "yue-synth"
VAE_NAME = "YuE2-Vae-F32.gguf"
REQUEST_NAME = "request.json"
LOG_NAME = "yue-synth.log"
SETUP_DOC = "docs/pins/2026-10-yue2-backend.md"

# yue2.cpp's documented sampling presets (docs/ARCHITECTURE.md, "Request JSON reference", at the
# pinned master 8af0174). A partial override from the owner is merged over these, so a request
# never sends a half-filled preset.
ABC_SAMPLING_DEFAULTS = {"temperature": 0.7, "top_p": 0.9, "top_k": 30,
                         "repetition_penalty": 1.005, "penalty_window": 100, "min_tokens": 32,
                         "max_tokens": 4096}
SEMANTIC_SAMPLING_DEFAULTS = {"temperature": 1.0, "top_p": 0.95, "top_k": 100,
                              "repetition_penalty": 1.2, "penalty_window": 50, "min_tokens": 200,
                              "max_tokens": 9000}

_TRUNCATED = re.compile(r"^\[AR\] Semantic song \d+: \d+ tokens \(truncated\)", re.M)
_DONE = re.compile(r"^\[Synth\] Done: ([\d.]+) s of audio, seeds (-?\d+) and (-?\d+)", re.M)
_FATAL = re.compile(r"^.*FATAL.*$", re.M)


class Yue2NotInstalled(RuntimeError):
    """The CLI or a weight file is missing; the message says what and how to set it up."""


class Yue2RenderError(RuntimeError):
    """yue-synth failed, timed out, or wrote no audio."""


def nc_enabled(name: str) -> bool:
    """True when ``ORPHEUS_NC_BACKENDS`` names ``name`` (comma, semicolon or space separated,
    any case). One opt-in per backend."""
    raw = os.environ.get(NC_ENV, "")
    return name.lower() in {p.strip().lower() for p in re.split(r"[,;\s]+", raw) if p.strip()}


def yue2_dir() -> Path:
    env = os.environ.get(DIR_ENV)
    return Path(env) if env else Path.home() / ".orpheus" / "yue2"


def sketch_root() -> Path:
    """Where rendered sketches live: outside the analysis cache, so clearing the cache never
    takes REAPER's sketch items offline."""
    env = os.environ.get(SKETCH_DIR_ENV)
    return Path(env) if env else Path.home() / ".orpheus" / "sketches"


@dataclass(frozen=True)
class Yue2Install:
    command: list[str]  # the CLI to run (tests put a fake script here)
    model: Path
    vae: Path
    bin_dir: Path  # put first on the child's PATH, for the ggml DLLs beside the binary


def find_install(root: Path | None = None) -> Yue2Install:
    """The yue-synth binary and the two GGUF files under ``root`` (default ``yue2_dir()``).
    The backbone prefers Q8_0, the quantisation measured on the 3080."""
    root = root or yue2_dir()
    build = root / "yue2.cpp" / "build"
    exe = next((p for p in (build / "Release" / EXE_NAME, build / EXE_NAME) if p.is_file()), None)
    models = root / "models"
    backbones = sorted(models.glob("YuE2-3B-*.gguf")) if models.is_dir() else []
    model = next((p for p in backbones if p.name == "YuE2-3B-Q8_0.gguf"),
                 backbones[0] if backbones else None)
    vae = models / VAE_NAME
    missing = []
    if exe is None:
        missing.append(f"yue2.cpp/build/Release/{EXE_NAME} (build yue2.cpp)")
    if model is None:
        missing.append("models/YuE2-3B-*.gguf (Q8_0 preferred)")
    if not vae.is_file():
        missing.append(f"models/{VAE_NAME}")
    if missing:
        raise Yue2NotInstalled(
            f"YuE2 is not set up in {root}: missing " + "; ".join(missing) + ". Build yue2.cpp "
            f"and download the two GGUF files as in {SETUP_DOC} (the owner downloads the "
            f"CC BY-NC weights; Orpheus never does), or point {DIR_ENV} at the folder.")
    assert exe is not None and model is not None
    return Yue2Install(command=[str(exe)], model=model, vae=vae, bin_dir=exe.parent)


def adapters_dir(root: Path | None = None) -> Path:
    """Where yue2.cpp looks for LoRA adapters: ``<ORPHEUS_YUE2_DIR>/yue2.cpp/adapters``."""
    return (root or yue2_dir()) / "yue2.cpp" / "adapters"


def list_adapters(root: Path | None = None) -> list[str]:
    """Adapter names a request can stack: ``.safetensors`` files, and folders holding one next
    to an ``adapter_config.json`` (yue2.cpp's adapters/README.md)."""
    folder = adapters_dir(root)
    if not folder.is_dir():
        return []
    names = [f.name for f in folder.glob("*.safetensors") if f.is_file()]
    names += [d.name for d in folder.iterdir()
              if d.is_dir() and (d / "adapter_config.json").is_file()]
    return sorted(names)


def _sampling(given: dict | None, defaults: dict) -> dict | None:
    if not given:
        return None
    unknown = set(given) - set(defaults)
    if unknown:
        raise ValueError(f"unknown sampling field(s) {', '.join(sorted(unknown))}; "
                         f"YuE2 takes {', '.join(defaults)}")
    return {**defaults, **{k: v for k, v in given.items() if v is not None}}


def build_request(*, style: str, lyrics: str, abc: str, cot: str, duration: float,
                  lm_seed: int, seed: int, compose: bool = False, steps: int | None = None,
                  cfg_scale: float | None = None, abc_sampling: dict | None = None,
                  semantic_sampling: dict | None = None,
                  adapters: list[dict] | None = None, source_tokens: str | None = None,
                  source_start: float = 0.0, source_end: float | None = None) -> dict:
    """The request JSON for one sketch. A sketch sings the owner's own score (``abc`` present,
    ``cot`` ``full`` or ``melody``), or with ``compose`` lets YuE2 write the tune to the owner's
    lyrics (empty ``abc``, ``cot`` ``full``; spec 2026-10-27 §4). Seeds are explicit so the
    sketch can be named and replayed. The other fields are sent only when given, so a default
    sketch is exactly the request it always was.

    ``source_tokens`` (an earlier take's semantic stream, from its replay JSON) with
    ``source_start``/``source_end`` (seconds of that take) is yue2.cpp's continuation: the new
    song opens with that stretch of the old one and YuE2 writes on from there, in its voice
    (2026-10-28, re-singing one section)."""
    if compose:
        if abc.strip():
            raise ValueError("compose lets YuE2 write the score, so abc must be empty")
        if cot != "full":
            raise ValueError("compose needs cot 'full' (YuE2 writes a chord-annotated score)")
        if not lyrics.strip():
            raise ValueError("compose needs lyrics for YuE2 to set to music")
    else:
        if cot not in ("full", "melody"):
            raise ValueError(f"cot must be 'full' or 'melody' for a scored sketch, not {cot!r}")
        if not abc.strip():
            raise ValueError("a sketch needs the lead sheet's score (abc)")
    if duration <= 0:
        raise ValueError("duration must be positive")
    if lm_seed < 0 or seed < 0:
        raise ValueError("seeds must be explicit (0 or more)")
    request: dict = {"style": style, "lyrics": lyrics, "abc": abc, "cot": cot,
                     "duration": float(duration), "lm_seed": int(lm_seed), "seed": int(seed),
                     "output_format": "wav24"}
    if steps is not None:
        if not 1 <= steps <= 200:
            raise ValueError("steps must be 1 to 200")
        request["steps"] = int(steps)
    if cfg_scale is not None:
        if not 0 < cfg_scale <= 10:
            raise ValueError("guidance (cfg_scale) must be above 0 and at most 10")
        request["cfg_scale"] = float(cfg_scale)
    for name, given, defaults in (("abc_sampling", abc_sampling, ABC_SAMPLING_DEFAULTS),
                                  ("semantic_sampling", semantic_sampling,
                                   SEMANTIC_SAMPLING_DEFAULTS)):
        merged = _sampling(given, defaults)
        if merged is not None:
            request[name] = merged
    if adapters:
        request["adapters"] = [{"name": str(a["name"]), "scale": float(a.get("scale", 1.0))}
                               for a in adapters]
    if source_tokens is not None:
        if not str(source_tokens).strip():
            raise ValueError("source_tokens is empty: give the earlier take's semantic stream")
        end = -1.0 if source_end is None else float(source_end)
        if source_start < 0 or (end >= 0 and end <= source_start):
            raise ValueError("source_end must come after source_start (seconds of the take)")
        request.update(source_tokens=str(source_tokens), source_start=float(source_start),
                       source_end=end)
    return request


def replay_request(replay: Path, *, seed: int, steps: int | None = None) -> dict:
    """An earlier render's replay JSON, re-rendered under a new acoustic ``seed`` (and
    optionally more ``steps``). It carries the semantic stream, so YuE2 skips the planning
    stages and sings the same performance (yue2.cpp: ``semantic_tokens``)."""
    data = json.loads(Path(replay).read_text(encoding="utf-8"))
    if not str(data.get("semantic_tokens") or "").strip():
        raise ValueError(f"{replay} has no semantic_tokens, so it can't be re-sung")
    if seed < 0:
        raise ValueError("seeds must be explicit (0 or more)")
    data["seed"] = int(seed)
    data["output_format"] = "wav24"
    if steps is not None:
        if not 1 <= steps <= 200:
            raise ValueError("steps must be 1 to 200")
        data["steps"] = int(steps)
    return data


@dataclass(frozen=True)
class RenderResult:
    wav: Path
    request: Path
    replay: Path | None
    log: Path
    render_s: float
    audio_s: float | None
    truncated: bool
    lm_seed: int
    seed: int
    score: Path | None = None  # the score YuE2 planned (compose renders)


def render(install: Yue2Install, request: dict, out_dir: Path, stem: str, *,
           timeout: float | None = None, adapters: Path | None = None,
           write_score: bool = False) -> RenderResult:
    """Run yue-synth once: ``out_dir/request.json`` in, ``out_dir/<stem>.wav`` and its replay
    ``<stem>.json`` out, the whole log kept as ``yue-synth.log``. A request that names LoRA
    adapters gets ``--adapters`` (``adapters``, default ``adapters_dir()``); ``write_score``
    also saves the score YuE2 planned as ``<stem>.score.abc``. Holds Orpheus's GPU semaphore
    for the run so its own GPU stages wait."""
    if stem.lower() == Path(REQUEST_NAME).stem:
        raise ValueError("the output stem 'request' would overwrite request.json "
                         "(yue-synth writes <out-stem>.json)")
    out_dir.mkdir(parents=True, exist_ok=True)
    req_path = out_dir / REQUEST_NAME
    req_path.write_text(json.dumps(request, ensure_ascii=False, indent=2), encoding="utf-8")
    wav, log_path = out_dir / f"{stem}.wav", out_dir / LOG_NAME
    cmd = [*install.command, "--model", str(install.model), "--vae", str(install.vae),
           "--request", str(req_path), "--out", str(wav)]
    if request.get("adapters"):
        cmd += ["--adapters", str(adapters or adapters_dir())]
    score_path = out_dir / f"{stem}.score.abc"
    if write_score:
        cmd += ["--score", str(score_path)]
    env = dict(os.environ)
    env["PATH"] = str(install.bin_dir) + os.pathsep + env.get("PATH", "")
    limit = timeout if timeout is not None else 300.0 + 3.0 * float(request["duration"])

    started = time.monotonic()
    with model_registry.GPU_SEMAPHORE:  # §15.5: no in-process GPU stage runs alongside YuE2
        try:
            proc = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace",
                                  cwd=out_dir, env=env, timeout=limit, check=False)
        except subprocess.TimeoutExpired as exc:
            log_path.write_text(_text(exc.stderr) + _text(exc.stdout), encoding="utf-8")
            raise Yue2RenderError(f"yue-synth did not finish in {limit:.0f} s and was stopped; "
                                  f"log: {log_path}") from exc
    render_s = time.monotonic() - started
    log = (proc.stderr or "") + (proc.stdout or "")
    log_path.write_text(log, encoding="utf-8")

    if proc.returncode != 0 or not wav.is_file():
        reason = "; ".join(m.strip() for m in _FATAL.findall(log)) or _tail(log)
        raise Yue2RenderError(f"yue-synth failed (exit {proc.returncode}): {reason}; "
                              f"log: {log_path}")
    done = _DONE.search(log)
    replay = wav.with_suffix(".json")
    return RenderResult(
        wav=wav, request=req_path, replay=replay if replay.is_file() else None, log=log_path,
        render_s=render_s, audio_s=float(done.group(1)) if done else None,
        truncated=bool(_TRUNCATED.search(log)),
        lm_seed=int(done.group(2)) if done else int(request.get("lm_seed", -1)),
        seed=int(done.group(3)) if done else int(request["seed"]),
        score=score_path if write_score and score_path.is_file() else None)


def _text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else value


def _tail(log: str, lines: int = 8) -> str:
    return " | ".join(log.strip().splitlines()[-lines:]) or "no output"
