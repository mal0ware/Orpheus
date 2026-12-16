"""A behavioural fake of a REAPER project + the M1 bridge handlers.

This is the *executable spec* for the M1 handlers in ``orpheus_bridge.lua``: it models
enough of REAPER's data (tracks, MIDI items/takes, tempo, time signature) and the exact
beats↔PPQ math the Lua side performs, so the Python tools can be tested over the real wire
protocol without launching REAPER. The Lua handlers and these handlers MUST agree — the
Lua-side tests (tests/lua/test_bridge.lua) guard the other half of that contract.

THE INVARIANT under test: the model speaks beats; PPQ/tempo conversion lives in the bridge.
A note written at beat B must read back at beat B (tests/test_midi_roundtrip.py).
"""

from __future__ import annotations

import contextlib
import hashlib
import itertools
import json
import math
import os
import threading
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# REAPER's MIDI takes use 960 ticks per quarter note by default. The conversion the
# bridge performs is beats(QN) -> PPQ and back; we mirror it exactly here.
PPQ_PER_QN = 960


@dataclass
class FakeNote:
    pitch: int
    start_ppq: int
    end_ppq: int
    velocity: int = 96
    channel: int = 0


_ITEM_SEQ = itertools.count(1)


def _next_item_guid() -> str:
    return f"{{ITEM-{next(_ITEM_SEQ):05d}}}"


@dataclass
class FakeTake:
    notes: list[FakeNote] = field(default_factory=list)
    # The take's item start, in project quarter-notes — PPQ is relative to this.
    item_start_qn: float = 0.0
    # The take's item END, in project quarter-notes. Models D_POSITION + D_LENGTH so a
    # regression test can assert the item grows to cover notes written by a later call
    # (e.g. arrange_song writing section 2 at a higher at_bar into the same shared track).
    item_end_qn: float = 0.0
    guid: str = field(default_factory=_next_item_guid)  # the MIDI item's GUID (snapshots)


@dataclass
class FakeFxInstance:
    """One FX loaded on a track's chain, for the Task 11.1 add/set/get FX verbs.

    ``params`` holds only EXPLICITLY-SET normalized (0..1) values, keyed by param index —
    a fresh FX reports no params set yet (mirrors a real plugin's compiled-in defaults,
    which this fake does not model). ``num_params`` is a floor on how many params
    ``get_fx_params`` enumerates; it grows automatically to cover any index that has been
    set (see ``get_fx_params`` below), the same way a real FX's param count is fixed at
    load time but this fake doesn't need to know it up front.
    """

    name: str
    params: dict[int, float] = field(default_factory=dict)
    num_params: int = 4


@dataclass
class FakeMediaItem:
    """One AUDIO media item on a track — what ``import_audio_files`` creates.

    Kept separate from ``FakeTake`` (which models a MIDI take's notes) because the two
    carry different state: an audio item is a source file pinned at a position for a
    duration, with a named take, and no note list at all.
    """

    source_file: str
    position: float = 0.0
    length: float = 0.0
    take_name: str = ""
    # C_BEATATTACHMODE as REAPER models it: 0=time, 1=beats, -1=project default. Imported
    # reference audio must be pinned to TIME (0) so a later set_tempo never stretches it —
    # the live incident (2026-07-25) was a beats-timebase item warping under a tempo change.
    # Default here is -1 (the buggy "inherit project default") so an un-set item fails the
    # assertion honestly rather than passing by accident.
    beat_attach_mode: int = -1
    playrate: float = 1.0
    # Take start offset (D_STARTOFFS) and take volume (D_VOL, LINEAR gain) — carried so
    # clone_track_items can prove it copies the offset and applies item_volume_db.
    start_offs: float = 0.0
    take_volume: float = 1.0
    fade_out: float = 0.0  # D_FADEOUTLEN, seconds (render_sketch fades a cut-off sketch)
    guid: str = field(default_factory=_next_item_guid)
    # The take's stretch markers (set_stretch_markers) as (position in the item, source
    # position) seconds, in order; B_PPITCH; and B_LOOPSRC (REAPER loops a source by default).
    stretch_markers: list[tuple[float, float]] = field(default_factory=list)
    preserve_pitch: bool = False
    loop_source: bool = True

    def plays_at(self, src_s):
        """Project seconds where the item plays each source moment: linear between its
        stretch markers, at rate 1 outside them (or straight through with none)."""
        src = np.atleast_1d(np.asarray(src_s, dtype=float))
        if not self.stretch_markers:
            return self.position + src - self.start_offs
        pos = np.array([m[0] for m in self.stretch_markers]) + self.position
        sp = np.array([m[1] for m in self.stretch_markers])
        out = np.interp(src, sp, pos)
        out[src < sp[0]] = pos[0] + src[src < sp[0]] - sp[0]
        out[src > sp[-1]] = pos[-1] + src[src > sp[-1]] - sp[-1]
        return out


@dataclass
class FakeTrack:
    guid: str
    name: str = ""
    volume_db: float = 0.0
    pan: float = 0.0
    mute: bool = False
    solo: bool = False
    folder_depth: int = 0  # I_FOLDERDEPTH: 1 opens a folder, -1 closes one
    takes: list[FakeTake] = field(default_factory=list)
    # Audio media items (import_audio_files). Distinct from `takes`, which models the
    # MIDI side; `num_items` in list_tracks reports both, mirroring CountTrackMediaItems.
    items: list[FakeMediaItem] = field(default_factory=list)
    fx: list[str] = field(default_factory=list)
    # The Task 11.1 FX chain (add_fx_by_name / set_fx_param / get_fx_params) — kept
    # separate from `fx` (which add_instrument/list_tracks use) so this task's additions
    # never touch that established behavior.
    fx_chain: list[FakeFxInstance] = field(default_factory=list)
    # REAPER has ONE FX chain. The order things were added to it across `fx` (an instrument
    # name) and `fx_chain` (a FakeFxInstance), so list_tracks can name the chain in order.
    chain_order: list = field(default_factory=list)
    # I_SOLO as REAPER models it: 0=off, 1=solo, 2=solo-in-place (SIP). Kept distinct from
    # the `solo` bool (which list_tracks reports) because render_track_region round-trips
    # the exact 0/1/2 value and asserts SIP (=2) on the target during a render (§15.2).
    i_solo: int = 0
    # Automation envelopes (set_envelope_points / get_envelope_points). Key: "volume" /
    # "pan" / an ("fx", fx_index, param_index) tuple. Value: list of {"time_s", "value"}
    # dicts holding the envelope's NATIVE scale (linear gain for volume — scaling mode 0
    # pass-through, mirroring the Lua stub). A volume/pan key must EXIST for a write to
    # succeed (GetTrackEnvelopeByName only finds visible envelopes and cannot create);
    # FX envelopes auto-create on write (GetFXEnvelope create=true), same as the Lua.
    envelopes: dict = field(default_factory=dict)
    # TrackFX_GetParam's (min, max) per (fx_index, param_index). Missing = (0.0, 1.0), the VST
    # norm; JSFX sliders keep their own range. FX envelope points are stored in this range.
    fx_param_ranges: dict = field(default_factory=dict)


@dataclass
class FakeReaperProject:
    """The mutable state a real REAPER session would hold for the M1 surface."""

    tempo: float = 120.0
    ts_num: int = 4
    ts_den: int = 4
    tracks: list[FakeTrack] = field(default_factory=list)
    play_state: int = 0
    installed_fx: list[str] = field(default_factory=list)
    markers: list[dict] = field(default_factory=list)
    # Time-signature changes as (bar, num, den), each in force from that bar on; bars before
    # the first change use ts_num/ts_den. Mirrors REAPER's measure map (the bridge's
    # bar_start_qn goes through TimeMap2_beatsToTime).
    meter_changes: list[tuple[int, int, int]] = field(default_factory=list)
    # Tempo changes as (bar, bpm, ramp), each from that bar's line on (spec 2026-10-27 §2);
    # bar 1 uses ``tempo`` / ``tempo_ramp``. A ramp glides to the next change's tempo linearly in
    # TIME, as REAPER does (live, 7.83, 2026-10-27: 92 -> 70 BPM over 8 QN took 5.926 s).
    tempo_changes: list[tuple[int, float, bool]] = field(default_factory=list)
    tempo_ramp: bool = False
    master: FakeTrack = field(default_factory=lambda: FakeTrack(guid="{MASTER}", name="MASTER"))
    # REAPER-sync identity + transport (get_project_timeline / get_project_snapshot).
    # state_change_count mirrors GetProjectStateChangeCount: every non-read handler bumps it.
    name: str = ""
    path: str = ""
    state_change_count: int = 1
    cursor_s: float = 0.0
    play_position_s: float = 0.0
    # Undo blocks, as RECORDED EVENTS: ("begin", desc) / ("end", desc) appended in order.
    # A real Undo_BeginBlock/EndBlock pair has no observable project state, so the only way
    # to assert the "one Ctrl+Z undoes the whole import" promise from a test is to prove
    # exactly one balanced pair wrapped the whole call — success AND partial-failure paths.
    undo_events: list[tuple[str, str]] = field(default_factory=list)
    _guid_seq: int = 0

    # -- render state (§15.2 render_track_region) -------------------------- #
    srate: int = 48000
    master_fxen: int = 1  # master-FX-chain enable (I_FXEN on the master track): 0=bypassed
    render_settings: dict = field(default_factory=dict)  # RENDER_* keys (dir/pattern/format/...)
    render_mutex_held: bool = False  # bridge-side non-reentrant render lock
    time_sel: tuple[float, float] = (0.0, 0.0)  # the current time selection (loop range)
    _render_snapshot: dict | None = None  # last full pre-render snapshot (for best-effort restore)
    # What was in effect at the instant the render wrote its file — lets a test prove the SIP
    # solo (=2) and master-FX bypass (=0) were ACTIVE *during* the render, not merely before.
    render_observed_master_fxen: int | None = None
    render_observed_solos: list[int] | None = None  # every track's solo during a mix render
    render_observed_target_solo: int | None = None

    # -- identity / lookup ------------------------------------------------- #

    def _next_guid(self) -> str:
        self._guid_seq += 1
        return f"{{ORPHEUS-{self._guid_seq:04d}}}"

    def resolve_track(self, ref: str) -> FakeTrack:
        ref = str(ref)
        if ref.lower() == "master":  # REAPER's master track, as the bridge resolves it
            return self.master
        if ref.startswith("{"):
            for tr in self.tracks:
                if tr.guid == ref:
                    return tr
            raise ValueError(f"no track with GUID {ref}")
        if ref.lstrip("+-").isdigit():
            idx = int(ref) - 1  # 1-based
            if 0 <= idx < len(self.tracks):
                return self.tracks[idx]
            raise ValueError(f"track index out of range: {ref}")
        for tr in self.tracks:
            if tr.name == ref:
                return tr
        raise ValueError(f"no track named '{ref}'")

    # -- musical-time math (the bridge's job, mirrored) -------------------- #

    def qn_per_bar(self) -> float:
        return self.ts_num * (4.0 / self.ts_den)

    def meter_at_bar(self, bar: int) -> tuple[int, int]:
        num, den = self.ts_num, self.ts_den
        for start, n, d in sorted(self.meter_changes):
            if bar >= start:
                num, den = n, d
        return num, den

    def bar_start_qn(self, bar: int) -> float:
        """Sum of every earlier bar's length in its own meter (the bridge's meter-map rule)."""
        bar = int(bar) if bar and bar >= 1 else 1
        qn = 0.0
        for b in range(1, bar):
            num, den = self.meter_at_bar(b)
            qn += num * 4.0 / den
        return qn

    def _tempo_segments(self) -> list[tuple[float, float, float, float]]:
        """(start_qn, end_qn, start_bpm, end_bpm) pieces of the tempo map; the last one is open
        (end_qn = inf) and constant."""
        points = [(0.0, float(self.tempo), self.tempo_ramp)]
        for bar, bpm, ramp in sorted(self.tempo_changes):
            if bar > 1:
                points.append((self.bar_start_qn(bar), float(bpm), bool(ramp)))
        segs = []
        for i, (qn, bpm, ramp) in enumerate(points):
            nxt = points[i + 1] if i + 1 < len(points) else None
            end_qn = nxt[0] if nxt else math.inf
            end_bpm = nxt[1] if (nxt and ramp) else bpm
            segs.append((qn, end_qn, bpm, end_bpm))
        return segs

    @staticmethod
    def _seg_time(q: float, length: float, a: float, b: float) -> float:
        """Seconds for the first ``q`` quarter notes of a piece ``length`` QN long whose tempo
        glides linearly in time from ``a`` to ``b`` BPM (it lasts T = 120 * length / (a + b) s,
        and q(t) = (a t + (b - a) t^2 / 2T) / 60)."""
        if q <= 0:
            return 0.0
        if abs(b - a) < 1e-12 or math.isinf(length):
            return q * 60.0 / a
        total = 120.0 * length / (a + b)
        c = (b - a) / (2.0 * total)  # q(t) * 60 = a t + c t^2
        return (-a + math.sqrt(a * a + 4.0 * c * 60.0 * q)) / (2.0 * c)

    def tempo_at_qn(self, qn: float) -> float:
        for start, end, a, b in self._tempo_segments():
            if math.isinf(end) or qn < end - 1e-12:
                if math.isinf(end) or abs(b - a) < 1e-12:
                    return a
                total = 120.0 * (end - start) / (a + b)
                return a + (b - a) * self._seg_time(qn - start, end - start, a, b) / total
        return float(self.tempo)  # pragma: no cover - the last piece is open

    def qn_to_time(self, qn: float) -> float:
        t = 0.0
        for start, end, a, b in self._tempo_segments():
            if qn <= start:
                break
            t += self._seg_time(min(qn, end) - start, end - start, a, b)
        return t

    def time_to_qn(self, t: float) -> float:
        elapsed = 0.0
        for start, end, a, b in self._tempo_segments():
            seg_t = math.inf if math.isinf(end) else self._seg_time(end - start, end - start, a, b)
            if t <= elapsed + seg_t + 1e-12:
                left = t - elapsed
                if math.isinf(end) or abs(b - a) < 1e-12:
                    return start + left * a / 60.0
                total = 120.0 * (end - start) / (a + b)
                return start + (a * left + (b - a) * left * left / (2.0 * total)) / 60.0
            elapsed += seg_t
        return 0.0  # pragma: no cover - the last piece is open

    def bar_beat_at(self, t: float) -> tuple[int, float]:
        """TimeMap2_timeToBeats, 1-based: the bar containing ``t`` and the beat within it
        (in the meter's beat unit)."""
        qn = self.time_to_qn(t)
        bar = 1
        while self.bar_start_qn(bar + 1) <= qn + 1e-9:
            bar += 1
        num, den = self.meter_at_bar(bar)
        # Rounded to a millionth, as the bridge does; never past the bar's last beat.
        beat = round((qn - self.bar_start_qn(bar)) * den / 4.0, 6)
        if beat >= num:
            bar, beat = bar + 1, 0.0
        return bar, max(beat, 0.0) + 1.0

    def tempo_map(self) -> list[dict]:
        points = [{"time_s": 0.0, "bar": 1, "beat": 1.0, "qn": 0.0, "bpm": self.tempo,
                   "meter": [self.ts_num, self.ts_den], "linear": self.tempo_ramp}]
        ramps = {bar: ramp for bar, _bpm, ramp in self.tempo_changes}
        bars = sorted(({b for b, _n, _d in self.meter_changes}
                       | {b for b, _bpm, _r in self.tempo_changes}) - {1})
        for bar in bars:
            qn = self.bar_start_qn(bar)
            num, den = self.meter_at_bar(bar)
            points.append({"time_s": self.qn_to_time(qn), "bar": bar, "beat": 1.0, "qn": qn,
                           "bpm": self.tempo_at_qn(qn), "meter": [num, den],
                           "linear": ramps.get(bar, False)})
        return points

    @staticmethod
    def qn_to_ppq(qn: float) -> int:
        return round(qn * PPQ_PER_QN)

    @staticmethod
    def ppq_to_qn(ppq: float) -> float:
        return ppq / PPQ_PER_QN


# --------------------------------------------------------------------------- #
# Task 11.2 (§12 slice-11): the closed FX-loop test needs a render whose SPECTRUM actually
# reflects the track's FX state, not just its presence — this is that mechanism.
#
# ``_synthesize_track_audio`` is the deterministic "track audio" every non-silent render is
# built from: 8 fixed sine partials, 1 kHz apart, 500 Hz–7.5 kHz — fixed content, fixed
# params, no seeds needed. At 1 s / 48 kHz every one of those frequencies lands exactly on an
# FFT bin (1 Hz resolution), so there is zero spectral leakage to muddy a band measurement.
# Three partials (2500/3500/4500 Hz) sit inside rule 1's 2–5 kHz band, so a peaking EQ
# centered at 3.5 kHz (rule 1's apply recipe) produces a REAL, measurable, closable delta.
# --------------------------------------------------------------------------- #

_TRACK_TONES_HZ: tuple[float, ...] = (500.0, 1500.0, 2500.0, 3500.0, 4500.0, 5500.0, 6500.0, 7500.0)
_TRACK_AUDIO_SECONDS = 1.0
_TRACK_TONE_AMPLITUDE = 0.08


def _synthesize_track_audio(sample_rate: int) -> np.ndarray:
    n = int(sample_rate * _TRACK_AUDIO_SECONDS)
    t = np.arange(n) / sample_rate
    sig = np.zeros(n, dtype=np.float64)
    for freq in _TRACK_TONES_HZ:
        sig += _TRACK_TONE_AMPLITUDE * np.sin(2.0 * math.pi * freq * t)
    return sig


def _apply_peaking_eq(
    x: np.ndarray, sr: int, freq_hz: float, gain_db: float, q: float
) -> np.ndarray:
    """Hand-rolled RBJ audio-EQ-cookbook peaking/bell biquad — the mechanism that makes a
    fake render REFLECT a track's ReaEQ band-1 FX state (not merely note that FX exists).
    Direct Form I, sample-by-sample: this only ever runs over a ~1 s clip a handful of times
    per test, so a plain Python loop is fine — scipy.signal.lfilter is deliberately avoided
    to keep this fake numpy-only/dependency-light."""
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / sr
    alpha = math.sin(w0) / (2.0 * q)
    cos_w0 = math.cos(w0)
    b0, b1, b2 = 1.0 + alpha * a, -2.0 * cos_w0, 1.0 - alpha * a
    a0, a1, a2 = 1.0 + alpha / a, -2.0 * cos_w0, 1.0 - alpha / a
    b0, b1, b2, a1, a2 = b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0
    y = np.zeros_like(x, dtype=np.float64)
    x1 = x2 = y1 = y2 = 0.0
    for i in range(x.shape[0]):
        xn = float(x[i])
        yn = b0 * xn + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        y[i] = yn
        x2, x1 = x1, xn
        y2, y1 = y1, yn
    return y


def _reaeq_band1_params(tr: FakeTrack) -> tuple[float, float, float] | None:
    """Band-1 bell freq/gain/Q in REAL units for ``tr``'s ReaEQ instance (if any), converted
    from the fake FX chain's stored NORMALIZED values via the SAME ``data/fx_param_maps.json``
    map ``tools/mix.py`` reads (Task 11.1's locked normalized-wire contract) — imported, not
    duplicated, so this can never silently drift from the real translation. Returns ``None``
    when the track carries no ReaEQ instance with ALL THREE band-1 params explicitly set (a
    fresh ReaEQ with no ``set_fx_param`` calls yet must not filter at some guessed default)."""
    from orpheus_mcp.tools.mix import from_normalized, load_param_maps

    fx = next((f for f in tr.fx_chain if f.name == "ReaEQ"), None)
    if fx is None:
        return None
    params = load_param_maps()["ReaEQ"]["params"]
    # Indices come FROM the map too (live-verified 7.78: the bell is Band 2 at 3/4/5, not
    # band 1 at 0/1/2) — hardcoding them here once let this helper silently drift from the
    # exact contract it exists to mirror.
    idx = {k: params[k]["index"] for k in ("freq", "gain", "q")}
    if not set(idx.values()) <= set(fx.params):
        return None
    freq = from_normalized(fx.params[idx["freq"]], params["freq"])
    gain = from_normalized(fx.params[idx["gain"]], params["gain"])
    q = from_normalized(fx.params[idx["q"]], params["q"])
    return freq, gain, q


def _write_wav(
    path: Path, *, nonsilent: bool, sample_rate: int, eq: tuple[float, float, float] | None = None
) -> None:
    """Write a real WAV so render_track_region's non-silent assertion is testable end-to-end,
    and (Task 11.2) so its SPECTRUM reflects the track's FX state. A track with items renders
    the deterministic multi-tone ``_synthesize_track_audio`` — passed through
    ``_apply_peaking_eq`` first when ``eq`` (this track's ReaEQ band-1 freq/gain/Q) is given;
    an empty track renders digital silence (all-zero samples) — exactly the §15.2 failure the
    non-silent assertion catches. 16-bit PCM here for simplicity; the real render is 32-bit
    float."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if nonsilent:
        sig = _synthesize_track_audio(sample_rate)
        if eq is not None:
            sig = _apply_peaking_eq(sig, sample_rate, *eq)
        # Full-scale int16 (not an arbitrary attenuated sub-range): the offline reference
        # WAV (Task 11.2's ``reference_wav`` fixture) is written float32 at nominal
        # amplitude, so a render written at a different effective scale would inject a
        # spurious overall-level delta into every band, on top of whatever the FX state
        # actually did — this keeps the two directly comparable.
        pcm16 = np.clip(np.round(sig * 32767.0), -32760.0, 32760.0).astype("<i2")
        frames = pcm16.tobytes()
    else:
        frames = b"\x00\x00" * 512
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(frames)


def _wav_is_silent(path: Path) -> bool:
    with wave.open(str(path), "rb") as w:
        data = w.readframes(w.getnframes())
    return all(b == 0 for b in data)


def reaper_fx_name(name: str, instrument: bool = False) -> str:
    """A plug-in name as TrackFX_GetFXName gives it: "VSTi: ReaSynth (Cockos)",
    "VST: ReaEQ (Cockos)", "JS: Saturation". Names that already carry a type prefix are kept.
    The fake's guess for anything else: an instrument is a VSTi, an effect a stock JSFX."""
    if name.startswith(("VST: ", "VSTi: ", "VST3: ", "VST3i: ", "JS: ", "CLAP: ", "AU: ")):
        return name
    if name.startswith("RS5K:"):  # add_sampler_zones' marker for one sampler instance
        name = "ReaSamplOmatic5000"
    if name.startswith("Rea"):
        return f"{'VSTi' if instrument else 'VST'}: {name} (Cockos)"
    return f"VSTi: {name}" if instrument else f"JS: {name}"


def track_fx_names(tr: FakeTrack) -> list[str]:
    """The track's one FX chain as REAPER lists it: in the order it was built. Anything put on
    the track directly (a test building a FakeTrack) follows, instruments first."""
    out: list[str] = []
    left_inst = list(tr.fx)
    left_fx = list(tr.fx_chain)
    for entry in tr.chain_order:
        if isinstance(entry, FakeFxInstance):
            if any(e is entry for e in left_fx):
                left_fx = [e for e in left_fx if e is not entry]
                out.append(reaper_fx_name(entry.name))
        elif entry in left_inst:
            left_inst.remove(entry)
            out.append(reaper_fx_name(entry, instrument=True))
    out += [reaper_fx_name(n, instrument=True) for n in left_inst]
    out += [reaper_fx_name(f.name) for f in left_fx]
    return out


def make_handlers(project: FakeReaperProject) -> dict:
    """Build the M1 handler dict (fn -> callable(params) -> result) over a project."""

    def get_connection_status(_):
        return {"reaper_version": "7.0/fake", "bridge_dir": "<fake>"}

    def get_project_info(_):
        return {
            "tempo": project.tempo,
            "time_signature": [project.ts_num, project.ts_den],
            "length": 0.0,
            "num_tracks": len(project.tracks),
            "playing": (project.play_state & 1) == 1,
        }

    def list_tracks(_):
        return [
            {
                "index": i + 1,
                "guid": tr.guid,
                "name": tr.name,
                "volume_db": tr.volume_db,
                "pan": tr.pan,
                "mute": tr.mute,
                "solo": tr.solo,
                "num_items": len(tr.takes) + len(tr.items),
                # TrackFX_GetFXName: the whole chain in the order it was built, each name as
                # REAPER shows it ("VSTi: ReaSynth (Cockos)", "JS: Saturation").
                "fx": track_fx_names(tr),
            }
            for i, tr in enumerate(project.tracks)
        ]

    def set_tempo(p):
        project.tempo = float(p["bpm"])
        return {"tempo": project.tempo}

    def set_time_signature(p):
        project.ts_num = int(p["numerator"])
        project.ts_den = int(p["denominator"])
        return {"time_signature": [project.ts_num, project.ts_den]}

    def set_tempo_map(p):
        """The bridge's set_tempo_map (spec 2026-10-27 §2): check every point first, then
        replace (default) or add to the map, in bar order."""
        raw = p.get("points") or []
        if len(raw) > 256:
            raise ValueError("set_tempo_map: at most 256 points per call")
        points = []
        for i, pt in enumerate(raw, 1):
            bar = pt.get("bar")
            if bar is None or float(bar) < 1 or float(bar) != int(bar):
                raise ValueError(f"set_tempo_map: point {i} needs a whole bar of 1 or more")
            bpm = pt.get("bpm")
            if bpm is not None and not 0 < float(bpm) <= 960:
                raise ValueError(f"set_tempo_map: point {i} (bar {bar}) has a bad bpm")
            meter = pt.get("meter")
            if meter is not None and (not 1 <= int(meter[0]) <= 32
                                      or int(meter[1]) not in (1, 2, 4, 8, 16, 32, 64)):
                raise ValueError(f"set_tempo_map: point {i} (bar {bar}) has a bad meter")
            points.append((int(bar), None if bpm is None else float(bpm),
                           None if meter is None else (int(meter[0]), int(meter[1])),
                           bool(pt.get("ramp", False))))
        points.sort(key=lambda x: x[0])
        for a, b in zip(points, points[1:], strict=False):
            if a[0] == b[0]:
                raise ValueError(f"set_tempo_map: two points at bar {a[0]}; merge them into one")
        if p.get("replace", True):
            project.meter_changes.clear()
            project.tempo_changes.clear()
            project.tempo_ramp = False
        for bar, bpm, meter, ramp in points:
            if bar == 1:
                if bpm is not None:
                    project.tempo = bpm
                if meter is not None:
                    project.ts_num, project.ts_den = meter
                project.tempo_ramp = ramp
                continue
            if meter is not None:
                project.meter_changes = [m for m in project.meter_changes if m[0] != bar]
                project.meter_changes.append((bar, *meter))
            here = project.tempo_at_qn(project.bar_start_qn(bar)) if bpm is None else bpm
            project.tempo_changes = [t for t in project.tempo_changes if t[0] != bar]
            project.tempo_changes.append((bar, here, ramp))
        project.meter_changes.sort()
        project.tempo_changes.sort()
        return {"tempo_map": project.tempo_map()}

    def play_stop_record(p):
        states = {"play": 1, "stop": 0, "record": 5}
        cmd = p["command"]
        if cmd not in states:
            raise ValueError(f"unknown transport command: {cmd}")
        project.play_state = states[cmd]
        return {"command": cmd, "play_state": project.play_state}

    def create_track(p):
        tr = FakeTrack(guid=project._next_guid(), name=p.get("name", ""))
        idx = p.get("index")
        if idx is None:
            project.tracks.append(tr)
            at = len(project.tracks)
        else:
            at = max(1, min(int(idx), len(project.tracks) + 1))
            project.tracks.insert(at - 1, tr)
        return {"guid": tr.guid, "index": at, "name": tr.name}

    def create_midi_item(p):
        tr = project.resolve_track(p["track"])
        start_bar = p.get("start_bar", 1)
        start_qn = project.bar_start_qn(start_bar)
        end_qn = project.bar_start_qn(start_bar + p.get("length_bars", 1))
        take = FakeTake(item_start_qn=start_qn, item_end_qn=end_qn)
        tr.takes.append(take)
        return {
            "track": tr.guid,
            "item_index": len(tr.takes) - 1,
            "start_bar": p.get("start_bar", 1),
            "length_bars": p.get("length_bars", 1),
            "start_qn": start_qn,
        }

    def insert_midi_notes(p):
        tr = project.resolve_track(p["track"])
        notes = p.get("notes") or []
        if len(notes) > 512:
            raise ValueError(f"too many notes in one call: {len(notes)} > 512")
        base_qn = project.bar_start_qn(p.get("at_bar", 1))
        max_end = max((n["start_beat"] + n["duration_beats"] for n in notes), default=0.0)
        if not tr.takes:
            tr.takes.append(FakeTake(item_start_qn=base_qn, item_end_qn=base_qn + max_end))
        take = tr.takes[0]
        # Grow the item to cover this call's notes too — mirrors the Lua fix: a later
        # call at a higher at_bar on the SAME shared track must not write notes past the
        # item's right edge.
        take.item_end_qn = max(take.item_end_qn, base_qn + max_end)
        for n in notes:
            start_ppq = project.qn_to_ppq(base_qn + n["start_beat"])
            end_ppq = project.qn_to_ppq(base_qn + n["start_beat"] + n["duration_beats"])
            take.notes.append(
                FakeNote(
                    pitch=n["pitch"],
                    start_ppq=start_ppq,
                    end_ppq=end_ppq,
                    velocity=n.get("velocity", 96),
                    channel=n.get("channel", 0),
                )
            )
        take.notes.sort(key=lambda x: (x.start_ppq, x.pitch))
        return {"track": tr.guid, "inserted": len(notes), "at_bar": p.get("at_bar", 1)}

    def get_track_midi(p):
        tr = project.resolve_track(p["track"])
        if not tr.takes:
            return {"track": tr.guid, "notes": []}
        base_qn = project.bar_start_qn(p.get("at_bar", 1))
        take = tr.takes[0]
        out = []
        for n in take.notes:
            start_qn = project.ppq_to_qn(n.start_ppq)
            end_qn = project.ppq_to_qn(n.end_ppq)
            out.append(
                {
                    "pitch": n.pitch,
                    "start_beat": start_qn - base_qn,
                    "duration_beats": end_qn - start_qn,
                    "velocity": n.velocity,
                    "channel": n.channel,
                }
            )
        return {"track": tr.guid, "notes": out}

    def transpose_notes(p):
        tr = project.resolve_track(p["track"])
        if not tr.takes:
            raise ValueError("track has no MIDI take to transpose")
        semis = int(p.get("semitones", 0))
        moved = 0
        for n in tr.takes[0].notes:
            np = n.pitch + semis
            if 0 <= np <= 127:
                n.pitch = np
                moved += 1
        return {"track": tr.guid, "transposed": moved, "semitones": semis}

    def clear_track_midi(p):
        tr = project.resolve_track(p["track"])
        cleared = 0
        if tr.takes:
            cleared = len(tr.takes[0].notes)
            tr.takes[0].notes.clear()
        return {"track": tr.guid, "cleared": cleared}

    def list_installed_fx(_):
        return {"fx": list(project.installed_fx)}

    def add_instrument(p):
        tr = project.resolve_track(p["track"])
        kind = p["kind"]
        if kind == "drumkit":
            if "ReaSamplOmatic5000" in tr.fx:
                return {"track": tr.guid, "loaded": "drumkit", "already_present": True}
            for _voice, _path in (p.get("samples") or {}).items():
                tr.fx.append("ReaSamplOmatic5000")
                tr.chain_order.append("ReaSamplOmatic5000")
            return {"track": tr.guid, "loaded": "drumkit", "already_present": False}
        name = p["name"]
        if name in tr.fx:
            return {"track": tr.guid, "loaded": name, "already_present": True}
        tr.fx.append(name)
        tr.chain_order.append(name)
        return {"track": tr.guid, "loaded": name, "already_present": False}

    # -- import_audio_files — the executable spec for the Lua handler ---------------- #

    def _source_length_s(file: str) -> float:
        """Model ``PCM_Source_CreateFromFile`` + ``GetMediaSourceLength`` over a REAL file.

        The fake-repo pattern renders real WAVs, so the honest thing here is to read the
        actual duration off disk rather than invent one. A missing path (or a file that is
        not decodable audio) raises — the per-file error the Lua handler reports when the
        source comes back nil/zero-length.
        """
        import soundfile as sf

        p = Path(file)
        if not p.is_file():
            raise ValueError(f"could not open audio file: {file}")
        try:
            info = sf.info(str(p))
        except Exception as exc:  # noqa: BLE001 — any decode failure is one per-file error
            raise ValueError(
                f"audio file is empty or not a readable audio source: {file}"
            ) from exc
        if info.frames <= 0 or info.samplerate <= 0:
            raise ValueError(f"audio file is empty or not a readable audio source: {file}")
        return info.frames / float(info.samplerate)

    def import_audio_files(p):
        files = list(p.get("files") or [])
        if not files:
            raise ValueError("import_audio_files: no files given")
        at_s = float(p.get("at_s") or 0.0)
        prefix = p.get("name_prefix") or ""
        fade_out_s = float(p.get("fade_out_s") or 0.0)
        # track (spec 2026-10-27 §3): put the items on an existing track instead of new ones.
        dest = project.resolve_track(p["track"]) if p.get("track") is not None else None
        desc = f"Orpheus: import {len(files)} audio files"
        # ONE undo block around the WHOLE import — opened after the empty-list guard
        # (which errors before any project mutation), closed in every path below.
        project.undo_events.append(("begin", desc))
        imported: list[dict] = []
        failed: list[dict] = []
        try:
            for file in files:
                try:
                    length_s = _source_length_s(file)
                    name = f"{prefix}{Path(file).stem}"
                    tr = dest or FakeTrack(guid=project._next_guid(), name=name)
                    tr.items.append(
                        FakeMediaItem(
                            source_file=str(file),
                            position=at_s,
                            length=length_s,
                            take_name=name,
                            # Pinned to time base + native playrate — see the Lua handler's
                            # import_one_audio_file (the 2026-07-25 tempo-stretch fix).
                            beat_attach_mode=0,
                            playrate=1.0,
                            fade_out=min(fade_out_s, length_s) if fade_out_s > 0 else 0.0,
                        )
                    )
                    if dest is None:
                        project.tracks.append(tr)  # append at the end
                    imported.append(
                        {"file": str(file), "track_guid": tr.guid, "length_s": length_s}
                    )
                except Exception as exc:  # noqa: BLE001 — recorded, never a silent skip
                    failed.append({"file": str(file), "error": str(exc)})
        finally:
            project.undo_events.append(("end", desc))
        return {"imported": imported, "failed": failed}

    # -- clone_track_items / set_track_params — executable spec for the Lua handlers --- #

    def clone_track_items(p):
        tr = project.resolve_track(p["src_track"])
        new_name = p.get("new_track_name") or ""
        if not new_name:
            raise ValueError("clone_track_items: new_track_name is required")
        total = len(tr.takes) + len(tr.items)  # mirrors CountTrackMediaItems (both kinds)
        if total == 0:
            raise ValueError(f"no items to clone on track: {p['src_track']}")
        offset_s = float(p.get("offset_s") or 0.0)
        take_vol = 10.0 ** (float(p.get("item_volume_db") or 0.0) / 20.0)
        desc = f"Orpheus: clone {total} items to {new_name}"
        # ONE undo block around the WHOLE clone (opened after the guards, which error
        # before any project mutation), closed in every path below.
        project.undo_events.append(("begin", desc))
        cloned = 0
        skipped_midi = 0
        failed: list[dict] = []
        dest = FakeTrack(guid=project._next_guid(), name=new_name)
        project.tracks.append(dest)  # ONE new track, appended at the end
        try:
            # MIDI takes: skipped silently, counted — never cloned, never an error.
            skipped_midi = len(tr.takes)
            for i, item in enumerate(tr.items):
                try:
                    if not item.source_file:
                        raise ValueError("source has no filename (in-project/section source)")
                    if not Path(item.source_file).is_file():
                        # Mirrors PCM_Source_CreateFromFile returning nil on re-open.
                        raise ValueError(f"could not re-open source file: {item.source_file}")
                    dest.items.append(
                        FakeMediaItem(
                            source_file=item.source_file,
                            position=item.position + offset_s,
                            length=item.length,
                            take_name=item.take_name,
                            # Tempo-immunity pins (f4394e9), same as import_audio_files.
                            beat_attach_mode=0,
                            playrate=1.0,
                            start_offs=item.start_offs,
                            take_volume=take_vol,
                        )
                    )
                    cloned += 1
                except Exception as exc:  # noqa: BLE001 — recorded, never a silent skip
                    failed.append({"item_index": i + 1, "error": str(exc)})
        finally:
            project.undo_events.append(("end", desc))
        return {
            "track_guid": dest.guid,
            "track_name": new_name,
            "cloned": cloned,
            "skipped_midi": skipped_midi,
            "failed": failed,
        }

    def set_track_params(p):
        tr = project.resolve_track(p["track"])
        if p.get("name") is not None:  # the Lua's rules, executable spec
            new = str(p["name"]).strip()
            if not new:
                raise ValueError("set_track_params: name must not be blank")
            if new.lower() == "master":
                raise ValueError("set_track_params: 'master' names the master track")
            if new.lstrip("+-").replace(".", "", 1).isdigit() or new.startswith("{"):
                raise ValueError("set_track_params: a name can't be a number or start with "
                                  "'{' (those address tracks by index and GUID)")
            if any(t is not tr and t.name == new for t in project.tracks):
                raise ValueError(f"set_track_params: another track is named '{new}'")
            tr.name = new
        if p.get("mute") is not None:
            tr.mute = bool(p["mute"])
        if p.get("volume_db") is not None:
            # Mirror the Lua exactly: dB -> linear D_VOL -> read back as dB with the
            # -150 floor (a deep-enough dB underflows the linear gain to 0.0 -> -inf).
            vol = 10.0 ** (float(p["volume_db"]) / 20.0)
            tr.volume_db = (20.0 * math.log10(vol)) if vol > 0 else -150.0
        if p.get("pan") is not None:
            tr.pan = max(-1.0, min(1.0, float(p["pan"])))
        return {"track_guid": tr.guid, "name": tr.name, "volume_db": tr.volume_db,
                "pan": tr.pan, "mute": tr.mute}

    # -- set_envelope_points / get_envelope_points — executable spec for the Lua ------- #

    _MAX_ENV_POINTS = 512

    def _resolve_envelope_key(spec):
        """Envelope spec -> (key, kind, desc) or (None, None, None) for a bad spec."""
        if spec in ("volume", "pan"):
            return spec, spec, spec
        if isinstance(spec, dict) and "fx_index" in spec and "param_index" in spec:
            fi, pi = int(spec["fx_index"]), int(spec["param_index"])
            if fi < 0 or pi < 0:
                return None, None, None
            return ("fx", fi, pi), "fx", f"fx {fi} param {pi}"
        return None, None, None

    def _fx_env_range(tr, key):
        """The Lua's fx_env_range: TrackFX_GetParam's (min, max), degenerate -> (0, 1)."""
        lo, hi = tr.fx_param_ranges.get((key[1], key[2]), (0.0, 1.0))
        return (0.0, 1.0) if hi <= lo else (float(lo), float(hi))

    def set_envelope_points(p):
        tr = project.resolve_track(p["track"])
        points = p.get("points")
        if not isinstance(points, list) or not points:
            raise ValueError("set_envelope_points: points is required and must be non-empty")
        if len(points) > _MAX_ENV_POINTS:
            raise ValueError(
                f"too many envelope points in one call: {len(points)} > {_MAX_ENV_POINTS}"
            )
        key, kind, desc = _resolve_envelope_key(p.get("envelope"))
        if kind is None:
            raise ValueError(
                "set_envelope_points: envelope must be 'volume', 'pan', or"
                " {fx_index, param_index}"
            )
        if kind == "fx":
            env = tr.envelopes.setdefault(key, [])  # GetFXEnvelope(create=true)
        else:
            env = tr.envelopes.get(key)
            if env is None:
                raise ValueError(
                    f"{desc} envelope not visible on track: {p['track']} — open it once"
                    f" in REAPER (track envelopes button, enable {desc} trim/read)"
                )
        clear = p.get("clear")
        if clear is None:
            clear = True
        lo, hi = _fx_env_range(tr, key) if kind == "fx" else (0.0, 1.0)
        undo_desc = f"Orpheus: set {len(points)} envelope points ({desc})"
        project.undo_events.append(("begin", undo_desc))
        try:
            if clear:
                times = [float(pt.get("time_s") or 0.0) for pt in points]
                tmin, tmax = min(times), max(times) + 1e-6  # the Lua's [start, end) epsilon
                env[:] = [pt for pt in env if not (tmin <= pt["time_s"] <= tmax)]
            for pt in points:
                t = float(pt.get("time_s") or 0.0)
                v = float(pt.get("value") or 0.0)
                if kind == "volume":
                    v = 10.0 ** (v / 20.0)  # dB -> native linear gain (scaling mode 0)
                elif kind == "pan":
                    v = max(-1.0, min(1.0, v))
                else:
                    v = lo + max(0.0, min(1.0, v)) * (hi - lo)  # normalized -> native range
                env.append({"time_s": t, "value": v})
            env.sort(key=lambda pt: pt["time_s"])  # Envelope_SortPoints
        finally:
            project.undo_events.append(("end", undo_desc))
        return {
            "track_guid": tr.guid,
            "envelope": desc,
            "inserted": len(points),
            "cleared": bool(clear),
        }

    def get_envelope_points(p):
        tr = project.resolve_track(p["track"])
        key, kind, desc = _resolve_envelope_key(p.get("envelope"))
        if kind is None:
            raise ValueError(
                "get_envelope_points: envelope must be 'volume', 'pan', or"
                " {fx_index, param_index}"
            )
        out = []
        lo, hi = _fx_env_range(tr, key) if kind == "fx" else (0.0, 1.0)
        for pt in tr.envelopes.get(key) or []:  # missing envelope reads as EMPTY
            v = pt["value"]
            if kind == "volume":
                v = (20.0 * math.log10(v)) if v > 0 else -150.0
            elif kind == "fx":
                v = (v - lo) / (hi - lo)  # native -> normalized
            out.append({"time_s": pt["time_s"], "value": v})
        return {"track_guid": tr.guid, "envelope": desc, "points": out}

    def trim_track_items(p):
        tr = project.resolve_track(p["track"])
        w0 = p.get("start_s")
        w1 = p.get("end_s")
        if w0 is None and w1 is None:
            raise ValueError("trim_track_items: at least one of start_s / end_s is required")
        if w0 is not None and w1 is not None and float(w1) <= float(w0):
            raise ValueError("trim_track_items: end_s must be > start_s")
        if len(tr.takes) + len(tr.items) == 0:
            raise ValueError(f"no items to trim on track: {p['track']}")
        desc = "Orpheus: trim items"
        project.undo_events.append(("begin", desc))
        trimmed = untouched = collapsed = 0
        try:
            for item in tr.items:
                lo = float(w0) if w0 is not None else item.position
                hi = float(w1) if w1 is not None else item.position + item.length
                new_pos = max(item.position, lo)
                new_end = min(item.position + item.length, hi)
                if new_end <= new_pos:
                    item.position = lo if item.position + item.length <= lo else hi
                    item.length = 0.001
                    collapsed += 1
                elif new_pos == item.position and new_end == item.position + item.length:
                    untouched += 1
                else:
                    if new_pos > item.position:
                        item.start_offs += new_pos - item.position
                        item.position = new_pos
                    item.length = new_end - new_pos
                    trimmed += 1
        finally:
            project.undo_events.append(("end", desc))
        return {
            "track_guid": tr.guid,
            "trimmed": trimmed,
            "untouched": untouched,
            "collapsed": collapsed,
            "skipped_midi": len(tr.takes),
        }

    def clone_item_region(p):
        tr = project.resolve_track(p["src_track"])
        new_name = p.get("new_track_name") or ""
        if not new_name:
            raise ValueError("clone_item_region: new_track_name is required")
        s0, s1, dest = p.get("src_start_s"), p.get("src_end_s"), p.get("dest_s")
        if s0 is None or s1 is None or dest is None:
            raise ValueError("clone_item_region: src_start_s, src_end_s and dest_s are required")
        s0, s1, dest = float(s0), float(s1), float(dest)
        if s1 <= s0:
            raise ValueError("clone_item_region: src_end_s must be > src_start_s")
        take_vol = 10.0 ** (float(p.get("item_volume_db") or 0.0) / 20.0)
        src_item = next(
            (it for it in tr.items if it.position < s1 and it.position + it.length > s0),
            None,
        )
        if src_item is None:
            raise ValueError(
                f"no audio item overlaps [{s0:.3f}, {s1:.3f}) on track: {p['src_track']}"
            )
        if not src_item.source_file:
            raise ValueError("source has no filename (in-project/section source)")
        clip0 = max(s0, src_item.position)
        clip1 = min(s1, src_item.position + src_item.length)
        desc = f"Orpheus: clone region [{s0:.2f}-{s1:.2f}] to {dest:.2f} on {new_name}"
        project.undo_events.append(("begin", desc))
        try:
            if not Path(src_item.source_file).is_file():
                raise ValueError(f"could not re-open source file: {src_item.source_file}")
            dtr = FakeTrack(guid=project._next_guid(), name=new_name)
            project.tracks.append(dtr)
            dtr.items.append(
                FakeMediaItem(
                    source_file=src_item.source_file,
                    position=dest + (clip0 - s0),
                    length=clip1 - clip0,
                    take_name=new_name,
                    beat_attach_mode=0,
                    playrate=1.0,
                    start_offs=src_item.start_offs + (clip0 - src_item.position),
                    take_volume=take_vol,
                )
            )
        finally:
            project.undo_events.append(("end", desc))
        return {
            "track_guid": dtr.guid,
            "track_name": new_name,
            "cloned_start_s": clip0,
            "cloned_end_s": clip1,
            "dest_s": dest + (clip0 - s0),
            "length_s": clip1 - clip0,
        }

    def nudge_take_offset(p):
        tr = project.resolve_track(p["track"])
        if p.get("delta_s") is None:
            raise ValueError("nudge_take_offset: delta_s is required")
        delta = float(p["delta_s"])
        total = len(tr.takes) + len(tr.items)
        if total == 0:
            raise ValueError(f"no items to nudge on track: {p['track']}")
        desc = f"Orpheus: nudge take offset {delta:+.3f}s"
        project.undo_events.append(("begin", desc))
        nudged = 0
        clamped = 0
        try:
            for item in tr.items:
                new_offs = item.start_offs + delta
                if new_offs < 0:
                    new_offs = 0.0
                    clamped += 1
                item.start_offs = new_offs
                nudged += 1
        finally:
            project.undo_events.append(("end", desc))
        return {
            "track_guid": tr.guid,
            "nudged": nudged,
            "skipped_midi": len(tr.takes),
            "clamped": clamped,
            "delta_s": delta,
        }

    def set_stretch_markers(p):
        """The executable spec for the Lua handler: same checks, same result shape."""
        tr = project.resolve_track(p["track"])
        idx = int(p.get("item") or 1)
        if not 1 <= idx <= len(tr.items) + len(tr.takes):
            raise ValueError(f"set_stretch_markers: no item {idx} on the track "
                             f"(it has {len(tr.items) + len(tr.takes)})")
        if idx > len(tr.items):
            raise ValueError("set_stretch_markers: a MIDI take can't be stretched")
        item = sorted(tr.items, key=lambda it: it.position)[idx - 1]
        if abs(item.playrate - 1.0) > 1e-9:
            raise ValueError(f"set_stretch_markers: the take plays at rate {item.playrate:g}; "
                             "only rate 1 is supported")
        marks = list(p.get("markers") or [])
        if not marks:
            raise ValueError("set_stretch_markers: markers is required")
        if len(marks) > 4096:
            raise ValueError(f"set_stretch_markers: too many markers ({len(marks)}, at most 4096)")
        src_len = _source_length_s(item.source_file)
        asked: list[tuple[float, float]] = []
        for i, m in enumerate(marks, start=1):
            if m.get("src_s") is None or m.get("pos_s") is None:
                raise ValueError(f"set_stretch_markers: marker {i} needs src_s and pos_s")
            s, q = float(m["src_s"]), float(m["pos_s"])
            if s < 0:
                raise ValueError(f"set_stretch_markers: marker {i} is before the source's start")
            if s > src_len + 1e-3:
                raise ValueError(f"set_stretch_markers: marker {i} is past the source's end "
                                 f"({s:.3f} s > {src_len:.3f} s)")
            if asked and (s <= asked[-1][0] or q <= asked[-1][1]):
                raise ValueError("set_stretch_markers: markers must rise in both src_s and "
                                 f"pos_s (marker {i})")
            asked.append((s, q))
        position = p.get("position_s")
        length = p.get("length_s")
        start_offset = p.get("start_offset_s")
        if length is not None and float(length) <= 0:
            raise ValueError("set_stretch_markers: length_s must be above 0")
        if start_offset is not None and float(start_offset) < 0:
            raise ValueError("set_stretch_markers: start_offset_s must be 0 or more")
        item_pos = float(position) if position is not None else item.position
        if asked[0][1] < item_pos - 1e-6:
            raise ValueError(f"set_stretch_markers: the first marker ({asked[0][1]:.3f} s) is "
                             f"before the item's start ({item_pos:.3f} s)")
        desc = f"Orpheus: {len(asked)} stretch markers on {tr.name}"
        project.undo_events.append(("begin", desc))
        try:
            item.position = item_pos
            if length is not None:
                item.length = float(length)
            if start_offset is not None:
                item.start_offs = float(start_offset)
            item.loop_source = False
            item.preserve_pitch = p.get("preserve_pitch") is not False
            kept = list(item.stretch_markers) if p.get("keep") is True else []
            item.stretch_markers = sorted(kept + [(q - item_pos, s) for s, q in asked])
        finally:
            project.undo_events.append(("end", desc))
        back = [(item_pos + pos, src) for pos, src in item.stretch_markers]
        moved = 0.0 if p.get("keep") is not True else None
        return {"track_guid": tr.guid, "item": idx, "markers_set": len(asked), "refused": [],
                "stretch_markers": len(back), "readback_moved_s": moved,
                "first": {"src_s": back[0][1], "pos_s": back[0][0]},
                "last": {"src_s": back[-1][1], "pos_s": back[-1][0]},
                "position_s": item.position, "length_s": item.length,
                "start_offset_s": item.start_offs, "preserve_pitch": item.preserve_pitch}

    def add_sampler_zones(p):
        tr = project.resolve_track(p["track"])
        zones = p.get("zones") or []
        if not zones:
            raise ValueError("add_sampler_zones: zones is required and must be non-empty")
        if len(zones) > 32:
            raise ValueError(f"too many zones: {len(zones)} > 32")
        added = 0
        failed = []
        for i, z in enumerate(zones, start=1):
            lo = int(z.get("note_lo", -1))
            hi = int(z.get("note_hi", 128))
            root = int(z.get("root", -1))
            if not z.get("file") or lo < 0 or hi > 127 or hi < lo or root < 0:
                failed.append({"zone": i, "error": "invalid zone spec"})
                continue
            tr.fx.append(f"RS5K:{z['file']}:{lo}-{hi}@{root}")
            tr.chain_order.append(tr.fx[-1])
            added += 1
        return {"track_guid": tr.guid, "zones_added": added, "failed": failed}

    def delete_track(p):
        tr = project.resolve_track(p["track"])
        project.undo_events.append(("begin", f"delete track {tr.name}"))
        project.tracks.remove(tr)
        project.undo_events.append(("end", f"delete track {tr.name}"))
        return {"deleted": True, "name": tr.name, "track_guid": tr.guid}

    def set_fx_preset(p):
        tr = project.resolve_track(p["track"])
        fx = int(p.get("fx_index", -1))
        idx = int(p.get("preset_index", -1))
        if fx < 0 or idx < 0:
            raise ValueError("set_fx_preset: fx_index and preset_index required (0-based)")
        inst = tr.fx_chain[fx]
        presets = getattr(inst, "presets", ["Init", "Warm Pad", "Acid Bass"])
        if idx >= len(presets):
            raise ValueError(f"could not set preset {idx} on fx {fx}")
        inst.preset_index = idx
        return {"track_guid": tr.guid, "preset_index": idx, "preset_name": presets[idx]}

    def get_fx_preset(p):
        tr = project.resolve_track(p["track"])
        inst = tr.fx_chain[int(p.get("fx_index", 0))]
        presets = getattr(inst, "presets", ["Init", "Warm Pad", "Acid Bass"])
        idx = getattr(inst, "preset_index", 0)
        return {"preset_index": idx, "preset_count": len(presets), "preset_name": presets[idx]}

    def rename_track(p):
        tr = project.resolve_track(p["track"])
        name = p.get("new_name") or ""
        if not name:
            raise ValueError("rename_track: new_name is required")
        tr.name = name
        return {"track_guid": tr.guid, "name": name}

    def add_region(p):
        s0, s1 = p.get("start_s"), p.get("end_s")
        if s0 is None or s1 is None or float(s1) <= float(s0):
            raise ValueError("add_region: start_s and end_s required, end_s > start_s")
        entry = {"name": p.get("name") or "", "start_s": float(s0), "end_s": float(s1),
                 "color": p.get("color")}
        project.markers.append(entry)
        return {"name": entry["name"], "start_s": entry["start_s"],
                "end_s": entry["end_s"], "index": len(project.markers)}

    def set_track_color(p):
        tr = project.resolve_track(p["track"])
        color = str(p.get("color") or "")
        hexs = color.lstrip("#")
        if len(hexs) != 6 or any(ch not in "0123456789abcdefABCDEF" for ch in hexs):
            raise ValueError(f"set_track_color: color must be '#RRGGBB' (got: {color})")
        tr.color = "#" + hexs.upper()
        return {"track_guid": tr.guid, "color": tr.color}

    def move_track(p):
        tr = project.resolve_track(p["track"])
        to = int(p.get("to_index") or 0)
        if to < 1 or to > len(project.tracks):
            raise ValueError(f"move_track: to_index out of range 1..{len(project.tracks)}")
        project.tracks.remove(tr)
        project.tracks.insert(to - 1, tr)
        return {"track_guid": tr.guid, "new_index": project.tracks.index(tr) + 1}

    def _in_folder(tr):
        open_ = 0
        for t in project.tracks:
            if t is tr:
                return open_ > 0 or t.folder_depth != 0
            open_ += t.folder_depth
        return False

    def make_folder(p):
        refs = p.get("tracks")
        if not isinstance(refs, list) or not refs:
            raise ValueError("make_folder: tracks must list at least one track")
        name = str(p.get("name") or "").strip()
        if not name:
            raise ValueError("make_folder: name must not be blank")
        numeric = name.lstrip("+-").replace(".", "", 1).isdigit()
        if name.lower() == "master" or numeric or name.startswith("{"):
            raise ValueError(f"make_folder: '{name}' can't name a track")
        if any(t.name == name for t in project.tracks):
            raise ValueError(f"make_folder: another track is named '{name}'")
        color = p.get("color")
        if color is not None:
            hexs = str(color).lstrip("#")
            if len(hexs) != 6 or any(ch not in "0123456789abcdefABCDEF" for ch in hexs):
                raise ValueError(f"make_folder: color must be '#RRGGBB' (got: {color})")
        kids = []
        for ref in refs:
            tr = project.resolve_track(ref)
            if tr in kids:
                raise ValueError("make_folder: a track is listed twice")
            if _in_folder(tr):
                raise ValueError(f"make_folder: '{tr.name}' is already part of a folder")
            kids.append(tr)
        first = min(project.tracks.index(t) for t in kids)
        parent = FakeTrack(guid=project._next_guid(), name=name)
        if color is not None:
            parent.color = "#" + str(color).lstrip("#").upper()
        for t in kids:
            project.tracks.remove(t)
        project.tracks.insert(first, parent)
        for k, t in enumerate(kids, start=1):
            project.tracks.insert(first + k, t)
        parent.folder_depth = 1
        for k, t in enumerate(kids):
            t.folder_depth = -1 if k == len(kids) - 1 else 0
        project.undo_blocks = getattr(project, "undo_blocks", 0) + 1
        return {"track_guid": parent.guid, "name": name, "index": first + 1,
                "children": [t.guid for t in kids]}

    def get_track_items(p):
        tr = project.resolve_track(p["track"])
        items = [{"index": i, "midi": False, "position_s": it.position, "length_s": it.length,
                  "file": it.source_file, "start_offset_s": it.start_offs}
                 for i, it in enumerate(tr.items)]
        items += [{"index": len(items) + k, "midi": True, "position_s": 0.0, "length_s": 0.0}
                  for k, _t in enumerate(tr.takes)]
        return {"track_guid": tr.guid, "items": items}

    def replace_item_source(p):
        tr = project.resolve_track(p["track"])
        idx = int(p.get("item_index") or 0)
        if not 0 <= idx < len(tr.items):
            raise ValueError(f"replace_item_source: no audio item {idx} on that track")
        if not Path(str(p.get("file") or "")).is_file():
            raise ValueError(f"replace_item_source: REAPER can't open {p.get('file')}")
        it = tr.items[idx]
        old = it.source_file
        it.source_file = str(p["file"])
        if p.get("position_s") is not None:
            it.position = float(p["position_s"])
        if p.get("length_s") is not None:
            it.length = float(p["length_s"])
        if p.get("start_offset_s") is not None:
            it.start_offs = float(p["start_offset_s"])
        project.undo_blocks = getattr(project, "undo_blocks", 0) + 1
        return {"track_guid": tr.guid, "item_index": idx, "old_file": old,
                "new_file": it.source_file, "position_s": it.position, "length_s": it.length}

    def rebuild_peaks(_p):
        project.peak_rebuilds = getattr(project, "peak_rebuilds", 0) + 1
        return {"rebuilt": True}

    def refresh_media(_p):
        project.media_refreshes = getattr(project, "media_refreshes", 0) + 1
        return {"refreshed": True}

    def add_marker(p):
        entry = {"name": p["name"], "bar": int(p["bar"])}
        project.markers.append(entry)
        return {"name": entry["name"], "bar": entry["bar"], "index": len(project.markers)}

    # -- FX verbs (§8 step 3, Task 11.1) -- the executable spec for the Lua handlers ---- #

    def add_fx_by_name(p):
        tr = project.resolve_track(p["track"])
        name = p["name"]
        # A JSFX added by its path under Effects reports its desc, as REAPER does (live, 7.83,
        # 2026-10-27: "JS:Orpheus/orpheus_tape_wobble.jsfx" came back as "JS: Orpheus Tape Wobble").
        if name.startswith("JS:") and "/" in name:
            from orpheus_mcp.jsfx import EFFECTS
            by_file = {file: desc for desc, file in EFFECTS.items()}
            desc = by_file.get(name.rsplit("/", 1)[-1])
            if desc:
                name = f"JS: {desc}"
        for i, existing_fx in enumerate(tr.fx_chain):
            if existing_fx.name == name:
                return {"track": tr.guid, "fx_index": i, "already_present": True}
        tr.fx_chain.append(FakeFxInstance(name=name))
        tr.chain_order.append(tr.fx_chain[-1])
        return {"track": tr.guid, "fx_index": len(tr.fx_chain) - 1, "already_present": False}

    def remove_fx(p):
        tr = project.resolve_track(p["track"])
        idx = int(p["fx_index"])
        if not 0 <= idx < len(tr.fx_chain):
            raise ValueError(f"remove_fx: no effect at index {idx} (the track has "
                             f"{len(tr.fx_chain)})")
        gone = tr.fx_chain.pop(idx)
        tr.chain_order = [e for e in tr.chain_order if e is not gone]
        return {"track": tr.guid, "removed": gone.name, "fx_count": len(tr.fx_chain)}

    def set_fx_param(p):
        tr = project.resolve_track(p["track"])
        fx_index = int(p["fx_index"])
        if not (0 <= fx_index < len(tr.fx_chain)):
            raise ValueError(f"fx index out of range: {fx_index}")
        tr.fx_chain[fx_index].params[int(p["param_index"])] = float(p["value"])
        return {"ok": True}

    def _tabs():
        """The open tabs: ``project.tabs`` (dicts with path, unsaved, tracks) when a test sets
        them, else the one project, current."""
        tabs = getattr(project, "tabs", None)
        if tabs is None:
            tabs = [{"path": project.path, "unsaved": False, "tracks": len(project.tracks),
                     "current": True}]
        return [{"index": i + 1, "name": Path(t["path"]).name if t["path"] else "",
                 "path": t["path"], "current": bool(t.get("current")),
                 "unsaved": bool(t.get("unsaved")), "tracks": int(t.get("tracks", 0))}
                for i, t in enumerate(tabs)]

    def list_project_tabs(_p):
        return {"tabs": _tabs()}

    def close_project_tab(p):
        tabs = getattr(project, "tabs", None)
        idx = int(p.get("index") or 0)
        if tabs is None or not 1 <= idx <= len(tabs):
            raise ValueError(f"close_project_tab: no project tab {idx}")
        t = tabs[idx - 1]
        if t.get("unsaved") and not t["path"]:
            raise ValueError(f"close_project_tab: tab {idx} is untitled and has unsaved changes")
        if t.get("unsaved") and p.get("save") is not True:
            raise ValueError(f"close_project_tab: tab {idx} has unsaved changes; save=true "
                             "saves them first")
        saved = bool(t.get("unsaved"))
        tabs.pop(idx - 1)
        if t.get("current") and tabs:
            tabs[min(idx - 1, len(tabs) - 1)]["current"] = True
        return {"closed": t["path"], "saved": saved, "tabs": _tabs()}

    def new_project_tab(_p):
        """REAPER's File: New project tab: a fresh, unsaved project becomes the current one."""
        project.tracks.clear()
        project.markers.clear()
        project.meter_changes.clear()
        project.tempo_changes.clear()
        project.tempo, project.ts_num, project.ts_den, project.tempo_ramp = 120.0, 4, 4, False
        project.name, project.path = "", ""
        return {"opened": True, "project_path": "", "project_name": ""}

    def save_project(p):
        path = p.get("path")
        if path:
            if not str(path).lower().endswith(".rpp"):
                raise ValueError("save_project: the path must end in .rpp")
            project.path, project.name = str(path), Path(str(path)).name
        return {"saved": True, "project_path": project.path, "project_name": project.name}

    def get_fx_params(p):
        tr = project.resolve_track(p["track"])
        fx_index = int(p["fx_index"])
        if not (0 <= fx_index < len(tr.fx_chain)):
            raise ValueError(f"fx index out of range: {fx_index}")
        fx = tr.fx_chain[fx_index]
        count = max(fx.num_params, (max(fx.params) + 1) if fx.params else 0)
        params = [
            {"index": i, "name": f"param{i}", "value": fx.params.get(i, 0.0)}
            for i in range(count)
        ]
        return {"fx_name": fx.name, "params": params}

    # -- render_track_region (§15.2) — the executable spec for the Lua handler ------ #

    def _render_snapshot():
        """Full pre-render snapshot: RENDER_* keys, every track's I_SOLO, master I_FXEN,
        and the time selection — everything a render mutates. Stored on the project so the
        error path can best-effort restore it (mirrors LAST_RENDER_SNAPSHOT in the Lua)."""
        snap = {
            "render_settings": dict(project.render_settings),
            "solos": {tr.guid: tr.i_solo for tr in project.tracks},
            "master_fxen": project.master_fxen,
            "time_sel": project.time_sel,
        }
        project._render_snapshot = snap
        return snap

    def _render_restore(snap):
        if snap is None:
            return
        project.render_settings = dict(snap["render_settings"])
        for tr in project.tracks:
            if tr.guid in snap["solos"]:
                tr.i_solo = snap["solos"][tr.guid]
        project.master_fxen = snap["master_fxen"]
        project.time_sel = snap["time_sel"]
        project._render_snapshot = None

    def render_track_region(p):
        # Step 1 (serialization): a render already in flight refuses a new one — and must
        # NOT touch the in-flight render's mutex on the way out (early return, no acquire).
        if project.render_mutex_held:
            raise ValueError("render busy")
        project.render_mutex_held = True
        try:
            if project.play_state != 0:
                raise ValueError("transport is playing/recording")
            snap = _render_snapshot()
            tr = project.resolve_track(p["track"])
            for t in project.tracks:  # step 3: clear ALL solos first
                t.i_solo = 0
            tr.i_solo = 2  # SIP on the target (§15.2, deliberate — keeps sends)
            project.master_fxen = 0  # step 4: bypass master FX
            project.time_sel = (float(p["start_s"]), float(p["end_s"]))  # step 5
            # step 6: point the render at out_dir/basename.wav, WAV/32f, project srate, master mix
            project.render_settings.update(
                {
                    "RENDER_FILE": p["out_dir"],
                    "RENDER_PATTERN": p["basename"],
                    "RENDER_FORMAT": "wav-32f",
                    "RENDER_SRATE": project.srate,
                    "RENDER_CHANNELS": 2,
                    "RENDER_SETTINGS": 0,
                    "RENDER_BOUNDSFLAG": 2,
                }
            )
            path = Path(p["out_dir"]) / f"{p['basename']}.wav"
            # Record what is in effect at render time so a test can prove SIP + master bypass
            # were ACTIVE during the render (not merely set then immediately reverted).
            project.render_observed_target_solo = tr.i_solo
            project.render_observed_master_fxen = project.master_fxen
            eq = _reaeq_band1_params(tr)  # Task 11.2: render REFLECTS ReaEQ band-1, if set
            _write_wav(path, nonsilent=bool(tr.takes), sample_rate=project.srate, eq=eq)
            # step 7: the render must exist and not be digital silence.
            if _wav_is_silent(path):
                raise ValueError(f"render is silent (digital silence): {path}")
            _render_restore(snap)  # step 8
            return {
                "path": str(path),
                "start_s": p["start_s"],
                "end_s": p["end_s"],
                "sr": project.srate,
            }
        except Exception:
            _render_restore(project._render_snapshot)  # restore in the error path too (§15.2)
            raise
        finally:
            project.render_mutex_held = False  # cleared in EVERY path

    def render_mix_region(p):
        """The bridge's render_mix_region: the whole mix, solos untouched, master chain on unless
        master_fx is False; same mutex, snapshot/restore and silence check."""
        if project.render_mutex_held:
            raise ValueError("render busy")
        project.render_mutex_held = True
        try:
            if project.play_state != 0:
                raise ValueError("transport is playing/recording")
            snap = _render_snapshot()
            if p.get("respect_solos") is not True:  # solos are listening, not the mix
                for t in project.tracks:
                    t.i_solo = 0
            project.render_observed_solos = [t.i_solo for t in project.tracks]
            project.master_fxen = 0 if p.get("master_fx") is False else 1
            project.time_sel = (float(p["start_s"]), float(p["end_s"]))
            project.render_settings.update({"RENDER_FILE": p["out_dir"],
                                            "RENDER_PATTERN": p["basename"],
                                            "RENDER_SETTINGS": 0, "RENDER_BOUNDSFLAG": 2})
            project.render_observed_master_fxen = project.master_fxen
            path = Path(p["out_dir"]) / f"{p['basename']}.wav"
            _write_wav(path, nonsilent=any(t.takes for t in project.tracks),
                       sample_rate=project.srate, eq=None)
            if _wav_is_silent(path):
                raise ValueError(f"render is silent (digital silence): {path}")
            _render_restore(snap)
            return {"path": str(path), "start_s": p["start_s"], "end_s": p["end_s"],
                    "sr": project.srate, "master_fx": p.get("master_fx") is not False}
        except Exception:
            _render_restore(project._render_snapshot)
            raise
        finally:
            project.render_mutex_held = False

    # -- REAPER sync reads: get_project_timeline / get_project_snapshot (spec 2026-10-23) -- #

    def _identity():
        length = 0.0
        for tr in project.tracks:
            for tk in tr.takes:
                length = max(length, project.qn_to_time(tk.item_end_qn))
            for it in tr.items:
                length = max(length, it.position + it.length)
        return {"name": project.name, "path": project.path, "length_s": length,
                "state_change_count": project.state_change_count}

    def _marks():
        markers, regions = [], []
        for m in project.markers:
            if "start_s" in m:  # add_region
                sb, sbeat = project.bar_beat_at(m["start_s"])
                eb, ebeat = project.bar_beat_at(m["end_s"])
                regions.append({"index": len(regions) + 1, "name": m["name"],
                                "start_s": m["start_s"], "end_s": m["end_s"],
                                "start_bar": sb, "start_beat": sbeat, "end_bar": eb,
                                "end_beat": ebeat, "color": m.get("color")})
            else:  # add_marker (by bar)
                t = project.qn_to_time(project.bar_start_qn(m["bar"]))
                bar, beat = project.bar_beat_at(t)
                markers.append({"index": len(markers) + 1, "name": m["name"], "time_s": t,
                                "bar": bar, "beat": beat})
        # EnumProjectMarkers3 walks them in timeline order, not the order they were added in;
        # ``index`` stays the number REAPER gave each one when it was added.
        markers.sort(key=lambda m: m["time_s"])
        regions.sort(key=lambda r: r["start_s"])
        return markers, regions

    def get_project_timeline(_p):
        markers, regions = _marks()
        return {
            "project": _identity(),
            "transport": {"playing": project.play_state & 1 == 1,
                          "paused": project.play_state & 2 == 2,
                          "recording": project.play_state & 4 == 4,
                          "cursor_s": project.cursor_s,
                          "play_position_s": project.play_position_s},
            "tempo_map": project.tempo_map(),
            "markers": markers,
            "regions": regions,
            "truncated": False,
        }

    def get_project_snapshot(_p):
        tracks = []
        for i, tr in enumerate(project.tracks, start=1):
            items = []
            for tk in tr.takes:
                pos = project.qn_to_time(tk.item_start_qn)
                bar, beat = project.bar_beat_at(pos)
                notes = tuple((n.pitch, n.start_ppq, n.end_ppq, n.velocity, n.channel)
                              for n in tk.notes)
                items.append({"guid": tk.guid, "position_s": pos,
                              "length_s": project.qn_to_time(tk.item_end_qn) - pos,
                              "bar": bar, "beat": beat, "kind": "midi",
                              "midi_hash": hashlib.sha1(repr(notes).encode()).hexdigest()})
            for it in tr.items:
                bar, beat = project.bar_beat_at(it.position)
                items.append({"guid": it.guid, "position_s": it.position,
                              "length_s": it.length, "bar": bar, "beat": beat,
                              "kind": "audio", "source": it.source_file})
            tracks.append({"guid": tr.guid, "index": i, "name": tr.name, "mute": tr.mute,
                           "solo": bool(tr.solo or tr.i_solo), "volume_db": tr.volume_db,
                           "pan": tr.pan, "fx_count": len(tr.fx) + len(tr.fx_chain),
                           "items": items})
        markers, regions = _marks()
        return {"project": _identity(), "tempo_map": project.tempo_map(), "markers": markers,
                "regions": regions, "tracks": tracks, "truncated": False}

    def get_bar_time(p):
        bar = p.get("bar")
        if bar is None or float(bar) < 1:
            raise ValueError("get_bar_time: bar must be 1 or more")
        bar = int(bar)
        qn = project.bar_start_qn(bar)
        num, den = project.meter_at_bar(bar)
        return {"bar": bar, "time_s": project.qn_to_time(qn), "qn": qn,
                "bpm": project.tempo_at_qn(qn),
                "meter": [num, den]}

    handlers = {
        "get_connection_status": get_connection_status,
        "get_project_info": get_project_info,
        "list_tracks": list_tracks,
        "set_tempo": set_tempo,
        "set_time_signature": set_time_signature,
        "set_tempo_map": set_tempo_map,
        "new_project_tab": new_project_tab,
        "list_project_tabs": list_project_tabs,
        "close_project_tab": close_project_tab,
        "save_project": save_project,
        "play_stop_record": play_stop_record,
        "create_track": create_track,
        "create_midi_item": create_midi_item,
        "insert_midi_notes": insert_midi_notes,
        "get_track_midi": get_track_midi,
        "transpose_notes": transpose_notes,
        "clear_track_midi": clear_track_midi,
        "list_installed_fx": list_installed_fx,
        "add_instrument": add_instrument,
        "import_audio_files": import_audio_files,
        "clone_track_items": clone_track_items,
        "set_track_params": set_track_params,
        "nudge_take_offset": nudge_take_offset,
        "set_stretch_markers": set_stretch_markers,
        "refresh_media": refresh_media,
        "move_track": move_track,
        "set_track_color": set_track_color,
        "make_folder": make_folder,
        "get_track_items": get_track_items,
        "replace_item_source": replace_item_source,
        "rename_track": rename_track,
        "set_fx_preset": set_fx_preset,
        "delete_track": delete_track,
        "add_sampler_zones": add_sampler_zones,
        "get_fx_preset": get_fx_preset,
        "add_region": add_region,
        "rebuild_peaks": rebuild_peaks,
        "clone_item_region": clone_item_region,
        "trim_track_items": trim_track_items,
        "set_envelope_points": set_envelope_points,
        "get_envelope_points": get_envelope_points,
        "add_marker": add_marker,
        "add_fx_by_name": add_fx_by_name,
        "set_fx_param": set_fx_param,
        "remove_fx": remove_fx,
        "get_fx_params": get_fx_params,
        "render_track_region": render_track_region,
        "render_mix_region": render_mix_region,
        "get_project_timeline": get_project_timeline,
        "get_project_snapshot": get_project_snapshot,
        "get_bar_time": get_bar_time,
    }

    # Every handler that can change the project bumps the change counter, like REAPER's
    # GetProjectStateChangeCount (reads and the connection probe don't).
    def _counted(fn):
        def wrapper(p):
            result = fn(p)
            project.state_change_count += 1
            return result
        return wrapper

    return {
        name: fn if name.startswith(("get_", "list_")) else _counted(fn)
        for name, fn in handlers.items()
    }


def with_fx_param_names(handlers: dict) -> dict:
    """``handlers`` with get_fx_params reporting the real param names of the plug-ins the effect
    recipes use (from ``data/effect_recipes.json``), as REAPER does; the plain fake reports
    'param0', 'param1', ... Returns the same dict."""
    from orpheus_mcp import recipes

    names: dict[str, dict[int, str]] = {}
    for fx, entry in recipes.load_recipes()["plugins"].items():
        names[fx] = {pe["index"]: pe["expect"] + " (x)" for pe in entry["params"].values()}
    plain = handlers["get_fx_params"]

    def get_fx_params(p):
        res = plain(p)
        known = names.get(res["fx_name"]) or names.get(res["fx_name"].removeprefix("JS: "), {})
        top = max(known, default=-1)
        params = {row["index"]: row for row in res["params"]}
        for i in range(top + 1):
            params.setdefault(i, {"index": i, "name": f"param{i}", "value": 0.0})
            if i in known:
                params[i]["name"] = known[i]
        res["params"] = [params[i] for i in sorted(params)]
        return res

    handlers["get_fx_params"] = get_fx_params
    return handlers


class FakeReaperBridge:
    """Stand-in for the in-REAPER Lua poll loop. Mirrors the wire protocol exactly.

    A real, threaded implementation of the file protocol the Lua loop speaks: read
    request_N.json → dispatch → write response_N.json atomically → delete request;
    touch heartbeat.lock. It is the executable spec for orpheus_bridge.lua, not a mock.
    """

    def __init__(
        self, bridge_dir: Path, handlers: dict, *, beat: bool = True, answer: bool = True
    ):
        self.dir = Path(bridge_dir)
        self.handlers = handlers
        self._beat = beat
        self._answer = answer
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        # None = the old bare timestamp; a string = heartbeat v2 JSON (the Lua loop's content).
        self.heartbeat_content: str | None = None

    def __enter__(self) -> FakeReaperBridge:
        self.dir.mkdir(parents=True, exist_ok=True)
        self._thread.start()
        if self._beat:
            # Single heartbeat writer is the thread; just wait until it's beaten once.
            deadline = time.monotonic() + 1.0
            while not (self.dir / "heartbeat.lock").exists() and time.monotonic() < deadline:
                time.sleep(0.005)
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)

    def wait_for_heartbeat_content(self, timeout: float = 1.0) -> None:
        """Block until the poller has written ``heartbeat_content`` at least once."""
        deadline = time.monotonic() + timeout
        hb = self.dir / "heartbeat.lock"
        while time.monotonic() < deadline:
            with contextlib.suppress(OSError):
                if hb.read_text(encoding="utf-8") == self.heartbeat_content:
                    return
            time.sleep(0.005)
        raise TimeoutError("fake bridge never wrote the requested heartbeat content")

    def _run(self) -> None:
        while not self._stop.is_set():
            if self._beat:
                # Heartbeat content is never parsed (only its mtime is checked by
                # BridgeClient.is_alive()); skipping one tick is harmless and the next
                # tick retries. Must not let a transient OSError propagate — an
                # uncaught exception here kills the poller thread for the rest of the
                # test (see _atomic_write for why this can happen on Windows).
                with contextlib.suppress(OSError):
                    self._atomic_write(
                        self.dir / "heartbeat.lock", self.heartbeat_content or str(time.time())
                    )
            if self._answer:
                for req_file in sorted(self.dir.glob("request_*.json")):
                    self._handle(req_file)
            time.sleep(0.005)

    def _handle(self, req_file: Path) -> None:
        try:
            req = json.loads(req_file.read_text())
        except (json.JSONDecodeError, FileNotFoundError, OSError):
            return  # half-written or already gone — atomicity means we just retry next tick
        result = self._dispatch(req.get("fn"), req.get("params") or {})
        self._atomic_write(self.dir / f"response_{req['id']}.json", json.dumps(result))
        req_file.unlink(missing_ok=True)

    def _dispatch(self, fn: str, params: dict) -> dict:
        if fn == "__batch__":
            try:
                results = [
                    self._dispatch(c["fn"], c.get("params") or {})["result"]
                    for c in params["calls"]
                ]
                return {"ok": True, "result": results}
            except Exception as exc:  # noqa: BLE001
                return {"ok": False, "error": str(exc)}
        handler = self.handlers.get(fn)
        if handler is None:
            return {"ok": False, "error": f"unknown fn: {fn}"}
        try:
            return {"ok": True, "result": handler(params)}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": str(exc)}

    # os.replace() below needs delete-share access to `path`. On Windows, a concurrent
    # reader that briefly opens the same path — e.g. BridgeClient.is_alive()'s
    # stat() of heartbeat.lock, called from a *different* thread on every dispatch —
    # can make the OS refuse that rename for a few milliseconds with
    # "PermissionError: [WinError 5] Access is denied". This is a real, if narrow,
    # threading race between this poller thread and any concurrent reader thread:
    # both live in the same process (unlike the real Lua bridge, which is a separate
    # OS process), so their file handles can transiently collide. The read side of
    # this protocol already treats such races as retryable (see _handle and
    # BridgeClient._await_response); the write side needs the same tolerance.
    _REPLACE_RETRIES = 25
    _REPLACE_RETRY_DELAY_S = 0.002

    @classmethod
    def _atomic_write(cls, path: Path, text: str) -> None:
        import tempfile

        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            f.write(text)
        last_exc: OSError | None = None
        for _ in range(cls._REPLACE_RETRIES):
            try:
                os.replace(tmp, path)
                return
            except OSError as exc:
                last_exc = exc
                time.sleep(cls._REPLACE_RETRY_DELAY_S)
        # Retries exhausted (genuinely stuck, not just a transient collision) — clean
        # up our temp file and surface the real error rather than leaving it orphaned.
        with contextlib.suppress(OSError):
            os.remove(tmp)
        assert last_exc is not None
        raise last_exc
