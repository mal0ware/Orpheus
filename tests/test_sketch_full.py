"""render_sketch with YuE2's full request (spec 2026-10-27 §4) and sheets that change tempo
(§3), end to end through the fake yue-synth CLI and the fake bridge."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from fake_reaper import FakeReaperBridge, FakeReaperProject, make_handlers
from orpheus_mcp.backends import yue2
from orpheus_mcp.bridge.client import BridgeClient
from orpheus_mcp.models import LeadSheet
from orpheus_mcp.notation.yue2_check import check_yue2_abc
from orpheus_mcp.tools.sketch import META_NAME, SKETCH_PREFIX, render_sketch_impl

FAKE_CLI = Path(__file__).parent / "fixtures" / "fake_yue_synth.py"

SHEET = {
    "key": "Eb", "mode": "major", "tempo_bpm": 86, "style": "piano pop, male vocal, falsetto",
    "sections": [
        {"name": "Verse 1", "bars": 2, "chart": "Eb | Gm", "melody": "Eb4:h G4:h Bb4:w",
         "syllables": "sun comes in", "lyrics": ["Sun comes in sideways"]},
        {"name": "Chorus", "bars": 2, "chart": "Ab | Eb",
         "melody": "Bb4:q G4:q Ab4:q Eb4:q r:w", "syllables": "at-ten-tion please"},
        {"name": "Bridge", "bars": 2, "meter": [6, 8], "tempo_bpm": 76, "chart": "Cm | Ab",
         "melody": "C5:q. Bb4:q. Ab4:q. G4:q.", "syllables": "a wo-man in"},
        {"name": "Outro", "bars": 2, "meter": [4, 4], "tempo_bpm": 86, "ramp_to_bpm": 70,
         "key": "F", "chart": "Bb | F", "melody": "C5:w F4:w", "syllables": "same time"},
    ],
}


def _sheet(**changes) -> LeadSheet:
    data = json.loads(json.dumps(SHEET))
    data.update(changes)
    return LeadSheet.model_validate(data)


@pytest.fixture
def yue_root(tmp_path, monkeypatch):
    root = tmp_path / "yue2"
    (root / "yue2.cpp" / "adapters").mkdir(parents=True)
    monkeypatch.setenv(yue2.DIR_ENV, str(root))
    return root


@pytest.fixture
def install(tmp_path, yue_root):
    models = tmp_path / "models"
    models.mkdir()
    return yue2.Yue2Install(command=[sys.executable, "-I", str(FAKE_CLI)],
                            model=models / "YuE2-3B-Q8_0.gguf",
                            vae=models / "YuE2-Vae-F32.gguf", bin_dir=tmp_path)


@pytest.fixture
def sketches(tmp_path, monkeypatch):
    root = tmp_path / "sketches"
    monkeypatch.setenv(yue2.SKETCH_DIR_ENV, str(root))
    return root


@pytest.fixture
def project():
    p = FakeReaperProject(tempo=86.0)
    # REAPER laid out like the sheet: 4/4 86, 6/8 76 from bar 5, 4/4 86 ramping from bar 7
    p.meter_changes = [(5, 6, 8), (7, 4, 4)]
    p.tempo_changes = [(5, 76.0, False), (7, 86.0, True), (9, 70.0, False)]
    return p


@pytest.fixture
def run(project, install, sketches, tmp_path, monkeypatch):
    bridge_dir = tmp_path / "bridge"
    bridge_dir.mkdir()
    monkeypatch.setattr("orpheus_mcp.bridge.client.DEFAULT_BRIDGE_DIR", bridge_dir)

    def _run(sheet=None, **kw):
        kw.setdefault("unpack", False)  # unpacking has its own tests
        with FakeReaperBridge(bridge_dir, make_handlers(project)):
            return render_sketch_impl(BridgeClient(), sheet or _sheet(), install=install, **kw)
    return _run


def _call(sketch_dir: str | Path) -> dict:
    return json.loads((Path(sketch_dir) / "fake_cli_call.json").read_text(encoding="utf-8"))


def _all_parts(out: dict) -> list[dict]:
    return [p for t in out["takes"] for tr in t["tracks"] for p in tr["parts"]]


def test_tempo_changes_sing_in_parts_on_one_track(run, project):
    out = run(seed=10)
    assert [(p["sections"], p["start_bar"], p["tempo_bpm"]) for p in out["parts"]] == [
        (["Verse 1", "Chorus"], 1, 86.0), (["Bridge"], 5, 76.0), (["Outro"], 7, 86.0)]
    track = project.resolve_track(out["track_guid"])
    assert track.name == SKETCH_PREFIX + "Verse 1 to Outro #10"
    assert len(track.items) == 3  # every part on the take's one track
    starts = [round(i.position, 6) for i in track.items]
    want = [round(project.qn_to_time(project.bar_start_qn(b)), 6) for b in (1, 5, 7)]
    assert starts == want
    abcs = [_call(p["sketch_dir"])["request"]["abc"] for p in _all_parts(out)]
    assert ["Q:1/4=86" in abcs[0], "Q:1/4=76" in abcs[1], "Q:1/4=86" in abcs[2]] == [True] * 3
    assert "M:6/8" in abcs[1].splitlines()[2] and "K:F" in abcs[2]
    assert all(check_yue2_abc(a) == [] for a in abcs)
    assert any("Outro glides from 86 to 70 BPM" in w for w in out["warnings"])
    assert not any("will not line up" in w for w in out["warnings"])


def test_defaults_send_exactly_the_old_request(run):
    out = run(sections=["Verse 1"], seed=3)
    req = _call(out["sketch_dir"])["request"]
    assert set(req) == {"style", "lyrics", "abc", "cot", "duration", "lm_seed", "seed",
                        "output_format"}
    assert "--adapters" not in _call(out["sketch_dir"])["argv"]


def test_takes_are_new_performances_on_new_tracks(run, project):
    before = len(project.tracks)
    out = run(sections=["Verse 1", "Chorus"], seed=100, takes=3)
    assert [t["lm_seed"] for t in out["takes"]] == [100, 101, 102]
    names = [t["tracks"][0]["track"] for t in out["takes"]]
    assert names == [SKETCH_PREFIX + f"Verse 1 to Chorus #{s}" for s in (100, 101, 102)]
    assert len(project.tracks) == before + 3
    reqs = [_call(p["sketch_dir"])["request"] for p in _all_parts(out)]
    assert [(r["lm_seed"], r["seed"]) for r in reqs] == [(100, 100), (101, 101), (102, 102)]


def test_variations_resing_the_same_performance_from_its_replay(run):
    out = run(sections=["Verse 1"], seed=7, variations=2, steps=48)
    tracks = out["takes"][0]["tracks"]
    assert [tr["track"] for tr in tracks] == [SKETCH_PREFIX + "Verse 1 #7",
                                              SKETCH_PREFIX + "Verse 1 #7 v2"]
    second = _call(tracks[1]["parts"][0]["sketch_dir"])["request"]
    assert second["semantic_tokens"] == "1,2,3"  # from the first render's replay JSON
    assert (second["lm_seed"], second["seed"], second["steps"]) == (7, 8, 48)


def test_quality_guidance_sampling_and_adapters_reach_the_request(run, yue_root):
    (yue_root / "yue2.cpp" / "adapters" / "warm-voice.safetensors").write_bytes(b"x")
    out = run(sections=["Verse 1"], seed=5, steps=64, guidance=1.5,
              melody_sampling={"temperature": 0.9}, sound_sampling={"top_k": 50},
              adapters=[{"name": "warm-voice.safetensors", "scale": 0.6}])
    call = _call(out["sketch_dir"])
    req = call["request"]
    assert (req["steps"], req["cfg_scale"]) == (64, 1.5)
    assert req["abc_sampling"] == {**yue2.ABC_SAMPLING_DEFAULTS, "temperature": 0.9}
    assert req["semantic_sampling"] == {**yue2.SEMANTIC_SAMPLING_DEFAULTS, "top_k": 50}
    assert req["adapters"] == [{"name": "warm-voice.safetensors", "scale": 0.6}]
    argv = call["argv"]
    assert argv[argv.index("--adapters") + 1] == str(yue_root / "yue2.cpp" / "adapters")


def test_an_unknown_adapter_is_refused_before_anything_renders(run, sketches):
    with pytest.raises(ValueError, match="no YuE2 adapter named nope"):
        run(sections=["Verse 1"], seed=1, adapters=[{"name": "nope"}])
    assert not sketches.exists()


def test_bad_sampling_is_refused():
    from pydantic import ValidationError

    from orpheus_mcp.models import YueSampling
    with pytest.raises(ValidationError):
        YueSampling(temperature=9)
    with pytest.raises(ValueError, match="unknown sampling field"):
        yue2.build_request(style="", lyrics="x", abc="X:1", cot="full", duration=1, lm_seed=0,
                           seed=0, abc_sampling={"warmth": 1})


def test_compose_melody_lets_yue2_write_the_tune(run):
    sheet = _sheet()
    for sec in sheet.sections:  # lyrics only: no melody for YuE2 to follow
        sec.melody, sec.syllables = None, None
    sheet.sections[1].lyrics = ["Attention, please"]
    out = run(sheet, sections=["Verse 1", "Chorus"], seed=2, compose_melody=True)
    req = _call(out["sketch_dir"])["request"]
    assert req["abc"] == "" and req["cot"] == "full"
    assert "[Verse]\nSun comes in sideways" in req["lyrics"]
    assert check_yue2_abc(out["planned_score"]) == []
    assert any("planned_score" in w for w in out["warnings"])
    assert not any("no tune to sing" in w for w in out["warnings"])


def test_compose_melody_needs_lyrics(run):
    sheet = LeadSheet(key="C", tempo_bpm=90, sections=[{"name": "Verse", "bars": 2,
                                                         "chart": "C | G"}])
    with pytest.raises(ValueError, match="needs lyrics"):
        run(sheet, compose_melody=True)


def test_words_with_no_notes_are_not_given_to_yue2(run):
    # a PA announcement over a held chord: the sheet keeps the words (for markers), YuE2 sings
    # the score note by note, so it must not be handed words it has no notes for
    data = json.loads(json.dumps(SHEET))
    data["sections"].insert(1, {"name": "PA Hold", "label": "interlude", "bars": 1,
                                "chart": "Ab---", "lyrics": ["(PA) Would the parent of a boy"]})
    out = run(LeadSheet.model_validate(data), sections=["Verse 1", "PA Hold", "Chorus"], seed=5)
    lyrics = _call(out["sketch_dir"])["request"]["lyrics"]
    assert "Would the parent" not in lyrics
    assert "[Interlude]" in lyrics and "Sun comes in sideways" in lyrics
    assert any("PA Hold has lyrics but no melody" in w for w in out["warnings"])
    assert not any("no melody in PA Hold" in w for w in out["warnings"])


def test_every_sketch_folder_says_what_it_was(run):
    out = run(sections=["Bridge"], seed=4)
    meta = json.loads((Path(out["sketch_dir"]) / META_NAME).read_text(encoding="utf-8"))
    assert meta["start_bar"] == 5 and meta["sections"] == ["Bridge"]
    assert meta["replay"] == Path(out["wav"]).with_suffix(".json").name


def test_replay_of_resings_an_earlier_sketch_at_its_bar(run, project):
    first = run(sections=["Bridge"], seed=4)
    again = run(None, replay_of=first["sketch_dir"], seed=99, steps=80)
    assert again["start_bar"] == 5
    assert again["track"] == SKETCH_PREFIX + "Bridge #4 re-sung #99"
    req = _call(again["tracks"][0]["sketch_dir"])["request"]
    assert (req["seed"], req["steps"], req["semantic_tokens"]) == (99, 80, "1,2,3")
    item = project.resolve_track(again["track_guid"]).items[0]
    assert item.position == pytest.approx(project.qn_to_time(project.bar_start_qn(5)))


def test_replay_of_a_folder_that_is_not_a_sketch_is_refused(run, tmp_path):
    with pytest.raises(ValueError, match="not an Orpheus sketch folder"):
        run(None, replay_of=tmp_path)


def test_limits_on_takes_and_variations(run):
    with pytest.raises(ValueError, match="takes must be 1 to 8"):
        run(takes=9)
    with pytest.raises(ValueError, match="variations must be 1 to 4"):
        run(variations=0)
