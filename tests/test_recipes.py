"""Effect recipes and Orpheus's own JSFX: recipe-file integrity, the JSFX installer, and
apply_effect_recipe through the behavioural fake bridge."""
from __future__ import annotations

import os
import re
from pathlib import Path

import pytest
from fastmcp import Client, FastMCP

from fake_reaper import FakeReaperBridge, FakeReaperProject, FakeTrack, make_handlers
from orpheus_mcp import jsfx, recipes
from orpheus_mcp.bridge.client import BridgeClient
from orpheus_mcp.registry import register_tools
from orpheus_mcp.tools.mix import load_param_maps

REQUIRED = {"pa_announcement", "telephone", "station_hall", "tape_wobble", "lofi_radio",
            "distant", "intimate_vocal"}
_SLIDER = re.compile(r"^slider(\d+):(?:\w+=)?([-\d.]+)<([-\d.]+),([-\d.]+)[^>]*>(.*)$")


def _sliders(text: str) -> list[tuple[float, float, str]]:
    """(min, max, label) per slider, in slider order (= REAPER's param order for JSFX)."""
    out = []
    for line in text.splitlines():
        m = _SLIDER.match(line.strip())
        if m:
            out.append((int(m.group(1)), float(m.group(3)), float(m.group(4)),
                        m.group(5).lstrip("-").strip()))
    return [(lo, hi, label) for _, lo, hi, label in sorted(out)]


@pytest.fixture(autouse=True)
def resource(tmp_path, monkeypatch):
    d = tmp_path / "REAPER"
    d.mkdir()
    monkeypatch.setenv(jsfx.RESOURCE_DIR_ENV, str(d))
    return d


# --------------------------------------------------------------------------- recipe file
def test_recipe_file_names_the_required_recipes_and_maps_every_param():
    data = recipes.load_recipes()
    assert set(data["recipes"]) >= REQUIRED
    stock = {k for k in load_param_maps() if not k.startswith("_")}
    assert not stock & set(data["plugins"]), "a calibrated stock map is redefined"
    for name, r in data["recipes"].items():
        assert r["description"] and r["chain"], name
        fxs = [s["fx"] for s in r["chain"]]
        assert len(fxs) == len(set(fxs)), f"{name}: an effect twice can't be added twice"
        for step in r["chain"]:
            entry = recipes.plugin_map(step["fx"], data)
            assert entry is not None, f"{name}: {step['fx']} has no param map"
            for param, value in step["params"].items():
                pe = entry["params"].get(param)
                assert pe is not None, f"{name}: {step['fx']}.{param} is not mapped"
                assert pe["min"] <= value <= pe["max"], f"{name}: {step['fx']}.{param}={value}"


def test_pa_announcement_is_band_limited_with_one_faint_slap_and_a_moderate_hall():
    # owner, 2026-10-27: the first PA (95 ms slap + 420 ms echo + 3.2 s hall) echoed far too much
    chain = {s["fx"]: s["params"] for s in recipes.load_recipes()["recipes"]["pa_announcement"]
             ["chain"]}
    band = chain["RBJ Highpass/Lowpass Filters"]
    assert band == {"low_cut": 300, "high_cut": 3500}
    assert "Saturation" in chain and "ReaDelay" not in chain
    slap = chain["Delay w/Tone Control"]
    assert slap["length"] < 150 and slap["feedback"] <= -24 and slap["mix"] <= 0.15
    hall = chain["Reverb (Zita-Rev1 port)"]
    assert hall["decay"] <= 2.0 and hall["mix"] <= 0.2


def test_orpheus_jsfx_maps_match_their_slider_lines():
    data = recipes.load_recipes()
    for fx, file in jsfx.EFFECTS.items():
        text = (jsfx.BUNDLED_DIR / file).read_text(encoding="utf-8")
        assert re.search(rf"^desc:{re.escape(fx)}$", text, re.M)
        sliders = _sliders(text)
        for param, pe in data["plugins"][fx]["params"].items():
            lo, hi, label = sliders[pe["index"]]
            assert (pe["min"], pe["max"]) == (lo, hi), param
            assert pe["expect"] in label, param


def test_orpheus_jsfx_is_mit_and_original():
    for file in jsfx.EFFECTS.values():
        text = (jsfx.BUNDLED_DIR / file).read_text(encoding="utf-8")
        assert "MIT License" in text and "Original code" in text


_REAPER_EFFECTS = Path(os.environ.get("APPDATA", "")) / "REAPER" / "Effects"
_STOCK_FILES = {
    "RBJ Highpass/Lowpass Filters": "sstillwell/hpflpf",
    "Delay w/Tone Control": "delay/delay_tone",
    "Reverb (Zita-Rev1 port)": "chmaha-fx/Reverb.jsfx",
    "Bit Reduction/Dither": "utility/dither_psycho",
}


@pytest.mark.skipif(not _REAPER_EFFECTS.is_dir(), reason="REAPER's stock JSFX are not here")
def test_stock_jsfx_maps_match_reapers_own_files():
    """On a machine with REAPER: the recipe maps match the shipped JSFX's slider lines."""
    data = recipes.load_recipes()
    for fx, rel in _STOCK_FILES.items():
        path = _REAPER_EFFECTS / rel
        if not path.is_file():
            pytest.skip(f"{path} missing")
        text = path.read_text(encoding="utf-8", errors="replace")
        assert fx.lower() in text.lower()
        sliders = _sliders(text)
        for param, pe in data["plugins"][fx]["params"].items():
            lo, hi, label = sliders[pe["index"]]
            assert (pe["min"], pe["max"]) == (lo, hi), f"{fx}.{param}"
            assert pe["expect"] in label, f"{fx}.{param}: {label}"


def test_list_recipes_reports_jsfx_needs_and_unchecked_settings():
    rows = {r["name"]: r for r in recipes.list_recipes()}
    assert rows["tape_wobble"]["needs_orpheus_jsfx"] == ["Orpheus Tape Wobble"]
    assert rows["telephone"]["needs_orpheus_jsfx"] == []
    assert "RBJ Highpass/Lowpass Filters" in rows["telephone"]["not_yet_checked_live"]
    assert "ReaComp" not in rows["telephone"]["not_yet_checked_live"]  # live-calibrated map


# --------------------------------------------------------------------------- JSFX install
def test_install_jsfx_copies_then_keeps_quiet(resource):
    first = jsfx.install_jsfx()
    target = resource / "Effects" / "Orpheus" / "orpheus_tape_wobble.jsfx"
    assert first["installed"] == ["orpheus_tape_wobble.jsfx"] and target.is_file()
    assert target.read_bytes() == (jsfx.BUNDLED_DIR / "orpheus_tape_wobble.jsfx").read_bytes()
    assert jsfx.installed("Orpheus Tape Wobble")
    assert not any(p.suffix == ".json" for p in target.parent.iterdir())  # nothing else in Effects
    again = jsfx.install_jsfx()
    assert again["unchanged"] == ["orpheus_tape_wobble.jsfx"] and again["installed"] == []


def test_install_jsfx_updates_its_own_old_copy(resource):
    jsfx.install_jsfx()
    target = resource / "Effects" / "Orpheus" / "orpheus_tape_wobble.jsfx"
    old = b"desc:Orpheus Tape Wobble\n// an older Orpheus release\n"
    target.write_bytes(old)
    record = resource / "Scripts" / "orpheus" / "jsfx-installed.json"
    import hashlib
    import json

    record.write_text(json.dumps({"files": {target.name: hashlib.sha256(old).hexdigest()}}))
    got = jsfx.install_jsfx()
    assert got["updated"] == [target.name]
    assert target.read_bytes() == (jsfx.BUNDLED_DIR / target.name).read_bytes()


def test_install_jsfx_never_overwrites_the_owners_edit(resource):
    jsfx.install_jsfx()
    target = resource / "Effects" / "Orpheus" / "orpheus_tape_wobble.jsfx"
    mine = target.read_bytes() + b"\n// my tweak\n"
    target.write_bytes(mine)
    got = jsfx.install_jsfx()
    assert got["kept_yours"] == [target.name] and target.read_bytes() == mine
    assert any("kept as it is" in n for n in got["notes"])


def test_install_jsfx_needs_a_resource_folder(monkeypatch):
    monkeypatch.delenv(jsfx.RESOURCE_DIR_ENV)
    monkeypatch.setattr(jsfx, "find_reaper_resource_dir", lambda: None)
    with pytest.raises(FileNotFoundError, match="resource folder"):
        jsfx.install_jsfx()


# --------------------------------------------------------------------------- apply (fake)
def _named_handlers(project: FakeReaperProject) -> dict:
    """The fake bridge, with get_fx_params reporting each plug-in's real param names (the fake
    alone reports 'param0', 'param1', ...)."""
    handlers = make_handlers(project)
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


@pytest.fixture
def project():
    p = FakeReaperProject(tempo=120.0)
    p.tracks.append(FakeTrack(guid=p._next_guid(), name="Announcer"))
    return p


@pytest.fixture
def client(project, tmp_path):
    with FakeReaperBridge(tmp_path / "bridge", _named_handlers(project)):
        yield BridgeClient(bridge_dir=tmp_path / "bridge")


def test_apply_pa_announcement_adds_every_effect_in_order_and_sets_params(client, project):
    got = recipes.apply_recipe(client, "Announcer", "pa_announcement")
    assert got["applied"] is True and got["not_applied"] == []
    chain = project.resolve_track("Announcer").fx_chain
    assert [fx.name for fx in chain] == [
        "RBJ Highpass/Lowpass Filters", "ReaEQ", "Saturation",
        "Delay w/Tone Control", "Reverb (Zita-Rev1 port)"]
    assert chain[0].params[0] == pytest.approx(0.3)                    # 300 Hz on 0..1000
    assert chain[0].params[1] == pytest.approx((3500 - 1000) / 21000)  # 3.5 kHz on 1k..22k
    rows = {e["fx"]: e for e in got["effects"]}
    assert {p["param"] for p in rows["Reverb (Zita-Rev1 port)"]["params"]} == {
        "predelay", "decay", "damping", "mix"}
    assert any("not yet checked live" in n for n in got["notes"])


def test_apply_reuses_an_effect_already_on_the_track_and_says_so(client, project):
    client.call("add_fx_by_name", track="Announcer", name="ReaComp")
    got = recipes.apply_recipe(client, "Announcer", "telephone")
    comp = next(e for e in got["effects"] if e["fx"] == "ReaComp")
    assert comp["already_present"] is True and comp["fx_index"] == 0
    assert any("retuned that one" in n for n in got["notes"])
    assert len(project.resolve_track("Announcer").fx_chain) == 4


def test_apply_reports_a_param_whose_name_is_not_the_expected_one(project, tmp_path):
    with FakeReaperBridge(tmp_path / "plain", make_handlers(project)):  # names: param0, ...
        got = recipes.apply_recipe(BridgeClient(bridge_dir=tmp_path / "plain"), "Announcer",
                                   "station_hall")
    assert got["applied"] is False
    skipped = {(r["fx"], r["param"]) for r in got["not_applied"]}
    assert ("RBJ Highpass/Lowpass Filters", "low_cut") in skipped
    assert ("Reverb (Zita-Rev1 port)", "decay") in skipped
    assert all("expected" in r["reason"] for r in got["not_applied"])
    assert project.resolve_track("Announcer").fx_chain[0].params == {}  # nothing written


def test_apply_leaves_a_misnamed_effect_alone(client, project, tmp_path):
    """REAPER's name matching found some other plug-in: nothing is written to it."""
    client.call("add_fx_by_name", track="Announcer", name="Something Else")
    handlers = _named_handlers(project)
    handlers["add_fx_by_name"] = lambda p: {"track": "x", "fx_index": 0, "already_present": True}
    with FakeReaperBridge(tmp_path / "other", handlers):
        got = recipes.apply_recipe(BridgeClient(bridge_dir=tmp_path / "other"), "Announcer",
                                   "station_hall")
    reasons = [r["reason"] for r in got["not_applied"]]
    assert all("so its params were left alone" in r for r in reasons) and len(reasons) == 2
    assert project.resolve_track("Announcer").fx_chain[0].params == {}


def test_apply_tape_wobble_installs_the_jsfx_first(client, project, resource):
    got = recipes.apply_recipe(client, "Announcer", "tape_wobble")
    assert got["jsfx_install"]["installed"] == ["orpheus_tape_wobble.jsfx"]
    assert got["applied"] is True
    wobble = project.resolve_track("Announcer").fx_chain[0]
    # added by its path (REAPER hasn't indexed a fresh JSFX by desc), reported by its desc
    assert wobble.name == "JS: Orpheus Tape Wobble"
    assert wobble.params[0] == pytest.approx(9 / 50)            # wow depth, cents on 0..50
    assert wobble.params[1] == pytest.approx((0.6 - 0.2) / 3.8)  # wow rate on 0.2..4 Hz


def test_apply_says_when_the_jsfx_is_missing(client, project):
    got = recipes.apply_recipe(client, "Announcer", "tape_wobble", install_missing_jsfx=False)
    assert got["not_applied"][0]["fx"] == "Orpheus Tape Wobble"
    assert "install_orpheus_jsfx" in got["not_applied"][0]["reason"]
    names = [fx.name for fx in project.resolve_track("Announcer").fx_chain]
    assert names == ["Saturation", "RBJ Highpass/Lowpass Filters"]  # the rest still applied


def test_apply_takes_adjustments_and_reports_bad_ones(client, project):
    got = recipes.apply_recipe(
        client, "Announcer", "station_hall",
        adjust={"Reverb (Zita-Rev1 port)": {"mix": 0.2, "colour": 3}, "ReaEQ": {"gain": 1}})
    verb = next(e for e in got["effects"] if e["fx"] == "Reverb (Zita-Rev1 port)")
    assert {"param": "mix", "value": 0.2} in [{k: p[k] for k in ("param", "value")}
                                              for p in verb["params"]]
    bad = {(r["fx"], r.get("param")) for r in got["not_applied"]}
    assert bad == {("ReaEQ", None), ("Reverb (Zita-Rev1 port)", "colour")}


def test_apply_names_an_unknown_recipe(client):
    with pytest.raises(ValueError, match="unknown effect recipe 'underwater'"):
        recipes.apply_recipe(client, "Announcer", "underwater")


def test_apply_reports_an_effect_reaper_cannot_add(project, tmp_path):
    handlers = _named_handlers(project)
    plain_add = handlers["add_fx_by_name"]

    def add(p):
        if p["name"] == "Delay w/Tone Control":
            raise ValueError("could not add fx: Delay w/Tone Control")
        return plain_add(p)

    handlers["add_fx_by_name"] = add
    with FakeReaperBridge(tmp_path / "b", handlers):
        got = recipes.apply_recipe(BridgeClient(bridge_dir=tmp_path / "b"), "Announcer",
                                   "pa_announcement")
    assert [r["fx"] for r in got["not_applied"]] == ["Delay w/Tone Control"]
    assert "couldn't add it" in got["not_applied"][0]["reason"]
    assert len(got["effects"]) == 4


# --------------------------------------------------------------------------- MCP tools
@pytest.fixture
def mcp_client(project, tmp_path, monkeypatch):
    monkeypatch.setattr("orpheus_mcp.bridge.client.DEFAULT_BRIDGE_DIR", tmp_path / "mcp")
    mcp = FastMCP(name="OrpheusRecipeTest")
    register_tools(mcp, profile="default")
    with FakeReaperBridge(tmp_path / "mcp", _named_handlers(project)):
        yield Client(mcp)


async def test_recipe_tools_over_mcp(mcp_client, project, resource):
    async with mcp_client as c:
        listed = await c.call_tool("list_effect_recipes", {})
        applied = await c.call_tool("apply_effect_recipe",
                                    {"track": "Announcer", "recipe": "lofi_radio"})
        installed = await c.call_tool("install_orpheus_jsfx", {})
    assert {r["name"] for r in listed.data["recipes"]} >= REQUIRED
    assert applied.data["applied"] is True and len(applied.data["effects"]) == 5
    assert installed.data["unchanged"] == ["orpheus_tape_wobble.jsfx"]


async def test_recipe_tool_annotations(mcp_client):
    async with mcp_client as c:
        tools = {t.name: t for t in await c.list_tools()}
    assert tools["list_effect_recipes"].annotations.readOnlyHint is True
    assert tools["apply_effect_recipe"].annotations.destructiveHint is True
    assert tools["install_orpheus_jsfx"].annotations.destructiveHint is True
    assert tools["find_instrument"].annotations.readOnlyHint is True
    assert tools["fetch_instrument"].annotations.destructiveHint is True
    assert tools["load_library_instrument"].annotations.destructiveHint is True


# --------------------------------------------------------------------------- dial-in


def _displaying(project: FakeReaperProject, show) -> dict:
    """The named fake, with each param's value shown as the plug-in would: ``show(fx_name,
    index, normalized)`` returns the display text."""
    handlers = _named_handlers(project)
    named = handlers["get_fx_params"]

    def get_fx_params(p):
        res = named(p)
        for row in res["params"]:
            row["formatted"] = show(res["fx_name"], row["index"], row["value"])
        return res

    handlers["get_fx_params"] = get_fx_params
    return handlers


def test_shown_number_reads_plugin_displays():
    assert recipes.shown_number("-9.0 dB") == -9.0
    assert recipes.shown_number("316.7") == 316.7
    assert recipes.shown_number("+4.6") == 4.6
    assert recipes.shown_number("-inf") == float("-inf")
    assert recipes.shown_number("ON") is None and recipes.shown_number(None) is None


def test_a_wrong_map_is_corrected_from_what_the_plugin_shows(project, tmp_path):
    """Live, 2026-10-27: Delay w/Tone Control's feedback map gave +4.6 dB for -9 dB, a runaway
    echo. The plug-in here shows feedback on -6..+6 dB and length on 0..4000 ms, unlike the map;
    dialing in lands on the recipe's values anyway."""
    def show(fx, index, n):
        if fx == "Delay w/Tone Control" and index == 1:
            return f"{-6 + 12 * n:.1f}"            # feedback, dB
        if fx == "Delay w/Tone Control" and index == 0:
            return f"{4000 * n:.1f}"               # length, ms
        return None

    with FakeReaperBridge(tmp_path / "d", _displaying(project, show)):
        got = recipes.apply_recipe(BridgeClient(bridge_dir=tmp_path / "d"), "Announcer",
                                   "pa_announcement",
                                   adjust={"Delay w/Tone Control": {"feedback": -3}})
    slap = next(e for e in got["effects"] if e["fx"] == "Delay w/Tone Control")
    rows = {r["param"]: r for r in slap["params"]}
    assert rows["length"]["matched"] and abs(float(rows["length"]["shown"]) - 120) <= 1.2
    assert rows["feedback"]["matched"] and abs(float(rows["feedback"]["shown"]) + 3) <= 0.3
    assert rows["length"]["live_verified"] is True
    fx = project.resolve_track("Announcer").fx_chain[3]
    assert -6 + 12 * fx.params[1] == pytest.approx(-3, abs=0.3)   # what REAPER really holds


def test_a_value_the_plugin_cannot_reach_is_reported(project, tmp_path):
    def show(fx, index, n):
        return f"{-6 + 12 * n:.1f}" if fx == "Delay w/Tone Control" and index == 1 else None

    with FakeReaperBridge(tmp_path / "r", _displaying(project, show)):
        got = recipes.apply_recipe(BridgeClient(bridge_dir=tmp_path / "r"), "Announcer",
                                   "pa_announcement")   # feedback -30 dB, below this -6 floor
    miss = [r for r in got["not_applied"] if r.get("param") == "feedback"]
    assert miss and "nearest it would go" in miss[0]["reason"]


def test_a_compressor_ratio_is_dialed_in_against_its_display(project, tmp_path):
    """Live 2026-10-28: ReaComp's ratio slider isn't linear, so the linear 1..20 map put the
    intimate_vocal compressor at 11.4:1 for 3:1. Ratios marked "dial" are set by the display."""
    def show(fx, index, n):
        if fx == "ReaComp" and index == 1:
            return f"{1 + 19 * n ** 0.25:.1f}"   # a non-linear taper, like REAPER's
        return None

    with FakeReaperBridge(tmp_path / "rc", _displaying(project, show)):
        got = recipes.apply_recipe(BridgeClient(bridge_dir=tmp_path / "rc"), "Announcer",
                                   "intimate_vocal")
    comp = next(e for e in got["effects"] if e["fx"] == "ReaComp")
    ratio = next(p for p in comp["params"] if p["param"] == "ratio")
    assert ratio["matched"] and abs(float(ratio["shown"]) - 3.0) <= 0.1
