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


def test_pa_announcement_is_band_limited_with_slap_and_a_big_space():
    chain = {s["fx"]: s["params"] for s in recipes.load_recipes()["recipes"]["pa_announcement"]
             ["chain"]}
    band = chain["RBJ Highpass/Lowpass Filters"]
    assert band == {"low_cut": 300, "high_cut": 3500}
    assert "Saturation" in chain and chain["ReaDelay"]["time"] < 150
    assert chain["Delay w/Tone Control"]["length"] > 250
    assert "Reverb (Zita-Rev1 port)" in chain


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
        "RBJ Highpass/Lowpass Filters", "ReaEQ", "Saturation", "ReaDelay",
        "Delay w/Tone Control", "Reverb (Zita-Rev1 port)"]
    assert chain[0].params[0] == pytest.approx(0.3)                    # 300 Hz on 0..1000
    assert chain[0].params[1] == pytest.approx((3500 - 1000) / 21000)  # 3.5 kHz on 1k..22k
    assert chain[3].params[3] == pytest.approx(95 / 3000)               # ReaDelay tap-1 time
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
    assert len(got["effects"]) == 5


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
