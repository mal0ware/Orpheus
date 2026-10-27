# src/orpheus_mcp/recipes.py
"""Effect recipes: named chains of REAPER effects with starting settings (spec 2026-10-27 §5).

``data/effect_recipes.json`` lists each recipe as steps: an effect to add by name and params to
set in their native units (Hz, dB, ms, ...). A step's params go through a param map: the
live-calibrated ``data/fx_param_maps.json`` for the stock plug-ins it covers, or the recipe
file's own ``plugins`` maps for the stock JSFX it doesn't and for Orpheus's own JSFX
(``orpheus_mcp.jsfx``). Applying is careful and honest: every effect added and every param set
comes back, and anything that couldn't be done (an effect REAPER couldn't add or added under
another name, a param whose name at that index isn't the one expected, a missing Orpheus JSFX)
is listed in ``not_applied`` instead of being skipped quietly.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from orpheus_mcp import jsfx
from orpheus_mcp.bridge import BridgeError
from orpheus_mcp.tools.mix import load_param_maps, to_normalized

SCHEMA_VERSION = 1


def recipes_path() -> Path:
    package_path = Path(__file__).resolve().parent / "data" / "effect_recipes.json"
    if package_path.is_file():
        return package_path
    return Path(__file__).resolve().parents[2] / "data" / "effect_recipes.json"


def load_recipes(path: Path | None = None) -> dict:
    p = Path(path) if path is not None else recipes_path()
    data = json.loads(p.read_text(encoding="utf-8"))
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{p}: unsupported schema_version {data.get('schema_version')!r}")
    return data


def _stock_maps() -> dict[str, Any]:
    return {k: v for k, v in load_param_maps().items() if not k.startswith("_")}


def plugin_map(fx: str, recipes: dict, stock: dict | None = None) -> dict | None:
    """The param map for effect ``fx``: the calibrated stock map if it has one, else the recipe
    file's own."""
    stock = stock if stock is not None else _stock_maps()
    return stock.get(fx) or recipes.get("plugins", {}).get(fx)


def _needs_jsfx(fx: str, recipes: dict) -> bool:
    return bool(recipes.get("plugins", {}).get(fx, {}).get("orpheus_jsfx"))


def list_recipes(recipes: dict | None = None) -> list[dict]:
    recipes = recipes if recipes is not None else load_recipes()
    stock = _stock_maps()
    out = []
    for name, r in recipes["recipes"].items():
        effects = [s["fx"] for s in r["chain"]]
        unverified = sorted({
            s["fx"] for s in r["chain"]
            if any(not (plugin_map(s["fx"], recipes, stock) or {}).get("params", {})
                   .get(p, {}).get("live_verified", False) for p in s["params"])
        })
        out.append({
            "name": name,
            "description": r["description"],
            "use_for": list(r.get("use_for", [])),
            "effects": effects,
            "needs_orpheus_jsfx": sorted({fx for fx in effects if _needs_jsfx(fx, recipes)}),
            "not_yet_checked_live": unverified,
        })
    return out


def _merge_adjust(chain: list[dict], adjust: dict[str, dict[str, float]] | None,
                  not_applied: list[dict]) -> list[dict]:
    steps = [{"fx": s["fx"], "params": dict(s["params"])} for s in chain]
    for fx, params in (adjust or {}).items():
        step = next((s for s in steps if s["fx"] == fx), None)
        if step is None:
            not_applied.append({"fx": fx, "reason": "adjust names an effect this recipe "
                                f"doesn't use (it uses: {', '.join(s['fx'] for s in steps)})"})
            continue
        step["params"].update(params)
    return steps


def apply_recipe(
    bridge,
    track: str,
    name: str,
    *,
    adjust: dict[str, dict[str, float]] | None = None,
    recipes: dict | None = None,
    install_missing_jsfx: bool = True,
    resource: Path | None = None,
) -> dict:
    """Add recipe ``name``'s effects to ``track`` in order and set their params. ``adjust``
    overrides a step's values: ``{"Reverb (Zita-Rev1 port)": {"mix": 0.2}}``. Orpheus JSFX the
    recipe needs are installed first when missing (never overwriting the owner's edits), unless
    ``install_missing_jsfx`` is False. Returns ``effects`` (each added or reused effect with the
    params written), ``not_applied`` (each step or param that wasn't, and why), ``applied``
    (nothing was left out) and ``notes``."""
    recipes = recipes if recipes is not None else load_recipes()
    recipe = recipes["recipes"].get(name)
    if recipe is None:
        raise ValueError(f"unknown effect recipe {name!r} (have: {', '.join(recipes['recipes'])})")
    stock = _stock_maps()
    not_applied: list[dict] = []
    notes: list[str] = []
    effects: list[dict] = []
    steps = _merge_adjust(recipe["chain"], adjust, not_applied)
    result: dict[str, Any] = {"recipe": name, "track": track}

    wanted = sorted({s["fx"] for s in steps if _needs_jsfx(s["fx"], recipes)})
    missing = [fx for fx in wanted if not jsfx.installed(fx, resource)]
    if missing and install_missing_jsfx:
        try:
            result["jsfx_install"] = jsfx.install_jsfx(resource)
        except FileNotFoundError as exc:
            notes.append(str(exc))

    for step in steps:
        fx = step["fx"]
        entry = plugin_map(fx, recipes, stock)
        if entry is None:
            not_applied.append({"fx": fx, "reason": "no param map for this effect"})
            continue
        if entry.get("orpheus_jsfx") and not jsfx.installed(fx, resource):
            not_applied.append({"fx": fx, "reason": "Orpheus's JSFX isn't installed in REAPER's "
                                "Effects/Orpheus folder: run install_orpheus_jsfx"})
            continue
        try:
            add_as = jsfx.add_name(fx) if entry.get("orpheus_jsfx") else fx
            added = bridge.call("add_fx_by_name", track=track, name=add_as)
            info = bridge.call("get_fx_params", track=track, fx_index=added["fx_index"])
        except BridgeError as exc:
            not_applied.append({"fx": fx, "reason": f"REAPER couldn't add it: {exc}"})
            continue
        index = int(added["fx_index"])
        reported = str(info.get("fx_name", ""))
        row: dict[str, Any] = {"fx": fx, "fx_name": reported, "fx_index": index,
                               "already_present": bool(added.get("already_present")),
                               "params": []}
        effects.append(row)
        if fx.lower() not in reported.lower():
            not_applied.append({"fx": fx, "reason": f"REAPER put {reported!r} in slot "
                                f"{index + 1}, not {fx!r}, so its params were left alone"})
            continue
        if row["already_present"]:
            notes.append(f"{fx!r} was already on the track (slot {index + 1}): the recipe "
                         f"retuned that one instead of adding a second.")
        live_names = {int(p.get("index", -1)): str(p.get("name", ""))
                      for p in info.get("params", [])}
        for param, value in step["params"].items():
            pe = entry.get("params", {}).get(param)
            if pe is None:
                not_applied.append({"fx": fx, "param": param, "value": value,
                                    "reason": "not in this effect's param map"})
                continue
            expect = pe.get("expect")
            got = live_names.get(int(pe["index"]))
            if expect and (got is None or expect.lower() not in got.lower()):
                not_applied.append({"fx": fx, "param": param, "value": value,
                                    "reason": f"param {pe['index']} is {got!r} in REAPER, "
                                              f"expected {expect!r}: not written"})
                continue
            normalized = to_normalized(float(value), pe)
            try:
                bridge.call("set_fx_param", track=track, fx_index=index,
                            param_index=int(pe["index"]), value=normalized)
            except BridgeError as exc:
                not_applied.append({"fx": fx, "param": param, "value": value,
                                    "reason": f"REAPER refused it: {exc}"})
                continue
            row["params"].append({"param": param, "value": value, "unit": pe.get("unit"),
                                  "index": int(pe["index"]), "normalized": round(normalized, 6),
                                  "live_verified": bool(pe.get("live_verified", False))})

    unverified = sorted({e["fx"] for e in effects
                         if any(not p["live_verified"] for p in e["params"])})
    if unverified:
        notes.append("Set from slider ranges read from the plug-in files, not yet checked live: "
                     f"{', '.join(unverified)}. Listen, and adjust by ear.")
    if effects:
        notes.append("These are separate changes in REAPER, not one undo step: to back the "
                     "recipe out, remove the effects it added.")
    result.update(effects=effects, not_applied=not_applied, applied=not not_applied, notes=notes)
    return result
