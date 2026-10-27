"""``recipes`` category (spec 2026-10-27 §5): named effect chains built from REAPER's own
plug-ins and Orpheus's own JSFX. Thin wrappers over ``orpheus_mcp.recipes`` and
``orpheus_mcp.jsfx``."""

from __future__ import annotations

from fastmcp import FastMCP

from orpheus_mcp.bridge import BridgeClient

_RO = {"readOnlyHint": True}
_DESTRUCTIVE = {"destructiveHint": True}


def register(mcp: FastMCP, *, include_stubs: bool = False) -> None:  # noqa: ARG001
    @mcp.tool(annotations=_RO)
    def list_effect_recipes() -> dict:
        """The named effect recipes apply_effect_recipe can put on a track: pa_announcement,
        telephone, station_hall, tape_wobble, lofi_radio, distant, intimate_vocal. Each has
        a description, what it's for, its effects in order, any Orpheus JSFX it needs, and the
        effects whose settings aren't checked live yet. Read-only."""
        from orpheus_mcp import recipes

        return {"recipes": recipes.list_recipes()}

    @mcp.tool(annotations=_DESTRUCTIVE)
    def apply_effect_recipe(
        track: str, recipe: str, adjust: dict[str, dict[str, float]] | None = None
    ) -> dict:
        """Put an effect recipe (see list_effect_recipes) on `track`: adds its effects in order
        and sets their params in real units. An effect of the same name already on the track is
        reused and retuned, not doubled. `adjust` overrides values per effect, e.g.
        {"Reverb (Zita-Rev1 port)": {"mix": 0.2, "decay": 4}}. Installs Orpheus's own JSFX into
        REAPER's Effects/Orpheus folder first if the recipe needs one that's missing. Returns
        every effect added and every param set, and `not_applied`: each effect or param that
        couldn't be done, with the reason; tell the owner about those."""
        from orpheus_mcp import recipes

        return recipes.apply_recipe(BridgeClient(), track, recipe, adjust=adjust)

    @mcp.tool(annotations=_DESTRUCTIVE)
    def install_orpheus_jsfx() -> dict:
        """Copy Orpheus's own JSFX effects (MIT; today: Orpheus Tape Wobble, tape wow and
        flutter) into REAPER's resource folder under Effects/Orpheus. Safe to run again: a file
        the owner changed is kept and reported, never overwritten. REAPER may need its FX
        browser refreshed (F5) to list a new one."""
        from orpheus_mcp import jsfx

        return jsfx.install_jsfx()
