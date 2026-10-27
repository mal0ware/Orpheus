"""Pin the instrument library: write data/instrument_library.json. Run by a maintainer:

    uv run --no-sync python scripts/pin_instrument_library.py            # write the manifest
    uv run --no-sync python scripts/pin_instrument_library.py --dry-run  # report only

No audio is downloaded. For each instrument the script reads GitHub's tree API at the pinned
commit (``gh api``) for every file's size and git blob SHA-1, and downloads only the small text
files: the SFZ (to work out which samples its chosen layer plays) and the licence/readme files,
each checked against its blob SHA-1. Users' fetches verify every file against these pins.

Licences were read by hand at these commits (2026-10-27); only CC0 sources are pinned.
"""

from __future__ import annotations

import json
import posixpath
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from orpheus_mcp.library import (  # noqa: E402
    SCHEMA_VERSION,
    git_blob_sha1,
    layer_samples,
    layer_summary,
)
from orpheus_mcp.soundpack import _http_get, raw_url  # noqa: E402

VCSL = ("sgossner/VCSL", "dfcf4a4918771eee884b96ad4493de82ef84daf6")  # the 'sfz' branch
VSCO = ("sgossner/VSCO-2-CE", "6dd651d55dde97fd4028699be9d4481f26917891")  # the 'SFZ' branch
CELLO = ("sfzinstruments/karoryfer-bigcat.cello", "6fd75fbfc1dbb3109bf26220ba1adea46188a18b")

VCSL_LICENSE = {
    "license": "CC0-1.0",
    "license_note": "Versilian Community Sample Library, Versilian Studios LLC: CC0 1.0, as "
                    "README.md states at this commit (the repo's master branch also carries the "
                    "CC0 LICENSE file).",
    "extra": ["README.md"],
}
VSCO_LICENSE = {
    "license": "CC0-1.0",
    "license_note": "VSCO 2 Community Edition, Versilian Studios LLC: CC0 1.0 (LICENSE). Its "
                    "Readme.txt asks, without requiring it, for credit to Versilian Studios / "
                    "Sam Gossner and that the samples not be sold as they are.",
    "extra": ["LICENSE", "Readme.txt"],
}
FREEPATS_LICENSE = {
    "license": "CC0-1.0",
    "license_note": "FreePats (freepats.zenvoid.org): CC0 1.0 public domain dedication.",
}

PINS: list[dict] = [
    {
        "id": "glockenspiel", "name": "Glockenspiel (VSCO 2 CE)", "role": "mallets",
        "tags": ["glockenspiel", "glock", "orchestra bells", "bells", "mallet", "sparkle",
                 "twinkle", "bright", "chromatic percussion"],
        "similar_to": ["celesta", "music box", "toy piano"],
        "repo": VSCO[0], "commit": VSCO[1], "sfz": "Glockenspiel.sfz",
        "velocity": 100, "one_shot": True, **VSCO_LICENSE,
    },
    {
        "id": "vibraphone", "name": "Vibraphone, soft mallets (VCSL)", "role": "mallets",
        "tags": ["vibraphone", "vibes", "mallet", "soft mallets", "warm", "jazz", "dreamy",
                 "chromatic percussion"],
        "similar_to": ["celesta", "electric piano", "rhodes"],
        "repo": VCSL[0], "commit": VCSL[1],
        "sfz": "Idiophones/Struck Idiophones/Vibraphone - Soft Mallets.sfz",
        "velocity": 100, "one_shot": True, **VCSL_LICENSE,
    },
    {
        "id": "tubular_bells", "name": "Tubular Bells (FreePats, from VCSL, 2024-11-30)",
        "role": "bells",
        "tags": ["tubular bells", "chimes", "orchestral chimes", "bells", "church bells",
                 "station bell", "chromatic percussion"],
        "similar_to": ["bell", "carillon"],
        "repo": "freepats/tubular-bells1", "commit": "7809b71545dab785a424280c67642a4b8c7b1cdd",
        "sfz": "TubularBells 20241130.sfz",
        "velocity": 100, "one_shot": True, "extra": ["LICENSE.txt", "README.txt"],
        **FREEPATS_LICENSE,
    },
    {
        "id": "wind_chimes", "name": "Mark Tree wind chimes (VCSL)", "role": "fx",
        "tags": ["wind chimes", "mark tree", "bar chimes", "chimes", "shimmer", "sparkle",
                 "glissando", "fairy dust", "transition", "magic"],
        "similar_to": ["bell tree"],
        "repo": VCSL[0], "commit": VCSL[1],
        "sfz": "Idiophones/Struck Idiophones/Mark Trees.sfz",
        "velocity": 100, "one_shot": True, **VCSL_LICENSE,
        "notes": ["Six gestures, not a scale: C4 up, C#4 down, D4 fast up, D#4 random, E4 slow "
                  "up, F4 slow down."],
    },
    {
        "id": "kalimba", "name": "Kalimba, Kenya (VCSL)", "role": "plucked",
        "tags": ["kalimba", "mbira", "thumb piano", "plucked", "african", "gentle"],
        "similar_to": ["music box", "toy piano"],
        "repo": VCSL[0], "commit": VCSL[1],
        "sfz": "Idiophones/Plucked Idiophones/Kalimba, Kenya.sfz",
        "velocity": 100, "one_shot": True, **VCSL_LICENSE,
    },
    {
        "id": "harp", "name": "Concert Harp (VSCO 2 CE)", "role": "harp",
        "tags": ["harp", "concert harp", "pedal harp", "plucked", "orchestral", "glissando",
                 "arpeggio"],
        "similar_to": ["lyre", "zither"],
        "repo": VSCO[0], "commit": VSCO[1], "sfz": "Harp.sfz",
        "velocity": 100, "one_shot": True, **VSCO_LICENSE,
    },
    {
        "id": "marimba", "name": "Marimba (VSCO 2 CE)", "role": "mallets",
        "tags": ["marimba", "mallet", "wooden", "warm", "chromatic percussion"],
        "similar_to": ["balafon"],
        "repo": VSCO[0], "commit": VSCO[1], "sfz": "Marimba.sfz",
        "velocity": 100, "one_shot": True, **VSCO_LICENSE,
    },
    {
        "id": "xylophone", "name": "Xylophone (VSCO 2 CE)", "role": "mallets",
        "tags": ["xylophone", "mallet", "wooden", "bright", "playful", "chromatic percussion"],
        "similar_to": ["toy piano"],
        "repo": VSCO[0], "commit": VSCO[1], "sfz": "Xylophone.sfz",
        "velocity": 100, "one_shot": True, **VSCO_LICENSE,
    },
    {
        "id": "cello", "name": "Solo Cello, sustain (Karoryfer x bigcat)", "role": "cello",
        "tags": ["cello", "solo cello", "violoncello", "bowed", "arco", "strings",
                 "solo strings", "yearning", "melancholy"],
        "similar_to": ["viola", "string ensemble"],
        "repo": CELLO[0], "commit": CELLO[1], "sfz": "Programs/vc_arco_sus_map.sfz",
        "velocity": 80, "note_range": [24, 83], "key_shift": 12, "one_shot": False,
        "extra": ["LICENSE", "readme.txt"],
        "license": "CC0-1.0",
        "license_note": "Karoryfer Lecolds and bigcat instruments, performed by Kamila "
                        "Borowiak: CC0 1.0 (LICENSE); readme.txt: royalty-free, open source.",
        "notes": [
            "The plain sustain map, mezzo-forte layer, first round robin; the bank's legato, "
            "vibrato and marcato scripting needs sforzando and isn't used.",
            "The SFZ maps its lowest sample (named C1) to MIDI 24, an octave below a cello's "
            "low C (MIDI 36), so Orpheus moves its zones up an octave. Check the first note by "
            "ear.",
        ],
    },
    {
        "id": "solo_violin", "name": "Solo Violin, vibrato (VSCO 2 CE)", "role": "violin",
        "tags": ["violin", "solo violin", "fiddle", "bowed", "strings", "solo strings",
                 "vibrato", "yearning"],
        "similar_to": ["viola"],
        "repo": VSCO[0], "commit": VSCO[1], "sfz": "SViolinVib.sfz",
        "velocity": 100, "one_shot": False, **VSCO_LICENSE,
    },
    {
        "id": "violin_section", "name": "Violin Section, sustain vibrato (VSCO 2 CE)",
        "role": "strings",
        "tags": ["violins", "violin section", "string section", "string ensemble", "strings",
                 "orchestral strings", "ensemble", "bowed", "sustain", "pad", "lush"],
        "similar_to": ["string pad", "orchestra"],
        "repo": VSCO[0], "commit": VSCO[1], "sfz": "ViolinEnsSusVib.sfz",
        "velocity": 100, "one_shot": False, **VSCO_LICENSE,
    },
    {
        "id": "viola_section", "name": "Viola Section, sustain vibrato (VSCO 2 CE)",
        "role": "strings_mid",
        "tags": ["violas", "viola section", "string section", "string ensemble", "strings",
                 "orchestral strings", "ensemble", "bowed", "sustain", "pad"],
        "similar_to": ["string pad", "orchestra"],
        "repo": VSCO[0], "commit": VSCO[1], "sfz": "ViolaEnsSusVib.sfz",
        "velocity": 100, "one_shot": False, **VSCO_LICENSE,
    },
    {
        "id": "cello_section", "name": "Cello Section, sustain vibrato (VSCO 2 CE)",
        "role": "strings_low",
        "tags": ["cellos", "cello section", "string section", "string ensemble", "strings",
                 "orchestral strings", "ensemble", "bowed", "sustain", "low strings", "warm"],
        "similar_to": ["string pad", "orchestra", "cello"],
        "repo": VSCO[0], "commit": VSCO[1], "sfz": "CelloEnsSusVib.sfz",
        "velocity": 100, "one_shot": False, **VSCO_LICENSE,
    },
    {
        "id": "soft_upright_piano",
        "name": "Upright Piano KW, soft layer (FreePats, 2022-02-21)", "role": "soft_keys",
        "tags": ["piano", "soft piano", "upright piano", "quiet piano", "intimate", "gentle",
                 "acoustic piano"],
        "similar_to": ["felt piano", "una corda", "muted piano"],
        "repo": "freepats/upright-piano-KW", "commit": "570f6c60ed2eff67accad3b85d5b452e57a3ad28",
        "sfz": "UprightPianoKW-20220221.sfz",
        "velocity": 40, "one_shot": False, "extra": ["LICENSE", "README.md"],
        **FREEPATS_LICENSE,
        "notes": ["The soft velocity layer of the sound pack's upright: a softer, darker tone. "
                  "Not a felt piano; no CC0 felt piano was found."],
    },
    {
        "id": "old_piano", "name": "Old Piano FB, honky-tonk (FreePats, 2020-04-01)",
        "role": "keys_character",
        "tags": ["old piano", "honky-tonk", "honky tonk", "player piano", "vintage piano",
                 "saloon", "station piano", "public piano", "piano"],
        "similar_to": ["detuned piano", "tack piano", "out of tune piano"],
        "repo": "freepats/old-piano-FB", "commit": "9707673c65d8a52d7b374af807384005564a89f2",
        "sfz": "PianoFB 20200401.sfz",
        "velocity": 100, "one_shot": False, "extra": ["LICENSE.txt", "README.txt"],
        **FREEPATS_LICENSE,
    },
    {
        "id": "glass", "name": "Glasses of Water (FreePats, 2019-12-27)", "role": "bells",
        "tags": ["glass", "glasses", "water glasses", "glassy", "bell-like", "delicate",
                 "twinkle", "struck glass"],
        "similar_to": ["music box", "celesta", "glass harmonica"],
        "repo": "freepats/glass", "commit": "8b2fd2c0dfc334b6c16eaac418c8e73020be1105",
        "sfz": "Glass-20191227.sfz",
        "velocity": 100, "one_shot": True, "extra": ["LICENSE", "README.md"],
        **FREEPATS_LICENSE,
    },
]

UNAVAILABLE = [
    {"want": "celesta",
     "nearest": ["glockenspiel", "vibraphone", "glass"],
     "checked": "VCSL, VSCO 2 CE and FreePats have no celesta; the sfzinstruments Discord GM "
                "bank's celesta is an empty placeholder."},
    {"want": "music box", "nearest": ["glass", "kalimba", "glockenspiel"],
     "checked": "No CC0 SFZ music box on GitHub; benjamindehli/4-track-music-box is GPL-3.0 "
                "Decent Sampler, so not used."},
    {"want": "toy piano", "nearest": ["xylophone", "glockenspiel", "old_piano"],
     "checked": "benjamindehli/4-track-toy-piano is GPL-3.0 Decent Sampler, so not used; no CC0 "
                "SFZ toy piano found."},
    {"want": "felt piano", "nearest": ["soft_upright_piano"],
     "checked": "No CC0 felt piano found."},
]


def _tree(repo: str, commit: str) -> dict[str, tuple[str, int]]:
    out = subprocess.run(
        ["gh", "api", f"repos/{repo}/git/trees/{commit}?recursive=1"],
        capture_output=True, encoding="utf-8", check=True,
    ).stdout
    data = json.loads(out)
    if data.get("truncated"):
        raise SystemExit(f"{repo}@{commit}: tree listing truncated")
    return {e["path"]: (e["sha"], int(e["size"])) for e in data["tree"] if e["type"] == "blob"}


def _text(repo: str, commit: str, path: str, tree: dict) -> str:
    data = _http_get(raw_url(repo, commit, path))
    if git_blob_sha1(data) != tree[path][0]:
        raise SystemExit(f"{repo}:{path}: git blob hash mismatch")
    return data.decode("utf-8", errors="replace")


def pin_one(pin: dict) -> dict:
    repo, commit = pin["repo"], pin["commit"]
    tree = _tree(repo, commit)
    sfz_text = _text(repo, commit, pin["sfz"], tree)
    for extra in pin["extra"]:
        _text(repo, commit, extra, tree)  # read and hash-checked like the SFZ
    sfz_dir = posixpath.dirname(pin["sfz"])
    samples = []
    for rel in layer_samples(sfz_text, pin):
        path = posixpath.normpath(posixpath.join(sfz_dir, rel))
        if path not in tree:
            raise SystemExit(f"{repo}:{pin['sfz']} plays {rel!r}, which is not at {commit}")
        samples.append(path)
    files = [{"path": p, "size": tree[p][1], "git_sha1": tree[p][0]}
             for p in [pin["sfz"], *pin["extra"], *samples]]
    entry = {k: v for k, v in pin.items() if k != "extra"}
    entry.update(layer_summary(sfz_text, pin))
    entry["size_bytes"] = sum(f["size"] for f in files)
    entry["files"] = files
    return entry


def main(argv: list[str]) -> None:
    dry = "--dry-run" in argv
    instruments = []
    for pin in PINS:
        entry = pin_one(pin)
        instruments.append(entry)
        print(f"{entry['id']}: {len(entry['files'])} files, {entry['size_bytes'] / 1e6:.1f} MB, "
              f"{entry['zones']} zones over {entry['notes_covered']}, SFZ volume "
              f"{entry['sfz_volume_db']}, max detune {entry['max_detune_cents']} cents",
              flush=True)
    if dry:
        return
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "description": "Public-domain sample instruments Orpheus can fetch when the owner says "
                       "yes. Every file is pinned by size and git blob SHA-1 at a fixed commit "
                       "(written by scripts/pin_instrument_library.py from GitHub's tree API).",
        "pinned": "2026-10-27",
        "instruments": instruments,
        "unavailable": UNAVAILABLE,
    }
    out = REPO / "data" / "instrument_library.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
