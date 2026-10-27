# tests/test_library.py
"""The instrument library: a pinned manifest, verified fetches, one-layer RS5k zones, search.

No network: ``fetch`` is injected and serves bytes a test-local manifest pins. The real
manifest is checked for shape, licence and completeness against the pinned SFZ texts in
``tests/fixtures/sfz/library`` (CC0 text, no samples).
"""
from __future__ import annotations

import posixpath
import re
from pathlib import Path

import pytest

from orpheus_mcp import library
from orpheus_mcp.sfz import parse_sfz

FIX = Path(__file__).resolve().parent / "fixtures" / "sfz" / "library"


@pytest.fixture(autouse=True)
def _empty_library(tmp_path_factory, monkeypatch):
    """A real ~/.orpheus/library on the dev machine never leaks into these tests."""
    monkeypatch.setenv(library.LIBRARY_DIR_ENV, str(tmp_path_factory.mktemp("library")))


# --------------------------------------------------------------------------- real manifest
def test_real_manifest_is_cc0_pinned_and_complete():
    m = library.load_manifest()
    ids = [i["id"] for i in m["instruments"]]
    assert len(ids) == len(set(ids)) >= 12
    for inst in m["instruments"]:
        assert inst["license"] == "CC0-1.0", inst["id"]
        assert re.fullmatch(r"[\w.-]+/[\w.-]+", inst["repo"])
        assert re.fullmatch(r"[0-9a-f]{40}", inst["commit"])  # a commit, never a branch
        paths = [f["path"] for f in inst["files"]]
        assert inst["sfz"] in paths and len(paths) == len(set(paths))
        assert any(re.match(r"(LICENSE|README|Readme|readme)", Path(p).name) for p in paths)
        for f in inst["files"]:
            assert re.fullmatch(r"[0-9a-f]{40}", f["git_sha1"]) and f["size"] > 0
            assert ".." not in Path(f["path"]).parts and not f["path"].startswith("/")
        assert inst["size_bytes"] == library.instrument_size(inst)
        assert inst["role"] and inst["tags"] and inst["zones"] > 0


@pytest.mark.parametrize("inst", library.load_manifest()["instruments"], ids=lambda i: i["id"])
def test_real_manifest_pins_every_sample_its_sfz_needs(inst):
    raw = (FIX / f"{inst['id']}.sfz").read_bytes().replace(b"\r\n", b"\n")
    sfz_pin = next(f for f in inst["files"] if f["path"] == inst["sfz"])
    assert library.git_blob_sha1(raw) == sfz_pin["git_sha1"]  # the fixture IS the pinned SFZ
    text = raw.decode("utf-8")
    sfz_dir = posixpath.dirname(inst["sfz"])
    pinned = {f["path"] for f in inst["files"]}
    needed = {posixpath.normpath(posixpath.join(sfz_dir, s))
              for s in library.layer_samples(text, inst)}
    assert needed and needed <= pinned
    summary = library.layer_summary(text, inst)
    for key in ("zones", "notes_covered", "sfz_volume_db", "max_detune_cents"):
        assert inst[key] == summary[key], key


def test_unavailable_wants_point_at_pinned_instruments():
    m = library.load_manifest()
    ids = {i["id"] for i in m["instruments"]}
    wants = {u["want"] for u in m["unavailable"]}
    assert {"celesta", "music box", "toy piano", "felt piano"} <= wants
    for u in m["unavailable"]:
        assert set(u["nearest"]) <= ids and u["checked"]


def test_library_dir_follows_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("ORPHEUS_LIBRARY_DIR", str(tmp_path))
    assert library.library_dir() == tmp_path
    monkeypatch.delenv("ORPHEUS_LIBRARY_DIR")
    assert library.library_dir() == Path.home() / ".orpheus" / "library"


def test_git_blob_sha1_matches_git():
    # `git hash-object` of "hello\n"
    assert library.git_blob_sha1(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"


# --------------------------------------------------------------------------- fetch
SFZ = """<group> ampeg_release=8
<region> sample=samples/C4.flac lokey=58 hikey=61 pitch_keycenter=60
<region> sample=samples/E4.flac lokey=62 hikey=65 pitch_keycenter=64
"""


def _manifest(files: dict[str, bytes], **extra) -> tuple[dict, dict[str, bytes]]:
    inst = {
        "id": "bells", "name": "Test Bells", "role": "bells", "tags": ["bells", "chimes"],
        "repo": "owner/bells", "commit": "c" * 40, "sfz": "Bells.sfz", "velocity": 100,
        "one_shot": True, "license": "CC0-1.0",
        "files": [{"path": p, "size": len(b), "git_sha1": library.git_blob_sha1(b)}
                  for p, b in files.items()],
        **extra,
    }
    served = {library.raw_url("owner/bells", "c" * 40, p): b for p, b in files.items()}
    return {"schema_version": 1, "instruments": [inst], "unavailable": []}, served


def _files() -> dict[str, bytes]:
    return {"Bells.sfz": SFZ.encode(), "LICENSE": b"CC0", "samples/C4.flac": b"C4",
            "samples/E4.flac": b"E4"}


def test_fetch_verifies_then_keeps_what_is_already_there(tmp_path):
    manifest, served = _manifest(_files())
    calls: list[str] = []

    def fetch(url):
        calls.append(url)
        return served[url]

    got = library.fetch_instrument("bells", tmp_path, fetch=fetch, manifest=manifest)
    assert got["installed"] is True and got["failed"] == []
    assert got["downloaded_files"] == 4 and got["already_present"] == 0
    assert (tmp_path / "bells" / "samples" / "C4.flac").read_bytes() == b"C4"
    assert library.is_installed(manifest["instruments"][0], tmp_path)

    again = library.fetch_instrument("bells", tmp_path, fetch=fetch, manifest=manifest)
    assert again["downloaded_files"] == 0 and again["already_present"] == 4
    assert len(calls) == 4  # nothing fetched twice


def test_fetch_writes_nothing_for_a_mismatched_file_and_keeps_going(tmp_path):
    manifest, served = _manifest(_files())

    def fetch(url):
        if url.endswith("C4.flac"):
            return b"XX"  # same size, wrong bytes
        return served[url]

    got = library.fetch_instrument("bells", tmp_path, fetch=fetch, manifest=manifest)
    assert got["installed"] is False
    assert [f["path"] for f in got["failed"]] == ["samples/C4.flac"]
    assert "checksum mismatch" in got["failed"][0]["error"]
    assert not (tmp_path / "bells" / "samples" / "C4.flac").exists()
    assert not (tmp_path / "bells" / "samples" / "C4.flac.part").exists()
    assert (tmp_path / "bells" / "samples" / "E4.flac").read_bytes() == b"E4"
    assert library.installed_instruments(tmp_path, manifest) == []


def test_fetch_replaces_a_corrupt_local_file_and_reports_download_errors(tmp_path):
    manifest, served = _manifest(_files())
    dest = tmp_path / "bells" / "samples"
    dest.mkdir(parents=True)
    (dest / "C4.flac").write_bytes(b"zz")  # right size, wrong content: re-fetched

    def fetch(url):
        if url.endswith("E4.flac"):
            raise OSError("connection reset")
        return served[url]

    got = library.fetch_instrument("bells", tmp_path, fetch=fetch, manifest=manifest)
    assert (dest / "C4.flac").read_bytes() == b"C4"
    assert got["failed"] == [{"path": "samples/E4.flac",
                              "error": "download failed: connection reset"}]


def test_fetch_never_writes_outside_the_instrument_folder(tmp_path):
    files = {"Bells.sfz": SFZ.encode(), "../escape.txt": b"x"}
    manifest, served = _manifest(files)
    got = library.fetch_instrument("bells", tmp_path / "lib", fetch=served.__getitem__,
                                   manifest=manifest)
    assert got["failed"] == [{"path": "../escape.txt",
                              "error": "path leaves the instrument folder"}]
    assert not (tmp_path / "lib" / "escape.txt").exists()


def test_describe_gives_what_the_owner_needs_to_say_yes(tmp_path):
    manifest, _ = _manifest(_files())
    d = library.describe(manifest["instruments"][0], tmp_path)
    assert d["source"] == f"https://github.com/owner/bells/tree/{'c' * 40}"
    assert d["size_bytes"] == sum(len(b) for b in _files().values())
    assert d["license"] == "CC0-1.0" and d["installed"] is False and d["files"] == 4


def test_unknown_instrument_is_named():
    manifest, _ = _manifest(_files())
    with pytest.raises(ValueError, match="unknown library instrument 'tuba'.*bells"):
        library.get_instrument("tuba", manifest)


# --------------------------------------------------------------------------- regions
def _regions(text: str):
    return parse_sfz(text)


def test_pick_regions_takes_the_loudest_crossfade_layer_per_note():
    text = """
<region> sample=soft.wav lokey=60 hikey=62 pitch_keycenter=60 xfout_lovel=0 xfout_hivel=83
<region> sample=med.wav lokey=60 hikey=62 pitch_keycenter=60 xfin_lovel=0 xfin_hivel=83
xfout_lovel=84 xfout_hivel=127
<region> sample=loud.wav lokey=60 hikey=62 pitch_keycenter=60 xfin_lovel=84 xfin_hivel=127
"""
    assert [r.sample for r in library.pick_regions(_regions(text), 100)] == ["med.wav"]
    assert [r.sample for r in library.pick_regions(_regions(text), 120)] == ["loud.wav"]
    assert [r.sample for r in library.pick_regions(_regions(text), 20)] == ["soft.wav"]


def test_pick_regions_drops_round_robins_keyswitches_and_cc_gated_regions():
    text = """
<group> seq_length=2
<region> sample=rr1.wav lokey=60 hikey=60 pitch_keycenter=60
<region> sample=rr2.wav lokey=60 hikey=60 pitch_keycenter=60 seq_position=2
<group>
<region> sample=a.wav lokey=62 hikey=62 pitch_keycenter=62 lorand=0 hirand=0.5
<region> sample=b.wav lokey=62 hikey=62 pitch_keycenter=62 lorand=0.5 hirand=1
<region> sample=ks.wav lokey=64 hikey=64 pitch_keycenter=64 sw_last=24
<region> sample=fourvoice.wav lokey=65 hikey=65 pitch_keycenter=65 locc107=16 hicc107=24
<region> sample=onevoice.wav lokey=65 hikey=65 pitch_keycenter=65 hicc107=15
<region> sample=rel.wav lokey=66 hikey=66 pitch_keycenter=66 trigger=release
"""
    got = [(r.sample, r.lokey) for r in library.pick_regions(_regions(text), 100)]
    assert got == [("rr1.wav", 60), ("a.wav", 62), ("onevoice.wav", 65)]


def test_pick_regions_never_doubles_a_note_when_layers_split_differently():
    text = """
<region> sample=wide.wav lokey=60 hikey=66 pitch_keycenter=62
<region> sample=narrow.wav lokey=63 hikey=64 pitch_keycenter=63
"""
    got = [(r.sample, r.lokey, r.hikey) for r in library.pick_regions(_regions(text), 100)]
    # every key gets exactly one region; ties go to the first in file order
    assert got == [("wide.wav", 60, 66)]


def test_pick_regions_honours_a_note_range():
    text = """
<region> sample=low.wav lokey=24 hikey=30 pitch_keycenter=24
<region> sample=harmonics.wav lokey=84 hikey=90 pitch_keycenter=84
"""
    got = library.pick_regions(_regions(text), 100, (24, 83))
    assert [r.sample for r in got] == ["low.wav"]


# --------------------------------------------------------------------------- zones
def _install(tmp_path: Path, sfz_path: str, text: str, **extra) -> dict:
    inst = {"id": "x", "name": "X", "sfz": sfz_path, "velocity": 100, "files": [], **extra}
    dest = tmp_path / "x" / sfz_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text, encoding="utf-8")
    return {"schema_version": 1, "instruments": [inst], "unavailable": []}


def test_zones_resolve_samples_from_the_sfz_folder(tmp_path):
    text = r"<region> sample=..\Samples\C1.wav lokey=24 hikey=25 pitch_keycenter=24"
    manifest = _install(tmp_path, "Programs/map.sfz", text)
    zones = library.zones_for("x", tmp_path, manifest)
    assert Path(zones[0]["file"]) == tmp_path / "x" / "Samples" / "C1.wav"


def test_zones_apply_key_shift_one_shot_and_round_fine_tune(tmp_path):
    text = """
<region> sample=a.wav lokey=24 hikey=25 pitch_keycenter=24 tune=-30 volume=6
<region> sample=b.wav lokey=26 hikey=28 pitch_keycenter=27 tune=78
"""
    manifest = _install(tmp_path, "m.sfz", text, key_shift=12, one_shot=True)
    a, b = library.zones_for("x", tmp_path, manifest)
    assert (a["note_lo"], a["note_hi"], a["root"]) == (36, 37, 36)
    assert a["tune_cents"] == -30.0 and a["gain_db"] == 6.0 and a["obey"] is False
    # +78 cents: one semitone up (root one note lower), -22 cents left over
    assert (b["note_lo"], b["note_hi"], b["root"]) == (38, 40, 38)
    assert b["tune_cents"] == -22.0 and "gain_db" not in b
    summary = library.layer_summary(text, manifest["instruments"][0])
    assert summary["max_detune_cents"] == 30.0 and summary["notes_covered"] == [36, 40]
    assert summary["sfz_volume_db"] == {"median": 3.0, "spread": 6.0}


def test_sustained_instruments_obey_note_offs(tmp_path):
    manifest = _install(tmp_path, "m.sfz", "<region> sample=a.wav key=60", one_shot=False)
    assert library.zones_for("x", tmp_path, manifest)[0]["obey"] is True


def test_zones_for_explains_a_missing_fetch(tmp_path):
    manifest, _ = _manifest(_files())
    with pytest.raises(FileNotFoundError, match=r"fetch_instrument\('bells', confirm=True\)"):
        library.zones_for("bells", tmp_path, manifest)


def test_load_notes_warn_about_level_unevenness_and_pitch():
    notes = library.load_notes({"sfz_volume_db": {"median": 8.0, "spread": 13.8},
                                "max_detune_cents": 44.0, "notes": ["pinned note"]})
    assert notes[0] == "pinned note"
    assert any("8 dB quieter" in n for n in notes)
    assert any("13.8 dB" in n for n in notes)
    assert any("44 cents off pitch" in n for n in notes)
    assert library.load_notes({"sfz_volume_db": {"median": 0, "spread": 0}}) == []


# --------------------------------------------------------------------------- roles + search
def test_instrument_for_role_needs_the_files(tmp_path):
    manifest, served = _manifest(_files())
    assert library.instrument_for_role("bells", tmp_path, manifest) is None
    library.fetch_instrument("bells", tmp_path, fetch=served.__getitem__, manifest=manifest)
    assert library.instrument_for_role("bells", tmp_path, manifest)["id"] == "bells"
    assert library.instrument_for_role("keys", tmp_path, manifest) is None


def test_search_ranks_direct_matches_and_offers_similar_ones():
    m = library.load_manifest()
    cello = library.search("solo cello", manifest=m)
    assert cello[0]["id"] == "cello" and cello[0]["match"] == "direct"
    box = library.search("music box", manifest=m)
    assert box and all(r["match"] == "similar" for r in box)
    assert {"glass", "kalimba"} <= {r["id"] for r in box}
    strings = {r["id"] for r in library.search("string ensemble", manifest=m)}
    assert {"violin_section", "viola_section", "cello_section"} <= strings
    assert library.search("", manifest=m) == []
    assert library.search("kazoo", manifest=m) == []


def test_match_score_ignores_plurals():
    assert library.match_score("bells", names=[], tags=["bell"]) >= 1
    assert library.match_score("chime", names=[], tags=["wind chimes"]) >= 1
