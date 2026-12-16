"""Score the recon key estimator on the rendered fixture songs, before and after.

Reads every fixture folder with a ``truth.json`` key and a ``mix`` file under
``~/.orpheus_fixtures`` (the desktop set, 24 songs) and ``tests/fixtures/audio`` (ci_sparse,
ci_vocal), decodes each the way recon does, and reads the key two ways from the same chroma:

- ``median``: the old estimator, the per-pitch median of the raw chroma;
- ``current``: what ``analysis.recon`` does now (log-compressed mean), with ``key_close``.

For each it prints how often the written key comes first, how often the first reading has
the written key's seven notes (the key or its relative), and how often the written key is
the first reading or in ``key_close``. CPU only, no network.

    python scripts/key_realmix.py [--out FILE]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from orpheus_mcp.analysis import recon as R  # noqa: E402
from orpheus_mcp.analysis.cachefs import decode  # noqa: E402

ROOTS = (Path.home() / ".orpheus_fixtures", REPO / "tests" / "fixtures" / "audio")
FLATS = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}
MAJOR = (0, 2, 4, 5, 7, 9, 11)
NATURAL_MINOR = (0, 2, 3, 5, 7, 8, 10)


def collection(root: str, mode: str) -> frozenset[int]:
    idx = R._PITCH_CLASSES.index(root)
    return frozenset((idx + s) % 12 for s in (MAJOR if mode == "major" else NATURAL_MINOR))


def songs():
    for root in ROOTS:
        if not root.is_dir():
            continue
        for folder in sorted(p for p in root.iterdir() if p.is_dir()):
            truth_file = folder / "truth.json"
            mix = next((p for p in folder.iterdir() if p.stem == "mix"), None)
            if not truth_file.is_file() or mix is None:
                continue
            key = json.loads(truth_file.read_text("utf-8")).get("key")
            if key:
                yield folder.name, (FLATS.get(key["root"], key["root"]), key["mode"]), mix


def readings(mix: Path):
    import librosa

    pcm = decode(str(mix))
    mono = R._to_mono(pcm.samples)
    tuning = float(librosa.estimate_tuning(y=mono, sr=pcm.sample_rate))
    harmonic = librosa.effects.harmonic(mono)
    chroma = librosa.feature.chroma_cqt(y=harmonic, sr=pcm.sample_rate, tuning=tuning, norm=None)
    median = R._rank_keys(np.median(chroma, axis=1))
    current = R._key_estimates(mono, pcm.sample_rate, tuning)
    return {"median": median, "current": current}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help="also write the report to this file")
    args = parser.parse_args()

    lines = []
    totals = {m: {"first": 0, "notes": 0, "first_or_close": 0} for m in ("median", "current")}
    n = 0
    for name, written, mix in songs():
        n += 1
        row = [f"{name:18s} {written[0]:>2s} {written[1]:5s}"]
        for method, (best, _alts, close) in readings(mix).items():
            top = (best.root, best.mode)
            close_keys = {(k.root, k.mode) for k in close}
            t = totals[method]
            t["first"] += top == written
            t["notes"] += collection(*top) == collection(*written)
            t["first_or_close"] += top == written or written in close_keys
            mark = "=" if top == written else ("~" if written in close_keys else " ")
            shown = ",".join(f"{r}{m[:3]}" for r, m in sorted(close_keys)) or "-"
            row.append(
                f"{method}: {mark}{best.root:>2s} {best.mode:5s} {best.confidence:.2f} "
                f"close[{shown}]"
            )
        lines.append(" | ".join(row))

    lines.append("")
    lines.append(f"{n} songs. '=' written key first, '~' written key in key_close.")
    for method, t in totals.items():
        lines.append(
            f"{method:8s} written key first {t['first']}/{n}, right seven notes first "
            f"{t['notes']}/{n}, written key first or in key_close {t['first_or_close']}/{n}"
        )
    header = [
        f"key_realmix.py, {dt.date.today().isoformat()}, librosa "
        f"{__import__('librosa').__version__}, KEY_CLOSE_MARGIN {R.KEY_CLOSE_MARGIN}",
        "",
    ]
    report = "\n".join(header + lines) + "\n"
    print(report, end="")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
