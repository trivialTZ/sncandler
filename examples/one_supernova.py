"""Everything public about one supernova, from its name alone: SN 2019ein in NGC 5353.

    python examples/one_supernova.py [--theme light|dark|both] [--out DIR]

The picture is the one that `sncandler sn "SN 2019ein" --spectra --out DIR` writes: nothing is added here.  It asks about fifteen
public archives and downloads about 10 MB, plus the stellar templates of the mass fit once per machine (250 MB).  Three to six
minutes the first time, most of it waiting for the archives; about 10 s after that (replies are cached).
Needs matplotlib, Pillow, sncosmo and iminuit, and no account.
"""
import argparse
from pathlib import Path

from sncandler import dossier

NAME = "SN 2019ein"
GALLERY = Path(__file__).resolve().parents[1] / "assets" / "gallery"

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--theme", default="both", choices=["light", "dark", "both"])
    p.add_argument("--out", type=Path, default=GALLERY)
    a = p.parse_args()

    d = dossier.build(NAME, spectra=True)
    print(d.card())                                                        # every number with its error and source, and what was not found

    a.out.mkdir(parents=True, exist_ok=True)
    for theme in ("light", "dark") if a.theme == "both" else (a.theme,):
        dossier.picture(d, a.out / f"one-supernova-{theme}.webp", theme=theme)
