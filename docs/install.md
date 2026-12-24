[Home](../README.md) · [All pages](README.md)

# Install

```bash
pip install "sncandler[salt,plots] @ git+https://github.com/trivialTZ/sncandler.git"
```

Python 3.10 or newer. The core needs only `numpy` 2, `scipy`, `pandas` and `astropy`; the names in brackets add optional parts.

| Extra | Adds | For |
|---|---|---|
| `salt` | `sncosmo`, `iminuit` | SALT2 and SALT3 fits |
| `plots` | `matplotlib`, `pillow` | Pictures |
| `spectra` | `ppxf` | Ages and metallicities from full spectra |
| `archive` | `zstandard` | `sncandler archive` |
| `bounds` | `clarabel` | `optimal_balance` |
| `all` | all of the above | |
| `dev` | `pytest`, `ruff` and helpers | Changing the package |

For a reproducible analysis append a published tag or a specific commit after `.git@`. For a development checkout, keep the local changes and record `sncandler --version` and the installed dependency versions. Install from that checkout to use those changes.

## To change the code

```bash
git clone https://github.com/trivialTZ/sncandler.git
cd sncandler
pip install -e ".[all,dev]"
```

## Star templates

The masses, star-formation rates and ages rest on star templates whose authors do not license others to pass them on. The package fetches them from the original source on first use and keeps them in its cache.

| Set | For | Command | Size |
|---|---|---|---|
| Bruzual & Charlot 2003, EAZY | Masses and SED fits | `sncandler data --sed --get` | 250 MB fetched, 3.3 MB kept |
| E-MILES, FSPS or GALAXEV | pPXF | `sncandler data --ppxf emiles --get` | 13–20 MB |

**On a cluster whose compute nodes have no network,** run these commands on the login node first, or copy the folder and point `$SNCANDLER_SED` and `$SNCANDLER_TEMPLATES` at it. Origins and terms: [THIRD_PARTY.md](../THIRD_PARTY.md).

## Settings

| Variable or file | Meaning |
|---|---|
| `~/.cache/sncandler` | Replies of the archives and templates; safe to delete, slow to fetch again |
| `~/.config/sncandler/sources.tsv` | Your private dataset table, merged into `sncandler data`. Keep paths and unreleased data here, never in the repository |
| `$SNCANDLER_NO_DOWNLOAD=1` | Blocks the package's stellar template downloads. Archive queries and sncosmo's own model, passband and reference spectrum downloads are separate |
| `$TNS_API_KEY`, `$TNS_TNS_ID`, `$TNS_MARKER_TYPE`, `$TNS_MARKER_NAME` | Your bot on the [Transient Name Server](https://www.wis-tns.org/bots). Without them TNS is not asked, and types and names come from SIMBAD |

For an offline check, run `python -m pytest -q -ra` in the checkout. Missing optional dependencies and uncached templates appear in the skip summary. No live service credentials are required.

`sncandler data --publishable` filters records by their policy text. A matching row can include paths from your private table. Check the release terms and the fields you intend to share. Use `sources.table(private=False)` for the bundled registry alone.
