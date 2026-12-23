# Changelog

All notable changes to **`sncandler`** (formerly `sniakit`) are documented in this file.

## Unreleased

## [0.8.0] - 2026-12-23

Two fixes can change numbers: SALT fits from ZTF alerts where an exposure had several alerts (19 of 102 supernovae tested; at most 0.1 in x1 and 0.014 in c), and the Si II velocity when the date of maximum is unknown.

### Added
- `examples/`: short scripts for common tasks, each with the picture it makes. The home page shows them.
- `sncandler sn` and `sncandler host`: `--theme dark` for a dark summary picture. `dossier.picture` takes `theme`.
- Documentation pages for installing, the two main commands, Python recipes, modules and limits. The README is one page now.
- `sncandler host NAME --find` accepts a name.
- Forms for reporting a wrong number or a failure.

### Changed
- The summary picture was drawn anew. It shows only the panels that have data, keeps a distant host inside the image, labels lines and units, and names an archive that failed.

### Fixed
- `sncandler sn` counted an exposure two or three times when ZTF had issued several alerts for it.
- Without a date of maximum, `sncandler sn --spectra` took a spectrum from the discovery day. It takes one near the expected maximum now, and prefers a stable velocity.
- SIMBAD could be reported as `not_found` when one mirror was off. The other mirror is asked now.
- The Legacy Surveys image server was reported as down when it only asked to wait.
- In `find_host` tables, `sep` was measured from the galaxy for some rows. It is always from the supernova now.
- `labels.family` did not know types written without a space, such as SIMBAD's `SNII`.
- Files of objects named by position lost the last part of their name.
- The card says so when a catalogue failure changed the ellipse of a large galaxy, and when a supernova is not of Type Ia.
- `hostspectra.combine` failed when a galaxy has no public spectrum. It returns an empty table now.
- The README linked to a SNooPy address that no longer exists.

## [0.7.1] - 2026-12-23

First public release.

### Changed
- Documentation, comments and the pitfall table now stand on their own: they no longer point to files outside this repository. Checks that used such files keep only their results in `docs/VALIDATION.md`.
- Five pitfalls and one dataset row that only concerned internal files are gone.
- `measure.MASS_SCALES`: `project_bagpipes` is now `bagpipes`.
- `sources.check_local` reads `$SNCANDLER_ROOT`, or the current folder.

## [0.7.0] - 2026-12-23

Results are unchanged: every rebuilt array equals the file shipped before, bit for bit.

### Changed
- The Bruzual & Charlot grids and the EAZY templates no longer ship with the package, because their authors do not license others to pass them on. `sedgrids` fetches them once from the original source (248 MB and 1.9 MB) and keeps 3.3 MB in the cache. Run `sncandler data --sed --get` before you go to a machine without network, or point `$SNCANDLER_SED` at a folder that has them. `$SNCANDLER_NO_DOWNLOAD=1` forbids fetching.
- `hostsed.GRID_FILE` and `INDEX_FILE` are gone; use `sedgrids.path("ssp")` and `path("index")`. `measure.SedLibrary` no longer takes a folder.

### Added
- `THIRD_PARTY.md`: origin and terms of all bundled and fetched data. The speclite licence now travels with its filter curves.

## [0.6.0] - 2026-12-23

Host decisions differ from 0.5.0 for conflicting, blended or competing sources. `find_hosts` recomputes batches saved by 0.5.0.

### Added
- Thirteen modules for covariate balance, bounds, delay times and response tests: `overlap`, `factorial_balance`, `optimal_balance`, `lightcurve_bounds`, `mixture_bounds`, `dust_transport`, `color_columns`, `delay_response`, `delay_capacity`, `response_rank`, `moment_slopes`, `gaussian_moments`, `azimuth`. Extra `bounds` installs `clarabel`.
- Eight documented pitfalls.
- `CONTRIBUTING.md`, and tests that keep the version, the pitfall count and the module index in step with the code.
- Python 3.13 and 3.14 are supported.

### Changed
- The version is set only in `src/sncandler/__init__.py`. Requests to archives now name the exact version.
- CI stops after 15 minutes, runs tests in parallel and repeats weekly against new releases of the dependencies.

### Fixed
- `closeout.keep_text` could hang or crash on Linux: worker processes were forked beside zstd threads. They are now spawned. Scripts that call it need an `if __name__ == "__main__":` guard on Linux too.
- `hostspec.dn4000` returned NaN for a spectrum with an empty pixel outside the two bands.
- The dataset registry no longer relies on a fill that pandas 4 rejects.
- Licence metadata uses the SPDX form. The old form stops building in February 2027.
- Associate voting-catalogue redshifts with the final image centre. Count positional support separately for distinct fitted sources, and enforce confidence caps even when the raw score was already low.
- Check nearby resolved peaks for dominating blends and independent spectral evidence. Report provisional centre changes with the original candidate, review flags and no probabilities. Recompute cached batch decisions under the revised rules.
- Preserve input order, duplicate names and exact catalogue identifiers in host batches. Invalidate stale results after input or option changes. Forward `--refresh` to host and centre queries.
- Report unsuccessful searches with archive failures as `incomplete`. Distinguish unassigned nearby spectra from adopted redshifts.
- Flag conflicting spectroscopy, stellar overlaps and unresolved host candidates. Withhold probabilities for these cases and check centre coordinates before joining Tractor profiles.
- Stop automatic event identification when several TNS events share a survey name.
- Read the technique in [NED redshift flags](https://ned.ipac.caltech.edu/Documents/Guides/Database). Photometric, unknown and missing flags no longer supply host spectra. Matching also excludes tentative and supernova-derived measurements from independent spectral evidence.
- Recheck native flags when replaying saved catalogues. Reject false or missing boolean flags, keep distance-derived GLADE+ estimates out of `host_zspec`, and take the quoted uncertainty from an eligible spectrum.
- Preserve false DESI primary flags when the archive returns strings.
- Count missing classification labels as `no_label` under pandas 3.
- Restore archive packing on Python 3.10 by reusing the existing streaming reader.

## [0.5.0] - 2026-12-18

### Changed
- **Renamed package, CLI, and repository from `sniakit` to `sncandler`** (*"Type Ia supernovae & host galaxies, held up to the light"*).
- Environment variables and user directories moved to `$SNCANDLER_*`, `~/.config/sncandler`, and `~/.cache/sncandler`, with automatic read-time fallback to legacy `$SNIAKIT_*`, `~/.config/sniakit`, and `~/.cache/sniakit` when the new variables or paths are unset/absent.
- Switched default summary-card output language (`--lang` and `dossier.card()`) to English (`en`); Chinese cards remain fully supported via `--lang zh`.
- Rewrote `README.md` and `docs/VALIDATION.md` in English, updated dataset (67) and trap (166) counts, and added light/dark vector SVG logos (`assets/logo-light.svg`, `assets/logo-dark.svg`, `assets/icon.svg`) and a GitHub Social Preview banner (`assets/social-preview.png`).

### Added
- MIT `LICENSE`, `CITATION.cff`, `CHANGELOG.md`, and GitHub Actions CI workflow (`.github/workflows/ci.yml`).
- Rich package metadata in `pyproject.toml` (`authors`, `keywords`, `classifiers`, `[project.urls]`, `dev` and `all` extras).
- Unit tests verifying legacy `$SNIAKIT_*` / `~/.config/sniakit` fallback and default English card rendering.

### Fixed
- Removed 8 unused imports and local variables flagged by `ruff` in `bigphot.py`, `hostspec.py`, `morph.py`, `query.py`, and `starpop.py`.

---

## [0.4.0] - 2026-12-17

### Added
- **End-to-end host pipeline (`hostcard`, `sncandler host`)**: one-command host identification, UV–IR photometry, graded SED fits (`ok` / `weak` / `bad` with `*_rejected` quarantine), size/site geometry, and combined multi-survey host spectroscopy.
- **Large nearby-galaxy image photometry (`bigphot`)**: automatic routing for $D_{25}/2 \ge 20''$ ($z < 0.05$) using unified elliptical apertures from GALEX to WISE and bundled Cosmicflows-4 distances.
- **Multi-survey host spectra (`hostspectra`)**: archive search, download, uniform starlight-subtracted measurements, cross-survey combination with conflict detection, SDSS fibre-to-total scaling, and IFU site extraction.
- **Calibrated host probabilities (`hosts`, `query.find_host`)**: $P(\text{host})$ and $P(\text{uncatalogued})$ benchmarked on planted-SN simulations and 779+ real SNe.

---

## [0.3.0] - 2026-12-17

### Added
- **Supernova dossier by name (`dossier`, `sncandler sn`)**: resolves TNS, SIMBAD, NED, ALeRCE, Milky Way dust, host, ZTF alerts/SALT fits, SN spectra, and host spectra with explicit `found` / `not_found` / `service_failed` / `not_asked` tracking.
- **ZTF difference-image photometry & fake-SN injection (`ztfimg`)**.
- **UV–IR host SED fitting (`hostsed`)**, **multi-band image Sérsic fitting with in-frame star PSFs (`morph`)**, and **full-spectrum stellar-population fitting (`starpop`)**.
- **External service clients (`services`)**, **held-out model comparison (`compare`)**, **differential cosmology shifts (`cosmoshift`)**, **SNANA cluster orchestration (`snana`)**, and **type-label merging (`labels`)**.

---

## [0.2.0] - 2026-12-17

### Added
- First version as a package: multi-catalogue host voting (`hosts`, `query`, `look`), host parameters and image photometry (`measure`, `hostparams`, `imphot`, `hostspec`), light-curve readers and model-free parameters (`lightcurves`, `lcparams`), SN spectra (`snspec`), dust laws (`dustlaw`), errors-in-variables Tripp standardization (`standardize`, `eiv`), sample deduplication (`samples`), coordinate/frame utilities (`sky`, `frames`), dataset/pitfall registry (`sources`), experiment-log indexing (`logbook`), and closeout archiving (`closeout`).
