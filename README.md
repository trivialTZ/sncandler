<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg">
  <img alt="sncandler — Type Ia supernovae and host galaxies, held up to the light" src="assets/logo-light.svg" width="580">
</picture>

<br/>

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Version](https://img.shields.io/badge/version-0.7.1-D97706)](CHANGELOG.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-10B981)](LICENSE)
[![CI](https://github.com/trivialTZ/sncandler/actions/workflows/ci.yml/badge.svg)](https://github.com/trivialTZ/sncandler/actions/workflows/ci.yml)
[![Validation](https://img.shields.io/badge/benchmarks-docs%2FVALIDATION.md-2563EB)](docs/VALIDATION.md)

*An end-to-end Python toolkit and CLI for Type Ia supernovae and their host galaxies — probabilistic host identification, UV–IR photometry and SED fitting, nearby-galaxy image photometry, public host & SN spectroscopy, light-curve standardization, cosmology shifts, and a searchable registry of documented pitfalls.*

[**Quickstart**](#-quickstart) · [**Host Galaxy Pipeline**](#-host-galaxy-end-to-end) · [**Module Index**](#-module-index) · [**Validation Benchmarks**](docs/VALIDATION.md) · [**Caveats**](#-where-not-to-over-trust)

</div>

---

## Why *sncandler*?

In craft and agriculture, **candling** means holding an object up to a bright light to inspect what is inside and catch hidden flaws before they cause trouble. Type Ia supernovae are cosmology's **standard candles**, yet real survey work is full of silent failure modes: shredded nearby galaxies, archive timeouts mistaken for empty sky, fibre apertures extrapolated too far, underestimated errors on bright cores, and host-selection biases baked into residuals.

**`sncandler`** turns tested research code into reusable functions. Four design rules:

1. **An outage is not empty sky.** Every archive call distinguishes `found`, `not_found`, `service_failed`, and `not_asked` — a timed-out server is reported and does not turn a bright host into `no_host`.
2. **Every host quantity is graded (`ok` / `weak` / `bad`).** Measurements graded `bad` are omitted from their primary column (e.g., `host_logm`) and quarantined in `<key>_rejected` with the reason, so that a script does not pick them up by accident. The grades catch most bad fits, not all: see the benchmarks.
3. **Large nearby galaxies switch automatically to image photometry (`bigphot`).** Galaxies with $D_{25}/2 \ge 20''$ and $z < 0.05$ bypass shredded catalogues in favour of unified UV–IR elliptical apertures on survey images and measured distances (Cosmicflows-4).
4. **Institutional memory ships with the code.** Query **66 curated public datasets** (`sncandler data`) and **169 documented pitfalls** (`sncandler traps`), each with a remedy and a note on where it was checked ("own check" means that no public record exists). Benchmarks of the tools are in [docs/VALIDATION.md](docs/VALIDATION.md).

```mermaid
flowchart LR
    IN["SN name or (RA, Dec, z)"] --> Q["Public Archives<br/>TNS · Sesame · ALeRCE · LS · PS1<br/>SDSS · DESI · Gaia · GALEX · WISE · WISeREP"]
    Q --> H["Host Identification<br/>hosts · query · look"]
    H --> P{"Large nearby galaxy?<br/>D25/2 ≥ 20″ & z < 0.05"}
    P -- Yes --> BP["Matched-Ellipse Images<br/>bigphot + Cosmicflows-4"]
    P -- No --> CAT["Catalogue UV–IR Photometry<br/>hostsed · imphot · morph"]
    BP --> SED["Graded SED & Host Card<br/>hostsed · hostcard · hostparams"]
    CAT --> SED
    Q --> HS["Host Spectra & IFU<br/>hostspectra · hostspec · starpop"]
    HS --> SED
    Q --> SN["SN Light Curves & Spectra<br/>lightcurves · lcparams · ztfimg · snspec"]
    SED --> COS["Standardization & Cosmology<br/>standardize · eiv · dustlaw<br/>compare · cosmoshift · snana"]
    SN --> COS
```

---

## Installation

Core dependencies are intentionally light: **`numpy>=2.0`**, **`scipy`**, **`pandas`**, and **`astropy`** (Python 3.10+).

```bash
# Install from GitHub
pip install "git+https://github.com/trivialTZ/sncandler.git"

# Or clone and install editable with all optional features
git clone https://github.com/trivialTZ/sncandler.git
cd sncandler
pip install -e ".[all]"
```

**Optional dependency extras** (install only what you need):

| Extra | Packages | Enables |
|---|---|---|
| `salt` | `sncosmo`, `iminuit` | SALT2 / SALT3 light-curve fitting (`lightcurves.fit_salt`) |
| `plots` | `matplotlib`, `pillow` | Dossier 4-panel figures & blind host-inspection montages |
| `spectra` | `ppxf` | Full-spectrum stellar-population fitting (`starpop`, `hostspec.stellar_continuum`) |
| `archive` | `zstandard` | Project closeout archiving & restoration (`sncandler archive`) |
| `bounds` | `clarabel` | Minimax contrasts (`optimal_balance.optimal_weights`) |
| `dev` | `pytest`, `pytest-xdist`, `pytest-timeout`, `ruff` | Offline test suite & linting |
| `all` | All runtime extras | Full toolkit (`salt`, `plots`, `spectra`, `archive`, `bounds`) |

> [!NOTE]
> Stellar templates are **not** bundled, because their authors do not license others to pass them on. They are fetched once from the original source and kept in the cache. The SED fit and colour masses need `sncandler data --sed --get` (250 MB to fetch, 3.3 MB kept; or a folder in `$SNCANDLER_SED`). `ppxf` needs `sncandler data --ppxf emiles --get` (13–20 MB; or `$SNCANDLER_TEMPLATES`). Both also run by themselves on first use. Do this before you move to a cluster node without network. Sources and terms: [THIRD_PARTY.md](THIRD_PARTY.md). Without installation, adding `src/` to `PYTHONPATH` works identically (`python3 -m sncandler`).

---

## Quickstart

### 1. One supernova, by name

```bash
sncandler sn "SN 2019ein"
```

Assembles a complete, provenance-tracked dossier in 25–120 seconds: position & redshift reconciliation, Milky Way extinction & CMB redshift, probabilistic host identification and properties, light curve & SALT fit, supernova spectra, and host spectra. Every value reports its uncertainty, unit, and source — and every missing piece is explicitly labeled `not_found`, `service_failed`, or `not_asked`.

| Flag | Purpose |
|---|---|
| `--out DIR` | Save `<name>.json`, one-row `<name>.csv`, and a 4-panel summary `<name>.png` |
| `--list names.csv --out DIR` | Resumable batch mode; aggregates into `DIR/summary.csv` |
| `--ra RA --dec DEC --z Z` or `--table FILE` | Supply your own coordinates and heliocentric redshift |
| `--spectra` | Fetch public near-maximum TNS/WISeREP spectra and measure Si II λ6355 velocity |
| `--lc FILE` | Use a local light-curve file (SNANA, ZTF DR2, IPAC/ATLAS forced, or plain CSV) instead of ZTF alerts |
| `--salt salt2-2.4` | Choose the SALT model/version (default `salt3`; use `salt2-2.4` to match ZTF DR2) |
| `--lang en \| zh` / `--json` | Card language (default `en`; Chinese cards supported via `--lang zh`) or machine-readable JSON |

Python equivalent: `from sncandler import dossier; d = dossier.build("SN 2019ein")`.

### 2. Host galaxy, end to end

```bash
sncandler host "SN 2011fe"
sncandler host 190.70387 10.36006 --z 0.0253
```

Given a supernova name or sky position, returns: which galaxy is the host and $P(\text{host})$; stellar mass, SFR, sSFR, and age; half-light radius, shape, and SN offset ($d_{\text{DLR}}$, kpc, enclosed light, escape speed); plus every public host spectrum combined into unified emission-line, metallicity, $D_n4000$, and stellar-population measurements. Typical runtime is 20–90 s per galaxy (1–5 min for large nearby galaxies measured directly on images; ~2 s on cached reruns).

- **Graded outputs (`ok` / `weak` / `bad`)**: `weak` indicates prior-dominated fits or method disagreement (use only with full errors).
- **Quarantined rejections**: quantities graded `bad` are omitted from their primary key (e.g. `host_logm`) and stored in `host_logm_rejected` alongside the rejection reason, preventing silent contamination when reading tables by column name.
- **Automatic nearby-galaxy imaging**: for $D_{25}/2 \ge 20''$ and $z < 0.05$, photometry automatically runs through `bigphot` using one matched elliptical aperture from FUV to WISE with measured distances instead of Hubble-flow redshifts.

| Flag | Purpose |
|---|---|
| `--at-host` | Treat `RA DEC` as the galaxy centre directly (skip host search) |
| `--find` | Host identification only (fast; no photometry, SED fit, or spectra) |
| `--quick` | Fast catalogue-row mode: colour mass and Tractor size only, no spectra |
| `--full` | Add multi-band image Sérsic fitting (`morph`) and `pPXF` starlight subtraction where installed |
| `--list hosts.csv --out DIR` | Resumable batch run with combined `summary.csv` |
| `--out DIR`, `--json`, `--lang en \| zh` | Save artifacts, output raw JSON, or switch summary card language |

Batch host identification alone: `sncandler hosts table.csv --out hosts.csv --workers 4`.
Python API: `hostcard.host("SN 2011fe")` or `dossier.build(..., parts=("name", "dust", "host", "hostspec"))`.

**Reading host matches.** A `firm` match is a model prediction. Inspect the field and check the redshift before using it for distances or host photometry. The default matcher marks unresolved sources, significant stellar overlaps, conflicts in spectroscopy and competing centres for review. These rows have class `doubtful` and no probabilities. Check `review_flags`, `host_zspec_state`, the `alt_*` fields and `reasons`.

The 5 arcsec voting group can contain several sources. The default spectrum match radius is 1.5 arcsec around the **selected image centre**, including for redshifts supplied with votes. If the selected component lacks a spectrum, the matcher checks nearby peaks even outside the image voter's normalized distance cut.

| Review flag | Evidence |
|---|---|
| `blend_dominated` | Neighbour light exceeds the fitted source flux in the Legacy Surveys profile and there is a brighter extended alternative. See `host_blend` and `alt_blend` for the maximum of the r and z flux ratios. |
| `offset_vote` | A catalogue redshift belongs at a brighter neighbouring peak. |
| `competing_centre` | A different image centre has a DESI or SDSS spectrum consistent with the transient. |

The matcher can provisionally prefer a nucleus within the original half-light ellipse when only that centre is supported by both Pan-STARRS and direct galaxy spectroscopy. It keeps the displaced candidate as runner-up. If the new centre lies beyond the usual directional-light-radius cut, a brighter nucleus and evidence of blending are also required. Both the association and any use of the galaxy redshift for the transient still need review.

A blank `host_zspec` means no spectrum was adopted at the chosen centre. The `nearby_spectra` field lists unassigned measurements in the queried tables within 5 arcsec. Check fibre positions and neighbouring galaxies before assigning them. A `no_host` row means no candidate passed the rules. With archive failures and no selected host the result is `incomplete`, with no probabilities. Inspect `down` and survey images before calling an event hostless.

**Rechecking older matches.** The first character of a [NED redshift flag](https://ned.ipac.caltech.edu/Documents/Guides/Database) gives the technique. Only `S` denotes spectroscopy. The host matcher can use catalogue positions without adopting their redshifts. It excludes tentative (`?`) and supernova-derived (`SSN`) values from independent spectral evidence. [GLADE+](https://glade.elte.hu/) distances can inform a nearby association but do not supply a host spectrum.

Run `query.decide_tables` on saved replies with their original `zflag` and `f_dL` columns, or rerun the batch command. Load `host_source_id`, `alt_source_id` and `ls_id` as strings or nullable integers. Some identifiers exceed the exact range of floating-point numbers.

**Batch runs.** The three commands preserve duplicate names and input order. `hosts` shares identical requests. With `sn --list` and `host --list`, `summary.csv` contains the current list and `list_file` points to each JSON. A row's `z` and `z_err` override command-line defaults. For a survey name shared by several TNS events, specify the IAU name and check the epoch.

The commands recompute rows when coordinates, redshift, redshift error or saved options change. Old files without a compatible signature are recomputed. Raw responses can be reused. Pass `--refresh` to repeat the lookups and refresh host matching and central redshift queries. Separate imaging and spectroscopy clients may maintain their own caches.

### 3. Dataset registry & known pitfalls

```bash
sncandler data ztf light          # Search the public datasets (+ your private table)
sncandler data --publishable      # Show only datasets cleared for public release
sncandler traps redshift          # Search the documented pitfalls
sncandler zcmb 0.015 190.7 10.36  # Heliocentric -> Planck 2018 CMB redshift
```

### 4. Python API examples

```python
from sncandler import hosts, query, measure, standardize as st

# Single transient: query public archives with explicit outage tracking
decision, down, tables = query.find_host(215.5876, -0.39378, z=0.00546)
print(decision)   # host, grade (firm/fair/doubtful/no_host/incomplete), P(host) when available, runner-up
print(down)       # archives that failed to answer — distinct from "no source"

# Offline batch host matching from catalogues already on disk
cands = hosts.candidates_from_tractor(tractor_rows)
vote, info = hosts.dlr_vote(ra, dec, cands, z)
votes = [v for v in (vote, hosts.Vote("SURVEY", released_ra, released_dec)) if v]
row = hosts.decide(ra, dec, z, votes, [cands], hosts.SpecZ(spec_table), tried={"CAT"}).row()

# Supernova spectroscopy: Si II 6355 velocity and pEW with calibrated errors
from sncandler import snspec
spec = snspec.read_spectrum("SN2011fe.dat")
si = snspec.measure_line(spec.wave_obs, spec.flux, spec.err, z=0.0008, line="Si6355")

# Host UV-IR photometry + SED fit (auto-routes large nearby galaxies to bigphot)
from sncandler import bigphot, hostsed
phot = hostsed.assemble(host_ra, host_dec, z)
is_big = phot.checks.get("method") == "bigphot"
fit = bigphot.fit(phot, z, phot.host.get("distance")) if is_big else hostsed.fit(phot, z, z_cmb)
print(fit["logm_p50"], fit["grade"], [f["text"] for f in fit["flags"] if f["level"] == "bad"])

# All public host spectra: search, fetch, measure uniformly, combine & flag conflicts
from sncandler import hostspectra
rows = hostspectra.search(host_ra, host_dec, sn=(ra, dec))
tabs = [hostspectra.fetch(r) for r in rows[rows.kind != "ifu"].to_dict("records")]
meas = hostspectra.measure(tabs, z=z)
best = hostspectra.combine(meas)

# Host mass step: errors-in-variables Tripp fit with probabilistic mass weights & host-clustered bootstrap
p_low = 1 - measure.prob_above(logm, logm_err, threshold=10.0)
tripp = st.fit_tripp(mB, x1, c, cov, mu, p_low, sigma_mu=sig_mu)
err = st.bootstrap_tripp(tripp, cluster=host_id)
```

---

## Module Index

### Host Galaxies

| Goal | Entry Point | Summary |
|---|---|---|
| Full host dossier in one call | `hostcard.host` / `sncandler host` | Host ID, mass, SFR, age, size, SN site, and public spectra with errors, sources, and grades |
| Identify host & reliability from sky position | `query.find_host`, `query.find_hosts` / `sncandler hosts` | Queries public catalogues; returns host, runner-up, calibrated $P(\text{host})$, and class (`firm` ≥ 0.95) |
| Large nearby-galaxy photometry & distances | `bigphot.assemble`, `bigphot.fit`, `bigphot.distance` | Unified UV–IR elliptical image photometry + Cosmicflows-4 distances; auto-triggered by `hostsed.assemble` |
| Offline batch host decision from local tables | `hosts.decide` | Family-grouped voting, spec-$z$ rejection, and shredded-knot merging |
| Adjudicate two disagreeing host catalogues | `hosts.adjudicate` | Resolves conflicts or honestly returns `inconclusive` |
| Blind visual host inspection | `look.montage` | Randomizes candidate labels in montages and writes the answer key separately |
| Fast catalogue-row stellar mass | `measure.mass_from_tractor`, `prob_above`, `convert_mass` | Taylor+11 $g-i$ colour mass with $K$-correction, $P(\log M_* > 10)$, and cross-survey scale conversions |
| Surface density, inclination, escape speed | `hostparams.density`, `inclination`, `measure.escape_speed` | Derived from host morphology and stellar mass |
| Multi-band galaxy size & shape from images | `morph.from_legacy`, `fit_sersic`, `star_psf` | Joint elliptical Sérsic fit using empirical in-frame star PSFs; reports upper limits when unresolved |
| SN location within its host | `hostparams.sn_position` | Projected kpc, $R/R_e$, $d_{\text{DLR}}$, major-axis angle, and enclosed light fraction with errors |
| Star-forming vs. passive classification | `hostparams.p_passive`, `nuv_r_class`, `sfr_*` | From SED posteriors, UV, IR, or Hα; allows an honest `uncertain` class |
| Star-population grids and galaxy templates | `sedgrids.path` / `sncandler data --sed` | Fetches the BC03 and EAZY templates once, checks them and builds the grids behind `hostsed` and `measure` |
| Custom cutout & aperture photometry | `imphot`, `measure.local_flux` | Legacy Surveys / PS1 cutouts, PSF matching, neighbour masking, empty-aperture noise calibration |
| UV–IR host SED fitting | `hostsed.assemble`, `hostsed.fit` | Assembles GALEX-to-WISE photometry; Bayesian mass/SFR/age/dust with systematics, grades, and optional spectral indices |
| All public host spectra (multi-survey) | `hostspectra.search`, `fetch`, `measure`, `combine` | Searches SDSS, DESI, 6dFGS, 2dFGRS, GAMA, OzDES, LAMOST (+ lists MaNGA, CALIFA, MUSE cubes); combines & flags discrepancies |
| Fibre-to-total extrapolation & IFU site | `hostspectra.fibre_to_total`, `hostspectra.site` | Global Hα SFR and $R_e$ metallicity from 3″ fibres; IFU extraction at the SN position |
| Low-level single host spectrum tools | `hostspec` | Readers for SDSS/DESI/LAMOST/OzDES/long-slit/IFU; emission lines, Balmer dust, metallicity, $D_n4000$, Lick indices |
| Stellar age & metallicity (full-spectrum) | `starpop.population` | `pPXF` full-spectrum fit: light- and mass-weighted age & `[Z/H]`, $\sigma_*$, covariance, and usability grade |
| Registered IFU spectrum at the SN site | `starpop.site_spectrum`, `register_cube` | Astrometrically aligns archival cubes to a reference image (MUSE offsets are often 0.4″–2.9″) before extraction |

### Supernovae

| Goal | Entry Point | Summary |
|---|---|---|
| Everything public on one supernova | `dossier.build`, `run_list` / `sncandler sn` | Position, redshift, host, light curve and spectra, with a status and reason for every service |
| Unified light-curve readers | `lightcurves.read_*` | Reads SNANA ASCII/FITS, FITRES, ZTF DR2, and ZTF/ATLAS forced photometry into one flux schema |
| Forced photometry cleaning & SALT fits | `lightcurves.clean_ztf_forced`, `fit_salt` | Quality cuts, baseline subtraction, error rescaling, and SALT fits with full $(m_B, x_1, c)$ covariance |
| Model-free light-curve parameters | `lcparams` | Peak epoch, $\Delta m_{15}$, colour curves, NIR/red second maximum, late-time tail slope, $t_\gamma$ |
| ZTF difference-image PSF photometry & bias | `ztfimg.light_curve`, `recover`, `bias_table` | Downloads public ZTF difference cutouts for PSF photometry and synthetic fake-SN injection recovery |
| Supernova spectroscopy | `snspec` | Readers, Si II / Ca II velocity & pEW, narrow Na I D, spectral stacking, group differences, synthetic photometry |
| Extinction laws & colour distributions | `dustlaw` | F99/CCM89 extinction curves, reddening slope $\beta(R_V)$, and Gaussian-core + exponential-tail colour fits |
| Cross-survey supernova deduplication | `samples.merge_supernovae` | Matches duplicates across surveys by name, position, redshift, and epoch; surfaces conflicts |
| Unified spectroscopic classifications | `labels.family`, `merge`, `compare` | Normalizes heterogeneous classification strings and tabulates cross-source disagreements |
| Tripp standardization & host steps/slopes | `standardize.fit_tripp`, `bootstrap_tripp`, `effect` | Errors-in-variables likelihood with $(m_B, x_1, c)$ covariance, host-clustered bootstrap, per-survey & leave-one-out checks |
| Errors-in-variables likelihood itself | `eiv.fit`, `eiv.wald` | The likelihood and gradient behind `standardize.fit_tripp` |
| Held-out model comparison | `compare.cv_gain`, `leave_one_group_out` | Evaluates whether a new host parameter truly improves out-of-sample scatter (grouped by host, refit per draw) |
| Estimator bias & recovery verification | `standardize.recovery` | Synthetic injection tests (including null worlds) to check step/slope recovery and coverage |

### Balance, Bounds & Delay Times

Numerical building blocks for comparing groups and for bounding explanations. Each has offline tests on synthetic data; none is benchmarked in `docs/VALIDATION.md` yet. Read the module docstring for the assumptions.

| Goal | Entry Point | Summary |
|---|---|---|
| Compare groups at equal covariates | `overlap.overlap_weights` | Logistic overlap weights, refitted for every bootstrap draw; no outcome enters |
| Balance several binary labels at once | `factorial_balance.layout`, `fit`, `fit_target` | Nonnegative minimum-dispersion weights over all label combinations |
| Contrast with least worst-case bias | `optimal_balance.optimal_weights` | Outcome-blind weights on two fit coordinates, exact balance (needs `clarabel`) |
| How large must a width/colour correction error be? | `lightcurve_bounds.graph_weights`, `cost_bound`, `mixed_bound` | Transport bounds for corrections of limited slope, within each survey |
| How far must population fractions move? | `mixture_bounds.binary_floor`, `turnover` | Lower limits on the change of occurrence between fixed components |
| What can foreground reddening explain? | `dust_transport.intrinsic_limit`, `level_interval` | Limits from nonnegative reddening for a range of effective laws |
| Colour as a Gaussian plus a positive column | `color_columns.column_terms` | Density, CDF and analytic scores for exponential or gamma-2 columns |
| Delay-time masses from a star-formation history | `delay_response.continuity_mass`, `ssp_delay_mass` | Formed mass per lookback bin, weighted by a delay-time distribution |
| Can one monotone delay law fit all hosts? | `delay_response.threshold_design`, `project_hull`; `delay_capacity` | Convex-hull test, and covariance ceilings when the delay is uncertain |
| Do responses share one direction? | `response_rank.profile_null_direction`, `proportionality` | Tests for a common null direction or ratio, with errors in both vectors |
| Slopes of a mean vector and its covariance | `moment_slopes.slope_moments`, `gaussian_moments.weighted_monomials` | Moment estimates corrected for known measurement noise |
| Light on the supernova's side against the far side | `azimuth.rotate_offsets`, `paired_flux`, `pair_logit` | Rotates positions at fixed elliptical radius and compares noisy aperture fluxes |

### Cosmology & Cluster Simulations

| Goal | Entry Point | Summary |
|---|---|---|
| Differential cosmological parameter shifts | `cosmoshift.shift` | Exact refit + first-order response of $(\Omega_m, w_0, w_a)$ to a distance-modulus shift $\Delta\mu$ (optional CMB + DESI BAO) |
| SNANA orchestration on HPC clusters | `snana` | Namelist editing, Slurm/SGE chunk submission, verified FITRES merging, diffing, and simulation `GENPDF` writers |

### Public Archives, Registry & Reproducibility

| Goal | Entry Point | Summary |
|---|---|---|
| Polite, cached public catalogue clients | `query` | Legacy Surveys, PS1, SDSS, DESI DR1, Gaia, SGA, GLADE+, NED, and arbitrary VizieR tables with cross-process rate locking |
| External forced photometry & transient APIs | `services.AtlasForced`, `ZtfForced`, `tns_*`, `wiserep_*` | Resumable personal-account forced photometry queues (`dry_run=True` supported); TNS & WISeREP queries |
| Redshift frames, MW dust & wavelengths | `frames` | Heliocentric ↔ CMB (Planck 2018), peculiar velocity, direct Lambert SFD98 lookup, band coefficients, air ↔ vacuum |
| Dataset catalog & usage policies | `sources` / `sncandler data` | Public datasets merged with an external private table (`~/.config/sncandler/sources.tsv`) |
| Known analysis pitfalls | `sources.traps` / `sncandler traps` | Documented traps with remedies and evidence pointers |
| Long experiment-register indexing | `logbook` / `sncandler log` | Index, full-text search, and safe block-tagged appends |
| Script file-read provenance tracing | `closeout.trace` | Runs a plotting/analysis script under read-only tracing to list every input file it actually opens |
| Research project closeout & archiving | `closeout` / `sncandler archive` | Pack, checksum-verify, search reports/code, and restore archived experiment directories (including from HPC bundles) |

---

## Before You Run

- **Choose hosts using position and redshift only.** Never let SN brightness, colour, width, or Hubble residual enter host selection.
- **Online queries transmit coordinates to public archives.** For proprietary or unannounced transients, run offline with tables on disk via `hosts.decide`.
- **ATLAS and IPAC forced photometry use your personal credentials.** Always inspect requests with `dry_run=True` first; timed-out submissions are never automatically re-queued to prevent duplicates.
- **`service_failed` (`SourceDown`) is not `not_found`.** Retry later rather than treating failed queries as empty sky.
- **ZTF cutouts download one image at a time** (~80 files / 1–2 min per SN, cached locally); large jobs pause at `max_files` until explicitly raised.
- **`doubtful` means a human must inspect the image** (`look.montage`), not "probably fine". Near large galaxies, also inspect the runner-up: faint dwarf companions can be absorbed into a bright neighbour.
- **Do not run too many `bigphot` jobs in parallel.** Each large nearby galaxy takes 1–5 min; the Legacy Surveys cutout service throttles above ~5 concurrent requests.
- **Keep private paths and unreleased datasets outside the repository.** Store them in `~/.config/sncandler/sources.tsv` (or `$SNCANDLER_PRIVATE`; legacy `~/.config/sniakit` and `$SNIAKIT_*` environment variables are automatically read as fallbacks). A dedicated test (`tests/test_sources.py`) looks for local paths and secrets in the package.

---

## Where Not to Over-Trust

`sncandler` is intentionally explicit about its measured limits. Full benchmark tables and sample splits live in **[docs/VALIDATION.md](docs/VALIDATION.md)**.

<details>
<summary><strong>Click to expand the full list of empirically verified caveats</strong></summary>

- **ZTF alert photometry in `sncandler sn`** is a quick look only ($\sigma_{x_1} \approx 0.5$ vs. ZTF DR2). Use `ztfimg`, `services.ZtfForced`, or your own light curve for cosmology-grade fits.
- **Catalogue-row masses (`--quick` / `measure.mass_from_tractor`) fail badly on shredded nearby galaxies** (e.g. M101 drops to $\log M_* = 8.9$). The default `bigphot` image-photometry path fixes this (M101 recovers $\log M_* = 10.26$ vs. z0MGS $10.38$).
- **Three bands in `bigphot` have known offsets**: W3 is ~0.3 mag fainter than z0MGS/DustPedia (unexplained — do not use W3 for SFR); southern $i$-band is ~0.1 mag fainter; UV and W1 are 0.03–0.13 mag fainter due to sky-background methodology. Northern sky scatter is roughly twice the southern sky.
- **Dusty starbursts bias SED SFR low** (M82 is 0.8 dex low). When both FUV and 22 μm exist, `host_log_sfr_uvir` is reported alongside the SED rate, and disagreements > 0.5 dex downgrade the SED SFR to `weak`.
- **Young-star-dominated galaxies** bias SED stellar mass low by 0.25–0.45 dex (flagged and folded into the systematic error).
- **Low-Galactic-latitude host ID without Legacy Surveys** drops `firm` purity from ~99% to ~90%. When the true host is uncatalogued (too faint), ~6% of cases assign a neighbour as `firm`.
- **Fibre-to-total Hα SFR** is calibrated only for SDSS 3″ fibres (NMAD 0.22 dex); biased low below 7% fibre light fraction and suppressed below 4%.
- **Untested host-spectrum paths on real data**: CALIFA, SAMI, and MUSE downloading/reading in `hostspectra`, and NED long-slit downloads. Default starlight subtraction uses the built-in SSP model (verified on SDSS/DESI) rather than `pPXF`.
- **ZTF difference-image errors on bright host cores** are underestimated by ~1.6× (up to ~3×) relative to true injection scatter.
- **IFU stellar metallicities** underestimate repeat-observation scatter (0.23 dex observed vs. 0.06 dex formal); always pass `floor="muse_1kpc"`. Young-star-dominated sites remain poorly constrained.
- **Spectral ages and `[Z/H]` are only comparable within a single SSP library** (switching GALAXEV vs. E-MILES shifts `[Z/H]` by +0.13 dex and age by −0.18 dex).
- **Compact galaxies ($R_e < 0.5 \times \text{seeing}$)** show only +0.015 dex median bias against HST once empirical in-frame star PSFs are used, with 0.10 dex per-object systematic scatter (`re_sys_dex`). Treat `marginal`/`unresolved` flags as upper limits rather than dropping them. `morph.fit_bulge_disc` is unvalidated.
- **SED ages rank galaxies only within one SFH family** (0.4–1.0 dex systematic shift across SFH assumptions from photometry alone; ~0.25 dex with spectral indices). Never pair GALEX UV with a fixed Calzetti law.
- **`cosmoshift` measures differential parameter shifts only** — do not use its compressed CMB prior for absolute cosmological tension claims ($w$ is offset high by ~0.02).
- **`compare.cv_gain` uncertainties are ~2× conservative under a true null.**
- **WISeREP classifications mostly mirror TNS** and are not an independent second label.
- **Among SN line velocities, only Si II λ6355 is reliable**; Ca II switches between high-velocity and photospheric components. `snspec` does not subtract host starlight, so absolute Na I D EW is not a direct dust measurement.
- **Balmer decrements require stellar continuum subtraction first** (`hostspec.ssp_continuum` or `stellar_continuum`); local linear continuum underestimates Hβ by ~0.14 dex.
- **`p_passive_colour`** is unreliable at $z < 0.1$; **`sfr_w3`** is an upper limit only; single-object **`t_gamma`** is noisy (use only for group comparisons).
- **CALIFA cubes** have been tested on synthetic files only, DESI raw coadds on one real target.

</details>

---

## Companion Tools & Scope Boundaries

- **Star-formation histories → delay-time distributions**: see [`hostsfh`](https://github.com/trivialTZ/hostsfh).
- **CIGALE / HostPhot pipelines**: not included. `Bagpipes` is supported via `hostsed.fit_bagpipes` if installed separately (~5 min/galaxy).
- **Malmquist / magnitude-limit selection likelihoods**: `fit_tripp(c_window=...)` handles colour windows; magnitude-limited selection still requires SNANA simulations (`snana`).
- **Colour-stretch $s_{BV}$**: use [SNooPy](https://csp.obs.carnegiescience.space/data/snpy) (GP $B-V$ peaks deviate from Burns+18).
- **Prost**: pass external Prost outputs as an additional voter via `hosts.Vote("PROST", ...)`.

---

## Development, Testing & AI Agent Skill

Run the offline test suite (no network calls) and static checks:

```bash
pytest -q -n 4 --dist loadfile
ruff check src/
```

How to change the package: [CONTRIBUTING.md](CONTRIBUTING.md).

- **Adding datasets or pitfalls**: append to your private registry via `sources.add(...)` (or `public=True` for public datasets without local paths); document new pitfalls in [src/sncandler/data/traps.tsv](src/sncandler/data/traps.tsv) with evidence.
- **AI coding-agent skill**: a ready-to-link skill specification ships at [skill/SKILL.md](skill/SKILL.md) (e.g., `ln -s /path/to/sncandler/skill ~/.claude/skills/sncandler`).

---

## Citation & License

The code is released under the **[MIT License](LICENSE)**; data from others keep their own terms ([THIRD_PARTY.md](THIRD_PARTY.md)). If you use `sncandler` in published research, please cite this repository via GitHub's *"Cite this repository"* button ([CITATION.cff](CITATION.cff)) and cite the underlying public surveys and models it queries (Legacy Surveys, Pan-STARRS, SDSS, DESI, GALEX, unWISE, Gaia, Cosmicflows-4, TNS, WISeREP, SALT, pPXF/SPS templates).
