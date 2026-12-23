# Validation Record

**Method:** Modules that grew out of earlier research code were checked item by item against that code on identical inputs. Wherever public data exist, outputs were also benchmarked against published catalogues. Scripts that run on public data alone are in `tests/validate_*.py`. The other checks used files that are not in this repository, so only their results are given here. **NMAD** denotes the normalized median absolute deviation ($1.4826 \times \mathrm{median}|x - \tilde{x}|$).

> [!NOTE]
> The offline unit-test suite (`pytest`) needs no network and no other files.

---

## 1. Host Identification: Live Public Archives

Without passing published host labels into the decision rules, `query.find_host` was compared against ZTF DR2 hosts (agreement defined as separation $< 1''$). On the run date, DESI rarely responded and NED returned zero responses, so these numbers reflect performance with two major archives offline.

| Sample | Agreement | `firm` class | `fair` class | `doubtful` class |
|---|---|---|---|---|
| 80 SNe (2 rules tuned after inspection) | 74 / 80 (before: 68) | 53 / 53 (before: 47 / 49) | 21 / 26 | 0 / 1 |
| **100 held-out SNe (blind)** | **96 / 100** | **65 / 65** | 31 / 34 | 0 / 1 |

The two rule refinements: (1) handle regions lacking $r$-band imaging so knots can still be compared against parent galaxies using $z$ or $g$ flux; (2) prevent heavily neighbour-blended faint knots next to a $>10\times$ brighter galaxy from winning as the nearest host.

### Nearby Supernovae ($z < 0.03$)

Nearby galaxies span several arcminutes, so the nearest catalogue entry is frequently a shredded knot. `sncandler` incorporates HyperLEDA $D_{25}$ galaxy sizes to measure host separation in units of $R_{25}$ (`tests/live_nearby_hosts.py`). Ground truth was drawn from the Asiago Supernova Catalogue (Type Ia, post-1990), split 50/50 into 150 tuning and 150 held-out test supernovae.

| Held-out test set (150 SNe) | Agreement | `firm` class | `fair` class | `doubtful` class |
|---|---|---|---|---|
| Before $D_{25}$ step | 144 / 150 | 128 / 130 | 2 / 4 | 14 / 16 |
| After $D_{25}$ step | 144 / 150 | 125 / 126 | 4 / 8 | 15 / 16 |

**Total top-1 matches did not increase** (one gain offset by one regression: SN 2012G, where a compact companion was merged into the giant host, though the runner-up is correct). The real gain is **honest grading**: among the 6 misses, the true host is the runner-up in 5 / 6 cases (up from 3 / 6). On the tuning half, matches improved from 140 / 149 to 143 / 149. Visual inspection shows several remaining discrepancies stem from catalogue coordinate errors rather than rule failures.

On a separate draw of 100 ZTF DR2 SNe (mostly higher $z$), agreement remained 90 / 100 before and after (`firm`: 56 / 58 → 57 / 59); both `firm` misses lie at $z = 0.037$ and $0.11$, outside the nearby-galaxy regime. All figures above were recorded while NED and DESI were unreachable.

Notable individual cases: **M101** (SN 2011fe), **NGC 5584** (SN 2007af), and **M82** (SN 2014J) are all identified cleanly. **SN 2005cf** previously latched onto a tidal-bridge knot; it now selects the true host **MCG-1-39-003** (126″ away, honestly graded `doubtful`, with **NGC 5917** as runner-up). **SN 2017cbv** (host **NGC 5643**, 160″ away) was downgraded from `firm` to `fair` because only catalogue cross-matching supported it without imaging corroboration.

---

## 2. Port Parity Against Original Research Code

| Component | Test Input | Parity Result |
|---|---|---|
| Full host-decision rules | 5,998 synthetic scenarios (+3,000 after 2 rule edits) | 0 discrepancies |
| Nearest-neighbour host lookup | 6,796 public positions (real) | 100% identical |
| Colour stellar mass (`measure.mass_from_tractor`) | 400 public hosts (real) | Max difference 0.00005 dex |
| 23 host parameters (size, density, $v_{\text{esc}}$, inclination, SN site, SFR, class) | ~2,900 ZTF DR2 hosts (real) + synthetic inputs | All within 0.00004; curve-of-growth stop radius within 2% |
| Aperture photometry, PSF matching, empty-sky noise scaling | Synthetic images | Identical to floating-point roundoff |
| ZTF forced-photometry cleaning | 25,151 epochs (synthetic) | Exact zero difference |
| Peak, second maximum, tail slope, $t_\gamma$ | 72 CSP, 79 & 132 ZTF DR2 light curves (real) | Identical |
| SN line velocity & pEW (`snspec`) | 476 ZTF DR2 spectra (real) | Median $\Delta v = +0.3$ km/s (NMAD 14.5), $\Delta\text{pEW} = +0.5$ Å (NMAD 0.55) |
| Host emission lines, $D_n4000$, H$\delta_A$ | 40 SDSS & 164 DESI DR1 spectra (real) | Identical |
| Dust extinction laws (`dustlaw`) | 1,100–30,000 Å | Within $10^{-14}$ of `extinction` package |
| SFD98 lookup, CMB conversion, flow corrections | Random synthetic inputs | Identical to floating-point roundoff |
| Experiment-log indexer (`logbook`) | One long log (real) | 608 / 608 entries matched |

---

## 3. Benchmarks Against Published Real Datasets

### Light Curves & Colours

| Benchmark | $N$ | Result (`sncandler` − published) |
|---|---|---|
| SALT2 refit vs. ZTF DR2 | 60 | $\Delta x_1 = +0.003$ (NMAD 0.053), $\Delta c = -0.001$ (0.009), $\Delta t_0 = +0.005$ d (0.046) |
| $\Delta m_{15}(B)$ vs. Krisciunas+17 (CSP) | 58 | $-0.005$ mag (NMAD 0.034) |
| Peak epoch vs. Krisciunas+17 (CSP) | 58 | $-0.06$ d (NMAD 0.23) |
| $r$-band second maximum vs. Deckers+25 | 79 | $+0.08$ d (NMAD 0.47) |
| Format readers: DEHVILS ASCII, Pantheon, DES-Dovekie | 96 files / 1,048 / 1,820 rows | 100% parsed cleanly |

### Supernova & Host Spectroscopy

| Benchmark | $N$ | Result |
|---|---|---|
| Si II λ6355 velocity vs. Burgaz+25 (ZTF DR2) | 476 | $-95$ km/s (NMAD 245) |
| Si II λ6355 pEW vs. Burgaz+25 (ZTF DR2) | 476 | $+0.6$ Å (NMAD 5.3) |
| Si II λ6355 vs. BSNIP | 18–29 | Velocity $-53$ km/s (NMAD 212), pEW $-1.0$ Å (NMAD 1.6) |
| Same-night repeat Si II λ6355 velocity | ~150 pairs | Scatter = $1.5\times$ formal error; calibrated to $1.0\times$ with repeat floor (set on this sample) |
| Host $D_n4000$ & Lick indices vs. MPA-JHU | 26–40 | All offsets ~0.002 |
| Host $\log(\mathrm{H}\alpha/\mathrm{H}\beta)$ vs. MPA-JHU | 20 | $+0.008$ (NMAD 0.021) with starlight subtraction; **$+0.145$ without** |
| Host emission lines vs. DESI DR1 (starlight subtracted) | 81–159 | $-0.03$ to $0.00$ dex |

### Host-Galaxy Parameters

| Benchmark | $N$ | Result |
|---|---|---|
| Half-light radius vs. Simard+11 | 28 | $-0.014$ dex (NMAD 0.091) |
| Axis ratio $q$ vs. Simard+11 | 28 | $-0.006$ (NMAD 0.019) |
| Image total magnitude vs. catalogue $r$ | 30 | $+0.016$ mag (NMAD 0.065) |
| $d_{\text{DLR}}$ vs. ZTF DR2 `d_DLR` column | 2,459 | **$+0.18$ dex larger** (ellipse-definition mismatch, unresolved) |
| W3 SFR vs. GSWLC | 11 | **$+0.40$ to $+0.55$ dex high** |
| Colour-based passive class ($0.05 < z < 0.10$) | 19 | **Only 47% agreement with GSWLC** |
| Extinction coefficients & $E(B-V)$ vs. Legacy Surveys | 4 bands | Agreement to 3 decimal places |

---

## 4. Synthetic Injection & Recovery Tests

| Test | Outcome |
|---|---|
| Host mass step (`fit_tripp` + probabilistic weights) | True 0 → $0.001$; true 0.05 → $0.051$; 1σ coverage 67% |
| Same sample with OLS + hard cut at $\log M_* = 10$ | True 0 → **$-0.012$**; true 0.05 → **$0.034$**; 1σ coverage only **25% / 10%** |
| Colour distribution (`dustlaw.fit_core_tail`) | Bias $< 0.001$; 1σ coverage 59%–66% (slightly under-dispersed) |
| Host emission lines ($\mathrm{S/N} = 5\text{–}40$) | Bias $0.03\sigma$; coverage 72%; 0 / 900 false detections on pure noise |
| SN Si II λ6355 velocity ($\mathrm{S/N} = 40$) | Bias $+10$ km/s; 1σ coverage 68% |
| GP $\Delta m_{15}$ at 3-day cadence | Biased low by 0.02–0.065 mag; peak early by 0.2–0.6 d (GP over-smoothing) |
| Blank-sky apertures | On these images the raw variance underestimates the scatter by $3.3\times$ (median of real cutouts: $2.4\times$); calibrated to $1.13\times$ |

---

## 5. End-to-End Dossier, Imaging, SED, Morphology & Stellar Populations (v0.3)

### Supernova Dossier by Name (`sncandler sn`)

40 ZTF DR2 supernovae (seed `20261217`), queried solely by IAU name and compared against ZTF DR2 (`tests/live_dossier.py`).

| Quantity | Result |
|---|---|
| Position | Median offset 0.15″ (all $< 1''$) |
| Redshift | NMAD 0.0006; 8 differ by $>0.005$ (6 lack spectroscopic $z$ on either side: DR2 template fit vs. rounded TNS) |
| Host | 36 / 37 comparable hosts agree |
| Stellar mass | $+0.06$ dex (NMAD 0.11) |
| SALT fit (from alerts) | 33 / 40 converged; among 23 passing coverage cuts: $\Delta x_1 = +0.18$ (NMAD 0.46), $\Delta c = +0.013$ (0.028) |

Offline fault-injection tests disabling each archive one by one all pass: every outage is reported as `service_failed`, never `not_found`.

### ZTF Difference-Image Photometry & Fake-SN Injection (`ztfimg`)

Exact parity ($10^{-15}$) against legacy code across 2 SNe (67 exposures).

| Benchmark | Sample | Result |
|---|---|---|
| Flux ratio vs. ZTF DR2 forced phot (DR2 baseline) | 6 SNe, 105 epochs | 1.0037 overall (1.0030–1.0057 per SN) |
| Flux ratio vs. ZTF DR2 forced phot (own baseline) | 6 SNe | 0.998–1.009 per SN |
| SALT parameters vs. ZTF DR2 | 6 SNe | $\Delta x_1 = +0.04$ (NMAD 0.10), $\Delta c = -0.003$ |
| Fake-SN injection on blank sky (synthetic) | 2,856 | $0.9993 \pm 0.0004$ |
| Fake-SN injection on host light (synthetic) | 3,395 | $1.0000 \pm 0.0004$; true error requires $1.18\times$ scaling |

Two fixes came from inspecting early runs: masking internal invalid pixels (fixed a $-15\%$ drop on one SN) and expanding baseline estimation from 8 sparse epochs to the 20 nearest epochs (fixed 3.5% and 9% offsets on 2 / 6 SNe). Note that injections use the same PSF model as fitting, so PSF-model errors are not tested by self-injection.

### UV–IR Host SED Fitting (`hostsed`)

150 real galaxies assembled automatically by sky coordinate.

| Benchmark | Result |
|---|---|
| Mass vs. GSWLC-X2 (matched IMF) | $-0.09$ dex (NMAD 0.10); fixed Calzetti: $-0.07$ (0.08) |
| Mass vs. MPA-JHU | $+0.06$ dex |
| SFR scatter vs. GSWLC (111 star-forming galaxies) | 0.28 dex (fixed Calzetti: 0.50 dex) |
| Passive vs. star-forming agreement with GSWLC | 87%–94% |
| Fast grid fit vs. `Bagpipes` (25 galaxies) | Mass $-0.004$ (0.045), SFR $+0.02$ (0.19) |
| Synthetic recovery (same SFH family) | 1σ coverage 64%–73% |
| Synthetic recovery (mismatched SFH family) | Mass bias 0.10–0.26 dex; **age bias 0.4–1.0 dex** |

Freeing the UV attenuation slope was selected on a separate 30-galaxy set after the first fixed-Calzetti run; both numbers are reported above.

### Model Comparison, Cosmology Shifts & SNANA (`compare`, `cosmoshift`, `snana`)

| Benchmark | Result |
|---|---|
| Synthetic CV with true gain (150 draws, true 8.35 mmag) | Bias $-0.27$ mmag; 1σ coverage 75% |
| Synthetic CV under null (300 draws) | Bias $< 0.02$ mmag; error bar ~2× conservative |
| `cosmoshift` vs. 19 published values | 16 / 19 match; **3 misses are CMB+BAO+SN combinations** ($w$ high by ~0.02, $\Delta\chi^2$ low by ~2.5) |
| Chunked vs. monolithic SNANA (two clusters, 50 SNe each) | Every column identical |
| Cross-version SNANA drift | Up to $\Delta x_1 = 0.07$ |

### Galaxy Morphology (`morph`)

Investigating a $+0.03$ dex (7%) upward size bias for compact synthetic galaxies ($R_e < 0.5 \times \text{seeing}$) isolated two causes:

1. **Noise-induced ellipticity bias** — resolved by per-galaxy forward-simulation calibration (synthetic $R_e / \text{FWHM} = 0.3\text{–}0.5$):
   - $\mathrm{S/N} = 50$ (532 trials): $+0.017 \to +0.001$ dex; $\mathrm{S/N} = 100$: $+0.005 \to -0.001$ dex; $\mathrm{S/N} = 20$: 85% flagged as upper limits (remaining detections $+0.06$ dex); correlated pixel noise ($\mathrm{S/N} = 50$, 266 trials): $+0.052 \to +0.026$ dex.
2. **Server PSF underestimation (dominant in real survey images)** — server PSFs were 14%–24% too narrow in 8 / 30 fields. Measuring the PSF directly from stars in the same frame dramatically improves agreement against COSMOS HST catalogues (units: dex, scatter in parentheses):

| $R_e / \text{seeing}$ | $N$ | Legacy fit | New fit (server PSF) | New fit (in-frame star PSF) |
|---|---|---|---|---|
| $< 0.5$ | 43 | $+0.068$ (0.16) | $+0.095$ (0.14) | **$+0.015$ (0.074)** |
| $0.5\text{–}2.0$ | 81 (legacy: 71) | $+0.004$ (0.050) | $+0.006$ (0.048) | $+0.011$ (0.036) |
| $> 2.0$ | 23 | — | — | $-0.021$ (0.092), 5 differ $> 0.2$ |

- The two reference HST catalogues themselves differ by 0.05–0.12 dex, so biases $< 0.02$ dex are below the reference floor.
- 6 / 43 compact galaxies are reported as upper limits; per-bin systematic floors (0.10, 0.05, 0.15 dex) are encoded in `re_sys_dex`.
- On 70 held-out galaxies not used during PSF-method selection, median offsets stay within $[-0.02, +0.02]$ dex (small-size sub-bins have only 4 objects each).
- Forcing exponential-disk priors stabilized compact galaxies but biased ellipticals low by 0.05–0.2 dex (creating an artificial mass-correlated bias), so it was rejected. `morph.fit_bulge_disc` is unvalidated.

### Stellar Populations (`starpop`)

E-MILES templates, light-weighted `[Z/H]` (dex).

| Benchmark | $N$ | Result |
|---|---|---|
| Parity vs. original code | 8 MUSE sites | Max difference 0.0013 dex |
| Site-spectrum extraction vs. saved spectra | 79 MUSE cubes | Identical to $2\times 10^{-12}$ |
| vs. Gallazzi+05 (random SDSS sample) | 60 | `[Z/H]` $-0.14$ (NMAD 0.21); age $-0.03$ (0.22) |
| vs. Firefly DR16 (same sample) | 60 | `[Z/H]` $-0.20$ (NMAD 0.11) |
| Velocity dispersion $\sigma_*$ vs. SDSS | 51 | $+5$ km/s (NMAD 10) |
| SDSS repeat spectra of the same galaxy | 30 pairs | Difference 0.18 dex (consistent with formal errors) |
| **MUSE repeat cubes at the same SN site** | 41 pairs (14 SNe) | **Difference 0.23 dex vs. 0.06 dex formal error** |
| Synthetic recovery (matched templates, S/N 60 / 30 per Å) | 24 | Bias $< 0.01$; scatter 0.04 / 0.07 dex |
| Synthetic recovery (mismatched FSPS / GALAXEV) | 24 / 18 | $-0.04$ / $-0.10$ dex (GALAXEV formal error $2.5\times$ too small) |
| Library swap: GALAXEV minus E-MILES | 60 | `[Z/H]` $+0.13$ dex; age $-0.18$ dex |

Settings were selected on half the repeat pairs and evaluated on the held-out half above. Half of the MUSE 0.23 dex repeat scatter comes from a single young-star site (pair difference 1.05 dex; removing it yields 0.16 dex). The scatter is dominated by flux differences across observations (sky subtraction, alignment) and requires the explicit systematic floor (`floor="muse_1kpc"`).

### Services & Classification Labels (`services`, `labels`)

- ZTF forced-photometry status parser: exact match on 2,508 and 4,652 lines vs. original code.
- ATLAS reply parser: 283 / 283 saved replies recognized.
- WISeREP spectra Si II velocity vs. BSNIP: 7 SNe, $-134$ km/s (NMAD 363).
- ZTF DR2 vs. TNS type labels: 56 disagreements out of 3,606 SNe.
- **Note:** Live submission to ATLAS and IPAC servers has only been tested against local mock HTTP servers.

---

## 6. End-to-End Host Pipeline Benchmarks (v0.4)

Each component was tuned on one half of its sample and evaluated on the held-out half before running the full pipeline from supernova positions against published host tables.

### Planted-SN Host Recovery (`hosts`, `query.find_host`)

Synthetic SN positions planted inside real spec-$z$ galaxies (630 DESI DR1, 110 SGA, 70 low-latitude 2MRS, 85 random sky; `tests/validate_hosts_planted.py`):

| Held-out evaluation half | Previous | Current |
|---|---|---|
| Correct host recovered | 0.924 | 0.937 |
| Fraction graded `firm` | 0.44 | 0.80 |
| Purity within `firm` | 0.987 | 0.991 |
| False `firm` on neighbour when true host is removed from all catalogues | 0.9% | 5.9% |

Predicted $P(\text{host})$ is well calibrated: bins with mean predicted 0.86, 0.93, 0.97, and 0.996 achieve empirical accuracy 0.89, 0.95, 0.96, and 0.994.

The original 779-record comparison (ZTF DR2, PS1, Asiago, DES and SDSS-II) found 746 positional matches, including 691 of 710 graded `firm`. The planted-source calibration above predates the additional review flags.

A later replay used cached public responses, including reconstructed SDSS-II reference positions, with 150 ZTF DR2, 150 PS1, 299 Asiago, 80 DES and 100 SDSS-II records. Agreement means centres within 1.5 arcsec, or 5 arcsec for Asiago (10 arcsec for approximate coordinates). Before and after the review checks, 747 of 779 positions agreed. The checks flagged 15 records, including 13 previously graded `firm`. Agreement among `firm` rows changed from 679/698 to 670/685. Reference positions may share the same catalogue errors. These counts measure positional agreement and cannot establish true host purity or completeness.

The centre-assignment revision was checked on the same 779 cached records against the previous version. The matcher saw only the transient position and redshift (redshift uncertainty 0.001) and the archived catalogue replies. We used the reference centres for evaluation. We inspected discrepancies while developing the rules, so this comparison measures regression on known data. It does not provide a new independent calibration.

| Centre agreement | Before | After |
|---|---:|---:|
| All records | 747/779 | 751/779 |
| Graded `firm` | 670/685 | 651/658 |
| Outside the positional tolerance among `firm` | 15 | 7 |

Four first choices moved, all from outside to inside the reference tolerance. All four remain `doubtful`. Of the 27 former `firm` records downgraded, 19 already agreed in position. This reduces the number accepted automatically. New offline tests cover close pairs, inconsistent spectra, alternative nuclei, catalogue votes away from the centre, contamination beyond the image selection cut and switches to a parent galaxy.

In the earlier test of 120 unseen SNe (60 Neill+09, 60 Jones+18), 118 / 120 match within 10″, and **109 / 109 `firm` hosts agree** (previous code: 117 / 120 with 1 `firm` error). Weak spot: low-Galactic-latitude sky outside Legacy Surveys (0.74 overall recovery, 0.90 `firm` purity).

### Updated SED Fitting (`hostsed`)

| Benchmark | Result |
|---|---|
| Mass vs. GSWLC-X2 (446 galaxies, $0.01 < z < 0.30$) | $-0.06$ dex (NMAD 0.09); 1σ/2σ coverage **71% / 91%** (improved from 61% / 85%) |
| Star-forming SFR scatter | vs. GSWLC: $0.25 \to 0.22$ dex; vs. MaNGA Hα: $0.42 \to 0.22$; without UV: $0.27 \to 0.22$ |
| Fibre photometry + spectral-index age vs. Gallazzi+05 | $+0.02$ dex (NMAD 0.12); 0.25 dex SFH-family spread (half included in error) |
| Corrupted catalogue photometry (e.g., shredded M101, NGC 1316) | 100% graded `bad`; ~1% false-rejection rate on normal galaxies |
| Unseen published host tables (130 hosts: Childress+13, Jones+18, Neill+09) | $+0.04$ to $+0.08$ dex, NMAD 0.13 / 0.19 / 0.23 (inter-paper scatter is 0.14–0.16 dex) |

### Large Nearby Galaxies (`bigphot`)

250 nearby galaxies measured directly on images (120 z0MGS, 40 DustPedia, 25 Brown+14, 20 LVL, 15 famous SN hosts, 30 threshold-tuning galaxies; `tests/validate_bigphot.py`). Held-out evaluation half ("Catalogue" = old catalogue-row method):

| Benchmark (held-out half) | Catalogue | `bigphot` |
|---|---|---|
| Mass vs. z0MGS (matched distance, 60 galaxies) | $-0.34$ dex (NMAD 0.50; $>50\%$ off by $>0.3$) | **$-0.05$ dex (NMAD 0.095; 3% off $>0.3$)**; coverage 62% / 93% |
| $r$-band vs. DustPedia (independent images) | $+0.10$ mag | **$+0.01$ mag (NMAD 0.07)** |
| W1 vs. DustPedia | $+1.31$ mag | **$+0.03$ mag (NMAD 0.06)** |
| W1 vs. Spitzer 3.6 μm | — | $-0.06$ mag (NMAD 0.07) |
| NUV vs. GALEX Galaxy Atlas | $+0.32$ mag | $+0.10$ mag |
| Half-light radius vs. SGA | — | $+0.005$ dex (NMAD 0.06) |

Among 15 famous nearby SN hosts, 13 / 15 masses agree with z0MGS within 0.15 dex (**M101** moves from 4.93, an SED fit to the catalogue fluxes, to **10.26** vs. z0MGS 10.38; M82 is $+0.19$; NGC 1316 is $-0.2$ to $-0.3$ dex; NGC 5195 embedded in M51 is properly rejected). Synthetic disks injected into 12 real blank-sky fields are recovered within 2% total flux, whereas standard sky subtraction biases fluxes bright by 5% ($r$), 8% (W1), and 17% (NUV) — explaining the 0.03–0.13 mag faintward offset vs. published UV/W1 catalogues.

Open issues: W3 is ~0.3 mag fainter than z0MGS/DustPedia (unexplained); southern $i$-band is ~0.1 mag fainter; northern scatter is ~2× southern; SED SFR vs. z0MGS has NMAD 0.24 dex (39% differ $>0.3$ dex).

### Public Host Spectra (`hostspectra`)

`tests/validate_hostspectra.py`:

| Benchmark | Result |
|---|---|
| SDSS spectra vs. MPA-JHU (140 spectra) | $\mathrm{H}\alpha/\mathrm{H}\beta$: built-in starlight $+0.009$ dex (NMAD 0.020), `pPXF` $+0.002$, local continuum $+0.128$; $[\mathrm{N\,II}]/\mathrm{H}\alpha$: $+0.007$; $D_n4000$: $-0.001$ |
| Same galaxy in SDSS (3″) vs. DESI (1.5″), 339 pairs | $D_n4000$ $-0.03$ (0.11), $\mathrm{H}\alpha/\mathrm{H}\beta$ $+0.024$ (0.057), age $-0.03$ (0.18), `[Z/H]` $-0.01$ (0.17); 88% class agreement |
| DESI spectra vs. FastSpecFit (140 spectra) | Hα flux $-0.019$ dex (NMAD 0.026) |
| SDSS fibre vs. matched MaNGA spaxels (24 galaxies) | $D_n4000$ $+0.04$ (0.06), age $+0.02$ (0.13); 23 / 24 class agreement |
| Fibre-to-total SFR vs. MaNGA Pipe3D (271 held-out) | $-0.03$ dex (NMAD 0.22); 1σ/2σ coverage 73% / 98% ($-0.18$ dex bias below 7% fibre light fraction) |
| Gas metallicity at $R_e$ (256 galaxies) | $-0.004$ dex (NMAD 0.05) |
| Unseen Childress+13 hosts (28 / 50 with public spectra) | EW(Hα) rank correlation 0.89, log ratio $-0.09$ (NMAD 0.17); 14 / 14 star-forming agree |

Caveats: aperture differences across surveys exceed formal line-ratio errors (68% interval covers 51%–72%; `combine` flags conflicts); built-in $\sigma_*$ is coarse (NMAD 28 km/s between repeat spectra); cluster-scale `pPXF` validation covered only a subset.

### Full End-to-End Host Card Comparison (`sncandler host`)

`tests/validate_hostcard.py` tested 148 unseen targets from supernova positions (36 Neill+09, 30 Jones+18, 30 Pan+14, 20 Hakobyan+20), 24 host positions (Childress+13), and 8 iconic nearby hosts. The acceptance criterion was that `sncandler` vs. each paper not exceed the scatter *between* published papers.

**On that criterion, stellar mass initially appeared to miss on two papers (Neill+09 and Childress+13):**

| Stellar Mass ($\log M_*$, `sncandler` − published) | Median | NMAD | $|{\Delta}| > 0.5$ dex |
|---|---|---|---|
| Inter-paper baseline: Neill−Jones / Neill−Childress / Jones−Childress | $+0.01$ / $-0.12$ / $-0.08$ | 0.14 / 0.15 / 0.16 | 7%–9% |
| Inter-paper baseline: Pan−Childress | $+0.33$ | 0.56 | 25% |
| `sncandler` − Jones+18 (29) | $-0.01$ | 0.16 | 0% |
| `sncandler` − Pan+14 (29) | $-0.26$ | 0.21 | 3% |
| **`sncandler` − Neill+09 (33)** | $+0.08$ | **0.18** | **12%** |
| **`sncandler` − Childress+13 (22)** | $-0.03$ | **0.26** | **9%** |

**Third-party adjudication** against two non-SN galaxy catalogues (at matched distances) explains the discrepancy:

| Third-party reference | `sncandler` − Reference | Published SN tables − Reference |
|---|---|---|
| **z0MGS** (39 nearby hosts) | **$0.00$ (NMAD 0.05), 0 outliers $>0.3$** | Neill+09 (14 hosts): $-0.08$ (NMAD 0.31, 21% $>0.5$) |
| **MPA-JHU** (42 SDSS hosts) | **$+0.03$ (NMAD 0.12), coverage 79% / 90%** | NMAD: Neill 0.14, Jones 0.22, Pan 0.11 ($+0.24$ offset), Childress 0.24 (vs. `sncandler` 0.06 / 0.15 / 0.09 / 0.16 on the same subsets) |

`sncandler` agrees more closely with MPA-JHU than each of the four SN reference tables does, and more closely with z0MGS than Neill+09 does (the only one compared there): four $>0.5$ dex outliers against Neill+09 (NGC 3368, UGC 3845, UGC 10743, NGC 6949) all match z0MGS within $<0.1$ dex while Neill+09 is offset by 0.6–0.8 dex; the only large outliers against MPA-JHU are giant nearby galaxies where MPA-JHU itself shreds the host (giving M101 $\log M_* = 9.1$). Note that z0MGS shares WISE imaging with `bigphot` (different photometry and $M/L$ method), whereas MPA-JHU is fully independent.

Additional end-to-end metrics on the 148 targets:

| Metric | Result |
|---|---|
| Host ID (66 SNe with published host coordinates) | 64 / 66 within 10″; **60 / 60 `firm` agree**; 2 misses (SN 2006bw `doubtful`, SN 2008bf `fair`) selected galaxies 70″ away |
| Routed automatically to `bigphot` | 83 / 148 |
| Mass graded `bad` | 5 / 148 (all with explicit reasons: sparse bands, mismatched apertures, or no valid model) |
| 8 iconic nearby hosts | All masses `ok`; M82 and 2 early-type SFRs honestly graded `weak` |
| SFR vs. Pan+14 spectroscopic SFR (29) | $-0.08$ (NMAD 0.44); Pan+14's own photometric vs. spectroscopic SFR is $+0.29$ (0.30) |
| SFR vs. z0MGS (31 star-forming) | $-0.05$ (NMAD 0.15; 23% $>0.5$ dex); UV+IR agrees within 0.03 dex (shared images); Neill+09 is $+0.45$ dex high |
| Passive vs. star-forming agreement | 89% vs. Neill+09, 85% vs. MPA-JHU, 64% vs. Childress+13 |
| Age rank correlation | $+0.47$ (Neill+09), $+0.38$ (Pan+14), $+0.84$ (Hakobyan+20); absolute offsets $-0.3$ to $+0.5$ dex |
| Public host spectra found | 83 / 148; gas metallicity vs. Pan+14 (5): $+0.04$ (NMAD 0.04) |
| Runtime | First run: median 37 s/host (90% $< 130$ s), 40 min total (4 workers); cached rerun: 2 s/host |

Remaining weak points: single-galaxy SED SFR accuracy is ~0.4–0.5 dex; dwarf hosts ($\log M_* < 9$ in Childress+13) lack third-party benchmarks, with 3 differing from published values by 0.5–0.6 dex.

---

## 7. Not Yet Validated

- **Host spectra**: CALIFA and MUSE cubes are listed only (not downloaded); SAMI lists aperture spectra only; NED long-slit succeeded once before service downtime.
- **Giant nearby galaxies**: Pan-STARRS images are skipped (background subtraction removes extended wings); galaxies with $D_{25}/2 > 20'$ (M31, M33, Magellanic Clouds) are explicitly rejected.
- **`--full` mode**: image Sérsic fitting and `pPXF` were not included in the 148-target end-to-end run.
- **Synthetic-only file readers**: raw ATLAS forced-photometry server files, SNANA FITS, and CALIFA cubes. (MaNGA cubes: 24 real galaxies; raw DESI coadds: one real target.)
- **Selection effects**: no standardization estimator yet models magnitude-limit Malmquist bias (use SNANA simulations).
- **$i$-band second maximum** and **CfA / Foundation $\Delta m_{15}$**: no benchmark tables were available locally.
- **Three formula citations not re-verified in original PDFs**: Marino+13 N2, Dopita+16, and Jørgensen aperture scaling (taken from a secondary citation).
