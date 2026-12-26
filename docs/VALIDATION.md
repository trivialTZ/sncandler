# Validation Record

**Method:** Modules that grew out of earlier research code were checked item by item against that code on identical inputs. Wherever public data exist, outputs were also benchmarked against published catalogues. Scripts that run on public data alone are in `tests/validate_*.py`. The other checks used files that are not in this repository, so only their results are given here. **NMAD** denotes the normalized median absolute deviation ($1.4826 \times \mathrm{median}|x - \tilde{x}|$).

Version 0.9.0 corrected many errors, and most tests of the parts it changed were run again. Where a result differs much from the one for version 0.8.0, both are given. "SYNTHETIC" marks made-up data with a known answer.

> [!NOTE]
> The numbered sections below were measured with version 0.9.0 or 0.9.2, as each says. The next table lists what was repeated with version 0.12.0.

### Repeated with version 0.12.0

Both versions read the same saved replies and files.

| Comparison | Version 0.10.0 | Version 0.11.0 | Version 0.12.0 |
|---|---|---|---|
| 779 published hosts: centres that agree | 752 | 752 | 752 |
| Of these graded `firm`: agree / all | 646 / 653 | 646 / 653 | 653 / 660 |
| Mass against GSWLC-X2, 446 galaxies (Kroupa scale) | −0.065 dex, NMAD 0.089 | −0.066 dex, NMAD 0.087; 18 galaxies move by more than 0.02 dex | the same; one galaxy moves, by −0.36 dex |
| Star-formation rate, the star-forming ones among them | −0.005 dex, NMAD 0.194 | −0.004 dex, NMAD 0.192 | the same |
| SALT2 against ZTF DR2, 60 supernovae, default settings | Δx1 +0.004 (NMAD 0.053), Δc 0.000 (0.010) | the same; with one model error per night Δx1 +0.014 (0.055), Δc 0.000 (0.008) | Δx1 +0.004 (0.052), Δc 0.000 (0.009) |
| Si II λ6355 velocity and strength, 514 ZTF DR2 spectra | | identical in every spectrum | identical |
| Ultraviolet to infrared totals of M101, M82, NGC 1316, NGC 4526 and NGC 5584 | | same fluxes and masses | the same |

The galaxy that moves in 0.12.0 has no red band, so its mass now rests on the new default prior; it moves away from the published mass, 1.04 dex below instead of 0.68, and carries the flag `no_red_band` and the grade `weak`. The 18 galaxies of 0.11.0 all lie at z > 0.2, where the ultraviolet slope of the dust is now free. One of them got clearly worse: its mass fell by 0.59 dex and is now 0.86 dex below the published one, with the grade `weak`. Another came 0.46 dex closer.

Version 0.9.2 gave 751 hosts and 643 of 650 `firm` ones. The rules for hosts changed the class of 12 of the 779 supernovae. Six became `firm`, all with the published centre. Three with the published centre went from `firm` to `doubtful`, because two spectra of the galaxy disagree. These records were used to write the rules, so this shows that nothing got worse; it does not calibrate them.

### Checks of the implementation

Run `python -m pytest -q -ra` from a checkout. Tests use offline fixtures. The skip summary lists missing optional packages and uncached model files. The checks below test the implementation under specific conditions.

| Check | What is compared |
|---|---|
| Native magnitude systems | The same SYNTHETIC flux curve in AB and equivalent mixed AB/Vega units, including the full fit covariance, in `tests/test_lightcurves.py` |
| Baseline and spectral errors | Shared baseline noise in nightly means and fits, and overlapping filters using the same spectral pixels in `tests/test_snspec.py` |
| Apertures and host fits | Background gradients, blends and invalid catalogue distances in `tests/test_bigphot.py`. Held-out W1 and Tractor r predictions, shared errors against a direct covariance solve and two-component stellar attenuation in `tests/test_sed_science.py` |
| Repeated objects | Transitive links by physical event and host in `tests/test_samples.py`. Overlapping hosts excluded from transfer training in `tests/test_compare.py` |
| Likelihood and uncertainty | Direct quadrature, parameter transformations, singular covariance and failure handling in `tests/test_dustlaw_inference.py`, `tests/test_popfit.py`, `tests/test_covariance.py` and `tests/test_standardize.py` |

For a small recovery check run `python examples/check_your_estimator.py --quick --out pictures`. With typical noise and eight SYNTHETIC samples of 800 per case, the mean recovered minus injected step was −0.0014 ± 0.0032 mag for an injection of zero and −0.0015 ± 0.0034 mag for 0.060 mag. Errors here describe the mean across the eight samples. The two injections use the same seeds. This short check gives little information about interval coverage or generalisation to another survey.

The separate `python examples/grey_or_dust.py --quick --out pictures` example uses 1,000 SYNTHETIC objects per case and seed 101. With differing dust costs and zero grey offset the standardisation fit gave 0.065 ± 0.011 mag. The population fit gave a grey component of 0.020 ± 0.015 mag. With an injected grey offset of 0.060 mag the corresponding estimates were 0.070 ± 0.010 and 0.072 ± 0.015 mag. These are single realisations under the example's assumptions.

A catalogue replay used 150 previously studied GSWLC-X2 galaxies in three mass strata, including 147 with both positive PS1 Kron and Tractor model r fluxes. PS1 minus Tractor had median +0.196 mag before foreground correction and +0.192 ± 0.015 mag after it (NMAD 0.114 mag, standard error of the median from 400 row resamples, seed 17). Direct conversion of the released columns agreed with the software within 0.00007 mag. The different apertures and responses make this a check of the inputs, with no zero-point adjustment. These galaxies were also used to choose settings.

For ZTF DR2 we selected 1,735 of 3,628 references with positive redshift below 0.08 and positive errors below 0.3 in x1 and 0.05 in c. We drew 60 with pandas seed 3 and another 60 from the remainder with seed 20261224. The [Python recipe](python.md#fit-a-local-light-curve) used SALT2 T21, sncosmo 2.12.1, the released redshift and Milky Way reddening, CCM89 and the [filter-dependent flux uncertainties](https://arxiv.org/html/2406.02073v2#S3). The fit found its own start date. All 120 converged. Only 55 and 51 had `quality="ok"`. In the two samples 52 and 50 agreed with the published colour to within 0.0001. The largest absolute x1 difference among the 106 `ok` fits was 0.60, and the largest brightness difference was 0.032 mag, from the x0 ratio. A separate 49.6 day discrepancy was flagged for parameter bounds and date ambiguity. Seven fits retained a total of 23 epochs outside the window at the fitted date. No eligible epoch inside was omitted. The largest x1 difference among the `ok` fits occurred for an object with two such extra points. These are same-survey comparisons with shared inputs, with no guarantee of matching the published fit or its selection.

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
| Full host-decision rules | 3,000 synthetic scenarios | 0 discrepancies with the original's redshift rule; 44 with ours (7 in class, 2 in host) |
| Nearest-neighbour host lookup | 6,796 public positions (real) | 100% identical |
| Colour stellar mass (`measure.mass_from_tractor`) | 400 public hosts (real) | Max difference 0.00005 dex |
| 23 host parameters (size, density, $v_{\text{esc}}$, inclination, SN site, SFR, class) | ~2,900 ZTF DR2 hosts (real) + synthetic inputs | All within 0.00004; curve-of-growth stop radius within 2% |
| Aperture photometry, PSF matching, empty-sky noise scaling | Synthetic images | Identical to floating-point roundoff |
| ZTF forced-photometry cleaning | 25,151 epochs (synthetic) | Identical up to version 0.8.0. Now different on purpose (baseline taken after the zero point, its error included): flux shift 0.12σ in the median, errors ×1.08 in the median, ×2.3 at the 95th percentile |
| Peak, second maximum, tail slope, $t_\gamma$ | 72 CSP, 79 & 132 ZTF DR2 light curves (real) | Identical |
| SN line velocity & pEW (`snspec`) | 476 ZTF DR2 spectra (real) | Median $\Delta v = +0.3$ km/s (NMAD 14.5), $\Delta\text{pEW} = +0.5$ Å (NMAD 0.55) |
| Host emission lines, $D_n4000$, H$\delta_A$ | 40 SDSS & 164 DESI DR1 spectra (real) | Identical when ported. Two later corrections change some line fluxes on purpose: masked pixels on a line, and the width of weak blue lines |
| Dust extinction laws (`dustlaw`) | 1,100–30,000 Å | Within $10^{-14}$ of `extinction` package |
| SFD98 lookup, CMB conversion, flow corrections | Random synthetic inputs | Identical to floating-point roundoff |
| Experiment-log indexer (`logbook`) | One long log (real) | 608 / 608 entries matched |

One host rule differs from the original on purpose. A redshift from a galaxy catalogue counts only for an image source within 1.5″ of the catalogue's position; the original gave it to every source in the 5″ group of votes. In real fields, 7 of 44 NED redshifts found 1.5–5″ from a source disagree with that source's own spectrum, against 6 of 697 within 1.5″.

---

## 3. Benchmarks Against Published Real Datasets

### Light Curves & Colours

| Benchmark | $N$ | Result (`sncandler` − published) |
|---|---|---|
| SALT2 refit vs. ZTF DR2 (independent model errors, `night=0`, as in the release) | 60 | $\Delta x_1 = +0.004$ (NMAD 0.053), $\Delta c = 0.000$ (0.010), $\Delta t_0 = +0.006$ d (0.044) |
| **SALT3-NIR against SNANA** (`SALT3.P22-NIR`, same photometry, filters, dust and windows; REAL public DES-SN5YR, griz) | 1,551 | $\Delta m_B = 0.000$ (NMAD 0.003), $\Delta x_1 = 0.000$ (0.028), $\Delta c = 0.000$ (0.002). The 300 that plain sncosmo loses agree as well: 0.003, 0.032, 0.002. Errors 2 to 5 % smaller than SNANA's |
| The same with SALT3 (`SALT3.K21-Frag`) | 1,581 | −0.001 (0.004), −0.001 (0.038), 0.000 (0.004); errors 4 to 6 % smaller |
| **A SALT3 surface from a folder against SNANA** (`SALT3.DOVEKIE` of the DES-Dovekie release, same setup and data) | 1,466 | $\Delta m_B = 0.000$ (NMAD 0.003), $\Delta x_1 = 0.002$ (0.030), $\Delta c = 0.000$ (0.002), no trend of distance with redshift. Errors 3 to 6 % smaller than SNANA's. |
| **Own integration and least squares (since 0.12) against sncosmo's**: band fluxes with `salt2`, `salt3`, `salt3-nir`, two dust laws, z 0.03 to 1.1 | 4,000 points | Equal to 1e-15 of the peak flux |
| The same, whole fits of REAL DES-SN5YR with `salt3`, `salt3-nir` and `SALT3.DOVEKIE` | 1,635 each | Quality the same for 4,901 of 4,905. Parameters differ by 0.004 of their errors (NMAD), errors by 0.03 % in the median. Against SNANA nothing changes: 1,468 with `SALT3.DOVEKIE`, 0.000 (0.002), 0.002 (0.027), 0.000 (0.002) |
| The same, REAL ZTF DR2 with `salt3`, `salt2` and `salt3-nir` | 449, 225, 225 | Parameters differ by 0.004 of their errors (NMAD). The quality changes for 2 or 3 in each, all with few points or a bad fit |
| Fits that had not settled | 1,598 `ok` DES fits | 8 with `salt3` move by more than 0.2 of their errors, one by 2.6. In noisy curves the solution and its model errors changed in turns, and version 0.11 kept whichever came last. Now they agree with each other |
| SALT3 on nearby, well measured supernovae (CSP, CfA and others, most of them used to train the model) | 142 | Median $\chi^2$ per degree of freedom 0.56, largest 2.6; none called `poor_fit` |
| $\Delta m_{15}(B)$ vs. Krisciunas+17 (CSP) | 58 | $-0.005$ mag (NMAD 0.034) |
| Peak epoch vs. Krisciunas+17 (CSP) | 58 | $-0.06$ d (NMAD 0.23) |
| $r$-band second maximum vs. Deckers+25 | 79 | $+0.08$ d (NMAD 0.47) |
| Format readers: DEHVILS ASCII, Pantheon, DES-Dovekie | 96 files / 1,048 / 1,820 rows | 100% parsed cleanly |

**SALT3 without a starting date.** The reference is the fit started at the published date. "Wrong" means more than 5 days or 0.3 mag from it; "kept" means not called `at_bound` or `t0_ambiguous`. The thresholds were set on other supernovae.

| Light curves | $N$ | This version | Version 0.8.0 |
|---|---|---|---|
| Whole curves of Foundation, PS1, DES, SDSS, SNLS, YSE DR1 and ZTF DR2 | 1,118 (1,008 for 0.8.0) | None wrong; 1 called `t0_ambiguous`, 11 `poor_fit` | 1 wrong, not flagged |
| First point 5 d before / at / 10 d after / 20 d after maximum | 300 / 300 / 297 / 282 | Right and kept: 285 / 273 / 175 / 88. Wrong and kept: 5 / 19 / 74 / 59, of these still `ok`: 3 / 7 / 16 / 5 | 289 / 272 / 184 / 104. Wrong and kept: 9 / 26 / 90 / 108, none of them flagged |
| Peak signal-to-noise lowered to 8 (synthetic noise added) | 300 | Right and kept: 290 | 291 |
| Dusty ZTF DR2 supernovae (c above 0.3), first point 4 d before maximum, no date given | 104 | 37 right and kept, 14 wrong and kept, 32 right but called `t0_ambiguous` | 56 right, 38 wrong |
| The same with the exact date given | 104 | 94 right, 7 wrong | 52 right, 44 wrong |

One of the 300 supernovae led to the rule on spikes, so that rule has no independent test.

### Supernova & Host Spectroscopy

| Benchmark | $N$ | Result |
|---|---|---|
| Si II λ6355 velocity vs. Burgaz+25 (ZTF DR2) | 476 | $-96$ km/s (NMAD 233) |
| Si II λ6355 pEW vs. Burgaz+25 (ZTF DR2) | 476 | $+0.4$ Å (NMAD 5.3) |
| Si II λ6355 vs. BSNIP | 18–29 | Velocity $-53$ km/s (NMAD 212), pEW $-1.0$ Å (NMAD 1.6) |
| Same-night repeat Si II λ6355 velocity | 137 pairs | Scatter = $1.4\times$ formal error; calibrated to $1.0\times$ with repeat floor (set on this sample) |
| SN 2011fe Si II λ6355 velocity, five instruments vs. SNIFS | 13 | rms 130 km/s: $3.8\times$ `v_err`, $1.2\times$ `v_err_tot` |
| High-velocity Si II λ6355 flag vs. Harvey+25, all before maximum | 312 | 47 of 81 found (58%); 4 of 231 false (1.7%) |
| Unstable Si II λ6355 velocities set to nan, public slit spectra from −20 to +20 d | 1,202 | 45: 9% before −8 d, 2% from −8 to +10 d |
| Host $D_n4000$ & Lick indices vs. MPA-JHU | 26–40 | All offsets ~0.002 |
| Host $\log(\mathrm{H}\alpha/\mathrm{H}\beta)$ vs. MPA-JHU | 102 | $+0.008$ (NMAD 0.022) with starlight subtraction; **$+0.145$ without** (20 spectra) |
| Other host lines vs. MPA-JHU | 86–210 | $[\mathrm{N\,II}]/\mathrm{H}\alpha$ $+0.006$ dex (0.015), $[\mathrm{O\,III}]/\mathrm{H}\beta$ $+0.022$ (0.034), EW(H$\alpha$) $-0.02$ Å (0.31), $D_n4000$ $-0.003$ (0.002), H$\delta_A$ $-0.13$ Å (0.24) |
| Masked pixels on lines, SDSS spectra vs. MPA-JHU | 220 | Spectra that lose a group of lines: 21 → 2. Hβ of the corrected spectra: $+0.053$ → $+0.008$ dex |
| Host emission lines vs. DESI DR1 (starlight subtracted) | 185 spectra | Hα $-0.004$ dex (0.045), Hβ $-0.014$ (0.060) |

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
| `fit_tripp`, no grey step, dust cost 3.9 mag per mag of colour in low-mass hosts and 2.8 in massive ones | **Returns 0.06 (with a magnitude limit) to 0.09 mag**: such a step is not grey |
| Step in a deep and a shallow survey, true 0.050 (x1 errors 0.18 / 0.65) | `fit_tripp` 0.050 / 0.050; least squares with a width column **0.047 / 0.021** |
| Two surveys, offset 0.05 mag, 20% and 60% low-mass hosts, true step 0.060 (100 samples) | 0.061 ± 0.001 with `groups=`; **0.080** without |
| Two surveys whose mean x1 differs by 0.6 and mean colour by 0.04, x1 error 0.9, true step 0 (60 samples) | 0.000 ± 0.002 with `groups=` |
| 120 surveys of 5 / 60 surveys of 10, about 70% of them with one kind of host only, true step 0.050 (240 samples each) | 0.049 ± 0.001 / 0.051 ± 0.002; coverage 68% / 95% and 70% / 95% (1σ / 1.96σ) |
| `fit_tripp` + `bootstrap_tripp`, surveys of 20 to 100 supernovae (150 samples each) | Coverage 74–81% / 96–99% |
| Host masses with errors of 0.5 dex, mean x1 differs by 0.8, true step 0.080 | `fit_tripp` 0.073 ± 0.001; a step of 0 stays 0 |
| `effect` with 1 / 2 / 3 / 5 low-mass hosts among 100 (300 samples each) | True value inside 1.96σ in 98 / 97 / 96 / 96%. The bootstrap error alone was 0.012 for a true 0.115 with one host |
| `eiv.lr_test` without a step, one survey, mean x1 differs by 0.8 | p < 0.05 in 4.5% (400 samples of 500) and 6.0% (2,500 of 600, also with unsure masses and skewed colours) |
| `eiv.lr_test` without a step, 2 to 100 surveys (900 samples) | p < 0.05 in 5% |
| Colour distribution (`dustlaw.fit_core_tail`) | Bias $< 0.001$; 1σ coverage 59%–66% (slightly under-dispersed) |
| Colour and brightness together (`dustlaw.fit_joint_core_tail`), error correlation 0.7 (20 samples of 1,500) | With the (mB, x1, c) covariance: intrinsic slope 2.04 (true 2.0), dust cost 3.96 (4.0), scatter 0.102 (0.10). With the errors called independent: **2.75**, 3.96, **0.062**. Formula errors cover 55–78% |
| One dust law through band residuals (`dustlaw.one_law`), 12 cases of 400 draws | The E(B−V) error covers the truth in 67–69%, the R_V interval in 67–70% |
| Gaussian + gamma colour density (`color_columns.column_terms`) | Log density within $10^{-13}$ of a 60-digit evaluation |
| Host emission lines ($\mathrm{S/N} = 5\text{–}40$) | Bias $0.03\sigma$; coverage 72%; 0 / 900 false detections on pure noise |
| Host equivalent widths, 6 to 280 Å | Scatter 0.96–1.01 of the quoted error (up to 7.8 without the error of the continuum) |
| SN Si II λ6355 velocity ($\mathrm{S/N} = 40$) | Bias $+10$ km/s; 1σ coverage 68% |
| Na I D filter and boxcar (`snspec.matched_filter_ew`), single spectra | Scatter 1.07–1.16 and 1.10–1.22 of the quoted error |
| ZTF forced photometry with exact errors, 10 / 15 / 30 / 100 / 300 baseline epochs | Scatter 0.99 / 0.97 / 0.97 / 1.00 / 1.03 of the quoted error (version 0.8.0: 3.9 / 1.43 / 1.18 / 1.04 / 1.03) |
| GP $\Delta m_{15}$ at 3-day cadence | Biased low by 0.02–0.065 mag; peak early by 0.2–0.6 d (GP over-smoothing) |
| Blank-sky apertures | On these images the raw variance underestimates the scatter by $3.3\times$ (median of real cutouts: $2.4\times$); calibrated to $1.13\times$ |

### Grey Step, Dust and Selection in One Fit (`popfit`)

All data are SYNTHETIC (`popfit.world`): 1,000 supernovae per sample, 40 samples per cell, mass error 0.12 dex, correlated errors, a magnitude limit, |c| < 0.3 and |x1| < 3. "Near" is z = 0.015–0.12, "deep" z = 0.08–0.85. Where dust differs, low-mass hosts have a dust cost of 3.9 instead of 2.8 and 20% less dust. Steps are in mag, positive where low-mass hosts are fainter.

| World | True grey step | `popfit` near | `popfit` deep | `fit_tripp` near / deep |
|---|---|---|---|---|
| Neither | 0 | +0.004 ± 0.003 | 0.000 ± 0.003 | +0.003 / 0.000 |
| Dust differs | 0 | +0.002 ± 0.002 | 0.000 ± 0.003 | **+0.061 / +0.064** |
| Grey step | 0.050 | 0.046 ± 0.002 | 0.052 ± 0.003 | 0.048 / 0.051 |
| Both | 0.050 | 0.052 ± 0.002 | 0.045 ± 0.003 | 0.110 / 0.111 |

**Errors.** 320 fits with the right model: all converged. The quoted error covers the grey step in 68% and 95% (1 and 1.96 errors), the change of the dust cost in 67% and 95%, the dust part in 74% and 98%. An earlier run of 1,060 fits gave 68 / 95, 68 / 96 and 70 / 97%. Typical errors: grey step 0.015 mag, dust cost 0.16, its change 0.24, mean dust colour 0.011, intrinsic slope 0.26.

**Large samples.** 160 samples of 6,000: grey step off by −0.0004 ± 0.0005, alpha by −0.0003 ± 0.0002.

**Several surveys.** Two surveys that differ by 0.7 in mean x1, 0.04 in mean colour, in depth and in host mix (480 fits, about 1,300 supernovae each): grey step off by −0.002 ± 0.001. With one mean for both surveys the change of x1 with the host came out as 0.92 for 0.60.

**Wrong assumptions**

| What is wrong | Shift of the grey step | Also |
|---|---|---|
| Limit off by ±0.2 mag | +0.001 ± 0.001 | mean dust colour +0.009 / −0.008 |
| Logistic selection | +0.003 ± 0.002 (80 samples; an earlier 96 gave −0.002 ± 0.003) | |
| Limit left out | +0.001 ± 0.002 | mean dust colour 0.025 too small |
| Rounder dust (gamma law, shape 2) fitted as exponential | **+0.017 to +0.020 ± 0.002** | intrinsic slope +0.3; no shift when dust does not differ |
| The same, fitted with `dust_shape=2` (40 samples) | −0.003 ± 0.003 | intrinsic slope +0.02 ± 0.04 |
| Dust of shape 0.7 fitted as exponential | −0.006 ± 0.002 | intrinsic slope −0.2 |
| Two-peaked x1, or a bent width slope | +0.001 ± 0.002 | 100 samples each, no magnitude limit |
| A step at log M = 10 fitted as a line | 0.036 to 0.038 for 0.050 | `nll` worse by 11 to 25 on average, worse in all 220 samples |
| A line fitted as a step | 0.045 for 0.041 | `nll` worse by 12 to 17 on average |

**A second generator,** written separately, whose errors grow with 10^(0.4 m): dust that differs and no grey step gives −0.001 ± 0.002 (40 samples), and −0.000 ± 0.004 with errors three times larger. With the large errors the mean x1 comes out 0.05 too high, because a missed supernova would have had larger errors than the listed ones; the changes with the host are not affected.

**Two host variables.** The mass acts (−0.06 mag per dex) and is known to 0.3 dex. A second variable follows the mass, is known better and does nothing. `popfit` gives −0.0605 ± 0.004 and +0.001 ± 0.006 (24 samples).

**No dust.** With 300 supernovae and no dust, 1.96 errors hold the true grey step in 80% of the converged fits, in 87% with the bootstrap, and in 94% when dust is not allowed to follow the host. `notes` says when this applies.

**Small surveys.** 800 supernovae in all, 48 samples each. 40 surveys of 20: grey step right to 0.003, intrinsic scatter 9% and intrinsic slope 0.06 too small. 80 surveys of 10: 0.003, 20% and 0.8. 160 surveys of 5: the intrinsic slope is lost (3.4 too small), and 9 of 48 fits do not converge.

**Transfer** (`popfit.transfer`, near → deep): with the same physics p < 0.05 in 5 of 100 pairs. It fails in 19 of 20 when the deep survey has no grey step (0.05 mag), in 20 of 20 when it has one dust cost, in 14 of 20 when it has 30% less dust. With errors three times larger only 21–38% of real differences are found.

**Numerics.** Log density against direct integration: $10^{-12}$ (gamma-law dust: $2\times10^{-10}$). Log of the selected fraction: $10^{-6}$ in the median, below $10^{-4}$ for nine rows in ten, at worst 0.02 (colour errors above 0.07 and costly dust); a finer rule moved no parameter by more than 0.005 of its error. Without dust it equals `fit_tripp`.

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
| SALT fit (from alerts), larger sample: 102 of 163 pass the coverage cuts | $\Delta t_0 = +0.04$ d (NMAD 0.22), $\Delta x_1 = -0.02$ (0.31), $\Delta c = +0.005$ (0.030); none off by more than 5 d |

Offline fault-injection tests disabling each archive one by one all pass: every outage is reported as `service_failed`, never `not_found`.

### ZTF Difference-Image Photometry & Fake-SN Injection (`ztfimg`)

With `order=3, psf_err=0` the fluxes are identical to the original code on 253 images of 3 supernovae (errors to $10^{-15}$). The defaults differ on purpose since version 0.9.0.

| Benchmark | Sample | Result |
|---|---|---|
| Flux ratio vs. ZTF DR2 forced phot (DR2 baseline) | 6 SNe, 105 epochs | 0.9995 overall, scatter 0.0018 (0.9990–1.0014 per SN); version 0.8.0: 1.0039, 0.0040 |
| Flux ratio vs. ZTF DR2 forced phot (own baseline) | 6 SNe | 0.995–1.005 per SN |
| SALT parameters vs. ZTF DR2 | 6 SNe | $\Delta x_1 = +0.05$ (NMAD 0.12), $\Delta c = -0.006$ (0.011) |
| SN 2021hpr (14 mag) vs. ZTF alerts | 34 epochs | g $-0.005$ mag; r $0.000$ above 1.8″ seeing, **$-0.030$ below** (cause not known; reported by `ap_ratio`, not corrected) |
| Same-night repeats, signal-to-noise above 100 | 7 pairs, SN 2021hpr | Scatter 0.86 of the quoted error (5.4 in version 0.8.0) |
| Same-night repeats, signal-to-noise 25–100 | 11 pairs, 7 SNe | Scatter 0.82 of the quoted error |
| One bad pixel on the source (synthetic) | S/N 20–1000 | Largest error that stays `usable`: 33% at S/N 20, 12% at 50, 7–10% from 100 on |
| Fake-SN injection on blank sky (synthetic) | 2,856 | $0.9993 \pm 0.0004$; with other random seeds $1.0004 \pm 0.0004$ |
| Fake-SN injection on host light (synthetic) | 3,397 | $1.0000 \pm 0.0004$; true error requires $1.18\times$ scaling |
| Stars on Roman's 0.11″ pixels, F062 to F184 (synthetic, no noise; `tests/validate_undersampled.py`) | 60 per band | PSF stamp 4 times finer than the image: flux error 0.01 to 0.10 %, scatter 0.01 to 0.04 %. Stamp on the image's pixels: $-9.1$ (scatter 3.8), $-8.3$, $-7.2$, $-4.4$, $-1.4$ and $0.0$ % (0.07) |

Two fixes came from inspecting early runs: masking internal invalid pixels (fixed a $-15\%$ drop on one SN) and expanding baseline estimation from 8 sparse epochs to the 20 nearest epochs (fixed 3.5% and 9% offsets on 2 / 6 SNe). Injections use the PSF of the fit, and DR2 uses the same PSF stamps, so neither tests an error of the PSF model. The aperture-to-PSF ratio (`ap_ratio`) does.

### UV–IR Host SED Fitting (`hostsed`)

150 real galaxies assembled automatically by sky coordinate.

| Benchmark | Result |
|---|---|
| Mass vs. GSWLC-X2 (matched IMF) | $-0.09$ dex (NMAD 0.10); fixed Calzetti: $-0.07$ (0.08) |
| Mass vs. MPA-JHU | $+0.06$ dex |
| SFR scatter vs. GSWLC (111 star-forming galaxies) | 0.28 dex (fixed Calzetti: 0.50 dex) |
| Passive vs. star-forming agreement with GSWLC | 87%–94% |
| Fast grid fit vs. `Bagpipes` (25 galaxies) | Mass $-0.004$ (0.045), SFR $+0.02$ (0.19) |
| Mass vs. the colour mass `measure.mass_from_tractor` (59 galaxies, $\log M$ 9.5–10.5, $z < 0.12$) | $+0.156 \pm 0.011$ dex (NMAD 0.07) |
| Synthetic recovery (same SFH family) | 1σ coverage 64%–73% |
| Synthetic recovery (mismatched SFH family) | Mass bias 0.10–0.26 dex; **age bias 0.4–1.0 dex** |

Freeing the UV attenuation slope was selected on a separate 30-galaxy set after the first fixed-Calzetti run; both numbers are reported above.

### Model Comparison, Cosmology Shifts & SNANA (`compare`, `cosmoshift`, `snana`)

| Benchmark | Result |
|---|---|
| Synthetic CV with true gain (150 draws, true 8.35 mmag) | Bias $-0.27$ mmag; 1σ coverage 75% |
| Synthetic CV under null (300 draws) | Bias $< 0.02$ mmag; error bar ~2× conservative |
| `cv_eiv`, `gain_brightness` (40 synthetic samples of 800, step 0.06 mag) | Gain 2.47 against true 2.66 mmag; coverage 70% / 95% |
| `cv_eiv`, `gain_total` (same samples) | Gain 1.72 against true 1.88 mmag; coverage 80% / 97% |
| Errors from the observed Hessian in `cosmoshift` (1,131 fits of 72 synthetic samples) | Within 2.5% of a fourth-order difference; within 0.02% on DES-SN5YR |
| `cosmoshift` vs. 19 published values | 16 / 19 match; **3 misses are CMB+BAO+SN combinations** ($w$ high by ~0.02, $\Delta\chi^2$ low by ~2.5) |
| Chunked vs. monolithic SNANA (two clusters, 50 SNe each) | Every column identical |
| Cross-version SNANA drift | Up to $\Delta x_1 = 0.07$ |
| `population_check` against numerical integration (60 synthetic maps of 2 to 14 nodes) | Mean and SD agree to $10^{-9}$ |
| M0DIF header (reference cosmology) | Read in more than 3,000 SALT2mu files, also where the reference is written as a formula; `MUREF` is the reference distance at the bin's zHD to 0.2 mmag (one file) |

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
- The COSMOS check covers one southern field with data in all four bands. In the north, and wherever one band has no data, version 0.8.0 used the server PSF for every band, and read the northern g and r stamps with the wrong pixel scale. Stars in northern images at 5 positions now have the same width as the stamps (1.2–1.7″ against 1.1–1.7″ in r).
- Total-flux errors (synthetic, 5 × 100 draws, n = 1–4): scatter 0.95–1.09 of the quoted error (1.9–7.2 in version 0.8.0). Correlated pixel noise is not included.
- Stars (synthetic, S/N 100–1000): 90–100% come back as upper limits. Version 0.8.0 called most stars above S/N 300 resolved.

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
- WISeREP labels: 68 of 68 files get their air or vacuum label with unchanged wavelengths. Of 690 records, 2 are in vacuum and micron (JWST).
- Forced-photometry ledgers on local fake servers, with random faults and stops, started by version 0.8.0 and continued by this one: 6,800 ATLAS runs and 1,600 IPAC runs. This version sent no position a second time without the user's word, and every run finished. In 38 ATLAS runs, all with a second user of the same tags, one task stayed on the server.
- **Note:** Submission to the ATLAS and IPAC servers has only been tested against local fake servers.

### Packed Folders (`closeout`)

680 random synthetic folders, with the pack, clear and restore processes killed at random: no file was ever missing from both the folder and the checked bundle, and every folder came back whole, also from bundles made by version 0.8.0.

---

## 6. End-to-End Host Pipeline Benchmarks (v0.4)

Each component was tuned on one half of its sample and evaluated on the held-out half before running the full pipeline from supernova positions against published host tables.

### Planted-SN Host Recovery (`hosts`, `query.find_host`)

Synthetic SN positions planted inside real spec-$z$ galaxies (630 DESI DR1, 110 SGA, 70 low-latitude 2MRS, 85 random sky; `tests/validate_hosts_planted.py`):

| Held-out evaluation half | Before v0.4 | v0.4 |
|---|---|---|
| Correct host recovered | 0.924 | 0.937 |
| Fraction graded `firm` | 0.44 | 0.80 |
| Purity within `firm` | 0.987 | 0.991 |
| False `firm` on neighbour when true host is removed from all catalogues | 0.9% | 5.9% |

A new draw of 1,151 synthetic positions in 410 other real galaxies gave the right host for 99.5% of the `firm` answers when the host has a spectrum, and 99.3% when it has none. With hidden hosts counted at their expected share it is 99.2%.

On the held-out half, predicted $P(\text{host})$ is on the safe side above 0.8, with hidden hosts counted at their expected share: bins with mean predicted 0.71, 0.87, 0.93, 0.97 and 0.997 are right in 0.62 ± 0.06, 0.995, 0.97, 0.999 and 0.998 of cases.

**Two galaxies in the light.** Real hosts at z = 0.03–0.3 were placed side by side (synthetic pairs), and positions were drawn where each holds at least 2% of the light. Since version 0.9.0 `p_host` counts the light of every catalogued galaxy at the supernova, weighted by redshift evidence, whether or not a catalogue named it. Held-out half, 129 fields:

| Light share of the other galaxies | Mean `p_host`, before | Now | Right |
|---|---|---|---|
| Below 0.02 | 0.976 | 0.979 | 0.979 ± 0.003 |
| 0.02–0.1 | 0.978 | 0.929 | 0.921 ± 0.006 |
| 0.1–0.3 | 0.960 | 0.776 | 0.799 ± 0.012 |
| Above 0.3 | 0.926 | 0.445 | 0.493 ± 0.017 |

The fitted weight of the others' light is 1.21 ± 0.15; 1 would mean that the supernova rate follows the light. Two cases stay wrong. When the other galaxies have no redshift and hold more than 0.3 of the light, `p_host` is too low (0.39 against 0.57 ± 0.08 in real fields). A companion at the same redshift that the catalogue blends with its bright neighbour is taken as a piece of it: such pairs get 0.96 and are right in 0.84 ± 0.03.

**779 published hosts.** The rules were run on saved replies for 150 ZTF DR2, 150 PS1, 299 Asiago, 80 DES and 100 SDSS-II supernovae. They saw only the position and the redshift (error 0.001). A match means centres within 1.5″, for Asiago 5″ (10″ for approximate coordinates).

| Rules | Centres that agree | `firm`: agree / all |
|---|---:|---:|
| First comparison | 746 | 691 / 710 |
| Flags for doubtful cases added | 747 | 670 / 685 |
| Centre checked against the peaks and spectra around it | 751 | 651 / 658 |
| Version 0.9.0, with the search circle below | 751 | 653 / 660 |
| Version 0.9.0, with the light of every other galaxy in `p_host` | 751 | 643 / 650 |
| Version 0.10.0, with redshifts taken from the supernova kept apart from those of the galaxy | 752 | 646 / 653 |
| With the measured share of hidden hosts (next paragraph) | 752 | 653 / 660 |

These records were inspected while the rules were developed. They show that nothing got worse; they are no independent calibration. The published positions may share errors with the catalogues, and agreement in position does not prove that a galaxy is the true host. The third step took the grade `firm` from 27 matches, of which 19 were right; the last step took it from 18 and gave it to 8, and all these 26 agree with the published host.

**The share of hidden hosts.** `p_none` starts from the share of supernovae whose host is fainter than the catalogue. The first version of that share came from a mass function and a fixed mass-to-light ratio. At r = 23.5 and z 0.6–1 it gave 16 %, where REAL galaxies in COSMOS give 61 %. It is now taken from the observed light of REAL galaxies in two other fields (55 %). The terms that weigh the evidence had to be fitted again. In the first fit, hidden hosts were made by taking any galaxy out of the catalogue. Of the galaxies then named, 61 % were satellites or pieces of the one removed, so the fit learned that a galaxy close to the supernova means little. Now only hosts fainter than r = 21, empty sky and two deep fields are used. The third field and half of the planted positions are kept for the test.

28,000 SYNTHETIC positions in REAL deep fields, redshift known to 0.001 or 0.08, new positions:

| Depth | Hidden hosts | Mean `p_none`, before | Now | Log loss of `p_host`, before | Now | `firm`: wrong / all, before | Now |
|---|---|---|---|---|---|---|---|
| r = 23.5 | 0.597 | 0.540 | 0.605 | 0.091 | 0.075 | 15 / 2,131 | 16 / 2,228 |
| r = 25.4 | 0.287 | 0.227 | 0.276 | 0.127 | 0.102 | 14 / 3,594 | 20 / 3,963 |
| r = 26.6 | 0.128 | 0.091 | 0.103 | 0.137 | 0.125 | 41 / 4,453 | 58 / 4,910 |
| Roman, H = 26.2 | 0.026 | 0.043 | 0.039 | 0.090 | 0.085 | 37 / 5,357 | 55 / 5,875 |

The Roman row uses 26.2 as if it were a depth in r. With 27.2 (galaxies this faint are 1 mag fainter in r than in H) the mean `p_none` is 0.026.

| Predicted, all depths | 0.35 | 0.66–0.68 | 0.85 | 0.93 | 0.97 | 0.995 |
|---|---|---|---|---|---|---|
| `p_host`: right | 0.40 | 0.65 | 0.83 | 0.91 | 0.95 | 0.994 |
| `p_none`: hidden | 0.45 | 0.74 | 0.89 | 0.92 | 0.95 | 0.993 |
| `p_none` before: hidden | 0.52 | 0.89 | 0.98 | 0.996 | – | – |

The table holds all three fields. Other positions with another law of offsets, host rates by mass alone and other redshift errors (5,000 for each depth, redshift known), only in the field kept aside: log loss of `p_none` 0.035, 0.056, 0.066 and 0.021 (0.091, 0.120, 0.094 and 0.034 before); `p_host` of 0.67, 0.86, 0.93, 0.97 and 0.997 is right in 0.62, 0.88, 0.92, 0.98 and 0.997. That field did help to choose which terms `p_none` has.

Near and with the Legacy Surveys, the case of most users, little changes. 4,300 other SYNTHETIC positions in and beside 619 REAL DESI galaxies, redshift known, hidden hosts (empty sky and satellites) at their expected share: log loss of `p_host` 0.065, 0.031, 0.057 and 0.092 at z below 0.03, 0.03-0.1, 0.1-0.3 and 0.3-0.6 (0.065, 0.032, 0.059 and 0.093 before). Of the true hosts 90, 94, 93 and 89 % are `firm` (90, 93, 91 and 86 % before), and 0.1, 0.3, 0.7 and 1.4 % of the `firm` ones are wrong (0.3, 0.3, 0.7 and 1.4 %). In a second test of bright galaxies taken out of all catalogues 11.0 % of 2,922 answers are `firm` (8.7 % before); 93 % of these name a piece or satellite within 2.5 half-light radii or 3 arcsec of the lost galaxy.

Both measures are better in each of five redshift bins from 0.1 to 2.5. In the field kept aside, the terms for `p_none` alone give a log loss of 0.049 (0.077 before). On the planted half kept aside, in REAL catalogues, they give 0.047 (0.058 before, if the new share is true) and `p_host` 0.056 (0.057). The price: when a bright galaxy is taken out of all catalogues, a neighbour is `firm` in 9.0 % of the cases (7.4 % before). With hosts fainter than r = 21 it is 1.9 % in both versions, on empty sky 7 of 170 (3 before).

**Search circle and survey gaps.** The image vote used to stop at 30 kpc. Since version 0.9.0 it also takes a galaxy within 5 light radii, inside 60″ (120″ below z = 0.02) and 100 kpc. Where the Legacy Surveys have a gap, Pan-STARRS gives the vote. The limit of 5 light radii was chosen with the planted set and the 40 supernovae; the last three rows are the check on other data.

| Check | Before | After |
|---|---:|---:|
| Planted, held-out half: correct host | 0.937 | 0.940 |
| 1,408 planted positions without their host, or on empty sky: neighbour `firm` | 5.5% | 5.7% |
| Many planted positions in 439 galaxies: `no_host` above 10^11 solar masses | 4.6% | 3.3% |
| 40 ZTF DR2 supernovae with the published host beyond 30 kpc: same host | 20 | 25 |
| 1,145 synthetic positions in 413 other galaxies: correct host | 0.980 | 0.983 |
| The same, true host removed: neighbour `firm` | 136 of 1,145 | 139 of 1,145 |
| 438 ZTF DR2 supernovae with saved replies: same host as published | 421 | 422 |

A small galaxy on the outskirts of a big one often loses: of synthetic dwarfs placed within 5 light radii of a real bright galaxy, 63–65% were named. The gap test was tried at 57,180 random places in 953 fields. It fired at 32 places in one real gap and at 5 places in two good fields; its 8″ limit was set on the same fields.

In the earlier test of 120 unseen SNe (60 Neill+09, 60 Jones+18), 118 / 120 match within 10″, and **109 / 109 `firm` hosts agree** (previous code: 117 / 120 with 1 `firm` error). Weak spot: low-Galactic-latitude sky outside the Legacy Surveys. In the held-out half 39 positions lie there: the right host is named in 0.74 of the tests, and 0.40 of the answers are `firm` (all of these are right).

### Updated SED Fitting (`hostsed`)

| Benchmark | Result |
|---|---|
| Mass vs. GSWLC-X2 (446 galaxies, $0.01 < z < 0.30$) | $-0.07$ dex (NMAD 0.09); 1σ/2σ coverage **78% / 94%** (65% / 89% without the systematic terms) |
| Star-forming SFR scatter | vs. GSWLC: $0.25 \to 0.22 \to 0.19$ dex; vs. MaNGA Hα: $0.42 \to 0.22$; without UV: $0.27 \to 0.22$ |
| The last step above: a GALEX source that the quality cuts leave out is no longer a non-detection (41 of 445 galaxies) | rms of all 311 star-forming galaxies vs. GSWLC: $0.77 \to 0.60$ dex; more than 1 dex low: 27 → 21 |
| The same on 699 other GSWLC galaxies | 69 star-forming ones changed: rms $1.16 \to 0.63$ dex. About 2 of the 699 lose a limit that was probably true |
| Coverage when few grid models match (180 synthetic galaxies, 1–2% photometry) | $\log M$ 52% / 78% → 74% / 97%; $\log$ SFR 46% / 72% → 72% / 93% |
| Distance error in the catalogue route, one galaxy placed at 5 redshifts | Error of $\log M$: 0.080 → 0.112 dex at $z = 0.01$, 0.075 → 0.080 at 0.03 |
| Fibre photometry + spectral-index age vs. Gallazzi+05 | $+0.02$ dex (NMAD 0.12); 0.25 dex SFH-family spread (half included in error) |
| Corrupted catalogue photometry (e.g., shredded M101, NGC 1316) | 100% graded `bad`; ~1% false-rejection rate on normal galaxies |
| Unseen published host tables (130 hosts: Childress+13, Jones+18, Neill+09) | $+0.04$ to $+0.08$ dex, NMAD 0.13 / 0.19 / 0.23 (inter-paper scatter is 0.14–0.16 dex) |

### Strength of the Gas Light (`hostsed.fit(gas=...)`)

Young stars make the gas around them shine. `hostsed` takes this light from Bagpipes (Cloudy, log U = −3). Up to version 0.9.1 it was added at full strength. The factors now used come from 242 star-forming SDSS galaxies with GALEX to WISE photometry and MaNGA maps of the whole galaxy; 177 others test them in the first row. The other rows use the 446 galaxies of the table above, which did not set them either.


| Benchmark | Full strength (`gas="cloudy"`) | Now (`gas="sdss"`) |
|---|---|---|
| Model line over measured line, whole galaxies, $D_n4000 < 1.5$ (the 177 test galaxies) | Hα + [N II] 1.5, Hβ 1.8, [O II] 2.9, [O III] 5.0, [S II] 1.4 | 0.96, 0.99, 0.94, 1.04, 0.97 |
| The same against 3″ fibres of 270 other galaxies, no aperture correction | 2.2, 2.3, 3.7, 5.6, 2.3 | 1.5, 1.3, 1.2, 1.1, 1.8 |
| SFR vs. GSWLC-X2 (305 star-forming galaxies) | −0.040 dex (NMAD 0.20) | −0.007 dex (NMAD 0.20) |
| Mass vs. GSWLC-X2 (424 galaxies) | −0.056 dex (NMAD 0.085) | −0.066 dex (NMAD 0.087) |
| FUV of star-forming galaxies above $z = 0.105$, in units of its error (64) | −0.09 (NMAD 0.55) | −0.01 (NMAD 0.40) |

Change of single results, for galaxies with $D_n4000 < 1.25$: log M −0.02 dex, log SFR +0.03, light-weighted age −0.04. Old galaxies do not change. The broad bands alone do not tell the two strengths apart (mean change of the log evidence −0.1). One factor per line serves all galaxies: single ones scatter by 0.2 dex, [O III] by 0.3, and below 10^9.3 solar masses [O III] is twice as strong as the factor says.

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

Among 15 famous nearby SN hosts, 13 / 15 masses agree with z0MGS within 0.15 dex (**M101** moves from 4.93, an SED fit to the catalogue fluxes, to **10.3** vs. z0MGS 10.38; M82 is $+0.19$; NGC 1316 is $-0.2$ to $-0.3$ dex; NGC 5195 embedded in M51 is properly rejected). Synthetic disks injected into 12 real blank-sky fields are recovered within 2% total flux, whereas standard sky subtraction biases fluxes bright by 5% ($r$), 8% (W1), and 17% (NUV) — explaining the 0.03–0.13 mag faintward offset vs. published UV/W1 catalogues.

The background filter of the unWISE W3 and W4 images (Lang 2014) takes the light of galaxies larger than half its box (139″ in W3, 278″ in W4), and they are not used there. On 27 galaxies W3 is fainter than z0MGS by 0.06 mag (D25 radius below 45″), 0.14 (80–139″) and 0.3 to 1.4 (larger). The table above was made before this change. For 38 supernova hosts the change left the offset of the mass from z0MGS as it was (+0.013 dex; NMAD 0.070 before, 0.065 after).

Open issues: southern $i$-band is ~0.1 mag fainter; northern scatter is ~2× southern; SED SFR vs. z0MGS has NMAD 0.24 dex (39% differ $>0.3$ dex).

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

## 7. Rubin and Roman

### Light curves of Rubin and Roman cadence

The SYNTHETIC curves hold SALT3 itself, with one draw of its model error per band and night, and photon noise. Rerun the same cases with `python tests/validate_rubin_roman.py`. 'Scatter' is the rms of (fit - truth) / quoted error.

| Check | Sample | Result |
|---|---|---|
| 5 visits a night, LSST deep field, z 0.1 to 0.9 | 800 SYNTHETIC curves | Scatter of mB, x1, c: 0.97, 0.97, 0.99. With independent errors (`night=0`) 1.14, 1.67, 1.11 |
| 20 visits a night | 46 SYNTHETIC curves | 1.07, 0.84, 1.02. With independent errors 1.70, 2.64, 1.74 |
| One visit a night (null) | 792 SYNTHETIC curves | Same numbers with both settings; 0.98, 1.00, 1.02 |
| ZTF DR2, shared against independent model errors | 150 REAL curves | x1 errors +5 % in the median, +30 % for one in ten; x1 moves by 0.08 (rms); quality changes for 6 |
| Response to the redshift against refits | about 830 SYNTHETIC curves | Median d(mB, x1, c)/dz agrees to 0.04, 0.2, 0.03 |
| `salt_z_response` with a redshift error of 0.02 (1 + z) | 599 SYNTHETIC curves | Scatter of z, mB, x1, c 0.97 to 1.12; same as `fit_salt_photoz` in 193 of 198 |
| The same with 0.05 (1 + z) | 595 SYNTHETIC curves | Fails for some: 15 of 182 differ from `fit_salt_photoz`, z scatters by 1.4 to 3.3 of its error |
| Supernova light in the template, up to 40 % of the peak | SYNTHETIC curves | After correction mB is right to 0.01 and x1 to 0.11 (rms) |
| Start without a 5σ point | 390 SYNTHETIC curves and 150 of pure noise | 250 usable dates, 2 of them wrong; no noise curve accepted |
| Roman bands, OpenUniverse2024 (public SIMULATION, noise added), z 0.8 to 2 | 309 fits | Mean offsets mB -0.001, x1 -0.01, c below 0.002; scatter 0.89 to 1.06 |
| LSST bands, ELAsTiCC2 (public SIMULATION), z below 0.8 | 497 fits | Mean offsets mB -0.009 to -0.016, x1 +0.02 to +0.04, c -0.003 to -0.013; scatter 0.75 to 1.10, for mB 1.25 above z = 0.5 |
| Roman passband per detector | 100 SYNTHETIC curves per redshift | Distance shift 0.004 mag or less with the detector's curve; -0.013 ± 0.005 at z = 0.9 and +0.015 ± 0.008 at z = 1.3 with one curve for all |
| Rubin reader | 81 public light curves | Same rows and counts as the reader it replaces |

Time per fit on one laptop core, in seconds, with version 0.11 in brackets: LSST wide 0.015 (0.3), LSST deep with 2,500 visits 0.06 (0.6), Roman 0.02 (0.9). `fit_salt_photoz` takes 0.15 to 0.3 (1.5 to 4.3) and `salt_redshift_scan` with 18 redshifts 0.1 to 0.2 (0.7 to 2.0).

### Photometric redshifts of REAL supernovae

Public DES-SN5YR light curves (griz), `SALT3.DOVEKIE`, and the photometric redshifts of their hosts from the Legacy Surveys DR10 (Zhou et al., from models that had not seen the galaxy's own spectrum; median error 0.022). The answer is the fit at the spectroscopic redshift of the host. 1,378 supernovae of the DES Hubble diagram with a classifier's P(Ia) above 0.5 that pass the cuts at the photometric redshift.

| | Scatter (NMAD) | Pull width | Beyond 3 errors |
|---|---|---|---|
| Redshift: host alone | 0.0220 | 0.95 | 1.8 % |
| Redshift: `salt_redshift_scan` with the host's as prior | 0.0132 | 1.01 | 2.5 % |
| Redshift: `fit_salt_photoz` | 0.0126 | 1.27 | 7.5 % |
| Colour: fit at the photometric redshift | 0.039 | 1.36 | 13 % |
| Colour: scan, averaged over the redshift | 0.025 | 1.00 | 2.8 % |
| Colour: `fit_salt_photoz` | 0.023 | 1.24 | 8.8 % |

In mB and x1 the scan has pull widths of 0.86 and 0.92. Its mean colour is 0.005 ± 0.001 too red, a fifth of its error. For a population fit take the scan: one redshift with one error hides the second solution of a tenth of the curves (`z_ambiguous`, 112 of 1,378). The test found two faults of the scan, repaired in 0.12: redshifts where the solution did not settle, and hosts whose redshift error reaches redshifts without any band. Version 0.11 lost 6 of these supernovae, 0.12 none.

**From these to the step.** The same 1,832 supernovae at P(Ia) > 0.5 in both routes (`tests/des_photoz/`, 100 paired resamplings), host masses from griz at each redshift, one colour slope. Photometric minus spectroscopic:

| Route | Step (mag) | alpha | beta |
|---|---|---|---|
| `salt_redshift_scan` with `popfit.photoz_alternatives` | −0.014 ± 0.009 | −0.010 ± 0.003 | −0.03 ± 0.04 |
| Redshift error given only as a distance error | +0.027 | −0.009 | −0.04 |
| 1,938 candidates of any type with P(Ia) and a second kind, first route | −0.010 | −0.006 | −0.03 |

So alpha comes out 6 % low. Two things do not hold on a sample of this size. With dust and intrinsic colour fitted apart, the intrinsic slope is lower by 0.4 at an error of 0.16, while the sum of the parts agrees: do not read that split from photometric redshifts. And cuts on colour and width at the photometric redshift lose 17 % of the good type Ia in low-mass hosts but 5 % in massive ones, because faint galaxies have worse photometric redshifts; `popfit` does not know this loss.

Limits: the classifier had been given the spectroscopic redshift, and three in four of these hosts are bright enough to have had a spectrum in the training set of the photometric redshifts. Hosts of an LSST sample will be fainter.

### Uncertain hosts in a deep survey

`tests/validate_alternatives.py`: SYNTHETIC positions in REAL 3D-HST galaxies, z 0.1–2.5, 15,000 supernovae per survey, masses good to 0.15 dex, a step of 0.040 mag at 10^10 solar masses, supernova redshifts good to 0.001. Step in units of 0.001 mag, errors 0.1–0.3:

| Host used | r = 23.5 | 25.4 | 26.6 | Roman-like |
|---|---|---|---|---|
| The named galaxy | 32.3 | 32.2 | 33.6 | 35.1 |
| `firm` hosts only | 35.1 | 35.7 | 36.1 | 36.3 |
| Average over the candidates | 37.7 | 38.8 | 39.5 | 40.5 |
| The right galaxy, known | 39.7 | 39.8 | 40.1 | 40.3 |

Of 34,047 `firm` hosts in this test 187 are wrong. In `tests/validate_hosts_deep.py`, on the same galaxies, 99 % of the `firm` hosts are right at every depth when the supernova has a redshift good to 0.001 or 0.08.

**779 published hosts with a SYNTHETIC redshift error**, three draws each: with an error of 0.03, 2,246 of 2,337 are right and 21 `firm` ones wrong (version 0.10.0: 2,217 and 28); with 0.05, 2,236 and 22 (2,198 and 29).

**Euclid DR1**, live: 14 of 14 published hosts in the Deep Field Fornax within 1.5″, one of which the Legacy Surveys miss.

**Rubin alerts.** Light curves of the 77 supernovae that TNS listed as type Ia with a Rubin name and a redshift on 24 December 2026: 63 of 5,988 forced fluxes in 81 objects were dropped as failed or empty, and 52 of 77 SALT3 fits are `ok`. Where a fit to ZTF alerts alone predicts the flux, Rubin r differs by −0.007 mag (6 supernovae, scatter 0.07) and Rubin i by +0.11 mag (15 supernovae).

### Host masses at z 0.2–2.5 and the footing of a sample

`python tests/validate_hostsed_highz.py`, 2,819 REAL COSMOS2020 galaxies (i < 25), 2,613 where LePhare and EAZY agree on the redshift. Median (NMAD) of log M in dex, `prior="flat"` (the default up to version 0.11):

| z | all bands - LePhare | u to y - all | + J | + J, H | share above 10: u to y / all |
|---|---|---|---|---|---|
| 0.2-0.5 | +0.06 (0.09) | +0.03 (0.04) | 0.00 | 0.00 | 0.13 / 0.13 |
| 0.5-0.8 | +0.05 (0.08) | +0.15 (0.09) | +0.01 | -0.02 | 0.26 / 0.21 |
| 0.8-1.1 | +0.01 (0.08) | +0.24 (0.15) | +0.04 | -0.02 | 0.42 / 0.32 |
| 1.1-1.5 | -0.03 (0.08) | +0.32 (0.12) | +0.13 | -0.01 | 0.47 / 0.30 |
| 1.5-2.0 | -0.06 (0.08) | +0.26 (0.19) | +0.21 | +0.01 | 0.54 / 0.39 |
| 2.0-2.5 | -0.08 (0.13) | +0.46 (0.27) | +0.33 | +0.19 | 0.73 / 0.30 |

The shares come from 2,498 of the galaxies. P(log M > 10), mean against the share with all bands (0.272): u to y 0.397, with J and H 0.282.

`same_footing`, table from one half of the galaxies, tried on the other half with u to y: share above 10 called / expected / with all bands 0.25/0.21/0.20, 0.37/0.28/0.30, 0.45/0.33/0.29, 0.55/0.37/0.45, 0.78/0.38/0.35 at z 0.5-0.8 ... 2-2.5; part of a step left, expected / real 0.81/0.79, 0.77/0.80, 0.71/0.65, 0.68/0.81, 0.48/0.44. On 91 REAL Euclid Q1 galaxies, griz against griz + VIS Y J H: -0.01, 0.04, 0.13 dex at z 0.2, 0.4, 0.6 (50, 31, 8 galaxies), expected 0.01, 0.04, 0.13.

**`prior="optical"`: masses without near-infrared bands.** Chosen on 436 of these galaxies, tested on 1,308 others; nothing was fitted to either. In this table `optical` replaces the history prior (`flat`) wherever no band beyond rest 0.6 micron sees the galaxy. u to y minus `flat` with all bands, median (NMAD) of log M in dex; class = the side of log M 10; step kept = the part of a mass step at 10 that is left:

| z | n | `flat` | `optical` | wrong class: `flat`, `optical` | share above 10: `flat`, `optical`, all bands | step kept: `flat`, `optical` |
|---|---|---|---|---|---|---|
| 0.2-0.5 | 178 | +0.03 (0.04) | the same fits | 0.00, 0.00 | 0.14, 0.14, 0.14 | 1.00, 1.00 |
| 0.5-0.8 | 300 | +0.15 (0.09) | +0.01 | 0.04, 0.00 | 0.28, 0.24, 0.23 | 0.84, 0.99 |
| 0.8-1.1 | 358 | +0.24 (0.14) | +0.00 (0.11) | 0.11, 0.04 | 0.38, 0.27, 0.28 | 0.72, 0.92 |
| 1.1-1.5 | 185 | +0.31 (0.13) | -0.02 (0.13) | 0.18, 0.06 | 0.49, 0.31, 0.30 | 0.62, 0.86 |
| 1.5-2.0 | 175 | +0.27 (0.19) | -0.00 (0.17) | 0.17, 0.06 | 0.58, 0.39, 0.41 | 0.70, 0.88 |
| 2.0-2.5 | 112 | +0.44 (0.27) | +0.07 (0.21) | 0.46, 0.21 | 0.79, 0.40, 0.34 | 0.43, 0.55 |

By mass (all bands) at z 0.5-1.1, galaxies without red light: +0.06, +0.01, -0.04, -0.04, -0.04 dex below 9, at 9-9.5, 9.5-10, 10-10.5 and above (`flat` +0.27, +0.25, +0.21, +0.16, +0.09). Passive galaxies +0.00 (`flat` +0.13), star-forming ones -0.01 (+0.25). Against LePhare, whose masses use the near infrared: +0.04, +0.01, -0.05, -0.05, +0.03 from z 0.5 on. Mean P(log M > 10) up to z 2: 0.269 for a true share of 0.269 (`flat` 0.375), Brier score 0.026 (0.065).

Where the shift comes from (327 galaxies of the first set, z 0.8-1.1 and 1.1-1.5): `flat` +0.25, +0.32; dust prior by mass alone +0.15, +0.24; star-formation prior alone +0.22, +0.25; delayed histories alone +0.06, +0.03; a continuity prior centred on the cosmic star-formation history (Madau & Dickinson 2014) +0.21, +0.26. SYNTHETIC galaxies at z 0.8 and 1.2, u to y at signal-to-noise 20, 40 each: with delayed histories `flat` is off by +0.25, +0.26 and `optical` by -0.03, -0.01; with histories from the continuity prior +0.04, +0.01 and -0.11, -0.21. Not for galaxies with red light: on 217 REAL SDSS galaxies (z 0.01-0.30) against GSWLC-X2 the three priors give -0.15 dex, `flat` -0.07. With J and H added to u to y, 132 galaxies at z 1.6-2 and 2-2.5: `flat` 0.00, +0.19, `optical` -0.11, 0.00; class at 10 wrong for 0.11 and 0.10.

**`prior="auto"`, the default.** A switch between the two priors moves a mass by their whole difference: 0.16 dex at rest 0.6 micron (68 galaxies, u to y), and 0.2 to 0.3 dex when J passes 3 sigma at z 0.8 to 1.5, because a band at 3 to 12 sigma does not yet show the old stars. So `auto` mixes draws of both. The share of `flat` rises from 0 to 1 between rest 0.55 and 0.65 micron and between 3 and 15 sigma of all light redward together; from z 1.6 on the wavelengths are 0.05 micron shorter, from the 132 galaxies above. Tried on 446 other REAL COSMOS2020 galaxies (i < 25, z 0.2-2.5) and on the REAL SDSS galaxies with GSWLC-X2 masses. Minus `flat` with all bands, median (NMAD) in dex:

| Bands | z | n | `flat` | `auto` | wrong class at 10: `flat`, `auto` | Brier score of P(log M > 10): `flat`, `auto` |
|---|---|---|---|---|---|---|
| u to y | 0.2-0.5 | 66 | +0.04 (0.05) | +0.04 (0.05) | 0.02, 0.02 | 0.008, 0.008 |
| u to y | 0.5-0.8 | 110 | +0.15 (0.11) | +0.03 (0.07) | 0.06, 0.01 | 0.027, 0.013 |
| u to y | 0.8-1.1 | 111 | +0.24 (0.17) | +0.01 (0.12) | 0.12, 0.05 | 0.076, 0.032 |
| u to y | 1.1-1.5 | 89 | +0.31 (0.12) | -0.01 (0.12) | 0.18, 0.03 | 0.117, 0.031 |
| u to y | 1.5-2.0 | 50 | +0.24 (0.16) | -0.02 (0.14) | 0.12, 0.08 | 0.086, 0.058 |
| u to y | 2.0-2.5 | 20 | +0.46 (0.41) | +0.03 (0.35) | 0.40, 0.20 | 0.267, 0.164 |
| u to y, J, H | 1.5-2.0 | 50 | +0.02 (0.09) | -0.01 (0.08) | 0.02, 0.02 | 0.034, 0.032 |
| u to y, J, H | 2.0-2.5 | 20 | +0.11 (0.19) | -0.04 (0.15) | 0.15, 0.05 | 0.106, 0.045 |
| u g r i | 0.2-0.5 | 66 | +0.08 (0.13) | -0.02 (0.12) | 0.03, 0.03 | 0.015, 0.017 |
| u g r i | 0.5-0.8 | 110 | +0.21 (0.14) | -0.07 (0.16) | 0.04, 0.05 | 0.031, 0.028 |
| g r i | 0.2-0.5 | 66 | +0.13 (0.11) | +0.02 (0.10) | 0.02, 0.02 | 0.010, 0.008 |
| u g r | 0.2-0.5 | 66 | +0.24 (0.18) | -0.03 (0.16) | 0.02, 0.03 | 0.018, 0.025 |
| g r z at 4 to 6 sigma | 0.2-0.5 | 66 | +0.16 (0.26) | -0.07 (0.26) | 0.03, 0.02 | 0.024, 0.023 |
| u g r, SDSS galaxies | 0.01-0.3 | 438 | +0.09 (0.06) | +0.03 (0.06) | 0.03, 0.03 | 0.025, 0.025 |
| GALEX NUV, g r, SDSS galaxies | 0.01-0.3 | 326 | +0.06 (0.05) | +0.01 (0.07) | 0.05, 0.04 | 0.031, 0.035 |

Against GSWLC-X2 itself u g r give +0.02 with `flat` and -0.03 with `auto`, NUV g r -0.01 and -0.07; all bands together lie 0.07 below that catalogue, so `auto` agrees better with the package's own masses and `flat` with GSWLC-X2. With J at 3, 6, 12 and 25 sigma added to u to y (58 galaxies, z 0.8-1.1): `flat` +0.20, +0.13, +0.06, +0.02, `auto` -0.02, +0.03, +0.03, +0.02. Between redshifts 0.03 apart log M of one galaxy changes by at most 0.05 dex (median of 12 galaxies, z 0.53-0.80), with a switch at 0.6 micron by 0.13, with `flat` by 0.08. `fit_pz` with u to y and an error of 0.03 (1 + z), 37 galaxies at z 0.5-0.8: +0.14 (0.06) with `flat`, +0.01 (0.04) with `auto`; the mean P(log M > 10) is off by 0.074 and 0.008. SYNTHETIC galaxies at z 0.8 and 1 in which most stars are old, u to y: `flat` +0.01, `optical` -0.17; with Dn4000 and H-delta +0.01 and -0.14.

Time per host on one laptop core, before and after the version that sums only models that can matter (same numbers to 1e-9): `fit` with u to y 0.37 and 0.15 s, 28 SDSS galaxies from GALEX to WISE 0.71 and 0.14 s, `fit_pz` with 26 redshifts 6.5 and 2.7 s.

SYNTHETIC hosts with histories, dust slopes and dust amounts that do not follow the fit's prior (`prior="flat"`, 3,000, z 0.3-2.5, i at 10 sigma): median bias at z 0.3-0.6, 0.6-0.9, 0.9-1.3, 1.3-1.8, 1.8-2.5: LSST +0.04, +0.06, +0.13, +0.20, +0.23; LSST + Roman F062 to F158 +0.02, +0.02, +0.03, +0.05, +0.13; LSST + Euclid +0.02, +0.01, +0.02, +0.04, +0.11. Statistical 68 / 95 % intervals cover 0.71-0.76 / 0.94-0.98, 0.67-0.77 / 0.92-0.99 and 0.68-0.76 / 0.94-0.98. Mean P(log M > 10) minus truth +0.047, +0.014, +0.014.

`fit_pz` with catalogue p(z): 1,144 SYNTHETIC hosts, z 0.3-1.6, sigma_z 0.03 (1 + z), 5 % outliers. Coverage 68 / 95 %: LSST 0.62/0.91 at the point redshift, 0.66/0.96 with the table, 0.68/0.96 from percentiles, 0.70/0.97 at the true redshift; LSST + Euclid 0.63/0.91, 0.71/0.97, 0.69/0.96 (point, table, true).

### 446 SDSS galaxies after the change of `dust='auto'` and `young_light`

log M against GSWLC-X2 (+0.034): median -0.065 -> -0.066, NMAD 0.089 -> 0.087, SD 0.192 -> 0.187 dex. 27 galaxies move (z 0.185-0.277): median -0.023 dex, 24 by less than their error, the others by -0.39, -0.46 and -0.59 dex. Their star-formation rates: offset -0.68 -> -0.15 dex, SD 0.80 -> 0.60. `young_light`: 25 -> 20 galaxies, none changed below z 0.12.

### Local dilution

Against brute-force images: largest difference 0.0016 in nine configurations. SYNTHETIC clumpy discs with an old bulge (28 galaxies, 2,760 positions, clumps of 0.35 and 1 kpc, patch 1.5 kpc): slope of measured against true contrast 0.2-0.3, 0.30-0.50, 0.58-0.72, 0.64-0.82, 0.87-0.94 at mean shares 0.15, 0.28, 0.43, 0.61, 0.76.

### Noise factor

SYNTHETIC noise blurred by 0.5, 0.7 and 1.0 pixels, r = 2, 3.5 and 5 pixels, 40 images each: returned factor over truth 0.95-1.01 (it was 0.84-0.95 with a filter of 6 r); white noise 1.01-1.04.

### Large samples (`popfit`)

Second generator, SYNTHETIC samples of 60,000 supernovae: the grey step is off by −0.0007 ± 0.0005 where dust differs (26 samples) and +0.0004 ± 0.0005 where it does not (27). All 15 parameters agree within 2 standard errors and the scatter is 0.8 to 1.35 of the quoted error. The selected fraction agrees with an independent triple integral in 4,050 random configurations: median error of ln P 9e-7; for |k_c| ≤ 1.5 and ln P > −6, 99 % below 2e-4.

What a wrong assumption costs the grey step, in units of 0.001 mag, for dust that differs / does not differ between hosts (19 to 20 SYNTHETIC samples of 20,000 each, paired with a sample that fits the model):

| Left out | Shift |
|---|---|
| 0.9 % / 3.7 % of other supernova types | −30 / −44 and −56 / −66 |
| Photometric redshift error of 0.03 (1 + z) / 0.01 (1 + z) | +46 / +21 and +2 / +2 |
| Light-curve errors stated 1.3 times too small | −20 / −20 |
| Rounder dust (shape 2) / peakier dust (shape 0.5) fitted as exponential | +9 / −3 and −10 / −1 |
| 30 % of the sight lines without dust | −11 / −2 |
| Dust that follows x1 | −9 / −7 |
| A bent width slope | +6 / +6 |
| Drifts with redshift in x1, colour, dust, M or the step; selection that also follows redshift or colour | +1 or less |
| Heavy tails of the scatter; a 10 mmag colour calibration error that swings with redshift | −2 / −1 and +2 / +2 |

**Time (December 2026).** A large sample now needs about 30 evaluations of the likelihood with all rows instead of 70 to 120, and each takes two thirds of the time. One core, the same SYNTHETIC samples with the code before and after:

| Sample | Before | After | Largest change of a parameter, of an error |
|---|---|---|---|
| 20,000 supernovae, near | 26 s | 8 s | 0.0003 errors, 0.02 % |
| 100,000 supernovae, near | 115 s | 31 s | 0.0017 errors, 0.02 % |
| 5,000 with nine redshifts each | 77 s | 31 s | 0.0002 errors, 0.06 % |
| 9,000 with almost no dust | 50 s | 12 s | 0.0003 errors, 0.5 % |

Twenty other samples (limits per supernova or fitted, two surveys, candidate hosts, a slope that changes with redshift, bends, templates, a second kind with and without a classifier, dust of shape 2) agree to 0.001 errors in the parameters and 0.5 % in the errors. A bootstrap draw takes a third of the time.

### Photometric redshifts, uncertain hosts and limits per supernova (`popfit`)

All data are SYNTHETIC (`popfit.world`, deep, z = 0.08 to 0.85), 5,000 supernovae per sample, grey step 0.04 and dust costs 0.8 apart unless stated. Errors are those of the mean over samples. Script: `tests/validate_popfit_alternatives.py`.

| Case | Samples | Grey step, fit minus truth | Also |
|---|---|---|---|
| Redshift errors 0.02 / 0.04 (1 + z) in the two classes, given in `sigma_mu` | 40 | **+0.043 ± 0.002** | dust slope +0.97, beta +1.0 |
| Nine redshifts, `prior="volume"` | 40 | −0.001 ± 0.002 | dust cost +0.01 ± 0.03; 1.96 errors hold the step in 95 % |
| Nine redshifts, `prior=None` | 40 | **+0.015 ± 0.002** | dust cost +0.19 |
| No grey step, no dust difference, `prior="volume"` | 20 | +0.001 ± 0.003 | |
| 5 % of the redshifts scattered by 0.15 (1 + z), `outlier=(0.05, 0.15)` | 40 | −0.003 ± 0.002 | R0 −0.05 ± 0.02 |
| Mean redshift error of 0.003 (1 + z) in one class | 40 | **−0.011 ± 0.002** | no flag |
| Response of SALT3 in LSST bands, local slope | 40 + 40 | **−0.016 and −0.019 ± 0.003** | dust slope +0.2 |
| The same, response as a table | 40 + 40 | −0.002 and −0.004 ± 0.003 | |
| Host labels exchanged for 2 % + 8 % z | 120 | −0.0040 ± 0.0007 | as alternatives −0.0009 ± 0.0007 |
| Unseen host replaced by a massive neighbour, 8 % of one class | 120 | −0.0031 ± 0.0007, R0 +0.07 | as alternatives −0.0010 ± 0.0007, R0 +0.006 |
| Limit in the i band, one value per supernova | 120 | −0.0003 ± 0.0006 | alpha +0.0003, mean dust colour −0.0007 ± 0.0004 |
| The same, one m_lim for all | 40 | −0.0024 ± 0.0013 | alpha −0.0039, mean dust colour +0.0047 |
| Detection in r or i | 120 | −0.0003 ± 0.0006 | mean dust colour +0.0015 ± 0.0004 |
| Slope 0.04 per dex that changes by −0.05 per unit z | 40 | −0.0004 ± 0.0012 and +0.002 ± 0.005 | no change put in: +0.004 ± 0.005 (20 samples) |

**Samples of 20,000 with photometric redshifts.** A small rest remains, −0.0027 ± 0.0010. It is −0.0001 ± 0.0008 when the light-curve errors do not grow with faintness, and −0.0007 ± 0.0010 when the sample is drawn from the likelihood itself. With exact redshifts it is +0.0007 ± 0.0006.

**Shape.** A step of 0.05 fitted as a line gives 0.035, with `nll` worse by 31 to 63 in 20 samples. A line with a free bend at 0: bend 0.003 ± 0.002, and twice the gain in `nll` follows chi-square with five degrees of freedom. A smooth ramp of 0.040 (logistic, 0.3 dex wide): line 0.030, step 0.038, bends at −0.5 and 0.5 0.040.

**Numerics.** ln L of nine redshifts against a fine integral over redshift: below 0.005 per supernova. Selected fraction with alternatives against 10⁶ draws: inside the counting error. Gradient against differences: below 10⁻⁹ without a magnitude limit; 10⁻⁵ (plain) to 4 × 10⁻⁵ (nine redshifts) where a limit and a colour window are integrated together.

### Other Types, Wrong Errors and Distance Trends (`popfit`)

All data are SYNTHETIC (`tests/validate_popfit_kinds.py`): the deep world (z = 0.08-0.85), grey step 0.04 mag, dust cost 0.8 apart, 5,000 supernovae per sample, 40 samples per line. Given is fit minus truth, with the error of the mean.

| Sample | Fit | Grey step | Change of dust cost | Intrinsic colour slope | 1.96 errors hold the step |
|---|---|---|---|---|---|
| 2 % and 6 % other types | plain | **−0.039 ± 0.002** | +1.25 ± 0.11 | −0.76 ± 0.03 | 17 % |
| the same | `p_ia` = true shares | −0.001 ± 0.001 | 0.00 ± 0.02 | −0.01 ± 0.02 | 95 % |
| the same | `other=True` | −0.001 ± 0.001 | 0.00 ± 0.02 | 0.00 ± 0.02 | 95 % |
| the same | half the true shares | −0.003 ± 0.001 | +0.03 ± 0.02 | −0.09 ± 0.02 | 93 % |
| two different other kinds | `other=True` | −0.001 ± 0.001 | +0.02 ± 0.02 | +0.05 ± 0.03 | 95 % |
| classifier of 3 sigma | rows above 0.5, plain | −0.012 ± 0.002 | +0.32 ± 0.07 | −0.39 ± 0.03 | 75 % |
| classifier of 3 sigma, odds off by 0.5 + 0.7 x | `calibrate` | −0.001 ± 0.001 | +0.02 ± 0.02 | −0.01 ± 0.02 | 95 % |
| classifier that used the light curve | `p_ia` | +0.003 ± 0.001 | +0.01 ± 0.02 | **+0.24 ± 0.02** | 90 % |
| errors 1.2 times too small | plain | −0.009 ± 0.001 | +0.02 ± 0.02 | −0.41 ± 0.02 | 82 % |
| the same | `fit_errors="all"` | −0.002 ± 0.001 | +0.02 ± 0.02 | −0.06 ± 0.04 | 95 % |
| errors too small for faint rows only | plain | −0.008 ± 0.001 | −0.01 ± 0.02 | −0.41 ± 0.01 | 78 % |
| the same | `fit_errors="all"` | **+0.022 ± 0.002** | −0.02 ± 0.02 | +2.6 ± 0.1 | 60 % |
| distance drift 0.015 mag per 0.2 in z | plain | +0.007 ± 0.001 | −0.02 ± 0.02 | +0.01 ± 0.02 | 72 % |
| the same | six redshift bins | 0.000 ± 0.001 | −0.01 ± 0.02 | −0.02 ± 0.02 | 100 % |
| photometric redshifts, other types, errors 10 % too small | nothing but `sigma_mu` | **+0.023 ± 0.006** | +0.9 ± 0.4 | +0.81 ± 0.02 | 38 % |
| the same | all three parts | −0.005 ± 0.002 | +0.07 ± 0.04 | −0.02 ± 0.05 | 97 % |
| the same, errors set by distance alone | all three parts | −0.001 ± 0.002 | +0.05 ± 0.02 | +0.09 ± 0.06 | 97 % |

**Nothing there.** Pure samples with `other=True`: the step moves by 0.0002 on average and 0.002 rms; the share is below 0.005 in half of the samples and 0.035 at most, always with a note; `nll` gains 7 in the median and 17 at most, against 420 to 1,020 with 4 % of other types. Right errors with `fit_errors="all"`: factor 0.980 ± 0.009. No drift, with redshift bins: step −0.001 ± 0.001.

**The fitted factor** is 1.173 ± 0.010 for 1.20, and 1.190 ± 0.008 where the errors follow from the distance alone. Three separate factors give 0.42, 1.26 and 1.11 for mB, x1 and c.

**Numerics.** The gradient agrees with differences to 1e-10; to 3e-6 with a magnitude limit and a colour window together. The mean slope of the log likelihood over 6,000 supernovae drawn from the model is zero for every parameter. 100,000 supernovae: 425 s on one core, 82 s on eight, 7 minutes on sixteen with nine redshifts, other types and error scales.

### A Second Generator, and Host Masses at Photometric Redshifts (`popfit`)

`python tests/validate_second_world.py`. The generator shares no code with `popfit`: its own cosmology, bands, detection on the flux in one band, two surveys of different depth, one broad mass function with many hosts near the limit of 10^10. SYNTHETIC, 10,000 supernovae per sample, |x1| < 3, true step 0.04 (or 0) and dust costs 0.8 (or 0) apart. *All* adds, at once: photometric redshifts with tails and catastrophic errors, some spectra, three other kinds of supernovae, a classifier with a prior of its own, an evolving mass function, unseen hosts, mass errors of 0.1 to 0.4 dex, light-curve errors that follow the supernova's own flux, errors 1.15 times too small in one survey, x1 with two peaks, and dust that changes smoothly with mass.

Fit minus truth ± error of the mean, 20 samples of 10,000 per line. `redshift`: `redshift_alternatives`, the host class from the measured mass. `joint`: `photoz_alternatives`.

| Sample | Fit | Grey step | Difference of dust cost | 1.96 errors hold the step |
|---|---|---|---|---|
| Redshifts, types and errors known | plain | +0.001 ± 0.001 | −0.01 ± 0.01 | 100 % |
| Photometric, host mass does not follow the redshift | `redshift` | −0.004 ± 0.002 | −0.01 ± 0.02 | 100 % |
| Host mass computed at the photometric redshift | `redshift` | **+0.015 ± 0.002** | 0.00 ± 0.02 | 55 % |
| the same | `joint` | −0.003 ± 0.002 | 0.00 ± 0.02 | 90 % |
| the same, no step and no dust difference | `redshift` | **+0.014 ± 0.002** | +0.04 ± 0.02 | 55 % |
| the same, no step and no dust difference | `joint` | −0.003 ± 0.002 | +0.03 ± 0.02 | 100 % |
| All | plain, redshift error as a distance error | **+0.023 ± 0.010** | not measured | 70 % |
| All | `redshift` | **+0.017 ± 0.002** | +0.03 ± 0.02 | 65 % |
| All | `joint` | −0.001 ± 0.002 | −0.07 ± 0.02 | 100 % |
| All, no step and no dust difference | `redshift` | **+0.019 ± 0.002** | +0.12 ± 0.03 | 45 % |
| All, no step and no dust difference | `joint` | +0.002 ± 0.002 | +0.03 ± 0.03 | 100 % |

Typical errors of the grey step at 10,000: 0.005 with everything known, 0.008 photometric, 0.010 in *all*. All fits converged.

**100,000 supernovae, *all*** (two samples each): the step is off by +0.003 ± 0.002, and by +0.007 ± 0.002 without a step; its quoted error is 0.003. The dust-cost difference is off by −0.09 and −0.03 with an error of 0.03. At this size the model, not the number of supernovae, sets the limit.

**A step that changes with redshift** (`host_basis=("with_z", 0.45)`, *all*). True change −0.04 mag per unit z: −0.049 ± 0.007 on average over 19 samples of 10,000 (error of one: 0.032) and −0.057 ± 0.003 in two of 100,000 (error 0.010). No true change: −0.014 ± 0.007. The dust cost then seems to change by +0.25 ± 0.04 per unit z, and in 100,000 its difference between hosts by +0.47 (error 0.15), where nothing changes.

**What stays off in *all*:** the intrinsic colour slope by −0.29 ± 0.02 (−0.21 in 100,000), its error 0.12.

**Likelihood against direct integration** by separate code, one supernova at a time: ln L to 1e-13 with a magnitude limit, 2e-6 with a colour window, 8e-4 with an x1 window. Nine redshifts against 161: 1e-3 in ln L.

**Tests of single assumptions** in the same generator, at 10,000, with everything fitted: non-Gaussian redshift errors move the step by +0.006 against the control, errors that follow the supernova's flux by +0.005, an x1 distribution that widens with redshift by +0.005 (and alpha by +0.007, the error factor to 1.17 for 1.00), three other kinds by −0.002, mass errors by −0.002, a wrong cosmology behind `mu` by −0.0005 with distance bins. These are 0.7 of the error or less. For 100,000 supernovae they are the larger part.

### From Light Curves to the Step (`tests/validate_chain.py`)

SYNTHETIC. Hosts, dust, x1 and colour from `popfit.world`; LSST light curves of the wide survey (SALT3 with a draw of its model error, one visit per band every 5 days); photometric redshifts with errors of 0.02 (1 + z) in massive hosts and 0.04 (1 + z) in the others; SALT fits, cuts on the fitted values, and `popfit`. 18 samples of 8,000 light curves, of which 2,640 pass the cuts.

Fit minus truth ± error of the mean:

| Redshift | Grey step (true 0.040) | Difference of dust cost (0.8) | Intrinsic colour slope | 1.96 errors hold the step |
|---|---|---|---|---|
| True | −0.001 ± 0.002 | +0.01 ± 0.03 | +0.01 ± 0.04 | 94 % |
| Photometric, its error as a distance error | **+0.032 ± 0.003** | +0.23 ± 0.03 | +1.02 ± 0.02 | 83 % |
| `salt_z_response`: one redshift and error from the light curve | **−0.048 ± 0.005** | +1.0 ± 0.4 | +0.44 ± 0.05 | 6 % |
| `fit_salt_photoz`, one error | **−0.027 ± 0.003** | +0.23 ± 0.04 | +0.70 ± 0.04 | 39 % |
| `salt_redshift_scan` | +0.003 ± 0.002 | +0.06 ± 0.03 | −0.06 ± 0.05 | 100 % |
| the same, host masses at the photometric redshift, `photoz_alternatives` | +0.005 ± 0.002 | +0.05 ± 0.03 | −0.06 ± 0.05 | 100 % |
| the same masses, `redshift_alternatives` | +0.006 ± 0.002 | +0.04 ± 0.03 | −0.06 ± 0.05 | 100 % |

The last two lines hardly differ, because the hosts of this world have two separate peaks in mass and few lie near the limit. With one broad mass function they differ by 0.017 (table above). Against the fit at the true redshifts of the same supernovae the scan is off by +0.003 ± 0.001 and `photoz_alternatives` by +0.005 ± 0.001, a third and half of the error of one sample (0.010).

`salt_redshift_scan` on 240 of these curves: the true redshift lies inside the 68 % interval for 0.66 and inside the 95 % interval for 0.93 of them. `z_lc` of `salt_z_response` in low-mass hosts, whose redshift is uncertain by 0.04 (1 + z): 1.5 to 2.5 times its error, with 3 to 28 % beyond 4 errors. `fit_salt_photoz` there, when it still chose between two redshifts by chi2 alone: right below z = 0.4, 1.8 times its error above, with a tenth beyond 4 errors. It now compares likelihoods, with ln det of the covariance. On other SYNTHETIC curves of the LSST wide survey at z = 0.42 to 0.75, with the same error of 0.04 (1 + z), the share beyond 4 errors fell from 35 of 321 to 19 of 349 and the scatter from 2.9 to 1.9 errors; that of the colour fell from 2.0 to 1.3. On 270 REAL DES curves with a made-up error of 0.05 (1 + z), 28 instead of 39 are beyond 4 errors of the spectroscopic redshift.

### From Hosts to w0 and wa (`hostbias`, forecasts in `cosmoshift`)

Script: `tests/validate_hostbias.py`. All supernovae are SYNTHETIC.

| Check | Result |
|---|---|
| No limit, step 0.05, share of low-mass hosts from 0.6 to 0.3 | 0.05 times the change of the share to 1e-12; nothing left with `host_term=0.05` |
| Against `popfit.simulate`: 48 supernovae, eight kinds of selection, 150,000 draws each | rms pull 1.02, largest 2.6 (error of a mean 0.6 mmag) |
| Against `popfit.world`: dust cost 3.9 / 2.8 with a magnitude limit, 240,000 supernovae in six bins | samples +0.6, 0, -2.3, -9.6, -18.4, -29.9 (+- 1.0, 0, 1.2, 0.8, 1.1, 2.0) mmag; model +0.7, 0, -2.9, -9.6, -18.4, -28.6 |
| Same without noise, grey step, no host effect, no limit, limit that depends on colour | within 1.9 errors in every bin, bias up to 52 mmag |
| Covariance against 60 draws of the parameters | errors equal within 10 % |
| `requirement` against a separate Fisher code, four shapes | within 0.4 % |
| Kessler et al. 2025, figure of merit from their numbers of supernovae | 656 (published 680, statistical) |
| Mitra et al. 2025, sigma(w0), sigma(wa) | 0.066, 0.288 (published 0.063, 0.267) |
| Frohmaier et al. 2025, sigma(w); figure of merit | 0.0117 (0.012); 39 without and 804 with the CMB (85, prior not stated): not reproduced |
| `photoz_dmu` against 20 million redshifts, scatter 0.03 (1 + z) | within 4 % from z 0.4 on, 6 % at z 0.2 |

Forecast with the defaults, the Planck prior and DESI DR2 BAO: sigma(w0) 0.0255, sigma(wa) 0.113. Size that moves w0 and wa together by a tenth of their error: z < 0.1 against the rest 0.69 mmag; Roman against the rest 3.0 mmag (0.7 without zero-point errors); trend linear in z 0.50 mmag per unit z; step tied to a low-mass share that rises by 0.2 up to z = 1, 3.8 mmag; step tied to the share of young progenitors 1.9 mmag. A photometric-redshift bias of 0.001 (1 + z) in the deep Rubin and all Roman supernovae, with light-curve parameters held fixed, moves w0 by +0.018 and wa by -0.081 (0.74 of their error together).

---

## 8. Not Yet Validated

- **Host spectra**: CALIFA and MUSE cubes are listed only (not downloaded); SAMI lists aperture spectra only; NED long-slit succeeded once before service downtime.
- **Giant nearby galaxies**: Pan-STARRS images are skipped (background subtraction removes extended wings); galaxies with $D_{25}/2 > 20'$ (M31, M33, Magellanic Clouds) are explicitly rejected.
- **`--full` mode**: image Sérsic fitting and `pPXF` were not included in the 148-target end-to-end run.
- **Synthetic-only file readers**: raw ATLAS forced-photometry server files, SNANA FITS, and CALIFA cubes. (MaNGA cubes: 24 real galaxies; raw DESI coadds: one real target.)
- **Selection effects**: `popfit` models a smooth limit in magnitude and colour; `fit_tripp` does not. `popfit` has been tested on SYNTHETIC selections only. For real selection functions use SNANA simulations.
- **Later corrections, older calibrations**: the error floors of `hostspectra.combine` and the constant of `fibre_to_total` still rest on the line errors of version 0.8.0.
- **$i$-band second maximum** and **CfA / Foundation $\Delta m_{15}$**: no benchmark tables were available locally.
- **Rubin and Roman**: no real Roman light curve, no crowded Rubin coadds, and no simulated survey taken from images to w0 and wa.
- **Three formula citations not re-verified in original PDFs**: Marino+13 N2, Dopita+16, and Jørgensen aperture scaling (taken from a secondary citation).
