[Home](../README.md) · [All pages](README.md)

# Limits

What the tests showed the tool does badly, or does not do. The tests themselves are in [VALIDATION.md](VALIDATION.md). Numbers marked SYNTHETIC come from made-up supernovae or galaxies with a known answer.

[Before you run](#before-you-run) · [Host identification](#host-identification) · [Mass, star formation and age](#mass-star-formation-and-age) · [Images](#images) · [Spectra](#spectra) · [Light curves](#light-curves) · [Steps between hosts](#steps-between-hosts) · [Packed folders](#packed-folders) · [Not here](#not-here)

## Before you run

- **Record the revisions and corrections.** Save the package version, model and filter versions, native flux system, selection cuts and service failures. Track Galactic extinction, K corrections, host terms, bias corrections and flow corrections separately. Avoid applying a correction a second time to published distances.
- **Keep the redshift frames explicit.** Wavelengths and rest-frame phases use the heliocentric redshift. A distance needs its documented cosmological or flow redshift and, where applicable, the heliocentric factor. A CMB-frame conversion alone does not model local peculiar velocities.

- **Positions leave your computer.** Online calls send sky positions to public archives. For an unannounced transient, use tables on disk and `hosts.decide`.
- **`service_failed` is not "nothing there".** The archive did not answer. Try again later.
- **ATLAS and IPAC forced photometry run under your own account.** Start with `dry_run=True`. An IPAC request without a clear answer is never sent again by itself: look at your account, then call `retry(key, confirm=True)`.
- **A forced-photometry tag stands for one position and one time window.** Use a new tag to follow a supernova further, and one `prefix` per project. In a folder made with version 0.8 or earlier, check the last date of each light curve.
- **Be kind to the image servers.** ZTF images come one at a time (about 80 files, 1–7 min per supernova). Run at most five large galaxies in parallel.

## Host identification

- **`doubtful` means that a person must look at the image** (`look.montage`).
- **Read `firm` as a rule-based grade.** It names the published galaxy in 646 of 653 cases. Some objects informed the matching rules. The rate needs a separate check for each survey and for the revised rules. Close pairs and small galaxies beside big ones remain difficult.
- **Catalogues can repeat the same spectrum.** For an independent comparison check the origins of redshifts and positions, and keep the host choice independent of the label used to score it.
- **Two galaxies in the light of one supernova:** when the others hold more than about 5 % of the light there (`other_light_share`), the host is rarely `firm`. The runner-up is then usually the strongest of them. Look at both.
- **A companion ten times fainter than its neighbour and blended with it** is taken as a piece of it, and P(host) does not show this doubt.
- **Near the Milky Way's plane, where the Legacy Surveys do not reach,** only three hosts in four are found (39 SYNTHETIC positions), and few are called `firm`.
- **When the true host is too faint for every catalogue,** a neighbour is called `firm` in 6 % of cases in one SYNTHETIC test and in 12 % in another.
- **Supernovae far outside massive galaxies are lost more often:** of SYNTHETIC positions 3.3 % get `no_host` above 10^11 solar masses, 1.3 % below. If you study host mass, count the `no_host` and `doubtful` rows too.
- **Choose hosts from position and redshift only.** Never from the supernova's brightness, colour, width or Hubble residual.

## Mass, star formation and age

- **The stellar grid approximates the mass integral near its positive best fit.** Weak detections, a fit close to zero mass and dominant upper limits need a more complete likelihood. A signed forced flux can constrain the fit even if it was never a detection.
- **Birth clouds are a sensitivity check.** The default gas factors assume a common attenuation screen. When `GridSpec.eta` differs from 1, the young bins receive a different attenuation. The stellar indices approximate attenuation as constant across each narrow feature and separately in the two Dn4000 bands. Host attenuation does not give the extinction of the supernova.

- **Catalogue-row masses** (`--quick`, `measure.mass_from_tractor`) fail on large nearby galaxies: M101 comes out at log M = 9.1. The default route measures the images and gives 10.3, against 10.38 in z0MGS.
- **Log M = 10 is not the same galaxy in every table.** The SED fit reads 0.16 dex above the colour mass of a catalogue row and above ZTF DR2. `host_logm_scale` says which scale a value is on. `measure.convert_mass` moves between them, to about 0.06 dex.
- **Dusty starbursts** get a star-formation rate that is too low (M82: 0.8 dex). Where 22 μm is detected the tool also gives `host_log_sfr_uvir`, and grades the first rate `weak` when the two differ by more than 0.5 dex.
- **Ultraviolet light is left out when it is unclear whose it is,** in the near UV for 13 % of the galaxies tested, in the far UV for 10 %. The band is then `rejected`, and the star-formation rate has a larger error.
- **Galaxies ruled by young stars** get a mass 0.25–0.45 dex too low. This is flagged and included in the error.
- **Gas light is an average.** The lines of the gas are set to those of typical SDSS galaxies. A dwarf with very strong [O III] has up to 5 % more g-band light than the model allows. If you have a spectrum, compare `ew_ha_nii_p50` with it and pass your own factors: `hostsed.fit(..., gas={"oiii": 0.6})`. `fit_bagpipes` keeps the full strength of Bagpipes.
- **Ages from photometry only rank galaxies.** Another family of star-formation histories moves them by 0.4–1.0 dex, and by about 0.25 dex with spectral indices. Do not combine GALEX fluxes with a fixed Calzetti law.
- **Nearby galaxies in `hostsed.fit`.** Give both redshifts. With the heliocentric one alone, log M can be off by up to 0.11 dex at z = 0.01. Its error leaves out the galaxy's own motion. The host card and `bigphot.fit` include it.
- **Model totals and Kron apertures can disagree.** The catalogue route uses PS1 as a check by default when a Legacy Surveys optical flux is available. Inspect `phot.checks`, the bands used and each aperture. A disagreement may have contributions from blending, matching, calibration, filter responses and missed outer light. A global magnitude offset cannot account for all of these.
- **Shared photometry.** `hostsed.fit` uses first-order covariance for SDSS colours sharing a Tractor r total or the SDSS model r denominator. Other cross-band calibration and aperture errors remain unknown. Keep the `flags` and statistical `err` columns. Reassemble older tables with multiple transferred colours to recover both error terms. For a low signal-to-noise denominator the linear approximation itself can fail.
- `p_passive_colour` is unreliable below z = 0.1, and `sfr_w3` is only an upper limit.

## Images

- **`bigphot` offsets.** The WISE images at 12 and 22 μm lose the light of large galaxies. Above a D25 radius of 139″ (12 μm) and 278″ (22 μm) the tool takes the z0MGS value or none; below, 12 μm is still 0.06–0.14 mag too faint. UV and W1 are 0.03–0.13 mag fainter than published, the southern i band about 0.1 mag, and northern images scatter twice as much as southern ones.
- **Small galaxies** (half-light radius below half the seeing) come out 0.015 dex too large against HST, with 0.07 dex scatter; the error includes 0.10 dex for it (`re_sys_dex`). Keep `marginal` and `unresolved` ones as upper limits. `morph.fit_bulge_disc` is untested.
- **`ztfimg` on bright supernovae.** For SN 2021hpr the r-band fluxes on sharp images (below 1.8″ seeing) are 0.03 mag brighter than the ZTF alerts; the others agree. `light_curve` warns when it sees this (`ap_ratio`) and corrects nothing.
- **Select ZTF rows with `usable`,** not with an empty `quality`. A defect can still pass: a bad pixel can add up to 10 % at a signal-to-noise ratio of 100 (SYNTHETIC).
- **ZTF difference images over a bright galaxy core** scatter about 1.6 times more than their quoted errors, up to 3 times.

## Spectra

- **Check absolute calibration and aperture before using Hα.** Keep relative fluxes separate, distinguish upper limits from detections and inspect `hostspec_by_aperture`. Shared pixels enter the colour and index errors. Resampling correlations between different input pixels and unknown exposure overlap across archives still need external covariance information.

- **Of the supernova lines only Si II λ6355 gives a reliable velocity,** from about −15 to +20 days. Give `measure_line` the phase: it then returns nan for later spectra. Without it you get a wrong velocity and no warning. Check `flags` too: a value with `mc_unstable` can be off by thousands of km/s.
- **Unstable velocities are nan, and not at random:** 9 % before −8 days, 2 % from −8 to +10 days. For a complete early sample look at `v_raw` and the spectrum.
- **`v_err` is the noise of one spectrum.** Between instruments it is about 4 times too small. Use `v_err_tot` for well-calibrated spectra and `v_err_rec` for a mixed archive.
- **`hvf_detected` finds about 60 % of the high-velocity components** in Harvey+25. No flag is no proof that there is none.
- **Na I D is not a dust measurement.** `snspec` does not subtract the host's starlight, which has the same line.
- **A Balmer decrement needs the starlight removed first** (`hostspec.ssp_continuum` or `stellar_continuum`). A straight continuum makes Hα/Hβ about 0.14 dex too high.
- **`unknown` is not a class of galaxy.** Hα was not observed (above redshift 0.49 in DESI, 0.40 in SDSS), or the lines do not decide, as for some metal-poor star-forming galaxies in poor spectra.
- **A dusty galaxy with Hα but no Hβ** gets only a lower limit on its star-formation rate.
- **Star formation of the whole galaxy from a fibre** is calibrated for 3″ SDSS fibres only, with a scatter of 0.22 dex. It is too low when the fibre holds less than 7 % of the light, and is not given below 4 %.
- **Metallicities from IFU cubes** differ by 0.23 dex between repeated observations, against a formal error of 0.06. Always pass `floor="muse_1kpc"`.
- **Ages and [Z/H] compare only within one template library.** GALAXEV against E-MILES shifts [Z/H] by +0.13 dex and age by −0.18 dex.
- **Not tested on real files:** CALIFA cubes, and the download of MUSE, SAMI and NED long-slit spectra. DESI raw coadds were tested on one target.

## Light curves

- **Use the native flux system.** With no `zpsys` or `magsys` the fallback is AB. The shared baseline term covers only the groups identified in the input. Additional calibration errors shared between bands or surveys need separate propagation.
- **Check the whole SALT covariance.** `salt_covariance` warns and returns NaN for a row that cannot define a covariance. Check the precision of the published columns. A displayed zero cross-term may reflect rounding. Never repair a failed row by zeroing the cross-terms.

- **`sncandler sn` finds a light curve only in the ZTF alerts.** For a supernova before 2018, or in the far south, pass your own with `--lc`. Alerts are a quick look: about 0.3 scatter in x1 against ZTF DR2.
- **`sncandler sn` fits SALT to any light curve.** For a supernova of another type it says so under *Watch out*, and the fit means nothing.
- **Read `salt_quality` before a SALT number.** [What the words mean](supernova.md#is-the-salt-fit-good-enough).
- **A light curve that starts after maximum gives a weak SALT fit.** We cut 300 real light curves to a first point 5 days before maximum, at maximum, 10 and 20 days after. Of the fits that were kept, 2 %, 7 %, 30 % and 40 % are off by more than 5 days or 0.3 mag, and some of them still read `ok`. Ask for points before maximum (`lc_coverage_pass`).
- **A dusty supernova without a seen rise often reads `t0_ambiguous`,** because one first seen weeks after maximum looks the same. Give `t0` where a spectrum dates it.
- **`t_gamma` of one supernova** is noisy. Use it to compare groups.
- **WISeREP types mostly copy TNS.** They are not a second opinion.

## Steps between hosts

A *step* is the brightness difference between supernovae in low-mass and in massive hosts, after the corrections for width and colour. It is *grey* when it is the same at every colour. All numbers here are SYNTHETIC.

- **Account for overlap before fitting.** Keep one reviewed identity per physical supernova, link siblings by host and check whether a pretrained model used the validation sample. Resampling linked records together prevents leakage between folds. Handling their statistical weight and any shared calibration still needs a separate decision.
- **Inspect failed fits and missing scores.** A singular Hessian, a boundary optimum, a single independent host or a test survey with too few training hosts cannot support the usual uncertainty estimate. Zero predictive variance leaves the Gaussian log score undefined. Check `reason` and the number of lost draws.
- **Numerical integration has limits.** Check the dust quadrature for sharp selection functions and the resolution of profile intervals for weakly identified ratios. A confidence interval spanning zero does not establish equivalence to zero.

- **`fit_tripp` cannot tell a grey step from dust.** Where dust costs 3.9 mag per mag of colour in one kind of host and 2.8 in the other, it reports 0.06–0.09 mag although nothing grey is there. Use [`popfit.fit`](python.md#is-a-host-step-grey-or-dust).
- **`popfit` has to assume the shape of the dust distribution.** A wrong shape gives a false grey step of 0.02 mag when dust differs between hosts, and 1,000 supernovae seldom show it. Fit with `dust_shape=1` and `dust_shape=2`, and quote the change as a systematic error.
- **`popfit` needs dust and numbers.** With almost no dust the error of the grey step is too small: ±1.96 errors hold the truth in 80 % of samples, not in 95 %. With 150 supernovae the errors are right, but 0.06 to 0.07 mag. With many small surveys the intrinsic scatter comes out too small, by 9 % for 20 supernovae each and 20 % for 10: put them under one name. Read `notes`.
- **`popfit` takes the change with the host as linear.** A step fitted as a line gives 0.037 instead of 0.050. Fit both forms and compare `nll`.
- **Magnitude limits are modelled only in `popfit`,** as a smooth limit in magnitude and colour. For anything else use SNANA simulations (`snana`). In `fit_tripp` a limit moves the step by less than 0.005 mag, if one colour slope holds for all hosts.
- **Several surveys need `groups=`.** Without it, an offset of 0.05 mag between surveys with 20 % and 60 % low-mass hosts adds 0.02 mag to the step. One scatter serves all surveys; compare with `tripp_by_group`.
- **Unsure host masses make the step of `fit_tripp` too small:** 0.073 instead of 0.080 with mass errors of 0.5 dex. A step of 0 stays 0.
- **`effect` and `by_group` are least squares.** With a measured width as a column the step depends on the noise of the survey. A kind of host with one to three galaxies says little in any fit.
- **`compare.cv_gain` is no test of brightness when x1 or colour is noisy.** Use `gain_brightness` of `compare.cv_eiv`. The errors of `cv_gain` are about twice too large when there is no gain.
- **`cosmoshift` gives shifts, not tensions.** Its short form of the Planck data puts w about 0.02 too high.

## Packed folders

- **Keep the bundle outside the source directory.** Verify a restore before clearing unique inputs. An incomplete stream, missing source or changed file stops cleanup. Restore preserves existing files at conflicting paths. Use a filesystem that supports hard links.

- **`archive grep` says "nothing found" only for what it could search.** A warning names the other folders. Run `closeout.keep_text` after packing more.
- **`archive clear` keeps `.git`, `node_modules` and `site-packages`,** which are not packed.
- **`closeout.trace` cannot stop compiled writers** (h5py, pyarrow, fitsio) or child processes. It names the files they changed.

## Not here

| You need | Use |
|---|---|
| Star-formation histories turned into delay times | [`hostsfh`](https://github.com/trivialTZ/hostsfh) |
| Colour-stretch s_BV | [SNooPy](https://csp.obs.carnegiescience.edu/data/snpy) |
| CIGALE or HostPhot | Those packages. Bagpipes works through `hostsed.fit_bagpipes` when installed (about 5 min per galaxy) |
| Prost | Run it, and pass its answer as one more vote: `hosts.Vote("PROST", ...)` |
