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
- **A supernova without a redshift is taken to be at z = 0.1** when the share of hidden hosts is computed. For more distant supernovae P(host) is then too high: in the test below, 0.93 was right in 0.64–0.84 of the cases at r depths from 23.5 to 26.6. Set `Rules.z_unknown` to the redshifts your survey finds; 0.93 is then right in 0.88–0.95.
- **Tested for Rubin and Roman depth on SYNTHETIC positions in REAL deep fields only** (z = 0.1–2.5, `tests/validate_hosts_deep.py`). With a redshift of the supernova, good to 0.001 or to 0.08, 99 % of the `firm` hosts are right at every depth. Values between 0.2 and 0.8 are too high, by up to 0.17 at r = 23.5 and 0.07 at 26.6. The test has no shredded galaxies, no real deblender and no faint stars.
- **`firm` depends on the mass of the host.** At r = 26.6 without a redshift, 50 % of the hosts below 10^8.5 solar masses are `firm`, 82 % near 10^10, and 63 % above 10^11 (SYNTHETIC, same test). A sample cut on `firm` is a sample cut on host mass. Use `p_host` as a weight, or put the cut into your simulation.
- **Two supernovae of one distant galaxy can lie within 2″.** `samples.merge_supernovae` keeps them apart only if you give it the dates (`peak=`).
- **Averaging over candidate hosts repairs most of a wrong host, not all.** 60,000 SYNTHETIC supernovae in REAL deep-field galaxies (z 0.1-2.5, masses good to 0.15 dex, true step 0.040 mag): 0.032-0.035 with the named galaxy, 0.035-0.036 with `firm` hosts only, 0.038-0.041 with `hosts.alternatives`. A cut on `firm` does not cure it.
- **Hosts in doubt are often close pairs, and the standard card gives no mass for them.** `hosts.alternatives` drops such candidates and counts them in a warning. Look at how many you lose, and whether they differ from the rest. `candidate_masses(mode="quick")` loses fewer, on another mass scale.
- **P(host) below 0.5 is too low for galaxies chosen by the review of nearby galaxies:** 11 of 15 such REAL hosts were right. Of 27 hosts with a review flag 20 were right; `candidate_table(p_review=0.75)` keeps them.
- **The share of hidden hosts is too small beyond z = 0.3.** At depth r = 23.5 and z 0.6-1 the default prior says 16 %, real galaxies give 61 %. `Rules(deep_unseen=True)` repairs it; middle values of P(host) then come out too low, because the model was fitted with the other prior.
- **Rubin DP1 and DP2 radii need a factor 2 ln 2,** and some Sérsic fits run away into the halo of a bright star or galaxy. `candidates_from_lsst` applies the factor for the release you name and limits the radius. Not checked: fields near the pole and later releases.
- **Euclid DR1 photometric redshifts:** for 720 galaxies in GOODS-S with a spectrum and `phz_flags` 0 the published 95 % interval holds the true redshift in 52 %. `candidates_from_euclid` widens it by 0.05 (1 + z), which gives 87 %; 9 % are off by more than 0.15 (1 + z).
- **Euclid sizes are second moments** times 1.2, good to 20-30 %; the public table has no Sersic radii. Big nearby galaxies are cut into pieces, so below z = 0.1 the Legacy Surveys vote first.
- **`--photo-z` never fills `z`.** Everything computed with a photometric redshift has a key of its own (`z_phot`, `salt_pz_*`, `host_logm_pz`). Do not join these columns with the others: the errors mean something else, and the redshift moves mB, x1 and colour together (`salt_pz_cov_z_mB_x1_c`).
- **Only the redshift of a `firm` host is used,** and the light-curve fit holds for a type Ia supernova only.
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
- **Photometric redshifts need `hostsed.fit_pz`.** 6,000 SYNTHETIC hosts at z 0.15–1.6 with redshift errors of 0.02(1+z) and 5 % outliers, signal-to-noise ratio above 10. With LSST bands and the photometric redshift taken as exact, 9 % of the masses are wrong by more than 0.5 dex (4 % with the true redshift), and the 68 % interval holds the truth in 65 %. Of the outliers 74 % are that wrong, with a P(log M > 10) near 0 or 1. With p(z) independent of the fluxes the intervals hold again and 26 % of the outliers remain. A p(z) made from the same fluxes cannot find its own outliers.
- **Masses from u to y alone are too high above z 0.5, and this fakes an evolution.** For 2,613 real COSMOS2020 galaxies (Weaver et al. 2022) with u and HSC grizy, log M is higher than with four near-infrared bands added: by 0.03 dex at z 0.35, 0.15 at 0.65, 0.24 at 0.95, 0.32 at 1.25, 0.26 at 1.8 and 0.46 at 2.2. With the near infrared the masses agree with LePhare within 0.08 dex in every redshift bin (scatter 0.08-0.13). The size follows the reddest rest wavelength that sees the galaxy: 0.04 dex at 0.63 µm, 0.19 at 0.53, 0.28 at 0.44, 0.33 at 0.34. At z 0.8-1.1 the share of hosts above log M 10 then reads 0.41 instead of 0.30, and only about 0.72 of a mass step at 10 is left. Run `hostsed.same_footing(fits)` before you compare a host step between redshifts. One band at 1.25 µm repairs the masses up to z 1.1, two (1.25 and 1.65 µm) up to z 2. The flag `no_red_band` marks such fits, and `logm_sys` then holds half the difference of the two history families. That widens the error but does not centre it: the mean P(log M > 10) stays 0.12 too high (0.01 with J and H).
- **P(log M > 10) of faint hosts follows the dust prior.** With LSST bands alone and a signal-to-noise ratio below 10, a wrong prior on A_V moves it by 0.15 on average, at 10–50 by 0.08, with four Roman bands by 0.02 or less (SYNTHETIC). Compare `GridSpec(av_scale=0.4)` with the default.
- **A free ultraviolet dust slope also lets young stars hide behind dust.** `dust="auto"` frees it for every band seen below rest 0.3 µm. In 446 real SDSS galaxies this moved 27 masses, 24 by less than their error. Three red or blended galaxies fell by 0.4-0.6 dex. Compare with `dust="calzetti"` when a red galaxy gets a high star-formation rate from a weak u band.
- **Gas lines at high redshift** have the strength of local galaxies in the models. On 2,300 real star-forming COSMOS2020 galaxies at z 0.2–2.5 the full Cloudy strength moves log M by 0.03 dex or less and fits better in two of five. Single galaxies with very strong lines can move by 0.15 dex (SYNTHETIC).
- **`young_light` is a local calibration carried to high redshift.** Up to z 0.1 its limit is a specific star-formation rate of 10^-9 per year, about ten times the main sequence. Beyond, it rises with the main sequence. In COSMOS2020 it marks 4 % of the star-forming galaxies at z 0.2-0.5, 3 % at 0.5-0.8 and almost none beyond. The marked ones lie 0.02-0.25 dex below LePhare. EAZY gives young galaxies above z 1.1 masses 0.1-0.2 dex higher relative to the others, so old stars hidden by young ones are not excluded there.
- **Nearby galaxies in `hostsed.fit`.** Give both redshifts. With the heliocentric one alone, log M can be off by up to 0.11 dex at z = 0.01. Its error leaves out the galaxy's own motion. The host card and `bigphot.fit` include it.
- **Model totals and Kron apertures can disagree.** The catalogue route uses PS1 as a check by default when a Legacy Surveys optical flux is available. Inspect `phot.checks`, the bands used and each aperture. A disagreement may have contributions from blending, matching, calibration, filter responses and missed outer light. A global magnitude offset cannot account for all of these.
- **Shared photometry.** `hostsed.fit` uses first-order covariance for SDSS colours sharing a Tractor r total or the SDSS model r denominator. Other cross-band calibration and aperture errors remain unknown. Keep the `flags` and statistical `err` columns. Reassemble older tables with multiple transferred colours to recover both error terms. For a low signal-to-noise denominator the linear approximation itself can fail.
- `p_passive_colour` gives nan outside z 0.1–0.45, and `sfr_w3` is only an upper limit.

## Images

- **`bigphot` offsets.** The WISE images at 12 and 22 μm lose the light of large galaxies. Above a D25 radius of 139″ (12 μm) and 278″ (22 μm) the tool takes the z0MGS value or none; below, 12 μm is still 0.06–0.14 mag too faint. UV and W1 are 0.03–0.13 mag fainter than published, the southern i band about 0.1 mag, and northern images scatter twice as much as southern ones.
- **Small galaxies** (half-light radius below half the seeing) come out 0.015 dex too large against HST, with 0.07 dex scatter; the error includes 0.10 dex for it (`re_sys_dex`). Keep `marginal` and `unresolved` ones as upper limits. `morph.fit_bulge_disc` is untested.
- **A local measurement stops being local early.** For a 1.5 kpc aperture at 4 kpc from the centre of a disc with R_e = 4 kpc, less than half of a true local contrast is left above z 0.07 in Legacy Surveys g (1.3"), 0.12 for LSST (0.8") and 0.20 for Euclid Y J H (0.5"). With stars of 0.16" (Roman, Euclid VIS) 0.57 is left at z 2. `local_radius` still says 'resolved' at z 0.2 for LSST, where 0.33 is left. A trend with local colour that weakens with redshift is therefore expected from blur alone: compute `measure.local_dilution` for every host.
- **Euclid Q1 VIS fluxes are too faint.** In 181 real Q1 galaxies and in stars, VIS lies 0.12 mag below what the DECam and near-infrared bands say. In one DR1 field stars lie 0.03 mag off. Use DR1.
- **The 70, 90 and 95 % redshift intervals of Euclid are the smallest intervals, not percentiles.** Do not put them into `pz_from_quantiles`; use the tabulated `phz_pdf`.
- **`ztfimg` on bright supernovae.** For SN 2021hpr the r-band fluxes on sharp images (below 1.8″ seeing) are 0.03 mag brighter than the ZTF alerts; the others agree. `light_curve` warns when it sees this (`ap_ratio`) and corrects nothing.
- **Select ZTF rows with `usable`,** not with an empty `quality`. A defect can still pass: a bad pixel can add up to 10 % at a signal-to-noise ratio of 100 (SYNTHETIC).
- **ZTF difference images over a bright galaxy core** scatter about 1.6 times more than their quoted errors, up to 3 times.

## Spectra

- **Check absolute calibration and aperture before using Hα.** Keep relative fluxes separate, distinguish upper limits from detections and inspect `hostspec_by_aperture`. Shared pixels enter the colour and index errors. Resampling correlations between different input pixels and unknown exposure overlap across archives still need external covariance information.

- **Prism spectra (R near 100).** Si II λ6355 velocities of SYNTHETIC Roman prism spectra come out 80 to 530 km/s too low, with a noise of 320 to 580 km/s at S/N 20 per pixel. Pass `res_kms=3000`. With two pixels per resolution element `hostspec.fit_lines` finds too few pixels around Hα and gives `no_coverage`. Its [N II] is blended with Hα at any sampling.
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

- **`sncandler sn` finds a light curve only in the ZTF alerts (2018 onwards) and the Rubin alerts (November 2025 onwards).** For any other supernova pass your own with `--lc`. Alerts are a quick look: about 0.3 scatter in x1 against ZTF DR2.
- **Rubin alert fluxes are a quick look too.** They are forced fluxes on difference images. The tool drops the visits that failed (about 1 %: a flux of exactly zero where a band has no difference image yet, or a visit far from the others of its night) and counts them in `lc_rubin_counts`. Two visits of a night that disagree both stay when Rubin reported a source in neither. The template can hold light of the supernova: `lightcurves.template_light` finds it from the dates of the template. The errors of bright points are up to 3 times too small. SALT fits to these alerts have not been compared with a reference light curve. Where a SALT3 fit to ZTF alerts alone predicts the flux, Rubin r agrees to 0.01 mag in the median of 6 supernovae (scatter 0.07), and Rubin i, outside the range of the ZTF bands, is 0.1 mag fainter (15 supernovae).
- **Alert replies are kept for a day while a supernova is still observed.** Later runs ask again. `--refresh` asks at once.
- **`sncandler sn` fits SALT to any light curve.** For a supernova of another type it says so under *Watch out*, and the fit means nothing.
- **Read `salt_quality` before a SALT number.** [What the words mean](supernova.md#is-the-salt-fit-good-enough).
- **A light curve that starts after maximum gives a weak SALT fit.** We cut 300 real light curves to a first point 5 days before maximum, at maximum, 10 and 20 days after. Of the fits that were kept, 2 %, 7 %, 30 % and 40 % are off by more than 5 days or 0.3 mag, and some of them still read `ok`. Ask for points before maximum (`lc_coverage_pass`).
- **A dusty supernova without a seen rise often reads `t0_ambiguous`,** because one first seen weeks after maximum looks the same. Give `t0` where a spectrum dates it.
- **A photometric redshift held fixed gives colours that are wrong by several of their errors,** with `quality` `ok`. Use `lightcurves.fit_salt_photoz`. It assumes a Gaussian prior and a supernova of type Ia. With a redshift error of 0.05 (1 + z) 3 to 6 % of SYNTHETIC LSST and Roman curves, and 30 of 105 REAL DES curves, have two possible redshifts (`z_ambiguous`).
- **A SALT fit needs one point above 5σ to start.** Fainter supernovae get `no_fit`, so the faint end of a deep survey is cut by brightness. `fit_salt(..., faint=True)` starts at the date where all points together show most signal. Of SYNTHETIC curves at z = 0.7 with a combined signal of 8σ, 101 of 138 get a usable date and none of them is wrong. At 6σ it is 65 of 147, and two are wrong.
- **Do not weight x1 by 1 / error² at low signal.** The SALT error of x1 depends on x1 itself. SYNTHETIC LSST curves with 20 days between visits in one band: the plain mean is right, the weighted mean is too low by 0.02 where the error is 0.5, by 0.09 at 0.8 and by 0.3 at 1.2.
- **Many visits in one night do not beat down the SALT model error.** `fit_salt` shares it among the visits of a night in one filter. Errors that differ from night to night are taken as independent, as SALT was trained. If the model errs in the same way for several days, the quoted errors are still too small.
- **Look at `visit_scatter`.** It is the scatter between the visits of a night in units of their errors. For Rubin alerts of a deep field it was 2.2: the errors of single visits are too small. Fit `lightcurves.nightly(flux)` then.
- **The LSST passbands depend on your sncosmo.** Before version 2.13.2 `lsstu` to `lssty` are the curves of 2016. They move distances by up to 0.04 mag, by an amount that changes with redshift. `fit_salt` warns. Update sncosmo or use `band_map=lightcurves.lsst_bands()`.
- **sncosmo has one curve per Roman filter, but the 18 detectors differ.** Their effective wavelengths spread over 45 Å (F062) to 110 Å (F213). One curve for all moves distances by 0.01 to 0.03 mag. `lightcurves.roman_bands()` gives one curve per detector.
- **A few per cent of supernova light in the template spoils x1.** SYNTHETIC curves at z = 0.1: 5 to 15 % of the peak moves x1 by -1.1 and mB by +0.08, and a third of these fits show no other fault.
- **A photometric redshift worse than about 0.03 (1 + z) can end at a wrong redshift.** The light curve then fits at a second one. `salt_z_response` finds only one of them. Use `fit_salt_photoz`, which looks from both sides.
- **`lcparams.peak` needs dense visits in its own band.** Of 40 SYNTHETIC LSST r curves at z = 0.1, 28 had a usable maximum with a visit every 8 days and none with one every 15 days. Fit SALT to all bands instead.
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
- **`popfit` takes the change with the host as linear unless you say otherwise.** A step fitted as a line gives 0.035 instead of 0.050, and `nll` shows it. `popfit.compare_shapes` fits a line, a step and a bend. A smooth ramp is harder: line and step fit equally well there and differ by 0.008 mag. Quote that spread.
- **Magnitude limits are modelled only in `popfit`,** as a smooth limit in magnitude and colour. For anything else use SNANA simulations (`snana`). In `fit_tripp` a limit moves the step by less than 0.005 mag, if one colour slope holds for all hosts.
- **Tell the fit about every cut.** `fit_tripp` takes `c_window` and `x1_window`. With |x1| < 3 and `x1` errors of 1.0, the cut left out turns alpha 0.150 into 0.177 and a step of 0.030 into 0.039. With errors of 0.3 it does not matter.
- **Other supernova types must be told to `popfit`.** They are faint and red, and the dust terms follow them. One per cent of them moves the grey step by −0.03 to −0.04 mag in a plain fit. Give `p_ia=` from a classifier, or `other=True` to fit their share. With 2 % and 6 % of them in two kinds of host the step is then right to 0.001 mag. All other types share one normal law: two very different ones leave the step right and the dust cost 0.05 off.
- **`p_ia` must not know the light curve twice.** It is the probability to be type Ia among the supernovae the survey kept, given the host, the distance and the classifier. A classifier that has already used `mB`, `x1` and `c` moves the intrinsic colour slope by +0.24, and `calibrate=True` makes it worse (+0.95). `notes` warns. Give the mean share instead. A cut on the probability is no substitute: rows above 0.5 of a good classifier still moved the step by −0.012 mag.
- **A second kind may be no second kind.** In pure samples `other=True` finds shares up to 0.035, which are the wing of the normal supernovae. `nll` then gains 17 at most; 4 % of real other types gain 400 to 1,000. Compare with `other=False`.
- **A host mass computed at a photometric redshift makes a step from nothing.** The mass moves with the redshift, by 0.4 dex per mag of distance. A host near 10^10 suns is then either nearer and lighter or farther and heavier, and the mass function decides which. Leave that out and a grey step of 0.014 to 0.019 mag appears where there is none, converged and without a large error. `popfit.photoz_alternatives` takes the mass at every redshift. Never quote a grey step from photometric redshifts without it.
- **Photometric redshifts need `alt=`.** A redshift error moves distance, `x1` and colour together. With errors of 0.02 (1 + z) in one kind of host and 0.04 in the other, an error given in `sigma_mu` doubles a step of 0.04 mag. Say what the redshift means (`prior=`): an estimate that scatters around the truth needs `"volume"`, and leaving that out costs 0.015 mag. A redshift that is wrong on average in one kind of host is not found: 0.003 (1 + z) moves the step by 0.009 mag.
- **What a light curve says about its redshift is not one number and an error** once the photometric redshift is uncertain by 0.04 (1 + z). The curve often fits at a second redshift too. Use `lightcurves.salt_redshift_scan` and `scan=`; with `z_lc` and `z_lc_err` instead a step of 0.040 came out as −0.008, with `fit_salt_photoz` and one redshift error as 0.014, and with the scan as 0.043 ± 0.002.
- **Wrong hosts make the step too small.** Labels exchanged for 2 % + 8 % z of the hosts take 0.004 mag from a step of 0.040. Give the second candidate, or an unseen host, as an alternative (`alt=`): 0.001 ± 0.001 remains.
- **Limits in observed bands move with redshift.** One limit in mB for z = 0.1 to 0.85 leaves the step right, but the mean dust colour comes out 6 % too large and alpha 0.004 too small. `popfit.selection_from_depth` gives one limit per supernova.
- **Light-curve errors that are too small bias `popfit` without a flag.** Errors 1.2 times too small: grey step −0.009 mag, alpha −0.013, intrinsic colour slope −0.41. `fit_errors="all"` fits one factor and leaves −0.002, −0.002 and −0.06. It helps only if all errors are wrong by the same factor. If only the faint supernovae have too small errors, the fit gets worse (+0.022 mag, colour slope +2.6), and `notes` says not to use it. A population that widens with redshift looks like a factor too: 1.17 came out where the errors were right.
- **A wrong distance scale enters the step when the kinds of host change with redshift.** A drift of 0.015 mag per 0.2 in redshift gave +0.007 mag. With `popfit.distance_templates` the distance scale is free in redshift, and the step is right to 0.001 mag at nearly the same error.
- **With 100,000 photometric supernovae the error of `popfit` is no longer the limit.** The shape of the redshift errors, errors that follow the supernova's own flux and mass errors of 0.1 to 0.4 dex each move the step by 0.003 to 0.006 mag. In the hardest SYNTHETIC samples the step was off by 0.003 to 0.007 mag, more than its statistical error of 0.003. Quote 0.006 to 0.01 mag as a systematic error until these are measured.
- **The intrinsic colour slope and a dust cost that changes with redshift are not safe in photometric samples.** With everything at once the slope came out 0.2 to 0.3 too low, and a dust cost that is constant seemed to rise by 0.25 per unit redshift.
- **Several surveys need `groups=`.** Without it, an offset of 0.05 mag between surveys with 20 % and 60 % low-mass hosts adds 0.02 mag to the step. One scatter serves all surveys; compare with `tripp_by_group`.
- **Unsure host masses make the step of `fit_tripp` too small:** 0.073 instead of 0.080 with mass errors of 0.5 dex. A step of 0 stays 0.
- **`effect` and `by_group` are least squares.** With a measured width as a column the step depends on the noise of the survey. A kind of host with one to three galaxies says little in any fit.
- **`compare.cv_gain` is no test of brightness when x1 or colour is noisy.** Use `gain_brightness` of `compare.cv_eiv`. The errors of `cv_gain` are about twice too large when there is no gain.
- **`cosmoshift` gives shifts, not tensions.** Its short form of the Planck data puts w about 0.02 too high.
- **`hostbias.distance_bias` is as good as the model you give it.** It assumes that the same host dependence holds at every redshift, unless the fit has a term that changes with redshift. Its covariance has the errors of the fit only, not those of alpha, beta, the host term or the selection.
- **A magnitude limit alone makes a trend in distance,** up to 0.015 mag at the faint end of a deep SYNTHETIC survey without any host effect. Simulated bias corrections remove it. Use `counterfactual=` for what your simulation leaves out.
- **`cosmoshift.forecast_sample` is a forecast.** The numbers of supernovae come from published simulations. The systematic floor (0.005 mag per row) and the zero-point error (0.005 mag per instrument) are assumptions. With other floors, without the zero-point error, without the Rubin wide survey, or with a third of the nearby supernovae, the allowed error of a step tied to small galaxies stays between 3.3 and 4.6 mmag.
- **Read `w0,wa` in `cosmoshift.requirement`.** A shape can leave w0 or wa alone almost unchanged and still move both along their narrow direction.
- **`photoz_dmu` is for small redshift errors.** At a scatter of 0.05 (1 + z) it is 8 % off, 13 % below z 0.3. Catastrophic redshifts are not in it.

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
