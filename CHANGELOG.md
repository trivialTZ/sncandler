# Changelog

All notable changes to **`sncandler`** (formerly `sniakit`) are documented in this file.

## [0.12.0] - 2026-12-26

Ten times faster SALT fits that no longer go through sncosmo's fitter, three times faster population fits, and host masses and hidden hosts that hold beyond z = 0.5. The first list says which results change.

### Results that can change

- **P(host) and `p_none`, mostly beyond z = 0.3.** The share of supernovae whose host is in no catalogue was far too small: 16 % at depth r = 23.5 and z 0.6 to 1, where REAL galaxies in COSMOS give 61 %. The package now uses 55 %, and the model behind P(host) was fitted again on realistic hidden hosts. On 28,000 SYNTHETIC positions in REAL deep fields both probabilities are better at every depth and in every redshift bin. The named galaxies do not change; some classes do. Of 779 published hosts 752 agree as before, and 653 of 660 `firm` ones (646 of 653 before). Tables of `find_hosts` are decided again from the saved replies. `Rules(deep_unseen=False)` brings back the old share, but the probabilities were not fitted with it.
- **SALT fits that had not settled.** The model errors depend on the solution. In about one of 200 noisy REAL DES curves the two changed in turns, and version 0.11 kept whichever came last, up to 2.6 errors away. Now they agree with each other. The typical fit moves by 0.4 % of its errors.
- **The date of maximum of a short curve after a long quiet season.** Starting dates were compared by all points they cover, so that empty nights could outvote the supernova. Now the detections count.
- **Host masses without red light.** The history prior expects as many stars formed early as late, and no optical band contradicts it at z 1. So masses from u to y alone were too high: by 0.15 dex at z 0.5 to 0.8, 0.24 at 0.8 to 1.1, 0.31 at 1.1 to 1.5. Where no band beyond rest 0.55 to 0.65 µm sees the galaxy, three published priors now stand in: delayed histories, the star-formation rate of the main sequence, and the mean dust of a galaxy of that mass (`hostsed.fit(prior="auto")`, the new default, also in `fit_pz` and the host cards). On REAL COSMOS2020 galaxies that nobody used to choose them the shift is 0.03, 0.01 and −0.01 dex, and the share on the wrong side of log M 10 falls from 0.12 to 0.05 at z 1. Hosts with red light keep their masses to 1e-9. `prior="flat"` gives the old numbers.
- **A mass from ultraviolet light alone is at best `weak`** (no band beyond rest 0.36 µm: LSST above z 1.7).
- **`fit_salt_photoz` chooses between two redshifts by their likelihood**, not by chi2 alone, which prefers the redshift where the model is vague. SYNTHETIC LSST curves with an error of 0.04 (1 + z): beyond 4 errors in z 5 % instead of 11 %.
- **`salt_redshift_scan` loses fewer supernovae**: redshifts where the solution did not settle, and hosts whose redshift error reaches redshifts without any band. Of 1,378 REAL DES supernovae 0.11 lost 6, 0.12 none.
- **Mass errors with a photometric redshift** in `measure.stellar_mass` and `mass_from_tractor` include the change of the rest-frame colour. At z 0.5 with an error of 0.05 (1 + z) the redshift part goes from 0.11 to 0.23 dex for a red galaxy and to 0.05 for a blue one (SYNTHETIC). Masses do not change.
- **Redshifts of 99, 999 and 9999 count as missing**, as -9 and -99 did. A supernova with z = 99 lost its host.
- **`samples.merge_supernovae` and `crossmatch` no longer join rows whose missing position is written (0, 0).**
- **SNANA tables**: `snana.truth_residuals` finds the true date of maximum under both names (`SIM_PKMJD`, `SIM_PEAKMJD`) and takes a truth of -9, -99, -999 or -9999 as missing. An id read as a float (101.0) joins 101; before, such tables had no rows in common. A supernova without photometry gives an empty table in `SnanaFits` instead of an error.

### Faster

One laptop core, same results unless said above.

| | 0.11 | 0.12 |
|---|---|---|
| `fit_salt`, REAL ZTF or DES curve | 0.25 s | 0.02 s |
| `fit_salt_photoz`, LSST to Roman | 1.5 to 4.3 s | 0.15 to 0.3 s |
| `salt_redshift_scan`, 18 redshifts | 0.7 to 2.0 s | 0.1 to 0.2 s |
| `popfit.fit`, 100,000 supernovae | 115 s | 31 s |
| `popfit.fit`, 5,000 with nine redshifts each | 77 s | 31 s |
| `popfit.bootstrap`, one draw of 10,000 | 0.8 s | 0.24 s |
| `fit_tripp(groups=)`, 100,000 supernovae | 9.8 s | 3.6 s |
| `hostsed.fit`, u to y / GALEX to WISE | 0.37 / 0.71 s | 0.15 / 0.14 s |
| `hostsed.fit_pz`, 26 redshifts | 6.5 s | 2.7 s |
| `hosts.decide_many`, 10,000 supernovae to r = 26.6 | 35 s | 18 s |
| `morph.fit_sersic`, four bands | 0.9 s | 0.3 s |
| `ztfimg.recover`, one fake supernova | 0.012 s | 0.003 s |
| `SnanaFits`, 2 million epochs | 0.8 s, 0.65 GB | 0.02 s, 0.26 GB |

### Added

- The band fluxes, exact derivatives, model errors and least squares of a SALT fit are computed in the package. sncosmo still supplies the surfaces, passbands and zero points. Fluxes equal those of sncosmo to 1e-15; whole fits were compared on 1,635 REAL DES and 449 REAL ZTF supernovae and with SNANA (docs/VALIDATION.md).
- `ztfimg.fit_psf`, `placed` and `inject` accept a PSF stamp on a finer grid than the image (`psf_oversample=`, `psf_has_pixel=`), as Roman images need. SYNTHETIC stars from F062 to F184: flux errors of 0.1 % or less, where a stamp on the image's own pixels is up to 9 % low.
- `hostsed.fit` results have `flat_share`; `hostsed.mean_av` and `GridSpec(av_scale="mass")` give the dust prior by mass (Garn & Best 2010). `hostparams.sn_position` takes one error per supernova above 20,000 supernovae.
- `popfit.fit(warm=f)` starts from an earlier fit: variants need half the evaluations. `popfit.bootstrap(n_jobs=)` spreads the draws over processes. `fit(n_jobs=)` gives the same digits for any number of processes. Where the part of a large sample that chooses the start misleads, all starts are tried with the whole sample.
- `hosts.decide_many` with no rows returns an empty table that `candidate_table` accepts. For a catalogue in H give `depth_r` 1 mag deeper than its H depth.
- **Photometric redshifts tested on REAL supernovae for the first time** (docs/VALIDATION.md, `tests/des_photoz/`): public DES light curves with the photometric redshifts of their hosts from the Legacy Surveys. The light curve narrows the redshift from a scatter of 0.022 to 0.013, and the errors of `salt_redshift_scan` are right. The host step differs from the one at spectroscopic redshifts by −0.014 ± 0.009 mag and alpha by −0.010 ± 0.003. The split between dust and intrinsic colour does not hold on photometric redshifts.

## [0.11.2] - 2026-12-25

This release fixes cross-survey matching, host redshifts, nightly photometry and host grouping. Results can change for the cases below.

- `samples.merge_supernovae` checks uncertain redshifts across both groups before joining them by position. An imprecise row could link two incompatible photometric redshifts. Shared names still join, with disagreements flagged for review. See `report["refused_details"]` for the separation, redshift and date differences and the reason for each rejected match. Recheck the matches before constructing validation groups.
- `hosts.decide_many` carries the transient's heliocentric `z` into `candidate_table`. Previously a galaxy's photometric redshift could replace it, and an unseen host could lose its weight. For old tables supply `z=` in the same row order and recompute candidate masses and weights. Invalid redshift codes no longer hide a valid fallback. The new `z_source` column identifies the input used for each candidate.
- `nightly` and SALT fits now set night boundaries per filter before separating detectors, zero points, magnitude systems and baseline groups. This keeps the model covariance, residuals and degrees of freedom consistent for closely spaced nights. Refit affected light curves from the original visits. Nightly means now use batched weighted sums.
- Survey splits in `standardize` and `compare.leave_one_group_out` preserve a genuine host ID 0 across folds and bootstrap draws. Reinterpreting it as missing in a subset could underestimate errors. `bootstrap_tripp` groups rows once instead of scanning the sample for every host.

## [0.11.1] - 2026-12-25

SALT3 surfaces from a folder, and a repair that keeps working when sncosmo changes. Results of 0.11.0 with sncosmo up to 2.13.3 do not change.

- `fit_salt` checked against SNANA on 1,635 REAL public DES supernovae with SALT3-NIR and SALT3: the same mB, x1 and c to a tenth of their errors, also where plain sncosmo loses the whole light curve. The fault is reported to sncosmo (issue 434).
- The repair of the SALT3 model error no longer builds on the wrong value that sncosmo writes. With a sncosmo that has repaired the fault itself, version 0.11.0 would give these points an error of 1 % instead of 7 to 14 % (`salt3-nir`). With sncosmo up to 2.13.3 nothing changes.
- `fit_salt(model=...)`, `fit_salt_photoz`, `salt_z_response`, `salt_redshift_scan` and `--salt` take the path of a folder with a SALT3 surface, plain or `.gz`, such as `./SALT3.DOVEKIE`. Checked against SNANA on 1,466 REAL DES supernovae: the same mB, x1 and c to a tenth of their errors.
- New pitfall: two different surfaces are public under the name SALT3.DOVEKIE.

## [0.11.0] - 2026-12-24

For the Rubin and Roman era: photometric redshifts and types, uncertain hosts, near-infrared bands, and what all of it does to w0 and wa. Start with [Rubin and Roman](docs/rubin-roman.md). Every module was also checked again. The first list says which results can change and how to see whether yours are affected.

### Results that can change

- **SALT fits with `salt3-nir`, and rarely `salt3`, could lose all their data.** Where the model error of a SALT3 surface interpolates below zero, sncosmo gives that point an error 1e12 times its flux. The fit then had chi2 = 0 and often `quality` `ok` at arbitrary parameters: 38 to 88 % of SYNTHETIC LSST and Roman curves, 53 of 178 REAL DES curves with `salt3-nir`. Repeat every `salt3-nir` fit. With the default `salt3`, 1,014 of 1,016 REAL ZTF and DES fits are unchanged.
- **SALT errors with many visits per night.** All visits of a night in one filter share one SALT model error. Errors of x1 came out up to 3 times too small in deep fields. For ZTF DR2 they grow by 5 % in the median. Curves with one visit per night do not change; `night=0` gives the old errors. `few_points`, `min_points` and the coverage rule count nights, not visits.
- **The date of maximum found without `t0`** no longer comes from a few bad images years away from the supernova.
- **`fit_tripp(groups=..., c_window=...)`**: beta was 2 to 5 % too large with many surveys of 5 to 10 supernovae and a colour window. Fits without `groups` or without a window do not change.
- **Hosts of supernovae with a photometric redshift** (error above 0.02). A host spectrum within 3 errors no longer speaks against its galaxy, and the catalogue vote and the review of nearby galaxies allow for the error. Host lists use rules revision 7 and are decided again from the saved replies. The 779 published hosts give the same 752 matches.
- **Two votes on two galaxies within 5″** and no agreeing spectrum: the galaxy with more light at the supernova is named, not the brighter one.
- **`hostsed.fit`**: `dust="auto"` frees the ultraviolet slope for every band seen below rest 0.3 µm, not only for GALEX. Of 446 SDSS galaxies 27 change, by −0.02 dex in the median and 24 of them by less than their error; such fits take five to six times as long. Grades above z 0.5 no longer rest on local rules: up to 43 % of good fits were graded `bad` at z 1.2 to 2.4. `young_light` rises with the main sequence. Intergalactic hydrogen dims the bluest bands (LSST u by 15 % at z 2.5).
- **Masses from optical bands alone are too high above z 0.5**, by 0.24 dex at z 0.95 and 0.46 at 2.2 (REAL COSMOS2020 galaxies). The number does not change. The flag `no_red_band` marks them, and their systematic error is larger.
- **Local fluxes.** `measure.local_flux` and `imphot.gaussian_kernel` hardly blurred when two bands differed by 2 to 8 % in seeing. Colours in small apertures were off by up to 0.06 mag, more in Roman pixels.
- **`morph` sizes and fluxes.** The mask of other sources also took noise peaks of the sky. SYNTHETIC galaxies came out 4 % too bright at a signal-to-noise ratio of 50; 40 REAL galaxies change by 0.5 %.
- **Host spectra beyond 9090 Å**: too much Milky Way dust was removed, 2.6 % at 1.035 µm for E(B−V) = 0.1. **Emission lines at a resolution below about 200** lost up to 73 % of their flux.
- **`snspec.read_spectrum`** converts fluxes in Jy and reads the errors and vacuum wavelengths of such files (JWST). They were read as flux per ångström.
- **Position errors from ALeRCE** for objects of the newer ZTF pipeline were read in degrees (62″ instead of 0.04″). 0.15″ of astrometric error is now added.
- **Survey names on TNS** are searched as whole names. PS15cy returned another supernova, PS15cyi. Check cards made from a short survey name.
- **Sizes in kpc and Hα star-formation rates with a photometric redshift** have errors from the distance formula. At z = 1 the error of a size was four times too large.
- **Ids that arrive as floating-point numbers of 2^53 or more are refused** in `samples` and `find_hosts`: neighbouring 64-bit ids had become one supernova. Right ascension written −180 to 180 is read.
- `measure.load_filter` reads the wavelength unit of the file; files in nm were taken as Å. `hostparams.p_passive_colour` gives nan outside z 0.1–0.45. `imphot.noise_factor` filters with 10 r: errors of small apertures rise by 1 to 10 % where pixels are correlated.
- `dustlaw.cost_by_refit`: above z of about 0.2 the cost of dust came out too high, 6.3 instead of 4.6 for DES griz at z = 0.6. Pass `modelcov=True`; the default warns above z = 0.1.

### Added: supernovae

- `lightcurves.read_lsst` reads alert packets, ALeRCE and Fink replies, DP1 and DP2 tables, and always returns the difference flux. `dp2_ab` applies the published offsets. `sncandler sn LSST-AP-DO-<18 digits>` finds a Rubin object and its public light curve; Rubin fluxes join the ZTF alerts.
- `lightcurves.lsst_bands` and `roman_bands` register the official passbands, Roman per detector. `fit_salt` names the curves it used and warns when sncosmo still holds the LSST curves of 2016.
- `lightcurves.fit_salt_photoz`: the redshift free under a prior, with the covariance of (z, mB, x1, c). `salt_z_response`: d(mB, x1, c)/dz and the redshift the light curve prefers.
- `lightcurves.template_light`: supernova light in the reference image, and its bias. `fit_salt(faint=True)` and `fit_salt(rest_wave=...)`.
- `labels.p_ia` and `labels.merge(prob=...)`: a classifier's P(Ia) beside the types. It never becomes a type.

### Added: hosts

- `hosts.decide_many` with `candidates_from_lsst`, `candidates_from_euclid` and `candidates_from_profiles`: hosts of many supernovae from one deep catalogue, without network. `query.euclid` and `--euclid` ask Euclid DR1.
- `hosts.candidate_table`, `hostcard.candidate_masses` and `hosts.alternatives`: every galaxy that may be the host, with its mass and probability, for `popfit.fit(alt=...)`.
- `hostsed.fit_pz` for a redshift distribution, `pz_from_quantiles`; LSST, Euclid and Roman bands, `lsst_measurements`, `euclid_measurements`, `add_band`.
- `hostsed.same_footing`: do the masses of a sample mean the same at every redshift? `measure.local_dilution`: how local is a local measurement?
- `--photo-z` for `sn` and `host`: without any other redshift the photometric one of a firm host is used, under keys of its own. `--workers` for lists.

### Added: population and cosmology

- `popfit.fit(alt=...)` averages every supernova over several redshifts and hosts. `redshift_alternatives`, `merge_alternatives`.
- `popfit.fit(host_basis=...)`: a step, a line with bends, a slope that changes with redshift, or your own function; `compare_shapes`. `selection_from_depth`: one magnitude limit per supernova from limits in observed bands.
- `popfit.photoz_alternatives`: the host mass, and the mass function of the hosts, at every redshift. A mass computed at the photometric redshift otherwise makes a grey step of 0.014 to 0.019 mag from nothing (SYNTHETIC). `popfit` notes when it was left out.
- `lightcurves.salt_redshift_scan`: how likely a light curve is at every redshift, for `scan=` in both functions. From SYNTHETIC LSST light curves with photometric redshifts, a step of 0.040 comes out as 0.043 ± 0.002 with it, and as −0.008 or 0.014 with one redshift and error per light curve.
- `popfit.fit(p_ia=...)` or `other=True`: a second population of supernovae that are not type Ia, through the same selection. Every supernova gets a probability. On SYNTHETIC samples with 2 % and 6 % of other types in two kinds of host the grey step is off by 0.001 mag instead of 0.039.
- `popfit.fit(fit_errors="all")` fits one factor for the stated light-curve errors. `templates=` and `template_prior=` carry calibration errors into all results; `distance_templates` frees the distance scale in redshift.
- `popfit.fit(n_jobs=...)`: 100,000 supernovae take 80 s on eight cores. An x1 window at 2.1 to 2.5 standard deviations, such as |x1| < 3, no longer makes the fit 25 times slower; the dust amount moves by up to 0.05 of its error in samples of 3,000.
- `fit_tripp`, `tripp_by_group`, `tripp_leave_one_out` and `compare.cv_eiv` take `x1_window`. With |x1| < 3 and x1 errors of 1.0 the cut left out turned a step of 0.030 into 0.039.
- New module `hostbias`: the distance error that hosts and dust leave at each redshift, through the survey's own limit. `cosmoshift.forecast_sample`, `requirement` and `photoz_dmu`; the example `how_well_must_we_know_the_host.py`.
- `cosmoshift.SNSample(err=, modes=)` takes shared systematics without a square matrix: a million supernovae in less than a minute. `read_snana_hd` reads SNANA's covariance, also in its factorized form.
- `snana` reads the public LSST and Roman inputs, warns about simulated host dust in `truth_residuals`, and recognises the end of a run.
- `frames.sigma_mu`: peculiar velocities and lensing in one distance error. `frames.mw_extinction` knows LSST, Roman and Euclid.

### Smaller repairs

- Masked numpy arrays count as missing pixels everywhere. `morph.fit_sersic` flags undersampled PSFs and gives nan for a band without data. `imphot.fill_masked(q=, theta=)` follows an inclined galaxy. `bigphot.measure` flags a star on the nucleus.
- `hostspectra.measure` flags lines around Hα that are not one narrow profile. `lcparams.peak` says when the peak is not constrained.
- Light curves of supernovae that are still observed are asked again after a day, and an empty reply does not replace a stored one.
- `closeout.pack` stops at a named pipe instead of waiting for it.
- The dataset registry has Rubin alerts, DP2, Euclid DR1, Roman and three simulated sets, and there are 15 new pitfalls.

## [0.10.0] - 2026-12-24

Results can change. Refit affected light curves and host measurements before combining runs. Host lists use association rules revision 5. Keep the original inputs, archive replies and per-service failure records when comparing versions.

### Changes affecting measurements

- **Light curves.** SALT uses the declared magnitude system of each epoch. A partial `band_map` leaves unlisted filters in place. To exclude a band explicitly map it to `None`. Baseline epochs stay out of the fit and a shared baseline error now propagates through nightly averages, SALT and single-band Gaussian processes. Check `chi2_prob`, phase coverage and quality together. `mw_law` and `mw_rv` make the foreground convention explicit.
- **ZTF DR2.** Use `read_ztf_dr2(..., error_floor="rigault25")` on original difference photometry for the filter-dependent uncertainty term in the [DR2 light-curve study](https://arxiv.org/html/2406.02073v2#S3). The default continues to use the file's errors unchanged. Inspect `rows_used`, `n_outside_phase` and `n_missing_phase` in a converged SALT fit to check the actual epochs.
- **Photometry and spectra.** Fix signed fluxes, PSF matching, masking, background gradients in large apertures, distances with missing catalogue values, FITS wavelength units and band coverage. Spectral indices and colours account for shared pixels. Reject incomplete spectral apertures wavelength by wavelength. Preserve flux units and separate upper bounds from detections when combining spectra.
- **Host assignment.** Keep identifiers exact, propagate redshift uncertainties through replay, use final galaxy centres for spectral matches and flag conflicting evidence. In batch calls opt in to a distance-redshift column with `--z-cmb-column`. Hosts near one another, catalogue overlap and failed services still require review.
- **Host properties.** Update the prior weights of the mass-error mixture, separate aperture measurements and propagate a shared distance error once. Hold out all uses of a band in `hostsed.check_bands`, including the infrared constraint. Match birth-cloud attenuation in line strengths and absorption indices to the photometry. The default gas calibration and single dust screen are those of 0.9.2, and masses of 446 comparison galaxies move by 0.02 dex at most.
- **Host photometry.** Preserve the covariance of SDSS colours transferred to a Tractor r total. Refitting a held-out r band removes the derived colours and matching colour checks. `large="always"` stays on the image route. A dust-service outage preserves bands with released transmissions and rejects those needing an unavailable foreground correction.
- **Emission lines.** Near zero velocity a one-sided numerical derivative could shift the Hα uncertainty when the same missing channels were masked or left out. Central differences remove this.
- **Template masses.** Fit dimensionless template weights to avoid all-zero solutions at large flux scales in older SciPy versions. The relative regularisation and flux uncertainty model are unchanged.
- **Inputs.** FITRES, SNANA, survey tables and sample joins preserve declared systems, masked values and long identifiers. Impossible SALT covariances are flagged in place. Masked mass and sSFR values no longer produce host labels. An unknown UV detection flag gives no lower bound. Check the row counts and flags before fitting.

### Inference and validation

- Link records of the same physical supernova and host with `samples.validation_groups`. Training excludes all hosts present in a held-out survey. Inspect `n_train`, `n_lost`, `n_refit_lost` and failure reasons. Shared hosts are resampled together even across surveys.
- Calibration bins include their final upper edge. Weighted diagnostics exclude missing rows, reject negative weights and handle rescaling. A bin with fewer than two bootstrap draws has an unknown error.
- Fix changes of units, rank and covariance checks, intrinsic-scatter profiling and the normalisation of selected populations. Handle one-sided cuts, vanishing dust tails, unidentifiable ratios and invalid likelihood curvature explicitly. A ratio estimate can have `best=None`. Check convergence and support before quoting errors.
- SNANA truth joins use object identifiers. Subsetting a distance table with a precision matrix marginalises the omitted rows. With missing SN distances, joint forecasts require `asimov=True` to generate all blocks from the fiducial model.

### Operational changes

- IPAC input accepts the `index` and `sindex` header variants. Truncated rows report their line numbers. The cleaner excludes unusable time, zero point, image diagnostics and unrecognised status values, and lists any retained processing warnings.
- Validate conflicting command options before querying archives. Keep service failures, missing results and access restrictions distinct. A supplied light curve is never silently replaced by alerts. `data --publishable` is a metadata filter and does not grant redistribution rights.
- Check stellar grids when opening or switching files. The offline tests report missing optional libraries and models separately. Archive cleanup checks the compressed stream and source paths, and restore preserves conflicting files. Publication of archive files uses hard links on the destination filesystem.
- Template downloads are tried again, up to twice, on temporary HTTP 502, 503 or 504 errors, and stop when the server names a time to return. Template versions and checksums are unchanged.

See [Python recipes](docs/python.md), [limits](docs/limits.md) and the [validation record](docs/VALIDATION.md).

## [0.9.2] - 2026-12-24

### Results that can change
- **`hostsed.fit`: the light of the ionised gas was too strong.** It was taken from Bagpipes at full strength, which makes the lines of star-forming galaxies 1.5 times (Hα) to 5 times ([O III]) stronger than in real spectra. Above redshift 0.12, Lyman alpha made 20–30 % of the model's GALEX FUV light. Each group of lines now has the strength seen in SDSS and MaNGA galaxies. For star-forming galaxies log M falls by 0.02 dex, log SFR rises by 0.03 and light-weighted ages fall by 0.02–0.04; nine of ten move by less than 0.1 dex. Old galaxies do not change. `gas="cloudy"` gives the earlier numbers back exactly. See the [validation record](docs/VALIDATION.md).

### Added
- `hostsed.fit(gas=...)`: `"sdss"` (default), `"cloudy"`, `"off"`, or your own factors per line. The result holds `ew_ha_nii_p50`, the equivalent width of Hα + [N II] of the model, to compare with a spectrum.

## [0.9.1] - 2026-12-23

### Added
- `sncandler --version` prints the installed version. No result changes against 0.9.0.

## [0.9.0] - 2026-12-23

Many results can change. The first list says which, by how much, and how to see whether yours are affected. Saved host lists and cards are computed again on the next run, from the saved replies of the archives. The samples behind the numbers are in the [validation record](docs/VALIDATION.md).

### Results that can change

**Steps between hosts, dust and cosmology**
- **`compare.cv_eiv`**: the old `gain` also rewarded a host variable that only tells the light-curve width, by up to 2.7 mmag without any step (SYNTHETIC). It is now called `gain_total`, and the new `gain_brightness` tests the brightness alone.
- **`compare.cv_gain` and `information` with `err=` and a score in mmag**: the intrinsic scatter was capped at 2 mmag, so false alarms came in 44 % of the cases instead of 5 %. Scores in mag, and calls without `err`, do not change.
- **`standardize.effect`, `by_group`, `leave_one_out`**: with one to three hosts of a kind the errors were up to 8 times too small, and with none there was still a number. Look at `hosts_1` and `hosts_0`; a step that cannot be measured is now nan.
- **Supernovae without a host id** counted as one single galaxy in every bootstrap and fold. Errors were from 10 % too small to twice too large. A warning now gives their number.
- **`fit_tripp` with an unusual zero point**, more than about 4 mag from the usual one, returned a wrong step with a small error (0.57 for 0.06 mag). Any zero point works now.
- **`cosmoshift`, w0 and wa without BAO**: the errors could be nan or wrong by a factor of two, in about one of five SYNTHETIC samples with supernovae alone. Fits without a proper minimum are now flagged.
- **`dustlaw.one_law`**: the error of E(B−V) held R_V fixed and was 1.5 to 3.7 times too small. The old number is `ebv_err_fixed_rv`.
- **`dustlaw.fit_core_tail` and `fit_joint_core_tail`** used rows outside the colour window: 0.5 % of such rows raised the dust tail from 0.070 to 0.077. `n_outside` counts them. A sample that was already cut does not change.

**Which galaxy**
- **`p_host` beside a second galaxy** was too sure: 0.96 where the named galaxy was right in 0.80 of the cases (SYNTHETIC pairs, the other one with 10–30 % of the light). It now counts the light of every catalogued galaxy at the supernova, so close pairs are rarely `firm`. The named galaxy does not change. See `other_light_share`.
- **Supernovae far out in massive galaxies** get a host more often. Beyond 30 kpc the search now goes on to 5 light radii of a galaxy: above 10^11 solar masses 3.3 % of planted positions stay without a host, before 4.6 %.
- **A failed request around the centre of a large galaxy** could leave a knot as `firm` host without a word. Such rows are now `doubtful`, with `ls_centre` in `down`.
- **Gaps in the Legacy Surveys** (0.1–0.2 % of fields) hid bright galaxies. Pan-STARRS now gives the vote there, and `image_catalog` says so.

**Host mass, star formation and distance**
- **Star formation with GALEX**: a source that GALEX saw, but that was flagged, near the edge of its tile or 3–5″ from the centre, was read as "not detected". This made rates too low in about 9 % of the test galaxies, in single cases by up to 4 dex. Such a band is now left out: status `rejected` in the table of `hostsed.assemble`.
- **Legacy Surveys release 9010** was read with the filter curves of the northern telescopes: masses up to 0.1 dex too low. The default DR10 rows are not affected.
- **Large nearby galaxies without a measured distance**: the flow distance used the heliocentric redshift. Log M and log SFR move by up to 0.11 dex at z = 0.01 and 0.04 at z = 0.03.
- **The largest galaxies**, above 5′ across: the 12 and 22 μm images lose their light, so these bands are now taken from z0MGS or left out. Log SFR rises by 0.06–0.19 dex for M101, NGC 1365, M82 and M96.
- **Errors of host mass, star formation and sizes in kpc** now hold the distance error: 0.09 dex in log M at z = 0.01, 0.03 at z = 0.03.
- **`host_log_sfr_uvir`** is written only where 22 μm is detected. For faint hosts it came from noise and was 0.1–0.6 dex too high.
- **`hostparams.sn_position`** put supernovae too close to the centre of hosts with a half-light radius below 0.5″ (2.5 times at 0.2″), so that the escape speed was too high. Its `d_dlr` has no minimum size any more; only the vote for the host has one. Larger hosts do not change.
- **`hostparams.density`** ignored the axis ratio: the surface density `logS` was too low, by 0.3 dex at b/a = 0.5.

**Host spectra**
- **Hosts whose Hα was never observed** could be called `passive`: above redshift 0.49 in DESI, 0.40 in SDSS, or with a masked line. They are now `unknown`. Discard earlier `passive` labels that have no EW(Hα).
- **Masked pixels on a line** made its flux up to 15 % too low, or removed the whole group of lines (21 of 220 SDSS spectra; now 2).
- **Weak Hβ and [O III]** in MUSE, CALIFA and slit spectra came out 10–16 % too faint, which raised E(B−V) by about 0.1 mag.
- **Metal-poor star-forming hosts** whose [N II] was lost in the noise could be called retired or passive. Any such label with EW(Hα) of 3 Å or more was wrong.
- **Errors**: that of the Hα star-formation rate was about 7 times too small where Hα/Hβ fell below its dust-free value, and that of an equivalent width up to 8 times where a strong line stands on a faint continuum.

**Supernova spectra**
- **Si II λ6355 velocities** that jump with the noise, or lie in a data gap, are now nan with a reason. This takes 4 % of the velocities in public slit spectra.
- **High-velocity silicon** (`hvf_detected`): about half of the flags in slit spectra were sodium of the host or a bend of the continuum. The sodium pixels are now left out.

**Light curves**
- **SALT fits** now say in `salt_quality` whether they can be used. A light curve with one band gives no fit any more. Where the date of maximum is not known, or a parameter sits at its limit, the values are under `salt_x1_rejected` and so on. Complete light curves give the same date as before, to within a day, in 1,007 of 1,008 tests; the other one was wrong before.
- **`clean_ztf_forced`** gave errors up to 4 times too small with 10 baseline epochs, and 20 % with 30.
- **`SnanaFits`** ignored the zero point of the file. Files at 27.5 are not affected; at 31.4 the magnitudes were off by 3.9.

**Photometry on images**
- **`ztfimg` fluxes** were 0.3–0.6 % too bright, up to 1 % on sharp images. Above S/N 100 the errors were 3–6 times too small: 0.2 % quoted, about 1.4 % now.
- **`ztfimg.light_curve`**: rows without an image, with masked pixels or without a baseline could enter a SALT fit. Select `t[t.usable & ~t.is_baseline]`.
- **`morph.from_legacy` in the north**, and wherever one band has no data: sizes below about 1.5″ came out up to 0.35 dex too large. The errors of total fluxes were 2–7 times too small.

**Forced photometry, SNANA and archives**
- **`AtlasForced`** could take over a task of another folder with the same tag, and store the light curve of another position. `ZtfForced.run()` could say `finished` although a refused batch had never been sent. Compare the positions in old folders.
- **`snana.merge_fits`** could join tables of an earlier run in the same folder. Older tables are now left out and named.
- **`snana.compare_m0dif`** compared runs with different reference cosmologies as if distances had changed, by tens of mmag. It now corrects for that or refuses.
- **`sncandler data --publishable`** let through datasets marked private or without a policy. Check lists made with it.
- **`sncandler archive grep`** skipped folders packed after the text file was made. Repeat searches that found nothing.

### Added
- **`popfit`**: how much of a brightness step between hosts is grey, dust, width or intrinsic colour, in one likelihood that holds the survey's magnitude limit. `decompose` splits the step, `transfer` tests one survey's result on another, `world` and `simulate` make SYNTHETIC samples. Example: `examples/grey_or_dust.py`.
- `fit_tripp(groups=...)`: each survey has its own zero point, mean x1 and mean colour, also with many small surveys. `tripp_by_group` and `tripp_leave_one_out` give the step survey by survey.
- `eiv.lr_test`: is there a brightness step, with the host free in width and colour?
- `salt_quality`, `peak_quality_<band>`, `host_logm_scale` (whose mass scale), `hostspec_flags` (why a number is flagged), `log_n2ha`, and lower limits of the Hα star-formation rate for dusty hosts.
- `measure_line(phase=...)` and `v_err_tot`, an error that holds the calibration between instruments.
- `sncandler host RA DEC --at-host --quick` gives a mass and a size.
- 41 pitfalls.
- `find_hosts` keeps every column of the input table.

### Changed
- `compare.cv_eiv`: there is no key `gain` any more, so an old script stops with a `KeyError`. The keys are `gain_brightness`, `gain_brightness_a` and `gain_total`, and the same endings for `se_fixed_*`, `lpd_gain_*`, `lpd_se_fixed_*`, `se_refit_*` and `lpd_se_refit_*`.
- These calls now stop, where they used to return a wrong number: `dustlaw.fit_joint_core_tail` without the covariance of the light-curve fit (intrinsic slope 2.75 instead of 2.0), `dustlaw.band_extinction` with a spectrum that ends inside the band, `fit_tripp` with impossible covariances or with rows outside `c_window`, `hostsed.fit` with W3 or W4 as starlight.
- `dustlaw.a_lambda` with the Calzetti law takes R_V = 4.05 unless told otherwise (before 3.1: 23 % too little at 5500 Å), and gives nan outside 1200–22000 Å.
- `AtlasForced` refuses another position or time window under a known tag. `ZtfForced` never sends a batch again after a server error: look at the account, then `retry(key, confirm=True)`.

### Fixed
- `sncandler archive clear` deleted the originals without reading the bundle again, even if it had been damaged since. Every file is now checked on the way in and out, and empty folders come back.
- An outage could be saved as an empty answer: error messages in plain text, Pan-STARRS with RA outside 0–360, TNS entries that were still empty. Searches near RA 0h lost every source on the other side.
- `services.wiserep_download` ignored the label "vacuum" (velocities 83 km/s too low; 2 of 690 spectra tested). `host_p_chance` was 10–100 times too high for bright hosts; the choice of the host does not use it.
- One bad row, one missing value or one exposure without pixels no longer stops a fit, or returns its starting values.
- `merge_supernovae` joined rows named `N/A` or `unknown`, and two supernovae of one galaxy through a row without a date.
- `labels` did not read `Type II`, `SN-II`, `CCSN` or `non-Ia`. Labels that cannot be read are listed under `unread`.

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
