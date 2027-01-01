# Changelog

All notable changes to **`sncandler`** (formerly `sniakit`) are documented in this file.

## [Unreleased]

## [0.15.0] - 2027-01-01

### Reviewing hosts in crowded fields

- [Search for a faint neighbour](docs/local-hosts.md#light-from-a-bright-neighbour)
  with `hostcontrast.peaks_cutout`. It looks for peaks in the original
  image and after subtracting a half-turn about the bright centre.
  Only verified pre-event filters can reveal the transient position.
- [Rank local candidates](docs/local-hosts.md#ranking-local-candidates)
  with `hostrank.from_tractor`. Keep the catalogue lead available when
  the transient mask hides a possible host. Use `hostcontrast.review_cutout`
  to inspect the first two centres and flag possible projections.
- [Inspect individual peaks](docs/local-hosts.md#reviewing-hosts-on-images)
  with `hostreview.review_cutout`, or
  [fit neighbours together](docs/local-hosts.md#joint-fits-on-reference-images)
  with `hostscene.fit_cutouts`. Check independent spectra separately.
  The image adapters check the event position against the ranking and
  respect bad pixels and missing exposure information. Joint fits treat
  centres beyond the last pixel centre as unavailable.

### Upgrading from 0.14

The new tools are optional and run on local data. The default host finder,
its probabilities and the mass estimator are unchanged. Keep the original
decision alongside the review. If you adopt a different centre, check its
redshift and repeat the photometry and mass estimate for that galaxy.

## [0.14.0] - 2026-12-31

### Upgrading from 0.13

- Refit objects that shared a Bagpipes working directory and object ID.
  Older fits could silently return the posterior of an earlier object.
  Save the new fit directory with each result.
- Rebuild PSF calibrations and review measurements that used a 2MASS
  extended source or SDSS colours. The filters on neighbours and the
  checks on the colour anchor can change which data enter a fit.
- Keep the full precision of stellar masses and record the redshift
  used for each fit. See [local host measurements](docs/local-hosts.md)
  for the comparison tools and optional diagnostics.

### Changes

- Report the joint conditional noise and posterior predictive covariance
  for several measured bands held out together with `predictive_grid=True`.
  Include shared model and measurement errors in predicted flux differences.
  The fit, draws and single-band diagnostics are unchanged.

- Compare the heliocentric redshift actually used in successive mass
  fits, even if the input redshift is missing or unchanged. Report the
  geometric distance term separately in `compare_mass_tables`. Exclude
  flags, timestamps, durations and complex values from numeric
  measurements in host comparisons.

- Record both the lower r signal-to-noise and the flux difference in
  sigma for SDSS and PS1 aperture comparisons. Keep the existing veto
  by default. An explicit diagnostic fit with `aperture_review=True`
  can examine a poorly constrained ratio, with a flag and grades
  capped at `weak`. Other rejection criteria still apply.

- Add an optional `sdss_anchor="detected"` to `hostsed.assemble` for
  SDSS model colours anchored to a measured Tractor total when r is
  weak or unavailable. Require calibrated colours, a well measured
  denominator, and a unique extended counterpart. Use
  `colour_response=True` for the fit.

- Add half-light radius and point versus extended profile diagnostics to
  `compare_reductions`. Treat zero-padded forms of one numeric Legacy
  Surveys ID as the same profile while retaining both input strings.
- Require a unique 2MASS XSC counterpart at the measured galaxy centre
  for catalogue photometry. Record its designation and support offline
  XSC cones. Ambiguous or displaced totals now stay out of fits.
- Preserve exact integer event keys across signed and unsigned host tables.
  Add optional `mass_threshold` and `export_digits` to `compare_mass_tables`
  to audit strict and inclusive mass splits, ties and rounding effects.
  Preserve the precision of decimal mass strings near a cut.
- Add `hostsed.index_repeatability` for an explicit repeat-observation
  error budget on fibre indices and their labelled covariance. The caller
  supplies the calibration. Existing fits keep their original errors.
- Require the model response for SDSS colours tied to a non-r total.
  Reject saved colour rows whose source and anchor disagree. Excluding
  the anchor still removes its dependent photometry.
- Isolate each `fit_bagpipes` call in a fresh folder under `workdir`.
  Reusing the default ID could otherwise silently reuse a different
  fit. Refit affected objects. Report the folder and distance method,
  respect the selected posterior rows and restore process settings
  on success or failure.
- Recompute separations for local Tractor catalogues in
  `morph.from_legacy`. Ignore secondary detections and invalid positions
  in image masks and calibration. Preserve missing shape parameters
  and flag missing Gaia associations when masking neighbours.
- Keep the size target out of stellar PSF calibration in both Legacy
  fields. Check for subpixel neighbours, finite measurement weights
  and the requested stamp size. Support masked and native FITS
  columns in `morph.psf_stars`.
- Measure stellar widths on finely sampled effective or optical PSFs.
  Use an exact point source and apply the detector response only to an
  optical input. Keep the declared sampling when changing the width.
- Support lists and one-pass iterables for stellar width scans. Check
  the trial grid, convergence and flux sign before estimating widths
  and uncertainties. Preserve row alignment for missing coordinates.
- Exclude repeated and negative reference stars when fitting the image
  response. Recheck the mask, fitted centres and convergence after
  fitting the common shape and individual widths. Rebuild the response
  before trusting a width gradient from a saved calibration.

## [0.13.0] - 2026-12-31

This release changes host searches, galaxy measurements and stellar masses.
See [local catalogues and migration](docs/local-hosts.md) and
[image photometry](docs/rubin-roman.md).

### Upgrading from 0.12

- Keep a copy of any manually reviewed host list. Rerun host searches in a
  fresh output directory. Older checkpoints lack the new checksums.
  Rebuild local tables for each trial redshift and keep the survey release
  with the object identifier.
- Check incomplete searches and competing hosts before using their masses.
  The named galaxy, the redshift evidence and the probability assigned to
  alternatives can all change. Use `candidate_table(allocation="all")` to
  keep probability outside the saved list separate.
- Refit masses for a consistent sample. The filter integration, treatment of
  correlated measurements, upper limits and quality flags have changed.
  Keep weak estimates with their full uncertainties and exclude bad ones.
- The projected stellar grid and integrated mass-threshold probabilities
  are opt-in. The standard grid and posterior draw method remain the defaults.

### Detailed changes

- Keep one-pass photometry and band iterators stable across prior
  mixtures, redshift nodes and diagnostic refits. A held flux stays out
  at every node. Report missing wavelength redshifts in band checks.
- Give each image axis room for both wings of its PSF in morphology
  fits and forced photometry. Preserve the detector response in refits
  and the sampling scale when rendering a profile in real space.
- Sort all catalogue alternatives by redshift-weighted light before saving
  four. Report probability outside the list and optionally keep it unallocated
  with `candidate_table(allocation="all")`. Check slot indices and probabilities
  and tolerate roundoff at unit coverage. Regenerate saved decisions to recover
  omitted light. This leaves the named host and confidence rules unchanged.
- Add an opt-in BC03 grid with projected continuum and native
  emission-line wavelengths. Use `sedgrids.build_projected` and
  `hostsed.projected_grid`. Keep the original grid as the default.
- Keep the chosen stellar measurement through colour and covariance
  checks, band predictions and redshift refits. Prevent an inactive
  alternative from changing the forward model or colour mass check.
- Integrate stellar fν and photon response over their combined grid,
  check full filter wings and use the interpolated response for custom
  pivots. This changes stellar fits and rest-frame r luminosities.
- Report conditional measurement predictions for individual bands
  with `hostsed.check_bands(..., detailed=True)`. Keep the original
  clipping rule and explicitly mark incomplete covariances.
  Use `predictive_grid=True` for deterministic conditional moments and
  two-sided tails under the fitted stellar weights and amplitude rule.
- Accept a labelled total measurement covariance for the stellar bands
  in `hostsed.fit`, including mixtures and refits. Check its units, band
  coverage, diagonal, symmetry and definiteness.
- Reject inconsistent shared anchor or denominator metadata in saved
  SDSS colours. Include a recorded SDSS model r denominator flux in
  photometry hashes.
- Add an opt-in, finite-range stellar mass integration with
  `fit(..., amplitude_bounds=(lo, hi))`. Compare the same templates
  with and without limit factors under two explicit mass priors.
  Screen negligible template weights independently in the two cases
  using bounds on their integrals. Report both retained counts.
- Reject transferred SDSS colours labelled as independent upper limits,
  including in held-out probability checks. A colour cannot be tied to a
  total flux available only as a limit.
- Use `covariance="drp"` for wavelength-dependent MaNGA spatial
  covariance in aperture spectra and site measurements. Preserve the
  scalar default. Flag unsupported channels and edge extrapolation.
- Apply IFU registration offsets in pixel units with the correct axis
  order, sky coordinate frame and local angular length for each axis.
  Preserve old registrations and avoid clipping subpixel edge overlap.
- Mask missing or invalid channels and reference pixels before IFU
  registration. Show how much of the cube supports the solution.
  Require at least half its usable footprint by default.
- Recover narrow Gaussian matches on strongly tilted grids by using
  shorter integer pixel steps, with no interpolation of the spectrum.
- Extract sky circles and match PSF second moments on non-square and
  sheared IFU grids, respecting celestial axis order and local scale.
- Integrate exact elliptical pixel areas with `sub=None` in
  `imphot.ellipse_weights` and `imphot.curve_of_growth`. This also permits
  thin ellipses below the historical axis ratio floor of 0.05.
- Propagate spatial masks in IFU spectra and measure edge losses after
  PSF smoothing. Report geometric coverage and the full weight retained
  per wavelength. Match narrow Gaussian second moments through one pixel.
- Compute actual circle–pixel intersection areas for local colours and
  spectroscopic apertures. Keep the full Gaussian matching kernel in
  `measure.aperture_weights`. Explicit `hostspec.circle_weights(ss=...)`
  still permits reproducing older subpixel grids.
- At fixed distance, request `fit(..., flux_confidence=.95)` to see which
  stellar masses are compatible with the measured fluxes and upper limits
  across all supplied shapes, independently of posterior grid weights.
- Expose `chi2_censored_delta` and attribute a new limit warning only
  when the joint fit crosses a threshold after adding the limits.
- Add `hostsed.check_limits` and withheld-band `p_nondetection` predictions,
  integrating the recorded depth and fitted stellar normalization.
- Test whether any stellar template and nonnegative mass can meet both
  the measured fluxes and all fitted non-detections. Flag irreconcilable
  combinations as bad and expose the joint discrepancy on cards and refits.
- Keep native [MgFe]' upper limits out of spectral means and Gaussian fibre
  age fits. The card records individual limits and aperture sizes separately.
- `hostspec.mgfe_interval` retains signed magnesium and iron measurements.
  `hostspectra.measure` reports the projected 95% interval, including weak
  absorption, missing coverage and incompatible measurements.
- Integrate measured uncertainty in stellar broadening across all fibre
  indices with `sigma_kms_err`. Report library support and flag clipped
  values. The host card passes through measured stellar dispersion errors.
- Propagate Hdelta infill through the Balmer decrement and the shared
  continuum. Use its covariance with Dn4000 for the host card's central
  age, leaving uncertain infill and unusable measurements out of that fit.
- `hostsed.spectral_indices(..., return_covariance=True)` propagates shared
  pixels and optional smoothing into labelled errors. Pass `index_cov` to
  `fit` to combine them with template floors and stellar broadening. Invalid
  negative or infinite stellar dispersions fall back to the unknown prior.
- Evaluate the stellar metallicity and extinction priors without rounding
  each template mass. Stabilize the dust normalization when the grid omits
  zero extinction. Fitted outputs can change at fixed random seed.
- Add optional statistical `grid_quantiles` in `hostsed.fit`, `fit_pz`
  and `bigphot.fit`. Invert the weighted model distribution, preserving
  the sampled outputs and reporting unresolved numerical gaps separately.
- Compare two fixed source models on one image using `forced.compare`.
  Propagate the covariance of shared pixels and report each source's
  contribution per unit flux under either model.
- Retain fitted detector positions and input indices in `star_psf`.
  Offer `morph.local_psf` for optional width interpolation within the
  calibration stars, with leave-one-out diagnostics and a common fallback.
- Separate wavelength coverage, hard classes and reported probabilities
  in `hostsed.same_footing`. Exclude rejected and limit-only masses, keep
  weak fits out of hard splits, and respect tied redshifts.
- Allow `star_psf` to evaluate the common effective response on a finer
  grid. Retain the sampling convention when fitting cutouts and masking
  neighbours. Avoid duplicate star pixels and invalid masked data.
- Fit the Sérsic mixture to enclosed light with half-light and total flux
  constraints, and include the exact Gaussian at index 0.5. Use the point
  response directly for unresolved templates. Evaluate broad, resolved
  wings before Fourier convolution so flux outside a crop stays outside.
- Preserve signed PSF sidelobes and interpolation in synthetic images, width
  perturbations and degradation. Update pixel integration on PSF replacement.
  Validate odd finite stamps, including rectangular PSFs.
- Add local fixed-profile image photometry in `forced`. Measure signed
  neighbouring fluxes and their covariance, including estimable sums for a
  degenerate pair. Keep this independent of automatic host selection.
- Integrate passive and young-light classifications over the full fitted
  posterior before sampling. The new `p_young_light` exposes the ambiguity
  near the boundary that controls the extra mass systematic.
- Add optional `threshold_method="grid"` to integrate mass thresholds over the
  fitted stellar templates, prior weights, redshift nodes and distance uncertainty.
- Omit unreliable posterior bounds at unresolved normalization. Include a
  separate Gaussian projection bound across the full template grid at fixed
  distance. Keep censored fits out of mass steps after changing distance.
- Report low-significance mass and recent star-formation fits as upper limits
  on cards and in candidate tables. Track their prior and redshift weights
  before resampling. Exclude limits from point estimates and mass-step probabilities.

- Retain a digest of the photometric inputs for each adopted mass.
  Compare these separately from distance, profile and mass scale, including
  when a changed flux leaves the same printed mass.
- Accept local GALEX GR6 GCAT primaries for offline SED measurements.
  Preserve negative forced FUV fluxes and the exact NUV aperture ID.
  Resolve neighbours within each image before comparing the depths.
  Check the actual target position before inferring a GR6/7 flux limit.
- Verify all MAST response pages, positions and artifact flags for GALEX.
  Select a matching pair of direct images, skip grism products and reject
  truncated files or inconsistent sky grids before aperture photometry.
- Read local DR11 L4 mask geometry for a separate check of nearby host
  positions, including FITS record arrays and masked Astropy tables.
- Pair the minimum chi-square and its tail probability in automatic
  prior mixtures. Retain each component's quality grades and account
  for weak or failed components when grading a mixed result.
- Check stored results before resuming host searches and dossier lists.
  Rebuild changed measurements separately, preserving edited checked
  cards and intact candidates with the same name.
- Add `hostsed.mass_at_distance` for fixed-weight stellar mass sensitivity
  checks, replacing the distance uncertainty once and retaining common
  photometric scatter. Save nominal mass draws for exact threshold ties.
- Preserve profile and distance information in candidate mass tables.
  Check redshift origins and spectrum copies after joins, normalise
  survey tags and hold results with conflicting IDs or fit redshifts.
- Record the heliocentric redshift, luminosity distance, distance method
  and photometry used by the adopted single-redshift stellar mass.
  `hostcard.compare_mass_tables` flags possible carryovers after a change
  to a position, profile, redshift, distance, method or mass scale.
- Apply native primary and quality flags to imported SDSS and DESI
  spectra. Keep class and error aliases when merging the tables.
  A QSO is ineligible to move the nucleus, including when its class
  came from an uppercase field. Update or clear the uncertainty in
  the decision row when a centre search replaces a spectrum.
- Record i or g proxies for a missing NSC r magnitude. Reject invalid
  magnitudes, use circular geometry for incomplete shapes and check
  the returned TAP fields before caching an NSC search.
- Keep missing profile flux from breaking a tied vote or promoting an
  impossibly bright parent. Treat infinite fitted sizes and light as
  missing, preserve signed measurements and keep trust order for ties.
- In a calibrated decision, an unmatched preferred position no
  longer borrows a vote from a different fitted source in its group.
  Keep that source as an alternative and flag `unresolved_vote`.
  `query.decide_tables` and `query.find_host` accept lower-priority
  `supplementary_votes` after the built-in catalogues.
- Keep the 2MASS extended-source catalogue's quality flags. Exclude
  fragments, artifacts and visually identified non-extended sources
  from automatic host and mass use. Keep large galaxies, mark K-based
  estimates of r, and read native XSC total magnitudes. VizieR VII/233
  can supply the same search when the primary service is unavailable.
- Validate DESI target IDs before lookup, including the ID in a
  SPARCL record if one is requested. SPARCL `specid` is now in its
  own attribute and no longer substitutes for a missing `targetid`.
  Reject misaligned pixel arrays. Exclude invalid weights and fluxes
  before merging arms and preserve explicit pixel masks.
- Reject incomplete CSV and VOTable replies, including cached tables
  with a late error. An interrupted NED redshift cone can be recovered
  from four disjoint queries with a separate count. Report an archive
  failure if the partitions do not agree.
- Treat incomplete galaxy catalogue ellipses as circles at the supplied
  major radius. Missing angles no longer impose a north-south axis.
  The catalogue vote, nearby review and membership test agree.
- Include signed W1 and W2 measurements of a uniquely identified
  Legacy Surveys profile in host tables. `hosts.compare_reductions`
  flags discrepant IR fluxes, including forced fluxes below zero.
  The comparison leaves votes, confidence and SED weights unchanged.

- Retain 2MRS source codes, original identifiers, references and quoted
  velocity errors in nearby matches. A 6dFGS entry repeated in the
  compilation cannot bypass the direct survey quality checks. Report
  a single usable spectrum's uncertainty in redshift units.

- Report host-conditional mass step probabilities from the fitted SED
  in cards and candidate lists. Keep the distance or photo-z posterior,
  the model-systematic sensitivity check and the summary tail model
  separate. A rejected mass yields no adopted probability.

- Ignore catalogue redshift and uncertainty sentinels when voting for
  hosts. An invalid nearby redshift cannot exclude a galaxy or hide
  a valid fallback spectrum. Keep the separate positional exception for
  coincident tentative or SN-derived entries.

- Check numeric identifiers in their original floating-point precision
  before grouping transients or hosts, building validation folds and
  linking profiles. In particular, a float32 column can merge distinct
  IDs at 2^24. Load large identifiers as exact integers or strings.

- `hosts.compare_reductions` aligns two saved host tables by a unique
  transient key and reports differences in position, measured r light,
  colour and redshift. Host probabilities and input tables are unchanged.
  Batch results now also record the Legacy Surveys viewer layer.

- Rotate VII/237 galaxy axes from B1950 to the local J2000 tangent
  plane before D25 matching. Preserve the original angle separately.
  Other input position angles continue to be interpreted in their
  supplied J2000 coordinates.

- Preserve native 6dFGS and 2dFGRS quality fields when adding nearby
  galaxy catalogues. Previously this could drop vetted spectra, hide
  conflicts and substitute a compiled redshift. Carry the quoted error
  of a unique selected spectrum through host decisions, alternatives,
  candidate mass inputs and cards. Leave errors of medians unassigned.

- Separate spectrum review from positional confidence. Retain the
  origin and status of alternative redshifts through CSV and candidate
  mass measurement. Withhold conflicting, transient-derived and very
  local 6dFGS redshifts from automatic use. Transient-related spectral
  disagreement alone no longer vetoes the host.

- Compare independent redshift solutions using the same WISE dust
  constraint. Flag changes with `pz_ir_common`. Check stellar wavelength
  coverage at the original edges of retained cells and preserve the
  reason even if too few bands remain to fit.

- Keep rare modes of independent redshift priors through the evidence
  calculation in `fit_pz`. Avoid broad tail cells for those priors. Explicit
  prior pruning or a missing prior solution limits the grade to weak or
  bad. Shared-flux distributions retain their existing pruning default.

- Optionally use the 6dFGS final and 2dFGRS best-redshift tables at
  candidate centres. Retain native quality and origin, exclude external
  copies, and surface direct conflicts for review. Use Q4 (6dFGS) or
  Q4–5 (2dFGRS) for automatic matches. Keep otherwise eligible Q3 for
  inspection. Cards and the CLI also support this opt-in check.

- Add the IDIA VizieR mirror and check the whole ASU TSV reply before
  caching. Retry another mirror for malformed coordinates, broken rows or
  an incomplete table. Keep exact text on request with `id_columns`.

- Retain strictly nested signed 68% photo-z percentiles before the
  positive-redshift restriction. Report the excluded fraction separately.

- Flag fitted W1/W2 measurements with substantial Tractor neighbour overlap
  for inspection. Surface band-level FRACFLUX in detailed leave-out tests
  and accept an ID-checked Tractor companion for DESI DR1 FastSpecFit.

- Query the four Euclid band flags alongside the existing fluxes and
  errors. Optionally include DECam griz on the same MER profile. Accept
  FITS and Astropy records, retain signed object IDs, and reject spurious
  sources or explicit model failures when the corresponding flags are present.

- Preserve large identifiers across TAP CSV nulls. Require unique MER and
  PHZ identifiers in the Euclid match. Ignore ambiguous classifications
  and check the shortest interval before applying any padding. Keep it out
  of the equal-tail redshift path in the dossier.

- Ignore malformed photometric redshift intervals during ranking and review.
  Preserve signed lower limits, flag invalid triplets, and keep missing or
  invalid spectral reference codes out of counterpart weights.

- Add optional posterior mass thresholds to `hostsed.fit` and `bigphot.fit`.
  Integrate the distance uncertainty once. Preserve the fixed-distance result.
  Report the Gaussian systematic sensitivity separately, including with
  `fit_pz`. Reject invalid cuts and provide `measure.posterior_above` for saved
  posterior draws. The existing card estimator keeps its empirical tail.

- Read corrected total photometry from DESI DR1 Iron FastSpecFit v3.0
  `METADATA` with `hostsed.fastspecfit_measurements`. Validate both
  identifiers and the filter system. Include southern DR9 reprocessing
  (9012) in checks for unmeasured Gaia profiles.

- Flag large galaxies in the DR11 catalogue (L4) as well as DR9–10 (L3).
  Require measured positive r flux for both sides of an automatic position
  change due to a bright neighbour. Reject invalid Tractor transmissions per
  band and keep signed measurements with finite, positive weights.

- Keep Gaia positions retained without a Legacy Surveys optical model for
  inspection. Skip them in the image vote, test coverage elsewhere and
  flag close unresolved cases. Prevent a retained row from supplying or
  redirecting a stellar mass or a photometric redshift.

- Share PS1 DR2 Stack retrieval between targeting and photometry. Keep primary
  detection conflicts and truncation visible. Accept offline PS1 rows and an
  exact `ps1_id` for a standalone Kron measurement. Preserve PS1 identities
  in cards and candidate masses. With `host --at-host`, select a catalogue
  profile using `--ps1-id` or `--ls-id`.

- Keep distance provenance and quality checks in `hostsed.check_bands`. Use `detailed=True`
  to inspect every round and the original fit. Exclude missing placeholders in WISE
  constraints, reject conflicting detections and allow partially documented apertures.

- Mark estimated Tractor r brightness in the host, runner-up and candidate table.
  Use detected bands for the image vote when r is missing. Keep measured signed fluxes.
  Withhold the approximate colour mass when r is estimated.

- Use signed Gaia parallaxes in host selection and both image masks. Respect missing astrometry,
  finite positive measurement errors and the direction-independent evidence from proper motion.
  A missing G magnitude stored as zero no longer identifies a bright star.

- Choose an online Legacy Surveys catalogue with `ls_layer=` or `--ls-layer`. Exact DR9, DR10 and DR11 profile IDs select the appropriate release for photometry and photo-z. The search keeps off-centre cutouts on the same layer and respects the requested order even if a different reduction is cached.

- `hostsed.sga_measurements` leaves aperture fluxes unscaled when a total, error or aperture fraction is invalid. `sga2020_measurements` reads matched grz isophotal magnitudes from the merged SGA-2020 tables, with optional r-band extrapolation. `fit` and `fit_pz` accept `mass_norm_logsd` for an independent common scale uncertainty.

- `hostsed.fit(..., colour_response=True)` optionally models the two r-band responses in SDSS colour transfers. The default is unchanged. Invalid anchors and inconsistent shared measurements are rejected.

- Host entries in dossier JSON and CSV retain the numerical precision used in the calculation. Printed cards still show errors to two significant digits. Old rounded masses can fall exactly on a cut.
- A rejected SDSS match no longer affects the aperture checks or supplies a fallback total. SDSS and Pan-STARRS photometry require an unambiguous nearby counterpart. The SDSS match checks quality flags. Local Tractor photometry accepts a local `sdss=` DataFrame.
- `hostsed.fit` records the distance convention. Pass a positive `dl_mpc` to use an independent luminosity distance even for a nearby blueshift. Physical sizes at an independent distance use the observed redshift. `fit_pz` returns the distance paired with each redshift draw and reports discarded probability.
- Redshift mixtures preserve nearby modes at different luminosity distances and track grade failures away from the highest-weight redshift. `pz_from_quantiles` handles very narrow distributions and extends either tail independently.
- `hostcard.candidate_masses` keeps the exact Legacy Surveys identity and transient redshift error through the list fit. A host photo-z now goes through the distribution fit if enabled. New columns record the mass grade and redshift used. List resumption detects changes to the templates.
- The photo-z host mass preserves an asymmetric catalogue median and can use both 68 and 95 percent limits for the same source. `fit_pz` and `pz_from_quantiles` accept `discrete=True` for probability per node. `dossier.run_list(return_summary=True)` also returns the current DataFrame.
- Correct the DR10 Legacy Surveys identifier used by NOIRLab. Older batches used the DR9 layout for DR10. Regenerate DR10 and DR11 host IDs from release, brickid and objid, and repeat affected photo-z joins and host decisions. The version and host cache revision have changed.
- A COSMOS2015 reference in a Legacy Surveys photo-z table no longer counts as spectroscopy. DESI-COSMOS spectra are unaffected.
- `query.tractor_rows`, `query.local_tables` and `hostsed.assemble(tractor=...)` support local Legacy Surveys cutouts without network requests. Masked integer identifiers stay exact. Rebuild the selection for each trial redshift.
- Archive member names, link targets and manifests preserve their file name bytes across UTF-8 and legacy Unix locales.
- Legacy Surveys DR11 matches use `ls_id_dr11`. For cones spanning releases the photo-z lookup uses each source's own release and rejects ambiguous joins.
- Host cards keep the selected Legacy Surveys object through the catalogue fit. `hostsed.assemble(ls_id=...)` rejects a missing or ambiguous object and skips offset image apertures.
- Template caches detect same-size replacements within one second on shared file systems with whole-second timestamps.
- A nearby stellar mass fitted with W1 and W2 and fewer than two other bands above three sigma is at best `weak`. The host card gives the reason and the fit keeps all measured fluxes.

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
