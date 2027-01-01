[Home](../README.md) · [All pages](README.md)

# Modules

Find what you want to do; the second column is what to call. Every module's docstring says what it assumes and what was tested.

[Host galaxies](#host-galaxies) · [Supernovae](#supernovae) · [Statistics](#statistics) · [Cosmology and SNANA](#cosmology-and-snana) · [Archives and tables](#archives-and-tables) · [Keeping a project in order](#keeping-a-project-in-order) · [Balance, bounds and delay times](#balance-bounds-and-delay-times)

## Host galaxies

| You want | Use | Good to know |
|---|---|---|
| Everything about one host | `hostcard.host`, `sncandler host` | Which galaxy, mass, star formation, age, size, spectra, with grades |
| Which galaxy is the host | `query.find_host`, `query.find_hosts`, `sncandler hosts` | Asks public catalogues; gives P(host), a class and the runner-up |
| The same from tables on disk | `query.tractor_rows`, `query.local_tables`, `query.decide_tables`, `hosts.decide` | [Local cutouts](local-hosts.md) and optional votes |
| Is the second centre a peak on the image? | `hostreview.review_cutout`, `hostreview.review`, `hostreview.plot_pair` | [Inspect a pair](local-hosts.md#reviewing-hosts-on-images) offline, keeping the original decision |
| Is there a faint source under the bright neighbour's light? | `hostcontrast.peaks_cutout`, `hostcontrast.peaks`, `hostcontrast.compare`, `hostcontrast.catalogue_lead`, `hostcontrast.review_cutout` | [Light from a bright neighbour](local-hosts.md#light-from-a-bright-neighbour) |
| Could a faint peak or an offset galaxy be missing from the short list? | `hostrank.from_tractor`, `hostrank.rank` | [Ranking local candidates](local-hosts.md#ranking-local-candidates) |
| Can a neighbour be measured under overlapping light? | `hostscene.fit_cutouts`, `hostscene.fit`, `hostscene.pre_event` | [Joint fits on reference images](local-hosts.md#joint-fits-on-reference-images) with optional independent spectroscopy |
| Hosts of many supernovae from one deep catalogue | `hosts.candidates_from_lsst`, `candidates_from_euclid`, `candidates_from_profiles`, `decide_many` | Rubin Object rows, Euclid DR1 or your own table; no network |
| Every galaxy that may be the host, for a population fit | `hosts.candidate_table`, `hostcard.candidate_masses`, `hosts.alternatives` | Gives the `alt=` of `popfit.fit`; you state what stands for a host nobody saw |
| Probability outside the listed galaxies | `hosts.candidate_table`, `_candidate_weights` | Read `p_not_listed` once per transient. See [host weights](rubin-roman.md). |
| Hosts of many transients from one deep catalogue | `hosts.candidates_from_profiles`, `hosts.decide_many` | Rubin, Roman or your own table of fitted profiles; about 5 ms each |
| To settle two catalogues that disagree | `hosts.adjudicate` | Can answer `undecided` |
| To check hosts by eye, blind | `look.montage` | Candidates are lettered at random; the key is a separate file |
| Fixed profiles in a blended image | `forced.templates`, `forced.solve` | [Fit signed fluxes together](local-hosts.md#joint-photometry-of-neighbours). Check estimability, covariance and the total |
| Photometry of a large nearby galaxy | `bigphot.assemble`, `fit`, `distance` | One ellipse from ultraviolet to infrared, on images; called by itself when needed |
| Evidence for foreground stars | `query.gaia`, `hosts.mark_gaia_stars`, `_astrometry` | Positive parallax and proper motion of either sign count. See [catalogue checks](local-hosts.md). |
| Mass, star formation, age and dust | `hostsed.assemble`, `hostsed.fit` | GALEX to WISE, Bayesian, systematic errors included |
| A mass with a photometric redshift | `hostsed.fit_pz`, `pz_from_quantiles` | Takes the p(z) of the Rubin and Euclid catalogues as it is |
| Masses from optical bands alone above z 0.5 | `hostsed.fit`, default `prior="auto"` | Priors stand in for the missing red light; near-infrared bands are better |
| Do the masses of a sample mean the same at every redshift? | `hostsed.same_footing` | False shift of log M with redshift, and how much of a mass step is left |
| Rubin, Euclid and other photometry for the fit | `hostsed.lsst_measurements`, `euclid_measurements`, `add_band` | LSST, Euclid and Roman bands are built in |
| DESI DR1 Iron FastSpecFit v3.0 metadata | `hostsed.fastspecfit_measurements` | [Corrected broad-band photometry](local-hosts.md#desi-dr1-fastspecfit) using the native Legacy Surveys filters |
| The same with a photometric redshift; Rubin and Roman bands | `hostsed.fit_pz`, `lsst_measurements`, `add_band` | P(log M > 10) over p(z); an optical band set alone is not enough above z 0.5 |
| A quick mass from one catalogue row | `measure.mass_from_tractor`, `prob_above`, `convert_mass` | Colour mass after Taylor et al. 2011; wrong for large galaxies |
| Size and shape from images | `morph.from_legacy`, `fit_sersic`, `star_psf` | Measures the seeing from stars in the image; small galaxies become upper limits |
| Where the supernova sits | `hostparams.sn_position` | Distance in kpc and in galaxy radii, enclosed light, angle to the major axis, escape speed of the stars |
| How local is a local measurement? | `measure.local_dilution` | Share of a true contrast left after the blur, for a given galaxy, redshift and image |
| Star-forming or passive; rates; density; tilt | `hostparams.p_passive`, `sfr_*`, `density`, `inclination`; `measure.escape_speed` | `uncertain` is a possible answer |
| Your own photometry on survey images | `imphot`, `measure.local_flux` | Cut-outs, matched seeing, masks, and noise measured on empty sky |
| Every public spectrum of a host | `hostspectra.search`, `fetch`, `measure`, `combine` | SDSS, DESI, LAMOST, GAMA, 6dFGS, 2dFGRS, OzDES; lists MaNGA, CALIFA and MUSE cubes |
| The whole galaxy from a fibre; the supernova's site from a cube | `hostspectra.fibre_to_total`, `hostspectra.site` | Calibrated for 3″ SDSS fibres |
| Lines and indices of one spectrum | `hostspec` | Emission lines, dust from Hα/Hβ, metallicity, Dn4000, Lick indices |
| Age and metallicity from a full spectrum | `starpop.population`, `site_spectrum`, `register_cube` | pPXF; lines a cube up with an image first |
| The star templates behind the masses | `sedgrids.path`, `sncandler data --sed` | Fetched once from their authors, never shipped |

## Supernovae

| You want | Use | Good to know |
|---|---|---|
| Everything public on one supernova | `dossier.build`, `run_list`, `sncandler sn` | Says for every archive whether it answered |
| To read a light curve | `lightcurves.read_*`, `good_rows` | SNANA (text and FITS), ZTF DR2, ZTF and ATLAS forced photometry; one table format in flux; bad rows are counted |
| To clean forced photometry and fit SALT | `lightcurves.clean_ztf_forced`, `flux_covariance`, `fit_salt` | Shared baseline errors and the covariance of mB, x1 and c. Inspect `quality`, `chi2_prob` and phase coverage |
| To read Rubin photometry | `lightcurves.read_lsst`, `dp2_ab` | Alert packets, ALeRCE, Fink, DP1 and DP2 tables; always the difference flux; every dropped row is counted |
| To use the official LSST and Roman passbands | `lightcurves.lsst_bands`, `roman_bands`, `passband_versions` | Downloaded once and cached; Roman per detector |
| To carry a photometric redshift through a SALT fit | `lightcurves.fit_salt_photoz`, `salt_z_response` | The second gives d(mB, x1, c)/dz and what the light curve says about the redshift |
| The light curve's own probability of every redshift, for a population fit | `lightcurves.salt_redshift_scan` | One fit per redshift, 0.1 to 0.2 s per supernova; the `scan=` of `popfit` |
| To check the reference image for supernova light | `lightcurves.template_light` | From the dates of the image; gives the bias in mB, x1 and c |
| Peak, Δm15, second maximum, tail | `lcparams` | No light-curve model |
| Photometry on public ZTF images | `ztfimg.light_curve`, `centroid`, `recover`, `bias_table` | Plants fake supernovae to measure its own bias; select rows with `usable` |
| The flux of a star or supernova on a sharp image, such as Roman's | `ztfimg.fit_psf`, `inject` with `psf_oversample=` | Takes arrays and a PSF stamp on a finer grid (STPSF's). A stamp on the image's own pixels reads up to 9 % low |
| Line velocities and widths, stacks | `snspec` | Si II with calibrated errors, and nan where it cannot be trusted; Na I D; synthetic magnitudes |
| Extinction laws and colour distributions | `dustlaw.band_extinction`, `one_law`, `fit_core_tail`, `fit_joint_core_tail` | Always names the law and the scale of an R_V |
| One label from many classifications | `labels.family`, `merge`, `compare` | Shows where sources disagree, and which labels it could not read |
| A classifier's P(Ia) beside the types | `labels.p_ia`, `merge(prob=)` | Never becomes a type |
| To find the same supernova in several surveys | `samples.merge_supernovae`, `validation_groups`, `host_folds` | Review conflicts first. Link physical SNe and hosts before splitting |

## Statistics

`_saltcore` computes the band fluxes, derivatives and model errors of a SALT surface and the least squares of `fit_salt`. Internal helpers `_arrays` and `_covariance` handle masked measurements, short arrays and checks on measurement covariances. Install the package as a whole.

| You want | Use | Good to know |
|---|---|---|
| A brightness step or slope with host property | `standardize.fit_tripp`, `bootstrap_tripp` | Errors in all variables; `groups=` for several surveys; resamples hosts |
| The step survey by survey | `standardize.tripp_by_group`, `tripp_leave_one_out` | Look here before the pooled number |
| How much of a step is grey, dust, width or colour | `popfit.fit`, `decompose`, `bootstrap` | One likelihood with the survey's magnitude limit inside. Two kinds of host, or a continuous variable, or several. Read `notes`; fit again with `dust_shape=2` and quote the change |
| To fit supernovae with photometric redshifts and host masses computed with them | `popfit.photoz_alternatives`, `fit(alt=)` | The mass at every redshift. State `prior=` |
| The same where the host does not hang on the redshift, or several possible hosts | `popfit.redshift_alternatives`, `merge_alternatives`, `fit(alt=)` | State `prior=`. Returns the probability of every redshift and host |
| Other supernova types in the sample | `popfit.fit(p_ia=)` or `other=True` | A second population through the same selection; gives the share and a probability for each supernova |
| Light-curve errors that may be too small | `popfit.fit(fit_errors="all")` | One factor per survey; read `notes` |
| A host result that does not depend on the distance scale or the calibration | `popfit.distance_templates`, `popfit.fit(templates=, template_prior=)` | Shared shifts with a prior; the error of the step then contains them |
| Whether the dependence on the host is a line, a step or a bend, and whether it changes with redshift | `popfit.compare_shapes`, `fit(host_basis=)` | Host errors are inside the likelihood. Quote the spread when shapes fit equally well |
| A survey limit stated in observed bands | `popfit.selection_from_depth` | One limit in mB and one colour term per supernova, from the SALT model |
| To know whether one survey's result predicts another | `popfit.transfer` | All parameters frozen; says which quantity fails |
| A SYNTHETIC survey with a known answer | `popfit.world`, `popfit.simulate` | Known dust, step, magnitude limit, share of other types and wrong errors |
| To know whether your method is biased | `standardize.recovery` | Puts a known step, or none, into SYNTHETIC samples |
| To know whether a host variable changes the brightness | `compare.cv_eiv`, `eiv.lr_test` | Read `gain_brightness`. The host may shape width and colour in both models |
| To know whether a new variable predicts better | `compare.cv_gain`, `leave_one_group_out` | Held-out hosts, everything refitted in each draw; also rewards a variable that only tells the width |
| A slope of any score, by least squares | `standardize.effect`, `by_group` | Not with a measured width or colour as a column |
| The likelihood behind `fit_tripp` | `eiv.fit`, `eiv.covariance` | Hold a parameter with `fixed={"gamma": 0}` |

## Cosmology and SNANA

| You want | Use | Good to know |
|---|---|---|
| The effect of a distance error on w0 and wa | `cosmoshift.shift`, `read_snana_hd` | Shifts only, not tensions. `SNSample(err=, modes=)` takes shared calibration errors without a square matrix |
| The distance error that hosts and dust leave at each redshift | `hostbias.distance_bias` | From a `popfit` fit or its parameters, through the survey's own magnitude limit. Hand `dmu`, `edges` and `cov` to `cosmoshift.shift` |
| How well an effect must be known | `cosmoshift.requirement` | Read the row `w0,wa`: one parameter alone can miss a shift |
| A Rubin or Roman sample that does not exist yet | `cosmoshift.forecast_sample` | Published forecasts, SYNTHETIC. Floor and zero-point errors are assumptions: set your own |
| What a photometric redshift error does to distances | `cosmoshift.photoz_dmu` | Bias and scatter per redshift; `response=` if the light curves were refitted |
| SNANA on a cluster | `snana` | Edits namelists, splits and joins jobs, compares fits, writes GENPDF files |

## Archives and tables

| You want | Use | Good to know |
|---|---|---|
| Any public catalogue, politely and cached | `query` | Legacy Surveys, Pan-STARRS, SDSS, DESI, Gaia, NED, any VizieR table |
| Forced photometry, TNS and WISeREP | `services.AtlasForced`, `ZtfForced`, `tns_*`, `wiserep_*` | Runs under your account; `dry_run=True` first. Never sends an unclear request twice by itself |
| Redshift frames, Milky Way dust, air and vacuum | `frames` | Planck 2018 dipole; SFD98 maps read directly; `sigma_mu` adds lensing to peculiar velocities |
| Which public datasets exist, and their traps | `sources`, `sncandler data` | Your private table can be merged in |
| Known mistakes on a topic | `sources.traps`, `sncandler traps` | Each with a remedy |

## Keeping a project in order

| You want | Use | Good to know |
|---|---|---|
| Which files a figure script really opens | `closeout.trace` | Runs the script, lists its input, and refuses writes into the project |
| To pack finished folders and still search them | `closeout`, `sncandler archive` | Checks every file before anything is removed, and again on the way back |
| To search and extend a long experiment log | `logbook`, `sncandler log` | Appends whole tagged blocks |

## Balance, bounds and delay times

Building blocks for comparing groups and for bounding explanations. They have offline tests on synthetic data only; none has a benchmark in the [validation record](VALIDATION.md).

| You want | Use | Good to know |
|---|---|---|
| Two groups with equal covariates | `overlap.overlap_weights` | The outcome does not enter |
| Balance in several yes/no labels at once | `factorial_balance.layout`, `fit`, `fit_target` | No negative weights |
| The contrast with the least worst-case bias | `optimal_balance.optimal_weights` | Needs `clarabel` |
| How wrong a width or colour correction must be | `lightcurve_bounds.graph_weights`, `cost_bound`, `mixed_bound` | Bounds for corrections of limited slope |
| How far population shares must move | `mixture_bounds.binary_floor`, `turnover` | Between fixed components |
| What foreground reddening can explain | `dust_transport.intrinsic_limit`, `level_interval` | For a range of dust laws |
| Colour as a Gaussian plus a positive tail | `color_columns.column_terms` | Density, CDF and derivatives |
| Delay-time weights from a star-formation history | `delay_response.continuity_mass`, `ssp_delay_mass` | Formed mass per time bin |
| Whether one delay law fits all hosts | `delay_response.threshold_design`, `project_hull`; `delay_capacity` | Convex-hull test |
| Whether two responses point the same way | `response_rank.profile_null_direction`, `proportionality` | Errors in both |
| Slopes of a mean and its covariance | `moment_slopes.slope_moments`, `gaussian_moments.weighted_monomials` | Corrected for known noise |
| Light on the supernova's side of the galaxy | `azimuth.rotate_offsets`, `paired_flux`, `pair_logit` | Same radius, opposite side |
