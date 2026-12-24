---
name: sncandler
description: >
  Type Ia supernova and host-galaxy toolkit ("holding standard candles up to the light"). Use in ANY astronomy project for:
  everything public on one supernova from its name; probabilistic host-galaxy identification (找宿主, 认宿主); polite cached
  public archive queries (Legacy Surveys, Pan-STARRS, SDSS, DESI, Gaia, NED, VizieR, TNS, WISeREP); host mass, colour, size,
  star formation, ages, UV-IR SED fits, matched-ellipse nearby-galaxy image photometry, and host spectra; reading ZTF / ATLAS /
  SNANA light curves, SALT fits, dm15, forced photometry, photometry and fake-supernova injection on ZTF images; supernova
  spectra (Si II velocity, Na I D); dust laws, R_V vs beta, Milky Way E(B-V), CMB redshift; type labels and merging samples;
  mass steps, errors-in-variables Tripp fits, whether a host step is grey or dust (popfit), held-out model comparison,
  cosmology shifts, Rubin / LSST, Roman and Euclid data (alert light curves, photometric redshifts, uncertain hosts, forecasts), SNANA cluster runs; public dataset registry and known pitfalls; archiving or slimming a research folder.
---

# sncandler

Installed in the active Python environment (editable install: edits in the package directory take effect immediately). Run
`sncandler --help`, or `from sncandler import query, measure, ...`. The package root is two levels above
`python3 -c "import sncandler; print(sncandler.__file__)"`: `docs/modules.md` lists every tool, `docs/limits.md` every caveat, and `docs/VALIDATION.md`
records what was empirically benchmarked. Another environment or cluster: `pip install -e FOLDER`.

## Before writing new code
1. `sncandler traps <topic>`: search the documented pitfalls across `host identification`, `host mass`, `host class`, `host spectra`, `large galaxies`, `tables`, `redshift`, `dust`, `images`, `archives`, `light curves`, `spectra`, `statistics`, `computing`.
2. `sncandler data <words>`: check whether a dataset already exists locally or on a cluster, and whether it may be published. `--publishable` hides internal sets; `--show KEY` prints the full record.

## Which call
| Task | Call |
|---|---|
| One supernova by name: everything public, and what was not found | `sncandler sn NAME` (`--list FILE --out DIR` for many, `--spectra`, `--lc FILE`) / `dossier.build(name)` |
| Everything about a host in one call: which galaxy, mass, SFR, age, size, SN site, public spectra | `sncandler host NAME` or `sncandler host RA DEC --z Z` (`--at-host`: the position is the galaxy's; `--quick`, `--full`, `--list FILE --out DIR`) / `hostcard.host(...)`. Read `host_logm_grade` etc.: a quantity graded `bad` is omitted under its own key and placed in `<key>_rejected` |
| One position, public archives | `query.find_host(ra, dec, z)` returns `(decision with p_host, archives that failed, tables)`; many: `query.find_hosts(table, out, workers)` / `sncandler hosts` |
| Large nearby galaxy ($D_{25}/2 \ge 20''$, $z < 0.05$): photometry on images, distance | `hostsed.assemble` routes there automatically; direct: `bigphot.assemble(ra, dec, z)`, `bigphot.fit(phot, z, phot.host["distance"])`, `bigphot.distance` (1–4 min/galaxy; at most 5 in parallel) |
| Many positions, catalogues on disk | `hosts.candidates_from_tractor`, `hosts.dlr_vote`, `hosts.Vote`, `hosts.decide` |
| Two catalogues disagree on the host | `hosts.adjudicate` |
| Quick mass from one catalogue row, $P(>\text{threshold})$, mass scale | `measure.mass_from_tractor` (wrong for shredded nearby galaxies), `prob_above`, `convert_mass` |
| Redshift frame, dust, air/vacuum | `frames.zcmb`, `frames.ebv` or `query.irsa_ebv`, `frames.air_to_vac` |
| Size, inclination, SFR, class, supernova position | `hostparams.*` (`sn_position` returns the full table with errors) |
| Galaxy size and shape from public images | `morph.from_legacy(ra, dec, calibrate=True, noise="measured")` (PSF from stars in the image; use `re_err_total_dex`; `marginal` / `unresolved` are upper limits — keep them); own images: `morph.star_psf` + `fit_sersic` |
| Photometry on public images | `imphot.legacy_cutout`, `aperture_flux`, `psf_match`, `empty_aperture_ratio` |
| Host mass, SFR, age, dust from UV to IR | `hostsed.assemble(ra, dec, z)` then `hostsed.fit(phot, z_hel, z_cmb)` (if `phot.checks.get("method") == "bigphot"`: `bigphot.fit`); check `grade` and `flags`; `<key>_p16_tot/_p84_tot` include systematics; `indices=` adds spectral indices; `check_bands` flags mismatched bands |
| Every public spectrum of a host | `hostspectra.search(ra, dec, sn=...)`, `fetch`, `measure(tabs, z)`, `combine`; `fibre_to_total` (SDSS 3" fibre to whole galaxy), `site` (IFU cube at the supernova) |
| One host spectrum, low level | `hostspec.read_sdss / read_desi / read_lamost / read_slit`, `fit_lines`, `ssp_continuum` or `stellar_continuum` (pPXF), `metallicity` (gas), `dn4000`, `lick` |
| Stellar age and metallicity; IFU spectrum at the supernova | `starpop.population(table, z, floor=...)`; `starpop.site_spectrum(cube, ra, dec, radius, reference=image)` (registers the cube first) |
| Supernova spectrum | `snspec.read_spectrum`, `measure_line(..., phase=)` (`v` is nan with a `reason` when it cannot be trusted; errors: `v_err` one spectrum, `v_err_tot` between instruments, `v_err_rec` mixed archive), `narrow_line`, `stack`, `group_difference`, `synth_mag` |
| Peak, $\Delta m_{15}$, second maximum, tail | `lcparams.peak`, `colour`, `second_maximum`, `tail_slope` |
| Extinction law, cost of reddening, colour distribution | `dustlaw.f99 / ccm89`, `band_extinction` (refuses a spectrum that ends inside the band), `one_law`, `cost_from_rv(r_v, scale)`, `fit_core_tail`, `fit_joint_core_tail(..., cov=, alpha=, sigma_mu=)` |
| Light curves, SALT | `lightcurves.read_*`, `good_rows`, `clean_ztf_forced`, `fit_salt`: read `quality` first (`at_bound` and `t0_ambiguous` are not measurements); give `t0` where a spectrum dates the supernova |
| Supernova photometry on public ZTF images; its bias | `ztfimg.light_curve`, then fit `t[t.usable & ~t.is_baseline]` (not `quality == ''`); `centroid`; `recover` + `bias_table` (SYNTHETIC injections) |
| Forced photometry from external services | `services.AtlasForced`, `services.ZtfForced` (user's personal accounts: `dry_run=True` first; submit only when requested; download every submitted target). One tag = one position and window. After an unclear IPAC reply a person looks at the account, then `retry(key, confirm=True)` |
| TNS, WISeREP | `services.tns_object`, `tns_table`, `wiserep_spectra`, `wiserep_download` |
| Type labels from several sources | `labels.family`, `merge`, `compare` |
| Duplicates across samples | `samples.merge_supernovae` |
| Step or slope, with errors | `standardize.fit_tripp(..., groups=survey)` + `bootstrap_tripp`; survey by survey `tripp_by_group`, `tripp_leave_one_out`. nan means not measurable: read `reason`. `effect`, `by_group`, `leave_one_out` are least squares: never with a measured width or colour as a column |
| Is a host step grey or dust? | `popfit.fit(mB, x1, c, cov, mu, p_low= or host=, sigma_mu=, groups=, selection=dict(m_lim, width, c_window, x1_window))`; read `converged` and `notes`, then `params["gamma"]` (grey step), `popfit.decompose(fit)`; repeat with `dust_shape=2` and quote the change. `popfit.transfer` (one survey predicts another), `popfit.world` (SYNTHETIC survey with a known answer), `popfit.bootstrap` |
| Rubin or Roman sample: photometric redshifts and types, uncertain hosts | Read `docs/rubin-roman.md` first. `lightcurves.read_lsst` (always the difference flux), `lsst_bands`, `roman_bands`, `fit_salt_photoz`; `hosts.decide_many`, `hosts.alternatives`; `hostsed.fit_pz`, `hostsed.same_footing`; for the step `lightcurves.salt_redshift_scan` of every supernova, then `popfit.fit(alt=popfit.photoz_alternatives(..., scan=), p_ia=, fit_errors="all")`. Never quote a grey step when host masses were computed at photometric redshifts and `photoz_alternatives` was not used: it makes 0.014 to 0.019 mag from nothing |
| What a host or dust effect does to w0 and wa, and how well it must be known | `hostbias.distance_bias(fit, z=, edges=, alpha=, beta=, counterfactual=)`, then `cosmoshift.shift(b["dmu"], sn, cmb, bao, edges=, cov_dmu=b["cov"], asimov=True)`; `cosmoshift.requirement(shape, cosmoshift.forecast_sample(), cmb, bao)`: a SYNTHETIC forecast, its floor and zero-point errors are assumptions |
| Does a host variable change the brightness? | `compare.cv_eiv`: read `gain_brightness`; `gain_total` also rewards a variable that only tells the width (there is no key `gain`). `eiv.lr_test` asks the same on the full sample |
| Does a new term predict better? | `compare.cv_gain` (host-grouped folds, refit per draw); `leave_one_group_out` for survey transfer |
| Cosmology shift from a distance change | `cosmoshift.shift(dmu, sn, cmb, bao)`; differential shifts only, not tension claims |
| SNANA on a cluster | `snana.prepare_fit`, `job_script`, `merge_fits`, `compare_fitres`; `write_genpdf`, `read_sim_truth` |
| Balance groups on covariates before comparing them | `overlap.overlap_weights`; `factorial_balance.layout` + `fit` (several binary labels, no negative weights); `optimal_balance.optimal_weights` (needs `clarabel`) |
| Bounds without a parametric model | `lightcurve_bounds`, `mixture_bounds`, `dust_transport`, `delay_response`, `delay_capacity`: see `docs/modules.md` |
| Estimator bias check | `standardize.recovery` with a null world |
| Provenance tracing; pack, find, restore folders | `closeout.trace`; `sncandler archive pack / find / grep / show / restore` (`grep` searches reports and code; `restore` fetches bundles from clusters if absent locally) |

## Rules
- Choose hosts from position and redshift only — never from supernova brightness, colour, width, or Hubble residual.
- Always report the host class and any archives that failed. `doubtful` means a human must visually inspect (`look.montage`).
- Online calls transmit sky positions to public archives. For unpublished targets, use catalogues on disk via `hosts.decide`.
- `SourceDown` (reported as `service_failed` in `sncandler sn`) is never equivalent to "no source there"; retry later.
- Never use a host quantity graded `bad`; `weak` quantities should only be used with their full error, not for marginal splits. Never silently backfill a missing `host_logm` from `host_logm_rejected` or `host_logm_colour`.
- Published host tables for the same galaxy typically differ by ~0.15 dex in stellar mass and ~1 dex in sSFR: benchmark agreement against that floor, not formal fitting errors alone.
- Alert photometry in `sncandler sn` is for quick inspection, not survey-grade cosmology. SED ages only rank galaxies within one SFH family; spectral `[Z/H]` and ages compare only within one template set, and IFU sites require the named systematic floor.
- Quote the mass scale beside any threshold, $(\alpha, \beta)$ beside any residual, and per-survey rows before any pooled number.
- The step of `fit_tripp` is not a grey step: in SYNTHETIC samples dust that differs between hosts makes a step of 0.06 to 0.09 mag although nothing grey is there. Say so, or use `popfit`.
- Rubin preview and release rows belong to people with data rights: never copy them, or tables made from them, into a public place. Alerts are public.
- A host step measured against redshift needs `hostsed.same_footing` first: masses from optical bands alone drift with redshift and fake an evolution.
- In tables of `sncandler sn` and `host` read `salt_quality`, `peak_quality_<band>`, `host_logm_scale` and `hostspec_flags` beside the numbers; values that cannot be used are under `<key>_rejected`.
- `hostspec_class` `unknown` means that Halpha was not observed or the lines do not decide: treat it as missing, not as passive.
- Weak tools (by test): velocities other than Si II 6355, `p_passive_colour`, `sfr_w3`, single-object `t_gamma`. A Balmer decrement requires `stellar_continuum` first (`hostspectra.measure` handles this; templates are cached on first use, not bundled: `sncandler data --ppxf fsps --get`).
- Templates for the SED fit and colour masses are fetched on first use (250 MB, once per machine). On a cluster run `sncandler data --sed --get` on a login node first, or copy the cache's `templates` folder and set `$SNCANDLER_SED`.
- After changing the package, follow `CONTRIBUTING.md`.
- The private registry `~/.config/sncandler/sources.tsv` (or legacy `~/.config/sniakit/sources.tsv` / `$SNCANDLER_PRIVATE`) holds internal paths and data-use limits: never copy it into the package or repository. `sncandler data` merges it with the public table; add private datasets via `sources.add`.
