[Home](../README.md) · [All pages](README.md)

# Use from Python

The first four recipes use public archives and share variables. The remaining ones use your own data. Longer examples with pictures are in [`examples/`](../examples/README.md).

## Everything about one supernova

```python
from sncandler import dossier

d = dossier.build("SN 2019ein")
print(d.get("host_name"), d.get("host_logm"), d.get("salt_x1"))
print(d.card())                     # the text that the command prints
```

## Which galaxy is the host

```python
from sncandler import query

decision, down, tables = query.find_host(215.5876, -0.39378, z=0.00546)     # SN 2007af
print(decision)                     # the galaxy, its class, P(host), the runner-up
print(down)                         # archives that did not answer: not the same as "nothing there"
```

## Mass, star formation and age from UV to infrared

```python
from sncandler import bigphot, frames, hostsed

ra, dec, z = 190.7050, 10.3575, 0.0253                    # IC 3690, host of SN 1992P
phot = hostsed.assemble(ra, dec, z)                       # GALEX, SDSS, Legacy Surveys, 2MASS and WISE
if phot.checks.get("method") == "bigphot":                # a large nearby galaxy was measured on images
    fit = bigphot.fit(phot, z, dist=phot.host.get("distance"))
else:
    fit = hostsed.fit(phot, z, frames.zcmb(z, ra, dec))
print(fit.get("logm_p50"), fit["grade"], [f["text"] for f in fit["flags"]])
```

Keep `phot.to_json()` with the input catalogue identifiers and the photometry ledger. The SDSS model colour transferred to a Tractor r total depends on that r measurement. The `flags` column records this dependence. The grid fit returns the covariance of the measured fluxes in squared microJy in `flux_cov`, ordered by `flux_cov_order`. Upper limits enter separately.

To predict a band, name it in `predict_bands`. Holding out the Tractor r total also removes the colours that used it. For catalogue photometry at a known distance redshift, the following check compares a PS1 Kron flux with the prediction from the other bands.

```python
if phot.checks.get("method") != "bigphot":
    prediction = hostsed.fit(phot, z, frames.zcmb(z, ra, dec), predict_bands=["ps1_r"])
    print(prediction["bands"], prediction.get("model_flux_best", {}).get("ps1_r"))
    print(phot.table.loc[phot.table.band == "ps1_r", ["status", "flux", "err_total", "aperture"]])
```

Check the apertures and host match before interpreting a difference. The exact set used for each quantity is in the returned bands, flags and ledger.

## Every public spectrum of a galaxy

```python
from sncandler import hostspectra

rows = hostspectra.search(ra, dec)
tabs = [hostspectra.fetch(r) for r in rows[rows.kind != "ifu"].to_dict("records")]
lines = hostspectra.measure(tabs, z=z, z_cmb=frames.zcmb(z, ra, dec))
best = hostspectra.combine(lines)                         # one value each, conflicts flagged
```

## Fit a local light curve

This example uses a ZTF DR2 file and the `salt` extra. Supply the heliocentric redshift `z_hel` and the Milky Way colour excess `ebv`. Use fluxes before Galactic extinction correction. The DR2 file already includes a baseline correction.

```python
from sncandler import lightcurves

header, flux = lightcurves.read_ztf_dr2("object_lc.csv", error_floor="rigault25")
fit = lightcurves.fit_salt(flux, z_hel, ebv, model="salt2", version="T21",
                           phase=(-10., 40.), magsys="ab", mw_law="ccm89", mw_rv=3.1)
print(flux.attrs, fit["rows_dropped"], fit["bands_dropped"], fit["n"])
if fit["converged"]:
    used = flux.iloc[fit["rows_used"]]
    print(fit["quality"], fit["first_phase"], fit["last_phase"], fit["chi2_prob"])
    print(fit["n_eligible"], len(used), fit["n_outside_phase"], fit["n_missing_phase"])
    print(fit["cov_order"], fit["cov"])          # mB, x1, c
    print(fit["cov_fit_order"], fit["cov_fit"])  # t0, x0, x1, c
else:
    print(fit["reason"])
```

The optional `error_floor="rigault25"` applies the [DR2 difference-photometry prescription](https://arxiv.org/html/2406.02073v2#S3) to the original files. It keeps `flux_err_released` and adds a fraction of the observed flux in quadrature to form `flux_err`. The fractions are 0.025, 0.035 and 0.060 in g, r and i. Apply it once. Omit the option to keep the released errors unchanged. Other surveys and scene-modelled photometry need their own error budgets.

Use the release's `mwebv` and `mwr_v` when comparing the DR2 fits. The [ZTF public client](https://github.com/ZwickyTransientFacility/ztfcosmo/blob/main/ztfcosmo/lightcurve.py) uses CCM89. The general `fit_salt` default is F99. Both use the supplied colour excess directly. The covariance conditions on the given redshift and extinction. `t0` is the MJD of maximum light. Check `frac_fitted` in the reference table because the published fit may have used fewer epochs.

`rows_used` gives zero-based positions in the table passed to `fit_salt`, before any of its cuts. Keep that table in the same order. The phase window moves with the fitted date. Iteration can keep edge epochs to prevent oscillation. Inspect `n_outside_phase` (used outside the final window) and `n_missing_phase` (eligible inside but omitted), even for an `ok` fit. See the [checks of the implementation](VALIDATION.md#checks-of-the-implementation) for the size of the residual differences.

Keep each epoch's native `zp` and `zpsys` (alias `magsys`). With no declaration the fallback is AB. Check SNANA FLUXCAL conventions first. Use `band_map={"g": "ztfg", "unusable": None}` to rename one band and explicitly exclude another. Keep negative fluxes. For forced photometry retain `group`, `baseline_err`, `flux_err_independent` and `is_baseline` so the common baseline uncertainty survives binning and fitting.

## A supernova spectrum

```python
from sncandler import snspec

spec = snspec.read_spectrum("my_spectrum.dat")
# phase: days from maximum, if you know it.  v is nan, with a reason, when it cannot be trusted
si = snspec.measure_line(spec.wave_obs, spec.flux, spec.err, z=0.0008, line="Si6355", phase=-3)
print(si["v"], si["v_err_rec"], si["pew"], si["flags"], si["reason"])
```

## A step in brightness between two kinds of host

The *step* is the standardised magnitude in low-mass hosts minus that in massive hosts. A positive sign means fainter in low-mass hosts. Keep fitted magnitudes, distance moduli and any published corrections in separate columns. Supply the full covariance in the order `mB, x1, c`.

When combining surveys, use `table, report = samples.merge_supernovae(table, survey="survey", peak="t_max_mjd")` and review `report["conflicts"]` and `report["refused_pairs"]`. Preserve the original IDs. Use a common set of host IDs. Linking records keeps them in the same fold, but repeated rows still receive extra weight in a likelihood. Resolve duplicates using a rule fixed before examining residuals, or model their covariance.

```python
from sncandler import compare, measure, samples, standardize as st

# All arrays here follow the same reviewed row order.
cluster = samples.validation_groups(sn_id, host_id)
p_low = 1 - measure.prob_above(logm, logm_err, threshold=10.0)

# Each survey has its own zero point, mean x1 and mean colour.
fit = st.fit_tripp(mB, x1, c, cov, mu, p_low, sigma_mu=sigma_mu, groups=survey)
if not fit["converged"] or fit["reason"]:
    raise ValueError(fit["reason"])
err = st.bootstrap_tripp(fit, cluster=cluster, n_boot=100, seed=17)
print(fit["step"], err["step"], err["n_lost"])
rows = st.tripp_by_group(mB, x1, c, cov, mu, p_low, survey, cluster=cluster, sigma_mu=sigma_mu)
held = compare.cv_eiv(mB, x1, c, cov, mu, None, p_low, host=cluster,
                      groups=survey, sigma_mu=sigma_mu, n_folds=5, n_refit=100, seed=17)
print(held["gain_brightness"], held["se_refit_brightness"], held["n_refit_lost"])
```

If zero is a genuine host ID set `zero_is_missing=False` in `validation_groups`. If the sample was cut on measured colour, pass the same `c_window` to the three fit functions after applying that cut. `gain_brightness` compares predictions with and without a brightness term, allowing both models to use the host in the width and colour distributions. Positive values mean lower held-out RMSE in mag. Fix the selection function, cuts and features before inspecting the held-out scores.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/gallery/check-your-estimator-dark.png">
  <img alt="Synthetic test: with typical noise a simple fit returns -0.013 and 0.043 mag for true steps of 0 and 0.06; sncandler returns 0.000 and 0.060" src="../assets/gallery/check-your-estimator-light.png" width="560">
</picture>

Before you trust any method, put a known step into SYNTHETIC supernovae and see whether it comes back: `standardize.recovery`, or [`check_your_estimator.py`](../examples/check_your_estimator.py).

## Is a host step grey or dust?

A step can have two very different causes. It is *grey* when supernovae in one kind of host are fainter at every colour. It is *dust* when dust there is thicker, or dims more light for the same reddening. The fit above gives one number for both. `popfit` fits them together, with the magnitude limit of the survey:

```python
import pandas as pd
from sncandler import frames, lightcurves, measure, popfit, sky

t = pd.read_csv("my_salt_fits.csv")               # one row per supernova, SNANA column names
t = t[(t.c.abs() < 0.3) & (t.x1.abs() < 3)]       # the cuts named below; no missing values
d = dict(mB=t.mB, x1=t.x1, c=t.c, cov=lightcurves.salt_covariance(t),
         mu=sky.COSMO.mu(t.zCMB, t.zHEL), sigma_mu=frames.sigma_mu_from_velocity(t.zCMB),
         p_low=1 - measure.prob_above(t.HOST_LOGMASS, t.HOST_LOGMASS_ERR, 10.0),
         selection=dict(m_lim=18.6, width=0.3, c_window=(-0.3, 0.3), x1_window=(-3, 3)))

fit = popfit.fit(**d)
print(fit["converged"], fit["notes"])             # read these first
print(fit["params"]["gamma"], fit["err"]["gamma"])      # grey step, mag; above 0: low-mass hosts fainter
print(popfit.decompose(fit)["table"][["part", "value", "err"]])

# again with another shape of the dust distribution: quote the change as a systematic error
other = popfit.fit(**d, dust_shape=2)
print(other["params"]["gamma"] - fit["params"]["gamma"])
```

`m_lim` is the peak magnitude mB at which the survey keeps half of its supernovae, and `width` how soft that edge is. If you only have a guess, add `fit_selection=("m_lim", "width")`. For several surveys give `groups=survey` and one selection per survey. In place of `p_low` you can give a continuous variable: `host=t.HOST_LOGMASS - 10, host_err=t.HOST_LOGMASS_ERR`. Then `gamma` is in mag per dex, and above 0 means that massive hosts are fainter.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/gallery/grey-or-dust-dark.png">
  <img alt="Two SYNTHETIC surveys with nearly the same step. Left: the gap between hosts grows with colour, and popfit finds no grey part. Right: the gap is the same at every colour, and popfit finds a grey part of 0.052 mag" src="../assets/gallery/grey-or-dust-light.png" width="560">
</picture>

<sub>SYNTHETIC supernovae, drawn by <a href="../examples/grey_or_dust.py">grey_or_dust.py</a>.</sub>

`decompose` gives the parts before any correction. With `alpha=` and `beta=` from your usual fit it gives what is left after the corrections for width and colour. The parts describe all supernovae that exploded. A magnitude limit removes the dustiest ones, so where dust makes the step, the survey sees a smaller one. Test your own numbers first with `popfit.world`, which makes a SYNTHETIC survey with a known answer, and read the [limits](limits.md#steps-between-hosts).

## Hosts from tables on your disk, without network

```python
from sncandler import hosts

cands = hosts.candidates_from_tractor(tractor_rows)
vote, info = hosts.dlr_vote(ra, dec, cands, z)
votes = [v for v in (vote, hosts.Vote("SURVEY", survey_ra, survey_dec)) if v]
row = hosts.decide(ra, dec, z, votes, [cands], hosts.SpecZ(spec_table), tried={"CAT"}).row()
# The class comes from a score here. query.find_host takes it from P(host): pass rules=hosts.NEARBY for the same.
```

All modules: [Modules](modules.md).
