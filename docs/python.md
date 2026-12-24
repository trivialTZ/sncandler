[Home](../README.md) · [All pages](README.md)

# Use from Python

The first four recipes run as they are, one after the other, and ask public archives. The last four need your own data. Longer ones, with pictures, are in [`examples/`](../examples/README.md).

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
    fit = bigphot.fit(phot, z, phot.host.get("distance"))
else:
    fit = hostsed.fit(phot, z, frames.zcmb(z, ra, dec))
print(fit.get("logm_p50"), fit["grade"], [f["text"] for f in fit["flags"]])
```

## Every public spectrum of a galaxy

```python
from sncandler import hostspectra

rows = hostspectra.search(ra, dec)
tabs = [hostspectra.fetch(r) for r in rows[rows.kind != "ifu"].to_dict("records")]
lines = hostspectra.measure(tabs, z=z)                    # one row per spectrum
best = hostspectra.combine(lines)                         # one value each, conflicts flagged
```

## A supernova spectrum

```python
from sncandler import snspec

spec = snspec.read_spectrum("my_spectrum.dat")
# phase: days from maximum, if you know it.  v is nan, with a reason, when it cannot be trusted
si = snspec.measure_line(spec.wave_obs, spec.flux, spec.err, z=0.0008, line="Si6355", phase=-3)
print(si["v"], si["v_err_rec"], si["pew"], si["flags"], si["reason"])
```

## A step in brightness between two kinds of host

The *step* is the difference in brightness between supernovae in low-mass and in massive hosts that is left after the corrections for light-curve width and colour.

```python
from sncandler import measure, standardize as st

# P(low-mass host), not a hard cut
p_low = 1 - measure.prob_above(logm, logm_err, threshold=10.0)

# errors in all variables; every survey has its own zero point, mean x1 and mean colour
fit = st.fit_tripp(mB, x1, c, cov, mu, p_low, sigma_mu=sigma_mu, groups=survey)
err = st.bootstrap_tripp(fit, cluster=host_id)      # resamples hosts, refits every time
print(fit["step"], err["step"], fit["reason"])      # nan, with a reason, if it cannot be measured

# the same survey by survey
rows = st.tripp_by_group(mB, x1, c, cov, mu, p_low, survey, cluster=host_id, sigma_mu=sigma_mu)
```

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
