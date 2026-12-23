[Home](../README.md) · [All pages](README.md)

# Use from Python

The first four recipes run as they are, one after the other, and ask public archives. The last three need your own data. Longer ones, with pictures, are in [`examples/`](../examples/README.md).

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
si = snspec.measure_line(spec.wave_obs, spec.flux, spec.err, z=0.0008, line="Si6355")
print(si["v"], si["v_err_rec"], si["pew"])
```

## A step in brightness between two kinds of host

```python
from sncandler import measure, standardize as st

p_low = 1 - measure.prob_above(logm, logm_err, threshold=10.0)               # P(low-mass host), not a hard cut
fit = st.fit_tripp(mB, x1, c, cov, mu, p_low, sigma_mu=sigma_mu)             # errors in all variables
err = st.bootstrap_tripp(fit, cluster=host_id)                               # resamples hosts, refits every time
```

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
