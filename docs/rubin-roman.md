[Home](../README.md) · [All pages](README.md)

# Rubin and Roman

These surveys find so many supernovae that chance no longer limits what we learn about their hosts. What is left out of the analysis does. This page goes from the light curve to dark energy, and says at each step what fakes a difference between host galaxies.

[What fakes a host effect](#what-fakes-a-host-effect) · [Light curves](#1-light-curves) · [Host galaxies](#2-host-galaxies) · [Host properties](#3-host-properties) · [The population fit](#4-the-population-fit) · [Dark energy](#5-what-it-does-to-dark-energy) · [What is public](#what-is-public) · [Not tested](#not-tested)

## What fakes a host effect

The true step is 0.040 mag in every row. All supernovae are SYNTHETIC; the [validation record](VALIDATION.md) has the samples.

| Left out | The step comes out as | What puts it right | Then |
|---|---|---|---|
| Host masses move with a photometric redshift | **0.055 to 0.057**, and 0.014 to 0.019 where the true step is 0 | `popfit.photoz_alternatives` | 0.037 to 0.039 ± 0.002, and −0.003 to +0.002 |
| A photometric redshift also moves x1 and colour; it was given as a distance error only | **0.083** | `popfit.photoz_alternatives`, `redshift_alternatives` | 0.039 ± 0.002 |
| Other types among the supernovae: 2 % and 6 % in the two kinds of host | **0.001** | `popfit.fit(p_ia=)`, or `other=True` | 0.039 ± 0.001 |
| A classifier only used as a cut at P(Ia) = 0.5 | 0.028 | `p_ia=` for all | 0.039 ± 0.001 |
| Dust that costs 3.9 and 2.8 mag per mag of colour, and no grey step at all | **0.062 instead of 0** in a Tripp fit | `popfit.fit` | 0.000 ± 0.002 |
| Host masses from u to y alone with `prior="flat"` (the default up to version 0.11), z 0.8 to 1.5 | 0.026 to 0.032, as if it faded | One near-infrared band to z 1.1, two beyond; without them the default `prior="auto"` | masses right to 0.04 dex |
| Light-curve errors stated 1.2 times too small | 0.031 | `fit_errors="all"` | 0.038 ± 0.001 |
| The most likely galaxy taken as the host | 0.032 to 0.035 | `hosts.alternatives` | 0.038 to 0.041 |
| A distance scale that drifts by 0.015 mag per 0.2 in redshift | 0.047 | `popfit.distance_templates` | 0.040 ± 0.001 |

Not on the list, because they matter less than expected: a magnitude limit that moves with redshift (0.002 mag for one common limit), and errors of the host mass of 0.4 dex (0.001 mag).

## 1. Light curves

`read_lsst` reads alert packets, replies of the brokers ALeRCE and Fink, and tables in the layout of DP1 and DP2. The same column name means different things there: in alerts `psfFlux` is the flux on the difference image, in the forced tables it is the flux on the image itself, host included. `read_lsst` always returns the difference flux, in nJy (zero point 31.4, AB), and a report of what it dropped.

```python
from sncandler import lightcurves

flux, report = lightcurves.read_lsst("alerts.json")                       # or a DataFrame, a packet, a csv or a parquet file
flux, report = lightcurves.read_lsst(forced_table, visits=visit_table)    # these tables carry no time: give the Visit table too
flux = lightcurves.dp2_ab(flux)                                           # DP2 only: the published offsets to AB

fit = lightcurves.fit_salt(flux, z_hel, ebv, band_map=lightcurves.lsst_bands())
fit["passbands"], fit["n_nights"], fit["visit_scatter"]
```

- **Passbands.** Before sncosmo 2.13.2 the names `lsstu` to `lssty` mean the curves of 2016. That moves distances by up to 0.04 mag. `lsst_bands()` fetches the official curves v1.9.2.
- **Many visits in one night** share one error of the SALT model. If `visit_scatter` is well above 1, the errors of the visits are too small: fit `lightcurves.nightly(flux)`.
- **Supernova light in the reference image** makes x1 too small. `lightcurves.template_light(flux, fit)` finds it from the dates of the image and gives the bias.

For Roman use the model `salt3-nir`, and one passband per detector: the 18 detectors differ by up to 110 Å.

```python
names = lightcurves.roman_bands()
flux["band"] = [names[b, s] for b, s in zip(flux.band, flux.detector)]    # band 'f158', detector 1 to 18
fit = lightcurves.fit_salt(flux, z_hel, ebv, model="salt3-nir")
```

**With a photometric redshift** never fit at a fixed redshift: its error turns into colour, and the quoted errors do not show it.

```python
fit = lightcurves.fit_salt_photoz(flux, z_phot, z_phot_err, ebv)          # redshift free, held by a Gaussian prior
fit["cov_z"]                                                              # covariance of (z, mB, x1, c)

scan = lightcurves.salt_redshift_scan(flux, z_phot, z_phot_err, ebv)      # for a population fit: one fit per redshift, 0.1 to 0.2 s
scan["z"], scan["lnl"], scan["y"]                                         # how likely the curve is at each redshift, and (mB, x1, c) there
scan["fit"]                                                               # the fit at z_phot: cut the sample on this one
```

The light curve narrows the redshift by a factor of 2 to 4. It does not do so as a normal law: with an error of 0.04 (1 + z) it often fits at a second redshift too. The scan keeps both. On REAL DES supernovae with real photometric redshifts its errors are right (pull width 1.01), those of `fit_salt_photoz` too small (1.27, and 7 % beyond 3 errors): use the scan for samples.

## 2. Host galaxies

```python
from sncandler import hosts, query

cand = hosts.candidates_from_lsst(objects, "dp2")          # your own rows of the Object table, out to 60 arcsec from every supernova
cand = hosts.mark_gaia_stars(cand, gaia)                   # optional
D = hosts.decide_many(sne, cand)                           # ra, dec, z, z_err; nothing is sent to an archive; about 5 ms each

decision, down, tables = query.find_host(ra, dec, z, z_err, euclid=True)       # Euclid DR1 through the public archive, slow
```

Euclid object IDs are signed integers. Preserve their digits on input. A repeated
or missing ID in the MER field, or multiple PHZ rows for one requested ID, gives
`phz_ambiguous=True`. Such a row keeps its position and image but receives no
photometric redshift or classification from the join. This check cannot prove
uniqueness outside the returned field. Examine `down` and keep the survey layer.

The [IRSA PHZ documentation](https://caltech-ipac.github.io/irsa-tutorials/euclid-intro-phz-catalog/)
describes shortest probability intervals. Use them for candidate compatibility only.
For a redshift mixture use the matched, tabulated `phz_pdf` and its grid from
the relevant release. The cone search does not retrieve this array.
Do not treat the endpoints as equal-tail quantiles or a Gaussian error.

Do not cut on `firm`: it depends on the mass of the galaxy. Keep every galaxy that may be the host, with its probability, and let the population fit average over them:

```python
import numpy as np
from sncandler import hostcard

c = hosts.candidate_table(D, n_other=4, allocation="all")         # use a fresh decision table
print(c.drop_duplicates("sn").p_not_listed.describe())
print(c.groupby(["kind", "z_source"]).size())                     # which redshift will set each candidate's mass?
c = hostcard.candidate_masses(c, "masses", workers=2)             # the same route for the named galaxy and the others
alt = hosts.alternatives(c, "logm", "logm_err", unseen="mass", zero=10)
keep = np.nansum(alt["weight"], 1) > 0
```

Decisions save up to four alternatives in descending order of light at the transient, weighted by redshift.
A runner-up identified by a second catalogue competes for these same slots. The named host, the
runner-up and the class remain separate decision outputs. With `allocation="all"` the fraction assigned
to each listed alternative accounts for light beyond the list. `p_not_listed` is repeated on all rows
of each transient. Read it once. For a complete decision with probabilities, the sum of the listed
probabilities including the unseen slot, plus this number, is one. An unlisted galaxy may already
be in a catalogue and cannot be represented by the below-depth mass model. An alternative may also be
missing entirely even though the model gives some probability to a different catalogued galaxy.

The default `allocation="selected"` shares all of `p_other` among the selected positive-light alternatives
where there are any, including the fraction reported by `p_not_listed`. Use this convention to reproduce
the previous weighting rule. For old files with four stored rivals the additional light is unknown.
Regenerate those decisions for `"all"`. Withheld probabilities stay missing unless you choose a value
for `p_review`. An unmeasured slot can further reduce the coverage tested by `alternatives(least=...)`.
The population fit normalises surviving weights per transient. Compare coverage and results under both
conventions when blending is important.

`z_source` records the first usable input in order of precedence. A `transient` value comes from the heliocentric redshift supplied for the supernova, which may itself be photometric. Otherwise a candidate galaxy can supply `host_zspec` or `host_zphot`. An unseen host has no such fallback. Its source is `missing` without a transient redshift.

`unseen="mass"` uses the mean and scatter of log mass below the catalogue depth at that redshift. An unseen host without a redshift loses its weight in this calculation. For a saved `decide_many` table from 0.11.1 or earlier, use `hosts.candidate_table(D, z=sne["z"])` with the original heliocentric redshifts in the same row order. Recompute candidate masses and weights.

## 3. Host properties

The Euclid cone returns MER VIS, Y, J and H total fluxes, their statistical
errors and individual band flags. For southern fields add `ground="decam"`
to both `query.euclid` and `hostsed.euclid_measurements` for external griz
measured using the same profile. Inspect the available bands and status
for the matched object. A field can lack all four external bands. Keep
the survey, exact object ID and an independent SFD98 reddening. Use this
option only for coordinates that may be sent to IRSA.

The [MER photometry cookbook](https://euclid.esac.esa.int/dr/dr1/dpdd/merdpd/merphotometrycookbook.html)
documents contamination, saturation and border bits. Cutouts made without
these flags get a `band_flag_missing` marker. The IRSA survey catalogue
does not carry all the [Sersic fit diagnostics](https://euclid.esac.esa.int/dr/dr1/dpdd/merdpd/mermorphologycookbook.html).
Local DR1 rows with `sersic_visnir_flags` or `sersic_ext_flags` preserve
those values. A reported failure of the shared space profile invalidates
both sets of fluxes. A failure of an external fit only affects the
ground fluxes. Examine other flags, including size changes, downsampling
and iteration limits, before using the result.

```python
from sncandler import hostsed, measure

table, ledger = hostsed.combine(hostsed.lsst_measurements(row), ebv_sfd)                    # a row of the Rubin Object table
table, ledger = hostsed.combine(hostsed.euclid_measurements(row, ground="decam"), ebv_sfd)  # a row of the public Euclid catalogue
fit = hostsed.fit_pz(table, z_grid, pz, same_fluxes=True)                                   # p(z) as the catalogues give it
fit["logm_p50"], fit["p_logm_above"], fit["flags"]

check = hostsed.same_footing(fits)                                # do the masses of the sample mean the same at every redshift?
check["ok"], check["notes"], check["table"]
```

- **Masses drift with redshift when no band sees the old stars.** With u to y alone and the history prior (`prior="flat"`, the default up to version 0.11) log M comes out 0.24 dex too high at z 0.95 (2,613 real COSMOS2020 galaxies). Then 41 % of the hosts at z 0.8–1.1 seem to lie above 10^10 suns instead of 30 %, and only 0.7 of a mass step is left. That looks like a step that fades with time. One band at 1.25 µm repairs it up to z 1.1, two (1.25 and 1.65 µm) up to z 2. Without such bands the default `prior="auto"` of `fit` and `fit_pz` helps: hosts seen well beyond rest 0.65 µm keep the history prior, those without light beyond 0.55 µm get priors that suit galaxies of their mass and redshift, and the others a mixture, so that log M does not jump with redshift. On 446 other galaxies of the same field the shift at z 0.8–1.1 is then 0.01 dex, 5 % instead of 12 % fall on the wrong side of 10^10 suns, and 0.89 of a step is left (0.75 before). Above z 2 it helps less.
- **Local stops being local.** `measure.local_dilution` gives the share of a true local contrast that the blurred image still shows. For a 1.5 kpc aperture on a typical disc it falls below one half at z 0.07 in the Legacy Surveys, 0.12 with Rubin and 0.20 in Euclid's near-infrared bands. Roman and Euclid VIS keep more than half at every redshift.

## 4. The population fit

```python
from sncandler import popfit

k = np.array([s["ok"] for s in scans])                                    # scans: one salt_redshift_scan per supernova
y = np.array([[s["fit"][q] for q in ("mB", "x1", "c")] for s in scans if s["ok"]])
cov = np.array([s["fit"]["cov"] for s in scans if s["ok"]])

alt = popfit.photoz_alternatives(z_phot[k], z_phot_err[k], logm[k], logm_err[k], prior="volume", scan=[s for s in scans if s["ok"]])
cut = popfit.selection_from_depth(z_phot[k], {"lsstr": 23.9, "lssti": 23.5}, c_window=(-0.3, 0.3), x1_window=(-3, 3))
T, names = popfit.distance_templates(alt["z"], 5)                         # a distance scale that is free in redshift

fit = popfit.fit(*y.T, cov, alt=alt, selection=cut["selection"], p_ia=p_ia[k], fit_errors="all", templates=T, template_names=names, n_jobs=8)
print(fit["notes"])
print(fit["params"]["gamma"], fit["err"]["gamma"])                        # the grey step
print(popfit.decompose(fit)["table"][["part", "value", "err"]])
```

Apply the cuts to the fits at `z_phot`, and give the same cuts to `selection`. Every part can be left out alone; the table at the top says what that costs.

- **`photoz_alternatives` takes the host mass at every redshift.** The mass was computed from fluxes at the photometric redshift, so it moves with it. The function also needs the mass function of the hosts. It takes that from the sample, or from you (`mass_function=`).
- **`prior="volume"`** is for a photometric redshift that scatters around the true one. If your code already returns the probability of the redshift, use `prior=None`, with the whole table as `pdf=(grid, p)`.
- **`p_ia`** is the probability to be type Ia among the supernovae your survey kept. 1 means typed by a spectrum, `nan` not classified. Without a classifier use `other=True`. If its odds may be off, add `other=dict(calibrate=True)`.
- **Calibration errors** go in as `templates`, the change of (mB, x1, c) per unit of each zero point, with their covariance as `template_prior`. The errors of all parameters then contain them.
- **Uncertain hosts:** the `alt` of `hosts.alternatives` above goes into the same argument. If every candidate has a redshift of its own: `popfit.merge_alternatives(dict(weight=w), [popfit.photoz_alternatives(z[:, i], z_err[:, i], logm[:, i], prior="volume") for i in range(w.shape[1])])`.
- **Step, line or bend?** `popfit.compare_shapes(data)` fits all three. `host_basis=("with_z", 0.4)` asks whether the change with the host itself changes with redshift.
- **Size.** 100,000 supernovae with exact redshifts take 30 s on one core. With photometric redshifts, 20,000 take 90 s on one core and 100,000 take 2 minutes with `n_jobs=3`. With host masses, types and an error scale as well, 10,000 take 90 s on one core. `n_jobs=` spreads one fit over processes, or the draws of `popfit.bootstrap`. To see how a result depends on a choice (`dust_shape=2`, another limit), fit again with `warm=fit`: that takes less than half the time. In a script put the call under `if __name__ == "__main__":`.

**What the numbers allow.** 10,000 supernovae with spectra: the grey step to 0.005 mag. 10,000 with photometric redshifts and types: to 0.008 to 0.010 mag, so a step of 0.04 is seen, but not its change with redshift. With 100,000 the statistical error is 0.003 mag. The fit itself is then off by 0.003 to 0.007 mag in the hardest SYNTHETIC samples, so more supernovae do not help until the errors of the redshifts and of the light curves are better known.

**A change with redshift** is harder. A step that shrinks by 0.04 mag per unit redshift came out as 0.057 ± 0.010 with 100,000 supernovae. Do not trust a dust cost that seems to change with redshift: +0.25 per unit redshift came out where there was none.

## 5. What it does to dark energy

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/gallery/how-well-must-we-know-the-host-dark.png">
  <img alt="Synthetic forecast for Rubin and Roman: a brightness step tied to small galaxies must be known to 0.004 mag, the difference in R_V to 0.05, and a step tied to young stars to 0.002 mag" src="../assets/gallery/how-well-must-we-know-the-host-light.png" width="640">
</picture>

*SYNTHETIC forecast, drawn by [`how_well_must_we_know_the_host.py`](../examples/how_well_must_we_know_the_host.py).*

A step that is the same at every redshift goes into the absolute magnitude. What moves w0 and wa is its change with redshift: another mix of hosts, or another part of the population above the magnitude limit.

```python
from sncandler import cosmoshift, hostbias

edges = np.array([0.01, 0.1, 0.2, 0.3, 0.5, 0.8])             # must hold all your redshifts
b = hostbias.distance_bias(fit, z=t.zCMB, edges=edges, alpha=0.15, beta=3.0, counterfactual={"r": 0, "lt": 0})
print(b["table"])                                              # what is left if the correction ignores that dust differs between hosts

cmb, bao = cosmoshift.planck18_distance_prior(), cosmoshift.desi_bao("dr2")
cosmoshift.shift(b["dmu"], sn, cmb, bao, edges=edges, cov_dmu=b["cov"], asimov=True)

future = cosmoshift.forecast_sample()                          # Rubin and Roman, from published numbers
share = 0.35 + 0.2 * np.minimum(future.zhd, 1)                 # your guess for the share of small galaxies
cosmoshift.requirement(share, future, cmb, bao, combos="SN+BAO+CMB")
```

For 10^5 supernovae pass `cosmoshift.SNSample(z, z_hel, err=..., modes=...)`: independent errors plus one column per shared systematic, without a square matrix.

## What is public

- **Rubin alerts** are public without delay. The brokers serve them; `sncandler sn LSST-AP-DO-<18 digits>` reads them by name.
- **Rubin data previews and releases** are for people with Rubin data rights. The readers here work on your own copy. Keep the rows, and tables made from them, out of public places.
- **Roman** and **Euclid** releases are public. Euclid asks for an acknowledgement.
- **Simulations to practise on:** `sncandler data roman`, `sncandler data elasticc`. They are marked SYNTHETIC.

## Not tested

- No real Roman light curve existed in December 2026. The Roman numbers come from public simulations.
- Crowded Rubin images: shredded and blended galaxies are not in the host tests.
- The whole chain, from images to w0 and wa, on one simulated survey. From light curves with photometric redshifts to the step it has been run, on SYNTHETIC LSST curves (`tests/validate_chain.py`).
- The scores of a classifier that does not know the spectroscopic redshift. Real photometric redshifts were tested on 1,832 REAL DES supernovae ([results](VALIDATION.md#photometric-redshifts-of-real-supernovae)): the step agrees with the spectroscopic one to 0.014 ± 0.009 mag, alpha is 6 % low, and the split between dust and intrinsic colour cannot be trusted.
