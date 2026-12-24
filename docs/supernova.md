[Home](../README.md) · [All pages](README.md)

# One supernova, by name

```bash
sncandler sn "SN 2019ein" --spectra --out cards
```

The command asks the public archives, measures what can be measured, and prints one card with six parts:

| Part | Holds |
|---|---|
| Name, position, redshift | Every name; the adopted position and redshift, and how far the other sources are from them |
| Dust and CMB redshift | Milky Way E(B−V) on both common scales; heliocentric redshift moved to the CMB frame |
| Host | Which galaxy, how sure, its distance, mass, star formation, age and size, and where the supernova sits in it ([more](host-galaxy.md)) |
| Light curve | ZTF alert photometry (2018 onwards) or your own file, a SALT fit with its covariance, peak and Δm15 |
| Supernova spectra | What is public, and the Si II λ6355 velocity from the best one near maximum |
| Host spectrum | Every public spectrum at the host centre, measured in one way |

Each value comes with its unit and source, and with its error where one exists. A missing piece says why: `not_found` (the archive answered: nothing there), `service_failed` (the archive did not answer: try again later) or `not_asked`.

A number that cannot be used is never under its own name in the table. It is under `salt_x1_rejected`, `dm15_ztfg_rejected` and so on, with the reason in `salt_quality` or `peak_quality_<band>`.

The first run of a supernova takes two to six minutes, almost all of it waiting for archives. Replies are cached, so the next run takes about ten seconds.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/gallery/one-supernova-dark.webp">
  <img alt="The summary picture of SN 2019ein" src="../assets/gallery/one-supernova-light.webp" width="838">
</picture>

<sub>Data: <a href="https://www.sdss.org/collaboration/#image-use">SDSS</a> image, ZTF alerts through ALeRCE, FLOYDS spectrum from WISeREP (Pellegrino et al. 2020), LAMOST.</sub>

## Options

| Option | What it does |
|---|---|
| `--out DIR` | Writes the card as `<name>.json` and a one-row `<name>.csv`, and the summary picture `<name>.png`. `--theme dark` draws a dark one |
| `--spectra` | Downloads public spectra near maximum and measures Si II λ6355 |
| `--lc FILE` | Uses your light curve (SNANA, ZTF DR2, IPAC or ATLAS forced photometry, or plain CSV) in place of ZTF alerts |
| `--salt salt2-2.4` | Chooses the SALT model; the default is `salt3`, and `salt2-2.4` matches ZTF DR2 |
| `--ra RA --dec DEC --z Z` | Your own position and heliocentric redshift |
| `--list names.csv --out DIR` | Many supernovae; continues where it stopped, and writes `DIR/summary.csv`. Add `--png` for a picture of each. After an update of the package every row is computed again, from the saved replies |
| `--no-host` | Skips the host |
| `--json`, `--lang en\|zh` | Machine-readable output; card in English or Chinese |

## Is the SALT fit good enough?

Read `salt_quality` before you use x1, c or mB. It says `ok`, or the reasons for doubt:

| Word | Meaning | The numbers |
|---|---|---|
| `poor_fit` | The model misses the points by far more than their errors | doubtful |
| `few_points` | Fewer than 7 points for 4 parameters | doubtful |
| `no_point_near_maximum` | Nothing was observed from 10 days before to 5 days after maximum | doubtful; the error of the date is 1.8 times too small |
| `at_bound` | A parameter ran to the end of its allowed range | not usable |
| `t0_ambiguous` | The date of maximum is not known; `t0_other` gives dates that fit as well | not usable |
| `zero_level` | The fluxes do not start from zero, for example because the reference image holds supernova light | doubtful, or not usable when the offset is large |

A light curve in one band gives no fit: one band cannot measure colour, and without colour the brightness is unknown too. The best remedy for the other cases is points before maximum. If a spectrum dates the supernova, give the date: `lightcurves.fit_salt(..., t0=...)`.

## From Python

```python
from sncandler import dossier

d = dossier.build("SN 2019ein", spectra=True)
d.get("host_logm"), d.get("salt_x1")
dossier.picture(d, "sn2019ein.png", theme="dark")
```

## Limits

ZTF alert photometry is a quick look: for 102 supernovae with points on both sides of maximum the scatter against ZTF DR2 is 0.3 in x1 and 0.03 in c. For cosmology use `ztfimg`, `services.ZtfForced` or your own light curve. More in [Limits](limits.md); the tests are in [VALIDATION.md](VALIDATION.md).
