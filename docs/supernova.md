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
| `--list names.csv --out DIR` | Many supernovae; continues where it stopped, and writes `DIR/summary.csv`. Add `--png` for a picture of each |
| `--no-host` | Skips the host |
| `--json`, `--lang en\|zh` | Machine-readable output; card in English or Chinese |

## From Python

```python
from sncandler import dossier

d = dossier.build("SN 2019ein", spectra=True)
d.get("host_logm"), d.get("salt_x1")
dossier.picture(d, "sn2019ein.png", theme="dark")
```

## Limits

ZTF alert photometry is a quick look: against ZTF DR2 the scatter is about 0.5 in x1 and 0.03 in c. For cosmology use `ztfimg`, `services.ZtfForced` or your own light curve. More in [Limits](limits.md); the test on 40 supernovae is in [VALIDATION.md](VALIDATION.md).
