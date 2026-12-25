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
| Light curve | ZTF alert photometry (2018 onwards), Rubin alert photometry (November 2025 onwards) or your own file, a SALT fit with its covariance, peak and Δm15 |
| Supernova spectra | What is public, and the Si II λ6355 velocity from the best one near maximum |
| Host spectrum | Every public spectrum at the host centre, measured in one way |

A name can be an IAU name (`SN 2019ein`), a survey name that the Transient Name Server knows (`ZTF19aatlmbo`, `GOTO26un`) or a Rubin object (`LSST-AP-DO-` and the 18-digit id, or the id alone). An object without an IAU name is looked up by its position. In a table keep Rubin ids as text: a floating-point number loses the last digits.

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
| `--lc FILE` | Uses your light curve (SNANA, ZTF DR2, IPAC or ATLAS forced photometry, a CSV of Rubin forced sources, or plain CSV) in place of the alerts |
| `--salt salt2-T21` | Chooses the model and version. The default is `salt3`. A path such as `./SALT3.DOVEKIE` takes the SALT3 surface in that folder. Verify the release's phase limits, calibration and dust law separately |
| `--band-map g=ztfg,r=ztfr` | Renames only the listed bands. Use the actual filter response of your survey |
| `--ra RA --dec DEC --z Z` | Your own position and heliocentric redshift |
| `--list names.csv --out DIR` | Many supernovae; continues where it stopped, and writes `DIR/summary.csv`. Add `--png` for a picture of each. After an update of the package every row is computed again, from the saved replies |
| `--no-host` | Skips the host |
| `--json`, `--lang en\|zh` | Machine-readable output; card in English or Chinese |

## Is the SALT fit good enough?

Read `salt_quality`, `lc_coverage_pass`, `salt_chi2_ndof` and `salt_chi2_prob` together. An `ok` result passed the listed checks. A small nominal tail probability can still signal a mismatch. The `poor_fit` flag requires both a probability below 10⁻⁷ and χ² per degree of freedom above 3.

The command keeps the original errors on a local ZTF DR2 file and uses the general SALT fitting settings. For an explicit comparison with DR2, see the [Python recipe](python.md#fit-a-local-light-curve) for the added photometric scatter, phase range and Milky Way law.

For an IPAC forced-photometry reply, keep the raw file and the report from `clean_ztf_forced`. A short row stops parsing with a line number. The cleaning report counts lost epochs, unknown processing codes and exposures that defaulted to 30 s. Review `kept_warnings` before using a curve. As documented in the [IPAC guide, Sect. 9](https://irsa.ipac.caltech.edu/data/ZTF/docs/ztf_forced_photometry.pdf#page=10), code 59 concerns the photometric uncertainties and 60 concerns the PSF. The package keeps both, along with 57 and 62. Missing, malformed or unknown status codes require review and are excluded.

Inspect `salt_n` and `salt_n_eligible`, the first and last rest-frame phases (`salt_first_phase`, `salt_last_phase`) and the counts `salt_n_outside_phase` and `salt_n_missing_phase`. The last two record points used outside and eligible points omitted inside the window at the fitted date. If your analysis needs an exact phase cut, check both counts are zero.

| Word | Meaning | The numbers |
|---|---|---|
| `poor_fit` | The model misses the points by far more than their errors | doubtful |
| `few_points` | Fewer than 7 nights, summed over the bands, for 4 parameters | doubtful |
| `template_light` | The reference image was taken while the supernova shone, and more than 1 % of its peak was subtracted | doubtful; `lightcurves.template_light` gives the bias |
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

For a local flux fit use the [light-curve recipe](python.md#fit-a-local-light-curve). A file given with `--lc` replaces the alert lookup for that object. The other requested archive steps still run. A failed file read is reported without switching to another light curve.

## Limits

ZTF alert photometry is a quick look: for 102 supernovae with points on both sides of maximum the scatter against ZTF DR2 is 0.3 in x1 and 0.03 in c. For cosmology use `ztfimg`, `services.ZtfForced` or your own light curve. More in [Limits](limits.md); the tests are in [VALIDATION.md](VALIDATION.md).
