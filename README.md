<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
  <img alt="sncandler: Type Ia supernovae and host galaxies, held up to the light" src="assets/logo-light.svg" width="560">
</picture>

**Give it a supernova's name. Get its host galaxy, spectra and ZTF light curve, with errors and sources.**

[![CI](https://github.com/trivialTZ/sncandler/actions/workflows/ci.yml/badge.svg)](https://github.com/trivialTZ/sncandler/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-0.15.0-D97706)](CHANGELOG.md)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-2563EB)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-0D9488)](LICENSE)

[**Quick start**](#quick-start) · [**Gallery**](#gallery) · [**Tested**](#tested-against-published-data) · [**Documentation**](docs/README.md) · [**Limits**](docs/limits.md)

<img src="assets/gallery/watch-a-supernova.gif" alt="Real ZTF images of the galaxy NGC 3147: SN 2021hpr appears, brightens and fades while its light curve is drawn" width="838">

<sub>SN 2021hpr in NGC 3147, measured by <a href="examples/watch_a_supernova.py"><code>sncandler</code></a> on the public ZTF images you see (IRSA). All nights are matched in sky level and sharpness, and blended in between.</sub>

</div>

## Quick start

```bash
pip install "sncandler[salt,plots] @ git+https://github.com/trivialTZ/sncandler.git"

sncandler sn "SN 2019ein" --spectra --out cards   # what public archives know about it
sncandler host "SN 2011fe"                        # its host galaxy, and how sure
sncandler traps "light curves"                    # known mistakes on a topic
```

No account is needed. **The first run of a supernova takes two to six minutes**, almost all of it waiting for archives; after that, about ten seconds. Once per machine it fetches star templates (250 MB). The light curve comes from ZTF alerts (2018 onwards) or from your own file. TNS is asked only if you have a [key](docs/install.md#settings).

<div align="center">
<img src="assets/gallery/terminal.gif" alt="A terminal: sncandler finds the host of SN 2011fe, lists a known pitfall and converts a redshift" width="838">
</div>

## One name in, one page out

`sncandler sn "SN 2019ein" --spectra --out cards` writes this picture, a table row and a JSON file. What an archive does not have is reported as `not_found`; an archive that did not answer is reported as `service_failed`, so an outage never looks like empty sky.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/gallery/one-supernova-dark.webp">
  <img alt="Summary picture of SN 2019ein: type, redshift, host NGC 5353, host mass, dust; finding chart, light curve with SALT3 fit, supernova spectrum with the silicon line, host spectrum" src="assets/gallery/one-supernova-light.webp" width="838">
</picture>

<sub>Data: <a href="https://www.sdss.org/collaboration/#image-use">SDSS</a> image, ZTF alerts through ALeRCE, FLOYDS spectrum from WISeREP (Pellegrino et al. 2020), LAMOST. Drawn by <a href="examples/one_supernova.py">one_supernova.py</a>.</sub>

## Gallery

Each picture is made by a script in [`examples/`](examples/README.md), from public data or from data marked SYNTHETIC.

<table>
<tr>
<td width="50%" valign="top"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/gallery/find-the-host-dark.webp"><img alt="SN 2007af lies on the disc of NGC 5584, where the catalogue has 249 sources; the nearest is a faint patch 1.4 arcsec away" src="assets/gallery/find-the-host-light.webp" width="410"></picture><br><a href="examples/find_the_host.py"><b>Find the host.</b></a> The catalogue has 249 sources on this galaxy, and the nearest is a patch of its disc. <code>sncandler</code> names the galaxy.<br><sub>Image: <a href="https://www.legacysurvey.org/acknowledgment/">Legacy Surveys / D. Lang (Perimeter Institute)</a></sub></td>
<td width="50%" valign="top"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/gallery/large-galaxy-dark.webp"><img alt="M101 in ultraviolet, visible and infrared light inside one ellipse; its mass is 1.2 billion Suns from the catalogue, 20 from the images and 24 as published" src="assets/gallery/large-galaxy-light.webp" width="410"></picture><br><a href="examples/large_galaxy.py"><b>Weigh a large galaxy.</b></a> The catalogue row of M101 gives a twentieth of its mass. One ellipse on every image comes close to the published value.<br><sub>Images: GALEX, MAST / STScI; <a href="https://www.legacysurvey.org/acknowledgment/">Legacy Surveys / D. Lang (Perimeter Institute)</a>; <a href="https://www.legacysurvey.org/acknowledgment/">unWISE / NASA/JPL-Caltech / D. Lang (Perimeter Institute)</a>. Published mass: Leroy et al. 2019</sub></td>
</tr>
<tr></tr>
<tr>
<td width="50%" valign="top"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/gallery/fit-a-galaxy-dark.png"><img alt="Eight bands of NGC 5584 from ultraviolet to infrared with the fitted model: 7.8 billion solar masses, 0.9 solar masses of new stars a year, light 1 to 6 billion years old" src="assets/gallery/fit-a-galaxy-light.png" width="410"></picture><br><a href="examples/fit_a_galaxy.py"><b>Fit its light.</b></a> Mass, star formation and age from ultraviolet to infrared, with errors and a grade. An age from photometry only ranks galaxies.<br><sub>Data: GALEX, Legacy Surveys, WISE</sub></td>
<td width="50%" valign="top"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/gallery/measure-a-spectrum-dark.png"><img alt="The silicon line of SN 2011fe in five spectra from 15 days before to 9 days after peak; the speed falls from 14,700 to 10,100 km/s" src="assets/gallery/measure-a-spectrum-light.png" width="410"></picture><br><a href="examples/measure_a_spectrum.py"><b>Clock the explosion.</b></a> The silicon line of SN 2011fe slows from 14,700 to 10,100 km/s in 24 days. The error of 370 km/s includes the scatter between repeated spectra.<br><sub>Spectra: Pereira et al. 2013, from WISeREP</sub></td>
</tr>
<tr></tr>
<tr>
<td width="50%" valign="top"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/gallery/grey-or-dust-dark.png"><img alt="Two SYNTHETIC surveys in which supernovae in small galaxies look 0.05 mag too faint. Left, dust does it: the gap grows with colour and popfit finds no grey part. Right, the gap is the same at every colour and popfit finds 0.052 mag" src="assets/gallery/grey-or-dust-light.png" width="410"></picture><br><a href="examples/grey_or_dust.py"><b>Dust, or not?</b></a> In both SYNTHETIC surveys supernovae in small galaxies look about 0.05 mag too faint. On the left only dust does it. The usual fit gives a step for both; <code>popfit</code> finds the part that is not dust.<br><sub>Truth: grey part 0 on the left, 0.06 on the right. It needs a large sample and an assumption about the dust: see <a href="docs/limits.md#steps-between-hosts">limits</a></sub></td>
<td width="50%" valign="top"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/gallery/shift-cosmology-dark.png"><img alt="Two ellipses in the w0-wa plane: making nearby supernovae 0.01 mag fainter moves w0 by 0.04" src="assets/gallery/shift-cosmology-light.png" width="410"></picture><br><a href="examples/shift_cosmology.py"><b>See what a calibration error does.</b></a> Nearby supernovae made 0.01 mag fainter move w0 by 0.7 of its error. This tests sensitivity and does not measure dark energy.<br><sub>Data: DES-SN5YR, Planck 2018, DESI DR2</sub></td>
</tr>
<tr></tr>
<tr>
<td width="50%" valign="top"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/gallery/how-well-must-we-know-the-host-dark.png"><img alt="SYNTHETIC forecast for Rubin and Roman: how large a host effect may stay uncorrected before it moves w0 and wa by more than their error" src="assets/gallery/how-well-must-we-know-the-host-light.png" width="410"></picture><br><a href="examples/how_well_must_we_know_the_host.py"><b>Ask what Rubin and Roman need.</b></a> SYNTHETIC forecast: how well a host effect must be known before it moves dark energy by more than its error.<br><sub>More on <a href="docs/rubin-roman.md">Rubin and Roman</a></sub></td>
<td width="50%" valign="top"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/gallery/check-your-estimator-dark.png"><img alt="SYNTHETIC samples with a known brightness step, and what the fit finds" src="assets/gallery/check-your-estimator-light.png" width="410"></picture><br><a href="examples/check_your_estimator.py"><b>Check your method.</b></a> Hide a known step in SYNTHETIC supernovae. With typical noise a simple fit returns 0.043 mag for a true 0.060, and −0.013 where there is none; <code>sncandler</code> returns 0.060 and 0.000.</td>
</tr>
</table>

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/workflow-dark.svg">
  <img alt="From a name or position to public archives, the host galaxy, photometry and spectra, graded host properties, and standardisation" src="assets/workflow-light.svg" width="838">
</picture>

- **Mass, star formation and age are graded** `ok`, `weak` or `bad`. A `bad` value is left out of its column, and the reason is kept beside it.
- **Large nearby galaxies are measured on images**, because catalogues cut them into pieces.
- **Check the data before fitting.** Search 236 documented pitfalls with `sncandler traps` and 71 curated dataset records with `sncandler data`. Some records have access restrictions. Read the policy for the data release you use.

## Tested against published data

The table reports version 0.12.0 for hosts, masses, light-curve fits and line velocities, and 0.9.0 for large galaxies and ZTF images. Later releases changed host searches, photometry and stellar masses. See the [validation record](docs/VALIDATION.md) and the upgrade notes for [0.13](CHANGELOG.md#upgrading-from-012) and [0.14](CHANGELOG.md#upgrading-from-013).

| Question | Test | Result |
|---|---|---|
| Is it the published galaxy? | 779 supernovae from five samples | 752 agree; of 660 graded `firm`, 653 |
| Is the stellar mass right? | 446 SDSS galaxies against GSWLC-X2 | −0.07 dex, scatter 0.09 |
| Also for large nearby galaxies? | 60 galaxies against z0MGS | −0.05 dex, scatter 0.10 (catalogue photometry: −0.34, 0.50) |
| Are light-curve fits right? | 60 SALT2 fits against ZTF DR2 | x1 +0.004, scatter 0.05; c 0.000, scatter 0.010 |
| And with a photometric redshift? | 1,378 DES supernovae with the redshifts of the Legacy Surveys | redshift scatter 0.022 → 0.013 with the light curve, its errors right (pull width 1.01) |
| Is photometry on ZTF images right? | 105 epochs of 6 supernovae against ZTF DR2 | flux ratio 1.000; with its own baseline 0.995–1.005 per supernova |
| Are line velocities right? | 476 spectra against Burgaz et al. 2025 | −96 km/s, scatter 233 |

Scatter is the normalised median absolute deviation. The 779 supernovae were also used to improve the matching rules. Samples, failures and what was never tested are in the [validation record](docs/VALIDATION.md). Read the [limits](docs/limits.md) before you publish a number.

## Use from Python

```python
from sncandler import dossier, query

d = dossier.build("SN 2019ein")
print(d.get("host_name"), d.get("host_logm"), d.err("host_logm"))

decision, down, tables = query.find_host(215.5876, -0.39378, z=0.00546)
print(decision)      # the galaxy, its class and P(host), and the runner-up
print(down)          # archives that did not answer
```

For crowded fields, [inspect local images and faint neighbours](docs/local-hosts.md#light-from-a-bright-neighbour) before adopting a host.

More [recipes](docs/python.md) and the full [list of modules](docs/modules.md): photometry on images, SED fits, galaxy sizes, host and supernova spectra, dust laws, brightness steps between hosts and what dust does to them, cosmology shifts, SNANA runs.

## Documentation

| Page | For |
|---|---|
| [Install](docs/install.md) | Optional parts, templates, clusters without network |
| [One supernova](docs/supernova.md) · [The host galaxy](docs/host-galaxy.md) | What the two main commands return, all options, how to read the grades |
| [Python recipes](docs/python.md) · [Modules](docs/modules.md) | Building your own analysis |
| [Rubin and Roman](docs/rubin-roman.md) | Photometric redshifts and types, uncertain hosts, and what they do to dark energy |
| [Limits](docs/limits.md) · [Validation record](docs/VALIDATION.md) | What to trust, and how far |
| [AI agent skill](skill/SKILL.md) | Lets a coding agent use the package correctly |

## Help and citation

Found a wrong number? [Open an issue](https://github.com/trivialTZ/sncandler/issues/new/choose) with the object, what you got and what you expected. To change the code, see [CONTRIBUTING.md](CONTRIBUTING.md).

If you use `sncandler` in a paper, cite it with the *Cite this repository* button, and cite the surveys and models behind your numbers: every value on a card names its source. The code is under the [MIT License](LICENSE). Data and images from others keep their own terms ([THIRD_PARTY.md](THIRD_PARTY.md)).

<sub>To *candle* is to hold something up to a light and look inside. Type Ia supernovae are the standard candles of cosmology.</sub>
