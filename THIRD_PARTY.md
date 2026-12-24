# Data and models from others

The MIT licence of sncandler covers its own code and text. Checked on 2026-12-23.

## In the package

| Files | Origin | Terms |
|---|---|---|
| `data/sed/filters_speclite_0.20/*.ecsv`; GALEX, SDSS u z, 2MASS, LSST (`lsst2023`, throughputs tag 1.9) and Euclid curves in `data/sed/hostsed_v1/filters.npz` | [speclite](https://github.com/desihub/speclite) 0.20. The curves in `filters.npz` are trimmed and scaled to peak 1. Those of LSST and Euclid are thinned to 0.2 % of the peak. | BSD 3-Clause, © 2015–2025 Speclite Developers; text in `data/sed/filters_speclite_0.20/LICENSE.rst` |
| Roman WFI curves in `filters.npz` | Roman Project, [reference information](https://roman.gsfc.nasa.gov/science/Roman_Reference_Information.html) of 2020-11-30, via sncosmo; thinned to 0.2 % of the peak and scaled to peak 1 | NASA data |
| Pan-STARRS1 curves in `filters.npz` | Tonry et al. 2012, ApJ 750, 99, via sncosmo; trimmed and scaled to peak 1 | Published measurement; cite Tonry et al. |
| `data/cf4_distances.csv.gz` | Cosmicflows-4, Tully et al. 2023, [ApJ 944, 94](https://doi.org/10.3847/1538-4357/ac94d8), from VizieR J/ApJ/944/94. Columns selected and renamed, distance-ladder and group values joined. | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `data/sed/hostsed_v1/population_prior_gswlc_x2.npz` | Our histogram of 650,153 galaxies in [GSWLC-X2](https://salims.pages.iu.edu/gswlc/). No single galaxy is in it. | Cite Salim et al. 2016, 2018 |

## Fetched on first use, never passed on

| Set | Origin | Why it is not in the package |
|---|---|---|
| Star populations and nebular light for `hostsed` | Bruzual & Charlot 2003, 2016 version, from [bruzual.org](https://www.bruzual.org/bc03/); nebular grid by Carnall et al. 2018 with Cloudy (Ferland et al. 2017). Both read from the Bagpipes 1.3.6 package on PyPI. | The models are "distributed freely" by their authors, whose code says "All Rights Reserved" and names no licence. Bagpipes is GPL-3. |
| Galaxy templates for `measure` | EAZY `fsps_QSF_12_v3`, Brammer et al. 2008, from [eazy-photoz](https://github.com/gbrammer/eazy-photoz); made with FSPS (Conroy et al. 2009) | The repository states no licence. |
| pPXF template sets (E-MILES, FSPS, GALAXEV) | [ppxf_data](https://github.com/micappe/ppxf_data), Cappellari 2023 and the authors named there | Given there with the authors' permission, which does not extend to us. |

If you publish results made with one of these sets, cite its authors.

## Pictures

The pictures in `assets/gallery/` are drawn by the scripts in `examples/`, except the terminal animation. They hold images and data from others, which keep their own terms. The MIT licence does not cover those images.

| Picture | Images and data | Terms or credit |
|---|---|---|
| `find-the-host` | Colour image from the Legacy Surveys viewer | [Legacy Surveys / D. Lang (Perimeter Institute)](https://www.legacysurvey.org/acknowledgment/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Marks and an enlarged part were added. |
| `large-galaxy` | GALEX near ultraviolet; Legacy Surveys r band; unWISE W1; published mass and distance | Based on observations made with the Galaxy Evolution Explorer, obtained from the MAST data archive at the Space Telescope Science Institute, operated by AURA under NASA contract NAS5-26555. [Legacy Surveys / D. Lang (Perimeter Institute)](https://www.legacysurvey.org/acknowledgment/) and [unWISE / NASA/JPL-Caltech / D. Lang (Perimeter Institute)](https://www.legacysurvey.org/acknowledgment/), CC BY 4.0. Leroy et al. 2019, ApJS 244, 24; Tully et al. 2023. |
| `watch-a-supernova` | ZTF science, reference and difference images of SN 2021hpr | Zwicky Transient Facility (Bellm et al. 2019; Masci et al. 2019), public data from the NASA/IPAC Infrared Science Archive |
| `one-supernova` | SDSS image; ZTF alerts through ALeRCE; a FLOYDS spectrum (Pellegrino et al. 2020, ApJ 897, 159); a LAMOST spectrum | [SDSS](https://www.sdss.org/collaboration/#image-use), CC BY; Förster et al. 2021; WISeREP (Yaron & Gal-Yam 2012); LAMOST DR10 |
| `fit-a-galaxy` | GALEX, Legacy Surveys and WISE photometry of NGC 5584 | Cite the surveys |
| `measure-a-spectrum` | Five spectra of SN 2011fe | Pereira et al. 2013, A&A 554, A27, from WISeREP |
| `shift-cosmology` | DES-SN5YR distances; Planck 2018 distance prior; DESI DR2 BAO | DES Collaboration 2024; Chen, Huang & Wang 2019; DESI Collaboration 2025 |
| `terminal` | Output of three commands | Sources as on the card: SIMBAD, HyperLEDA, Cosmicflows-4, GALEX, Legacy Surveys, WISE, SDSS |
| `check-your-estimator`, `grey-or-dust` | SYNTHETIC | |
