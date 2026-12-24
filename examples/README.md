[Home](../README.md) · [Documentation](../docs/README.md)

# Examples

Each script does one thing, with public data or with SYNTHETIC supernovae, and draws one picture. The first half is the part to copy.

```bash
git clone https://github.com/trivialTZ/sncandler.git
cd sncandler
pip install ".[salt,plots]"
python examples/find_the_host.py --out .
```

<img alt="SN 2021hpr in NGC 3147 one day after maximum, with its light curve" src="../assets/gallery/watch-a-supernova.webp" width="838">

<sub>`watch_a_supernova.py`: public ZTF images (IRSA) of SN 2021hpr, and the brightness measured on them.</sub>

Replies are cached, so a second run takes seconds. The first-run times below were measured on a busy day for the archives.

| Script | Question | Uses | First run |
|---|---|---|---|
| [`one_supernova.py`](one_supernova.py) | What is public about this supernova? | `dossier` | 2–6 min |
| [`watch_a_supernova.py`](watch_a_supernova.py) | How bright was it, measured on the survey's own images? | `ztfimg` | 5–25 min, 22 MB |
| [`find_the_host.py`](find_the_host.py) | Which galaxy did it explode in? | `query`, `sky` | 1 min |
| [`large_galaxy.py`](large_galaxy.py) | What is the mass of a galaxy that catalogues cut into pieces? | `bigphot` | 2–10 min |
| [`fit_a_galaxy.py`](fit_a_galaxy.py) | How much mass, how many new stars, how old? | `hostsed` | up to 5 min |
| [`measure_a_spectrum.py`](measure_a_spectrum.py) | How fast does the explosion expand? | `services`, `snspec` | 20 s |
| [`check_your_estimator.py`](check_your_estimator.py) | Does my method return the step that I put in? | `standardize` | 10 s, no network |
| [`grey_or_dust.py`](grey_or_dust.py) | Is a brightness step between hosts dust, or is it grey? | `popfit`, `standardize` | 30 s, no network |
| [`shift_cosmology.py`](shift_cosmology.py) | What does a small calibration error do to w0 and wa? | `cosmoshift` | 5 s, 16 MB |

The scripts that fit masses also fetch star templates once (250 MB, see [Install](../docs/install.md#star-templates)).
Credits for the data and pictures: [THIRD_PARTY.md](../THIRD_PARTY.md#pictures).
