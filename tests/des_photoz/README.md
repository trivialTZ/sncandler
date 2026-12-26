# Photometric redshifts and types against spectra, on real DES supernovae

Does the recipe of [Rubin and Roman](../../docs/rubin-roman.md) give the same host step, alpha and beta as the same supernovae with their spectroscopic redshifts? The scripts here need public data that are not in the package.

| Step | Script | Input |
|---|---|---|
| 1 | `release_tables.py`, `hosts_list.py`, `extract_curves.py` | The DES-SN5YR release: light curves, header table, classifier probabilities, passbands |
| 2 | `get_photoz.py`, `make_targets.py` | Photometric redshifts of Legacy Surveys DR10.1 (Zhou et al.), matched to the host within 2 arcsec |
| 3 | `run_fits.py DATA OUT PART PARTS` | SALT fits at both redshifts, `salt_redshift_scan`, `fit_salt_photoz`, host masses from griz. `DATA/SALT3.DOVEKIE` holds the SALT3 surface of the release |
| 4 | `compare.py DATA OUT result.json` | Redshifts, mB, x1 and c against the spectroscopic fit |
| 5 | `population.py`, `summary.py`, `own_samples.py`, `check_types.py` | Population fits of both routes with paired resamplings |

The SALT fits of 4,056 candidates take about 35 minutes on one laptop core with version 0.12 (0.11: 6 hours or more). Half of that goes into 3 % of them, which are no type Ia supernovae.

What it cannot say: the classifier (SuperNNova) knew the spectroscopic redshift, and 74 % of the hosts in the Hubble diagram were in the training set of the photometric redshifts, each predicted by a model that had not seen it. The spectroscopic route is no truth for the step: only the difference of the two routes is tested.
