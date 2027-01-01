"""Automatic prior mixtures must disclose the fit that supplied each diagnostic."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2

from sncandler import hostsed as h


@pytest.fixture
def phot():
    return pd.DataFrame(dict(band=["sdss_u", "decam_g", "decam_r", "decam_i"],
                             flux=[135., 300., 620., 920.], err_total=[10., 18., 35., 920. / 6.],
                             status="ok", limit=np.nan, fit=True))


def test_chi_square_and_tail_probability_must_refer_to_the_same_minimum(phot):
    options = dict(n_sfh=350, n_draws=400, systematics=False, ir="off")
    a, b, o = [h.fit(phot, .125, .125, prior=p, **options) for p in ("flat", "optical", "auto")]
    assert o["prior"] == "mixed"
    assert o["chi2_p"] == pytest.approx(chi2.sf(o["chi2_min"], max(o["n_bands"] - 2, 1)))
    best = min([a, b], key=lambda x: x["chi2_min"])
    dominant = a if o["flat_share"] >= .5 else b
    assert o["chi2_min"] == best["chi2_min"] and o["chi2_prior"] == best["prior"]
    assert o["model_prior"] == dominant["prior"]
    assert o["model_flux_best"] == dominant["model_flux_best"]
    for x in [a, b]:
        t = o["prior_components"][x["prior"]]
        assert t["grade"] == x["grade"] and t["chi2_p"] == x["chi2_p"]


@pytest.fixture(scope="module")
def template():
    d = pd.DataFrame(dict(logm=[9.99, 10.01]*50, log_age_lw=[8.99, 9.01]*50, log_sfr=[.01, .03]*50))
    grades = dict.fromkeys(h.GRADE_KEYS, "ok")
    o = dict(grade=grades, flags=[], prior="flat", log_evidence=-2., p_passive=.2, family="continuity",
             chi2_min=.5, chi2_p=float(chi2.sf(.5, 2)), **h._summ(d, h.GRADE_KEYS))
    o.update({"grade_" + k: v for k, v in grades.items()})
    return o, d


@pytest.mark.parametrize("key", h.GRADE_KEYS)
@pytest.mark.parametrize("grade", ["weak", "bad"])
@pytest.mark.parametrize("fraction", [.024, .025, .20])
@pytest.mark.parametrize("minor", ["flat", "optical"])
def test_grades_count_both_components_by_quantity(monkeypatch, template, key, grade, fraction, minor):
    a, b = (deepcopy(template) for _ in range(2))
    b[0]["prior"] = "optical"
    m = a if minor == "flat" else b
    m[0]["grade"][key] = m[0]["grade_" + key] = grade
    m[0]["flags"] = [h._flag("chi2_high", "minor", "bad" if grade == "bad" else "check")]
    dominant = b if minor == "flat" else a
    dominant[0]["flags"] = [h._flag("chi2_high", "dominant", "check")]
    monkeypatch.setattr(h, "fit", lambda *args, prior, **kw: a if prior == "flat" else b)
    share = fraction if minor == "flat" else 1. - fraction
    o, draws = h._between_priors(share, None, .02, .02, True, 100, dict(seed=0), thresholds=(10.,))
    target = "ok" if fraction < .025 else grade
    assert o["grade_" + key] == o["grade"][key] == target
    assert all(o["grade"][k] == "ok" for k in h.GRADE_KEYS if k != key)
    assert o["prior_" + grade][key] == pytest.approx(fraction)
    assert o["prior_components"][minor]["share"] == pytest.approx(fraction)
    assert o["p_logm_above"][10.] == np.mean(draws.logm > 10.)
    assert all(v == "ok" for v in dominant[0]["grade"].values())
    codes = [flag["code"] for flag in o["flags"]]
    assert len(codes) == len(set(codes))
    if fraction >= .025:
        assert "prior_" + grade + "_" + key in codes
    if grade == "bad" and fraction >= .025:
        assert next(f for f in o["flags"] if f["code"] == "chi2_high")["level"] == "bad"
    if fraction < .025:
        assert not any(f["level"] == "bad" for f in o["flags"])
