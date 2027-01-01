"""Synthetic colour-transfer entries do not have independent survey depths."""
import json
import numpy as np
import pandas as pd
import pytest
from sncandler import hostsed as h


def scene(legacy=False):
    bands = ["decam_r", "decam_g", "decam_z", "wise_w1", "sdss_u"]
    t = pd.DataFrame(dict(band=bands, flux=[140., 112., 181., 91., np.nan],
                          err_total=[8., 7., 9., 8., 7.], status=["ok"]*4+["limit"],
                          limit=[np.nan]*4+[7.], fit=True, source="test", flags="{}"))
    if legacy:
        t.loc[4, "source"] = "SDSS_DR17_model_x_decam_r"
    else:
        t.loc[4, "flags"] = json.dumps(dict(anchor="decam_r", colour_denominator="sdss_r", transfer_factor=1.05))
    return t


KW = dict(n_sfh=10, n_draws=100, prior="flat", ir="off", systematics=False, ml_check=False)


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("response", [False, True])
def test_no_independent_limit_for_transferred_colour(legacy, response):
    t = scene(legacy)
    with pytest.raises(ValueError, match="sdss_u.*limit"):
        h.fit(t, .05, .05, colour_response=response, **KW)
    with pytest.raises(ValueError, match="sdss_u.*limit"):
        h.fit(t, .05, .05, predict_bands="sdss_u", colour_response=response, **KW)
    with pytest.raises(ValueError, match="sdss_u.*limit"):
        h.check_limits(t, .05, .05, colour_response=response, **KW)
    t.loc[4, "fit"] = False
    result = h.fit(t, .05, .05, colour_response=response, **KW)
    assert not result["n_limits"]
    np.testing.assert_allclose(result["logm_p50"], h.fit(t.iloc[:4], .05, .05, **KW)["logm_p50"])


def test_measurement_cannot_depend_on_a_censored_anchor():
    t = scene()
    t.loc[0, ["flux", "status", "limit"]] = [np.nan, "limit", 8.]
    t.loc[4, ["flux", "status", "limit"]] = [13., "ok", np.nan]
    with pytest.raises(ValueError, match="decam_r.*limit"):
        h.fit(t, .05, .05, **KW)


def test_native_sdss_limit_is_valid():
    t = scene()
    t.loc[4, "flags"] = "{}"
    t.loc[4, "source"] = "SDSS_DR17_cmodel"
    result = h.fit(t, .05, .05, **KW)
    assert result["n_limits"] == 1
    assert "sdss_u" in h.fit(t, .05, .05, predict_bands="sdss_u", **KW)["p_nondetection"]
