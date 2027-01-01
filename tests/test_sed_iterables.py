"""SYNTHETIC. A held measurement must stay out of every prior, refit and redshift."""
import numpy as np
import pandas as pd
import pytest

from sncandler import hostsed as H

FAST = dict(n_sfh=8, n_draws=250, systematics=False, ml_check=False, ir="off", prior="flat",
            spec=H.GridSpec(logz=(0.,), av=(0., .45)))


def table():
    return pd.DataFrame(dict(band=["decam_g", "decam_r", "decam_i", "decam_z", "wise_w1", "wise_w2"],
                             flux=[650., 1250., 1730., 2160., 1690., 1030.], err_total=[33., 63., 87., 108., 85., 52.],
                             fit=True, source="synthetic", status="ok", limit=np.nan))


def rows(t):
    return iter(t.to_dict("records"))


@pytest.mark.parametrize("z", ["0.05", np.array([.05]), .05])
@pytest.mark.parametrize("stream", ["bands", "table", "both"])
def test_check_bands_keeps_all_requested_rows_between_passes(z, stream):
    t = table()
    ref = H.check_bands(t, .05, .05, bands=list(t.band), detailed=True, pull_max=np.inf, **FAST)
    result = H.check_bands(rows(t) if stream != "bands" else t, z, .05,
                           bands=iter(t.band) if stream != "table" else list(t.band),
                           detailed=True, pull_max=np.inf, **FAST)
    pd.testing.assert_frame_equal(result, ref)
    assert result.n_bands.eq(5).all() and result.pull.notna().all()


@pytest.mark.parametrize("z", [None, pd.NA, np.nan, np.ma.masked, "bad", -1., 999.])
def test_missing_spectral_redshift_leaves_an_explanation(z):
    t = table()
    d = H.check_bands(t, z, .05, detailed=True, **FAST)
    assert d.band.tolist() == t.band.tolist()
    assert d.grade_logm.eq("bad").all() and d["flags"].str.contains("no_redshift").all()
    assert not d.suspect.any() and d.predicted.isna().all()


@pytest.mark.parametrize("stream", ["bands", "table", "both"])
def test_limit_checks_reuse_the_same_input(stream):
    t = table()
    t.loc[[2, 5], ["status", "flux", "limit"]] = ["limit", np.nan, 500.]
    ref = H.check_limits(t, .05, .05, bands=list(t.band), **FAST)
    x = H.check_limits(rows(t) if stream != "bands" else t, "0.05", .05,
                       bands=iter(t.band) if stream != "table" else list(t.band), **FAST)
    pd.testing.assert_frame_equal(x, ref)
    assert x.n_other_limits.eq(1).all() and x.n_bands.eq(4).all()


@pytest.mark.parametrize("stream", ["bands", "table", "both"])
def test_prior_mixture_never_exhausts_the_second_fit(stream):
    t = pd.DataFrame(dict(band=["sdss_u", "decam_g", "decam_r", "decam_i"],
                          flux=[135., 300., 620., 920.], err_total=[10., 18., 35., 920. / 6.],
                          status="ok", limit=np.nan, fit=True))
    opt = dict(FAST, prior="auto", n_sfh=36)
    ref = H.fit(t, .125, .125, bands=list(t.band), **opt)
    got = H.fit(rows(t) if stream != "bands" else t, .125, .125,
                bands=iter(t.band) if stream != "table" else list(t.band), **opt)
    assert ref["n_bands"] == got["n_bands"] == 4
    assert ref["logm_p50"] == got["logm_p50"]
    assert got["prior"] == ref["prior"]


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("with_ir", [False, True])
def test_prediction_is_held_out_at_every_redshift(shared, with_ir):
    t = table()
    if with_ir:
        t.loc[len(t)] = dict(band="wise_w3", flux=550., err_total=5., fit=False, status="ok", source="synthetic", limit=np.nan)
    options = dict(FAST, ir="auto" if with_ir else "off", same_fluxes=shared, discrete=True, predictive_grid=True)
    args = ([.04, .08], [.1, .9])
    ref = H.fit_pz(t, *args, predict_bands=["decam_g"], **options)
    for factor in (1., 50.):
        x = t.copy()
        x.loc[0, "flux"] *= factor
        got = H.fit_pz(x, *args, predict_bands=iter(["decam_g"]), **options)
        assert got["n_bands"] == 5 and "decam_g" not in got["bands"]
        assert list(got["flux_prediction"]) == ["decam_g"]
        np.testing.assert_allclose(got["z_weights"], ref["z_weights"], atol=1.e-14)
        assert got["logm_p50"] == ref["logm_p50"]
        a, b = (p["flux_prediction"]["decam_g"] for p in (ref, got))
        assert a["conditional_mean"] == pytest.approx(b["conditional_mean"])
        if factor != 1.:
            assert a["predictive_cdf"] != b["predictive_cdf"]
