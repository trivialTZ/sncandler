"""Named total measurement covariance on the signed stellar fluxes."""
import numpy as np
import pandas as pd
import pytest

from sncandler import hostsed as H

Z = .048
FAST = dict(n_sfh=1, n_draws=150, systematics=False, ml_check=False, ir="off", prior="flat",
            spec=H.GridSpec(logz=(0.,), av=(.35,), dlog_age=.4, log_tau=(0.,)))


def example(rho=.62):
    t = pd.DataFrame(dict(band=["decam_g", "decam_r", "decam_i", "decam_z", "wise_w1"],
                          status="ok", fit=True, flux=[650., 1250., 1740., 2160., 1690.],
                          err_total=[33., 63., 87., 108., 85.], limit=np.nan))
    u = t.err_total.to_numpy()
    r = rho**np.abs(np.subtract.outer(np.arange(5), np.arange(5)))
    return t, pd.DataFrame(r*np.outer(u, u), index=t.band, columns=t.band)


def run(t, c, **kw):
    return H.fit(t, Z, Z, flux_cov=c, **dict(FAST, **kw))


def test_named_one_shape_matches_gls_in_any_order():
    t, c = example()
    frozen = c.copy()
    ref = run(t, c)
    assert ref["flux_cov_source"] == "supplied"
    assert ref["flux_cov_order"] == t.band.tolist()
    np.testing.assert_allclose(ref["flux_cov"], c)
    diag = run(t, None)
    m0 = np.array([diag["model_flux_best"][b] for b in t.band])
    scale = (m0 @ np.linalg.solve(c, t.flux))/(m0 @ np.linalg.solve(c, m0))
    model = m0*scale
    resid = t.flux-model
    assert abs(scale-1) > .001
    for case, mat in [(t,c.iloc[::-1]), (t.iloc[::-1],c.iloc[[1,0,3,4,2], ::-1])]:
        a = run(case, mat)
        np.testing.assert_allclose([a["model_flux_best"][b] for b in t.band], model, rtol=2.e-11)
        assert a["chi2_min"] == pytest.approx(resid @ np.linalg.solve(c,resid), abs=1.e-9)
        assert a["snr"]**2 == pytest.approx(model @ np.linalg.solve(c,model), abs=1.e-8)
    pd.testing.assert_frame_equal(c, frozen)


def test_diagonal_bitwise_same():
    t, c = example(0.)
    opts = dict(threshold_method="grid", thresholds=(10.,), amplitude_bounds=(6.,13.),
                flux_confidence=.95, return_draws=True)
    a, u = run(t, None, **opts)
    b, v = run(t, c, **opts)
    pd.testing.assert_frame_equal(u,v)
    for k in ("p_logm_above", "mass_region", "amplitude_check", "grade", "flags", "log_evidence"):
        assert a[k] == b[k]


def test_holdouts_marginalize_measurements_and_ignore_independent_limits():
    t, c = example(-.45)
    t.loc[5] = ["wise_w2", "limit", True, np.nan, 250., 250.]
    b = "decam_i"
    a = run(t, c, predict_bands=b)
    assert a["n_limits"] == 1 and a["n_bands"] == 4
    d = c.drop(index=b,columns=b)
    np.testing.assert_allclose(a["flux_cov"], d)
    ref = run(t[t.band != b], d, predict_bands=b)
    assert a["logm_p50"] == ref["logm_p50"]
    assert a["model_flux_best"] == ref["model_flux_best"]
    with pytest.raises(ValueError, match="flux_cov"):
        run(t, c.rename(index={b:"wise_w2"},columns={b:"wise_w2"}))


@pytest.mark.parametrize("fault", ["array","incomplete","unknown","different","duplicate","string",
                                   "inf","asymmetric","variance","indefinite","singular","negative","boolean","extra"])
def test_fail_closed_on_ambiguous_or_invalid_inputs(fault):
    t, c = example()
    if fault=="array":
        c = c.to_numpy()
    elif fault=="incomplete":
        c = c.iloc[:-1,:-1]
    elif fault=="unknown":
        c = c.rename(index={"decam_z":"typo"},columns={"decam_z":"typo"})
    elif fault=="different":
        c = c.rename(columns={"decam_z":"decam_y"})
    elif fault=="duplicate":
        c = c.iloc[[0,0,1,2,3,4],[0,0,1,2,3,4]]
    elif fault=="string":
        c = c.astype(str)
    elif fault=="boolean":
        c = c.astype(bool)
    elif fault=="inf":
        c.iloc[1,3] = np.inf
    elif fault=="asymmetric":
        c.iloc[1,3] = 0.
    elif fault=="variance":
        c.iloc[2,2] *= 1.01
    elif fault=="negative":
        c.iloc[2,2] *= -1.
    elif fault=="indefinite":
        c.iloc[1,3] = c.iloc[3,1] = -.99*np.sqrt(c.iloc[1,1]*c.iloc[3,3])
    elif fault=="singular":
        t, c = example(1.)
    elif fault=="extra":
        c.loc["decam_y"] = 0.
        c["decam_y"] = 0.
        c.loc["decam_y","decam_y"] = 1.
    with pytest.raises(ValueError, match="flux_cov"):
        run(t,c)


def test_nested_grids_and_redshift_fits_use_same_covariance(monkeypatch):
    t,c = example()
    monkeypatch.setattr(H, "_red_light", lambda *args: .5)
    original = H.fit
    results = []
    def record(*args, **kw):
        result = original(*args, **kw)
        r = result[0] if isinstance(result, tuple) else result
        results.append((r["flux_cov_source"], r["flux_cov"]))
        return result
    monkeypatch.setattr(H, "fit", record)
    H.fit_pz(t, [.04, .05], [.4, .6], same_fluxes=True, step=0., flux_cov=c,
             **dict(FAST, prior="auto", systematics=True, thresholds=(9.5,), threshold_method="grid"))
    assert len(results) >= 8
    for source, mat in results:
        assert source == "supplied"
        np.testing.assert_allclose(mat,c)


def test_clipping_rounds_subset_the_covariance():
    t,c = example()
    t.loc[4,"flux"] *= 10.
    t.loc[5] = ["wise_w2","ok",True,1020.,80.,np.nan]
    c.loc["wise_w2"] = 0.
    c["wise_w2"] = 0.
    c.loc["wise_w2","wise_w2"] = 80.**2
    r = H.check_bands(t, Z, Z, flux_cov=c, detailed=True, pull_max=1., **FAST)
    assert r.iteration.max() >= 2
    second = r[r.iteration.eq(2)]
    assert second.bands.str.split(",").map(len).eq(4).all()
    assert not second.bands.str.contains(second.removed.iloc[0]).any()
