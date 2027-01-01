"""SYNTHETIC. Shared pixels and uncertain stellar broadening in fibre spectra."""

import numpy as np
import pandas as pd
import pytest

from sncandler import hostsed as H, hostspec as S


def spectrum():
    x = np.arange(3800., 5450., .8)
    y = .9 + .1 * np.tanh((x - 4000.) / 28.)
    for c in (4102., 4340., 4861., 5170., 5270., 5335.):
        y -= .4 * np.exp(-.5 * ((x - c) / 3.)**2)
    var = (0.02 + 0.01 * np.sin(x / 13.))**2
    return x, y, var


@pytest.mark.parametrize("smooth", [False, True])
def test_native_pixel_derivatives(smooth):
    x, y, var = spectrum()
    op = S.smoothing_operator(x, 1.5, 3.) if smooth else None
    # One missing pixel away from the contributing bands. Include NaNs explicitly.
    var[0] = y[0] = np.nan
    good = (x < 5000.) | (x > 5020.)
    args = dict(good=good, op=op, return_gradient=True)
    dn = S.dn4000(x, y, var, **args)
    line = {k: S.lick(x, y, var, k, **args) for k in H.LICK_NAMES}
    mg, emg, dg = S.mgfe_from_indices(line, var, return_gradient=True)
    assert mg > 0 and emg > 0
    g = np.vstack([dn["grad"], *(line[k]["grad"] for k in ("HdA", "HgA", "Hb")), dg])
    assert not np.any(g[:, ~good | ~np.isfinite(var)])
    idx, cov = H.spectral_indices(x, y, var, good, op=op, return_covariance=True)
    assert list(idx) == list(cov) == list(cov.index) == list(H.INDEX_KEYS)
    assert idx == H.spectral_indices(x, y, var, good, op=op)
    np.testing.assert_allclose(np.diag(cov), [v[1]**2 for v in idx.values()])
    np.testing.assert_allclose(cov, (g * np.nan_to_num(var)) @ g.T, atol=1e-17)
    assert cov.loc["HdA", "Dn4000"] != 0.
    # Numerical differentiation through the full measurement, including smoothing.
    rng = np.random.default_rng(3957)
    for d in rng.normal(size=(3, len(x))):
        pos, neg = [H.spectral_indices(x, y + h * d, var, good, op=op) for h in (1.e-5, -1.e-5)]
        np.testing.assert_allclose(g @ d, [(pos[k][0] - neg[k][0]) / 2.e-5 for k in idx], rtol=2.e-7, atol=1.e-9)


def test_unusable_and_absent_bands():
    x, f, v = spectrum()
    mask = x < 4300.
    i, a = H.spectral_indices(x, f, v, mask, return_covariance=True)
    j, b = H.spectral_indices(x, f, v, mask, .6, return_covariance=True)
    assert list(i) == list(a) == ["Dn4000", "HdA"]
    assert j["HdA"][0] == pytest.approx(i["HdA"][0] + .6)
    pd.testing.assert_frame_equal(a, b)
    i, a = H.spectral_indices(x, f, v, ~np.ones(len(v), bool), return_covariance=True)
    assert i == {} and a.shape == (0, 0)
    bad = {nm: {"value": -1.} for nm in ("Mgb", "Fe5270", "Fe5335")}
    assert S.mgfe_from_indices(bad, v, return_gradient=True)[2] is None
    assert len(S.mgfe_from_indices(bad, v)) == 2


@pytest.fixture
def phot():
    return pd.DataFrame(dict(band=["decam_g", "decam_r", "decam_i", "decam_z"],
                             flux=[650., 1250., 1730., 2160.], err_total=[33., 63., 87., 108.],
                             fit=True, limit=np.nan, status="ok"))


FAST = dict(systematics=False, prior="flat", ml_check=False, n_sfh=24, n_draws=40, ir="off")
LINES = {"Hb": (3.2, .3), "HdA": (4.5, .6), "MgFe": (1.5, .2)}
SIG = np.array([.3, .6, .2])


def measurement(rho):
    r = np.eye(3)
    r[0, 1] = r[1, 0] = rho
    return pd.DataFrame(r * np.outer(SIG, SIG), index=list(LINES), columns=list(LINES))


@pytest.fixture
def model(monkeypatch):
    class IndexGrid:
        def composite(self, m, logz, sigma):
            x = (sigma - 150.) / 75.
            return {k: np.full(len(m), y + x * z) for k, y, z in zip(LINES, (3., 4., 1.6), (.3, -.45, .2))}
    monkeypatch.setattr(H, "index_grid", IndexGrid)


@pytest.mark.parametrize("rho", [-1., -.55, 0., .85, 1.])
@pytest.mark.parametrize("sigma", [None, 150.])
def test_joint_likelihood(phot, model, rho, sigma):
    ref = H.fit(phot, .05, .05, **FAST)
    meas = measurement(rho)
    got = H.fit(phot, .05, .05, indices=LINES, index_cov=meas.iloc[::-1, [2, 0, 1]], sigma_kms=sigma, **FAST)
    noise = meas.to_numpy() + np.diag([H.INDEX_FLOOR[k]**2 for k in LINES])
    shift = np.array([.3, -.45, .2]) if sigma is None else np.zeros(3)
    total = noise + np.outer(shift, shift)
    residual = np.array([.2, .5, -.1])
    chi = residual @ np.linalg.solve(total, residual)
    expected = -.5 * (chi + np.log(np.linalg.det(total) / np.linalg.det(noise)))
    assert got["log_evidence"] - ref["log_evidence"] == pytest.approx(expected, abs=1.e-9)
    assert got["index_cov_order"] == list(LINES)
    np.testing.assert_allclose(got["index_cov_best"], total)
    assert got["index_chi2_best"] == pytest.approx(chi)
    np.testing.assert_allclose(list(got["index_pull_best"].values()), residual / np.sqrt(np.diag(total)))
    if not rho:
        diagonal = H.fit(phot, .05, .05, indices=LINES, sigma_kms=sigma, **FAST)
        assert got["log_evidence"] == pytest.approx(diagonal["log_evidence"], abs=1.e-10)
        assert got["logm_p50"] == diagonal["logm_p50"]


def test_drop_balmer_keeps_marginal(phot, model):
    ref = H.fit(phot, .05, .05, indices={"MgFe": LINES["MgFe"]}, **FAST)
    cov = measurement(.55)
    cov.loc["MgFe", "HdA"] = cov.loc["HdA", "MgFe"] = .03
    fit = H.fit(phot, .05, .05, indices=LINES, index_cov=cov, balmer="drop", **FAST)
    assert fit["log_evidence"] == pytest.approx(ref["log_evidence"], abs=1.e-10)
    assert fit["index_cov_order"] == ["MgFe"] and fit["n_indices"] == 1


@pytest.mark.parametrize("op", [
    lambda a: a.to_numpy(), lambda a: a.iloc[:2], lambda a: a.rename(columns={"Hb": "Other"}),
    lambda a: a.rename(index={"Hb": "HdA"}), lambda a: a.rename(columns={"Hb": "HdA"}),
    lambda a: a.assign(Hb=np.nan), lambda a: a * 2, lambda a: measurement(1.01),
    lambda a: a.assign(Hb=[.09, .08, 0.]), lambda a: a * (1 + 1j),
])
def test_bad_covariance_rejected_before_drop(phot, model, op):
    with pytest.raises(ValueError, match="index_cov"):
        H.fit(phot, .05, .05, indices=LINES, index_cov=op(measurement(.3)), balmer="drop", **FAST)


@pytest.mark.parametrize("indices", [None, {}, {**LINES, "Hb": (.2, np.nan)}, {**LINES, "Hb": (.2, -.3)}])
def test_covariance_requires_usable_indices(phot, model, indices):
    with pytest.raises(ValueError, match="index_cov"):
        H.fit(phot, .05, .05, indices=indices, index_cov=measurement(.3), **FAST)


def test_invalid_velocity_dispersion_is_unknown(phot, model):
    ref = H.fit(phot, .05, .05, indices=LINES, **FAST)
    for invalid in (-999., -1., np.inf):
        got = H.fit(phot, .05, .05, indices=LINES, sigma_kms=invalid, **FAST)
        assert any(f["code"] == "invalid_sigma_kms" for f in got["flags"])
        assert got["log_evidence"] == ref["log_evidence"]

def test_errors_propagate_to_nested_fits(phot, model, monkeypatch):
    monkeypatch.setattr(H, "_red_light", lambda *args: .4)
    original = H.fit
    seen = []

    def record(*a, **kw):
        seen.append(kw.get("index_cov"))
        return original(*a, **kw)

    monkeypatch.setattr(H, "fit", record)
    m = measurement(.3)
    result = original(phot, .05, .05, indices=LINES, index_cov=m, **{**FAST, "prior": "auto", "systematics": True})
    assert result["prior"] == "mixed"
    assert len(seen) == 4
    for cov in seen:
        pd.testing.assert_frame_equal(cov, m)
    assert result["index_cov_order"] == list(m)


@pytest.mark.parametrize("scale_covariance", [False, True])
def test_index_repeatability_is_explicit_and_keeps_pixel_terms(scale_covariance, phot, model):
    raw = measurement(-.42)
    coeff = {"HdA": (1.25, .20), "Hb": (1.45, .08)}
    meas, c = H.index_repeatability(LINES, raw.iloc[::-1, [2, 0, 1]], coeff, scale_covariance=scale_covariance)
    # Model repeat differences as a new independent component, or scale
    # the shared measurement term first and then add independent scatter.
    a, b = np.array([1.45, 1.25, 1.]), np.array([.08, .20, 0.])
    expect = raw.to_numpy() * (np.outer(a, a) if scale_covariance else 1.)
    np.fill_diagonal(expect, (a * SIG)**2 + b**2)
    assert list(meas) == list(c.index) == list(c.columns) == list(LINES)
    assert [v for v, _ in meas.values()] == [v for v, _ in LINES.values()]
    np.testing.assert_allclose([s for _, s in meas.values()], np.hypot(a * SIG, b))
    np.testing.assert_allclose(c.to_numpy(), expect)
    assert meas["MgFe"] == LINES["MgFe"]
    result = H.fit(phot, .05, .05, sigma_kms=150., indices=meas, index_cov=c, **FAST)
    total = expect + np.diag([H.INDEX_FLOOR[k]**2 for k in meas])
    np.testing.assert_allclose(result["index_cov_best"], total)
    pd.testing.assert_frame_equal(raw, measurement(-.42))
    np.testing.assert_array_equal([s for _, s in LINES.values()], SIG)


def test_index_repeatability_on_native_gradient():
    values, c = H.spectral_indices(*spectrum(), return_covariance=True)
    dn, error = values["Dn4000"]
    assert c.at["Dn4000", "HdA"] != 0
    new, cov = H.index_repeatability(values, c, {"Dn4000": (1.4, .016)})
    assert new["Dn4000"] == pytest.approx((dn, np.hypot(1.4 * error, .016)))
    # The raw dot products can differ by a rounding bit across the diagonal.
    # fit and index_repeatability both validate and symmetrize the input.
    expected = .5 * c + .5 * c.T
    np.testing.assert_array_equal(cov.loc["HdA"], expected.loc["HdA"])
    np.testing.assert_array_equal(cov["HdA"], expected["HdA"])
    assert new["HdA"] == values["HdA"]
    assert new["Dn4000"][1] > values["Dn4000"][1]


@pytest.mark.parametrize("params", [None, [], {"name": (1., 0.)}, {"Hb": (1., .2, .1)},
                                    {"Hb": (.95, .3)}, {"HdA": (1., -.2)}, {"MgFe": 1.},
                                    {"Hb": (True, 1.)}, {"Hb": (np.nan, .2)}, {"Hb": (1., np.inf)},
                                    {"Hb": (1e301, .2)}, {"Hb": ("1.2", .1)}])
def test_index_repeatability_bad_coefficients(params):
    with pytest.raises(ValueError, match="calibration"):
        H.index_repeatability(LINES, measurement(.2), params)


def test_index_repeatability_requires_full_covariance_and_labels():
    with pytest.raises(ValueError, match="index_cov"):
        H.index_repeatability(LINES, None, {"Hb": (1., .2)})
    with pytest.raises(ValueError, match="index_cov"):
        H.index_repeatability(LINES, measurement(1.25), {"Hb": (5., .3)})
    with pytest.raises(ValueError, match="scale_covariance"):
        H.index_repeatability(LINES, measurement(.55), {}, scale_covariance="yes")
    assert H.index_repeatability({}, pd.DataFrame(), {})[0] == {}


def test_repeatability_rejects_unrepresentable_coefficients_and_copies_input():
    with pytest.raises(ValueError, match="calibration"):
        H.index_repeatability(LINES, measurement(.1), {"Hb": (10**500, 0.)})
    with pytest.raises(ValueError, match="calibration"):
        H.index_repeatability(LINES, measurement(.1), {"HdA": (1., [1., 2.])})
    original = {k: list(v) for k, v in LINES.items()}
    meas, c = H.index_repeatability(original, measurement(.1), {})
    original["Hb"][1] = 7.
    assert meas == LINES
    pd.testing.assert_frame_equal(c, measurement(.1))
