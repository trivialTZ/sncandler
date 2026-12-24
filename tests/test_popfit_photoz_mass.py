"""Host masses computed at the photometric redshift: popfit.photoz_alternatives.  SYNTHETIC data from a small generator of its own.

The mass follows the redshift: log M = log M_true + 0.4 [mu(z_phot) - mu(z_true)].  A host near the class limit is then either nearer and lighter or
farther and heavier, and the mass function says which is likelier.  The test of the likelihood: at the TRUE parameters its summed slope must be zero."""
import numpy as np
import pytest
from scipy.special import ndtr

from sncandler import popfit


class _Cosmo:
    def __init__(self, om=0.3, h0=70.0):
        self.zg = np.linspace(0, 6, 60001)
        ez = np.sqrt(om * (1 + self.zg) ** 3 + 1 - om)
        self.dc = np.concatenate([[0.0], np.cumsum(0.5 * (1 / ez[1:] + 1 / ez[:-1]) * np.diff(self.zg))]) * 299792.458 / h0

    def mu(self, z, *_):
        z = np.asarray(z, float)
        return 5 * np.log10(np.maximum((1 + z) * np.interp(z, self.zg, self.dc), 1e-12)) + 25


COS, J = _Cosmo(), (0.0, 2.0, -1.3)
TRUE = {"M": -19.3, "gamma": 0.04, "alpha": 0.15, "beta": 2.3, "mx0": -0.4, "mx": 0.6, "lsx0": np.log(0.9), "mc0": -0.06, "mc": 0.0, "lsc0": np.log(0.045),
        "lt0": np.log(0.09), "lt": np.log(0.11 / 0.09), "R0": 3.1, "r": 0.8, "lsi0": np.log(0.10)}


def _sample(n, seed, coupled=True):
    """No selection, one survey, photo-z error 0.02 (1 + z) in heavy and 0.04 (1 + z) in light hosts, mass error 0.05 dex."""
    rng, m = np.random.default_rng(seed), 4 * n
    zg = np.linspace(0.02, 1.6, 4000)
    d = np.interp(zg, COS.zg, COS.dc)
    w = d ** 2 * np.gradient(d, zg) * (1 + zg) ** -0.5            # with the photo-z law below: the "volume" prior of the package
    z = np.interp(rng.random(m), np.cumsum(w) / w.sum(), zg)
    logm = 11.1 - rng.gamma(3.0, 0.32, m) + rng.normal(0, 0.2, m)                # one peak, many hosts at the limit of 10
    h = (logm < 10).astype(float)
    e = np.where(h > 0, 0.04, 0.02) * rng.normal(size=m)
    zf = (z + e) / (1 - e)
    x, u, E = rng.normal(TRUE["mx0"] + TRUE["mx"] * h, 0.9), rng.normal(TRUE["mc0"], 0.045, m), np.where(h > 0, 0.11, 0.09) * rng.exponential(1.0, m)
    mB = TRUE["M"] + COS.mu(z) + TRUE["gamma"] * h - TRUE["alpha"] * x + TRUE["beta"] * u + (TRUE["R0"] + TRUE["r"] * h) * E + rng.normal(0, 0.10, m)
    sd = np.array([0.03, 0.3, 0.025])
    y = np.array([mB, x, u + E]) + sd[:, None] * rng.normal(size=(3, m)) + np.array(J)[:, None] * (zf - z)                 # fitted at the wrong redshift
    seen = logm + 0.05 * rng.normal(size=m) + (0.4 * (COS.mu(zf) - COS.mu(z)) if coupled else 0.0)
    k = np.flatnonzero((zf > 0.35) & (zf < 0.9))[:n]              # far from the ends of the redshift range
    return dict(y=y[:, k], cov=np.tile(np.diag(sd ** 2), (len(k), 1, 1)), z=z[k], zf=zf[k], logm=seen[k], s=np.column_stack([0.02 * (1 + zf[k]), 0.04 * (1 + zf[k])]))


def _alternatives(s, **o):
    return popfit.photoz_alternatives(s["zf"], s["s"], s["logm"], 0.05, J, **{**dict(prior="volume", cosmo=COS), **o})


def _score(s, alt, p_low=None):
    """chi-square of the summed slope at the true parameters: about 15 +- 5 for 15 of them when the likelihood is that of the data."""
    D = popfit._Data(*s["y"], s["cov"], None, 0.0, p_low=p_low, alt=alt)
    lay = popfit._Layout(D.q, D.groups)
    S = popfit._evaluate(np.array([TRUE[k] for k in lay.names]), D, lay, scores=True)[1]
    g, F = S.sum(1), S @ S.T
    return float(g @ np.linalg.solve(F, g))


@pytest.fixture(scope="module")
def coupled():
    return _sample(24000, 11)


def test_likelihood_of_a_mass_that_follows_the_redshift(coupled):
    assert _score(coupled, _alternatives(coupled)) < 40


def test_what_is_left_out_shows(coupled):
    """The mass at one redshift with the plain prior, and the mass at every redshift without the mass function: both are not the likelihood of these data."""
    s, one = coupled, np.where(coupled["logm"] < 10, *coupled["s"].T[::-1])
    assert _score(s, popfit.redshift_alternatives(s["zf"], one, J, prior="volume", cosmo=COS), ndtr((10 - s["logm"]) / 0.05)) > 50
    assert _score(s, _alternatives(s, mass_function=None)) > 80


def test_mass_that_does_not_follow_needs_nothing():
    s = _sample(12000, 5, coupled=False)
    s["s"] = np.where(s["logm"] < 10, 0.04, 0.02) * (1 + s["zf"])
    assert _score(s, popfit.redshift_alternatives(s["zf"], s["s"], J, prior="volume", cosmo=COS), ndtr((10 - s["logm"]) / 0.05)) < 45


def test_a_second_measurement_of_the_redshift(coupled):
    """z_lc: the alternatives move to it, the likelihood stays right, and nan changes nothing."""
    s, rng = {k: v[..., :12000] if k == "y" else v[:12000] for k, v in coupled.items()}, np.random.default_rng(3)
    e = 0.02 * (1 + s["z"])
    a, b = _alternatives(s), _alternatives(s, z_lc=(s["z"] + e * rng.normal(size=len(e)), e))
    off = [np.std(np.nansum(q["weight"] * q["z"], 1) - s["z"]) for q in (a, b)]
    assert off[1] < 0.75 * off[0] and _score(s, b) < 45
    c = _alternatives(s, z_lc=(np.full(len(e), np.nan), e))
    np.testing.assert_allclose(c["weight"], a["weight"], rtol=1e-12)
    with pytest.raises(ValueError, match="tenth"):
        _alternatives(s, z_lc=(s["z"], 1e-3))


def test_a_table_of_the_light_curve_at_every_redshift():
    """scan: with a parabola for ln L and straight lines for the fits it is z_lc with a slope; with two peaks it keeps both."""
    s, rng = _sample(150, 9), np.random.default_rng(4)
    e = 0.03 * (1 + s["zf"])
    z2 = s["z"] + e * rng.normal(size=len(e))
    grid = [np.linspace(max(0.02, z - 0.35), z + 0.35, 40) for z in s["zf"]]
    table = [dict(z=g, lnl=-0.5 * ((g - a) / b) ** 2, y=np.outer(g, J) + [22.0, 0.3, 0.1]) for g, a, b in zip(grid, z2, e)]
    for a, b in ((_alternatives(s, z_lc=(z2, e)), _alternatives(s, scan=table)),
                 (_alternatives({**s, "s": s["s"][:, 0]}, z_lc=(z2, e), split=None), _alternatives({**s, "s": s["s"][:, 0]}, scan=table, split=None))):
        k = np.nan_to_num(a["weight"]) > 0.01
        assert np.abs(np.nansum(a["weight"], 1) - np.nansum(b["weight"], 1)).max() < 1e-9 and np.abs(np.nan_to_num(a["weight"]) - np.nan_to_num(b["weight"])).max() < 1e-3
        for q in ("mu", "z", "dy"):
            np.testing.assert_allclose(a[q][k], b[q][k], atol=3e-3)
    two = [q | dict(lnl=np.logaddexp(-0.5 * ((q["z"] - z - 0.08) / 0.01) ** 2, -0.5 * ((q["z"] - z + 0.08) / 0.01) ** 2)) for q, z in zip(table, s["zf"])]
    a = popfit.redshift_alternatives(s["zf"], 0.06, scan=two, prior=None, cosmo=COS)
    near = np.nansum(a["weight"] * (np.abs(np.abs(a["z"] - s["zf"][:, None]) - 0.08) < 0.03), 1)
    assert near.min() > 0.9
    for bad in (dict(scan=table[:-1]), dict(scan=[None] + table[1:]), dict(scan=table, z_lc=(z2, e))):
        with pytest.raises(ValueError):
            _alternatives(s, **bad)


def test_forms_of_the_mass():
    s = _sample(300, 2)
    a = _alternatives(s)
    assert np.allclose(np.nansum(a["weight"], 1), 1) and set(np.unique(a["p_low"][np.isfinite(a["p_low"])])) == {0.0, 1.0}
    grid = np.linspace(0.03, 1.8, 900)                            # the same masses as a table against redshift
    table = s["logm"][:, None] + 0.4 * (COS.mu(grid)[None] - COS.mu(s["zf"])[:, None])
    b = popfit.photoz_alternatives(s["zf"], s["s"], (grid, table), 0.05, J, prior="volume", cosmo=COS)
    np.testing.assert_allclose(np.nansum(a["weight"] * a["p_low"], 1), np.nansum(b["weight"] * b["p_low"], 1), atol=2e-3)
    c = _alternatives({**s, "s": s["s"][:, 0]}, split=None)       # a continuous host: every redshift has its mass
    np.testing.assert_allclose(c["host"], s["logm"][:, None] + 0.4 * (COS.mu(c["z"]) - COS.mu(s["zf"])[:, None]) - 10, atol=1e-9)
    assert np.nanmax(c["host_err"]) == 0.05
    g = _alternatives(s, groups=np.repeat(["a", "b"], 150))       # each survey has its own mass function
    h = popfit.photoz_alternatives(s["zf"][:150], s["s"][:150], s["logm"][:150], 0.05, J, prior="volume", cosmo=COS)
    np.testing.assert_allclose(g["weight"][:150], h["weight"], rtol=1e-9)
    flat = _alternatives(s, mass_function=lambda m: 7.0 + 0 * m)
    np.testing.assert_allclose(flat["weight"], _alternatives(s, mass_function=None)["weight"], rtol=1e-9)


def test_known_redshifts_keep_their_mass():
    """Spectra among the photometric redshifts, also with a share of outliers: one redshift, the class from the mass alone."""
    s = _sample(200, 4)
    s["s"][::2] = 0
    for o in ({}, dict(outlier=(0.05, 0.15), n=13)):
        a = _alternatives(s, **o)
        p = np.nansum(a["weight"] * a["p_low"], 1)
        np.testing.assert_allclose(p[::2], ndtr((10 - s["logm"][::2]) / 0.05), atol=1e-6)
        z = np.where(np.isfinite(a["weight"]), a["z"], s["zf"][:, None])
        assert np.abs(z[::2] - s["zf"][::2, None]).max() < 1e-9 and np.isfinite(a["weight"]).sum(1)[::2].max() <= 2
    b = popfit.redshift_alternatives(s["zf"], s["s"][:, 0], J, n=13, prior="volume", outlier=(0.05, 0.15), cosmo=COS)
    assert (np.isfinite(b["weight"]).sum(1)[::2] == 1).all() and np.isfinite(b["weight"]).sum(1)[1::2].min() > 5


def test_two_candidate_hosts_with_redshifts_of_their_own():
    s = _sample(120, 8)
    z, m, w = np.column_stack([s["zf"], s["zf"] + 0.05]), np.column_stack([s["logm"], 21 - s["logm"]]), np.tile([0.7, 0.3], (120, 1))
    z[::3, 1] = m[::3, 1] = np.nan                                # no second candidate
    w[::3] = [1.0, np.nan]
    one = lambda i, k=slice(None): popfit.photoz_alternatives(z[k, i], s["s"][k], m[k, i], 0.05, J, prior="volume", z_fit=s["zf"][k], cosmo=COS)          # noqa: E731
    a = popfit.merge_alternatives(dict(weight=w), [one(0), one(1)])
    assert np.allclose(np.nansum(a["weight"], 1), 1) and np.isnan(a["weight"][::3, 18:]).all() and np.allclose(np.nansum(a["weight"][1::3, 18:], 1), 0.3)
    k = np.isfinite(z[:, 1])
    np.testing.assert_allclose(one(1)["mu"][k], one(1, k)["mu"], rtol=1e-12)
    f = popfit.fit(*s["y"], s["cov"], alt=a, n_start=1, selection=None, depends=("brightness",))
    assert f["alt_posterior"].shape == (120, 36) and np.isfinite(f["nll"])


def test_what_cannot_be_right_is_refused():
    s = _sample(20, 6)
    for bad, text in ((dict(prior="?"), "state prior"), (dict(split=None), "n, 2"), (dict(mass_function="flat"), "mass_function"), (dict(mass_function=lambda m: 0 * m), "no probability")):
        with pytest.raises(ValueError, match=text):
            _alternatives(s, **bad)
    with pytest.raises(ValueError, match="log_mass is missing"):
        popfit.photoz_alternatives(s["zf"], 0.02, prior="volume")
    with pytest.raises(ValueError, match="z_mass"):
        g = np.linspace(0.1, 1, 50)
        popfit.photoz_alternatives(None, None, s["logm"], pdf=(g, np.ones((20, 50))), prior=None)


def test_fit_says_that_the_host_must_follow_the_redshift():
    s = _sample(400, 3)
    one, p = np.where(s["logm"] < 10, *s["s"].T[::-1]), ndtr((10 - s["logm"]) / 0.05)
    said = lambda f: any("same at every alternative distance" in q for q in f["notes"])                                 # noqa: E731
    assert said(popfit.fit(*s["y"], s["cov"], p_low=p, alt=popfit.redshift_alternatives(s["zf"], one, J, prior="volume", cosmo=COS), n_start=1))
    assert not said(popfit.fit(*s["y"], s["cov"], alt=_alternatives(s), n_start=1))
    assert not said(popfit.fit(*s["y"], s["cov"], COS.mu(s["zf"]), p_low=p, n_start=1))


# ------------------------------------------------------------------ tabulated probabilities
def _pdf(m, seed=0):
    grid, z = np.linspace(0.05, 1.0, 400), np.random.default_rng(seed).uniform(0.2, 0.8, m)
    return grid, np.exp(-0.5 * ((grid[None] - z[:, None]) / 0.03) ** 2), z


def test_pdf_for_more_than_one_block():
    grid, p, z = _pdf(2001)
    a, b = (popfit.redshift_alternatives(None, None, J, n=5, prior=None, pdf=(grid, p[k]), z_fit=z[k]) for k in (slice(None), slice(2000, None)))
    for k in ("weight", "mu", "z"):
        np.testing.assert_allclose(a[k][2000:], b[k], rtol=1e-12)
    assert np.abs((a["weight"] * a["z"]).sum(1) - z).max() < 2e-3


def test_pdf_with_narrow_support_is_accepted_by_fit():
    """A probability cut to two grid points leaves pieces without spread.  Their variance must be zero, not -1e-20, which fit refuses."""
    grid = np.arange(0.012, 1.2, 0.002)
    p = np.exp(-0.5 * ((grid - 0.5) / 0.06) ** 2) * (np.abs(grid - 0.47) < 0.004)
    a = popfit.redshift_alternatives(None, None, (0.3, 2.0, -1.3), n=9, prior=None, pdf=(grid, p[None]), z_fit=np.array([0.5]))
    assert np.nanmin([a["cov_add"][0, :, i, i] for i in range(3)]) >= 0
    popfit._Data(np.array([22.0]), np.array([0.1]), np.array([0.02]), np.diag([0.01, 0.1, 0.001])[None], alt=a)


# ------------------------------------------------------------------ an error scale beside a population that widens
def _errors(n, seed, widen, follow=True):
    rng = np.random.default_rng(seed)
    z = rng.uniform(0.1, 0.9, n)
    mu, h = 5 * np.log10(z * (1 + 0.6 * z)) + 43.2, (rng.random(n) < 0.4).astype(float)
    x, u, E = rng.normal(-0.4 + 0.6 * h, 0.9 * (0.75 + 0.5 * z if widen else 1.0)), rng.normal(-0.06, 0.045, n), 0.1 * rng.exponential(1.0, n)
    mB = -19.3 + mu + 0.04 * h - 0.15 * x + 2.3 * u + 3.1 * E + rng.normal(0, 0.1, n)
    s = 0.02 * 10 ** (0.4 * ((mu if follow else rng.permutation(mu)) - 42.0))
    sd = np.array([np.hypot(0.02, 0.3 * s), np.hypot(0.1, 6 * s), np.hypot(0.015, 0.35 * s)])
    cov = np.zeros((n, 3, 3))
    cov[:, [0, 1, 2], [0, 1, 2]] = (sd ** 2).T
    y = np.array([mB, x, u + E]) + sd * rng.normal(size=(3, n))
    return dict(mB=y[0], x1=y[1], c=y[2], cov=cov, mu=mu, p_low=h)


def test_error_scale_beside_a_population_that_widens():
    """The errors are right, the scale comes out above 1, and notes say why.  Null: errors that do not follow the distance."""
    f, g = (popfit.fit(**_errors(3000, 0, *k), fit_errors="all", n_start=1) for k in ((True,), (False, False)))
    said = [any("follow the distance" in q for q in r["notes"]) for r in (f, g)]
    assert f["params"]["err_scale"] > 1.05 and said == [True, False] and abs(g["params"]["err_scale"] - 1) < 4 * g["err"]["err_scale"]
