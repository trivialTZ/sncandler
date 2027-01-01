"""Stellar synthetic photometry, independent of the template library and redshift fits."""
import numpy as np
import pytest
from scipy.integrate import quad

from sncandler import hostsed as H


def grid(lam):
    g = H.SSPGrid.__new__(H.SSPGrid)
    g.lam = np.asarray(lam, dtype=float)
    g.dlnlam = np.mean(np.diff(np.log(g.lam)))
    return g


def reference(x, f, w, r):
    # Split at every kink. Scalar adaptive quadrature uses neither pixel centres nor stored weights.
    knots = x[(x > w[0]) & (x < w[-1])]
    knots = np.union1d(knots, w[1:-1])
    def integrate(fn):
        return quad(lambda l: np.interp(l, w, r) * fn(l) / l, w[0], w[-1], points=knots, epsabs=1e-14)[0]
    return integrate(lambda l: np.interp(l, x, f)) / integrate(lambda l: 1)


@pytest.mark.parametrize("offset", [0, .01, .5, .99, 1])
@pytest.mark.parametrize("z", [0., .042, 1.71])
def test_narrow_band_at_arbitrary_phase(offset, z):
    g = grid(np.geomspace(3900, 6200, 94))
    x = g.lam * (1 + z)
    w = x[33] + (x[34] - x[33]) * (offset + np.array([-.1, .0, .14]))
    r = np.array([0., .7, 0.])
    a = g._weights((w, r), z)
    assert np.min(a) >= 0
    assert a.sum() == pytest.approx(1., abs=2e-15)
    f = np.arange(x.size) % 4
    assert f @ a == pytest.approx(reference(x, f, w, r), abs=2e-12)


def test_irregular_spectrum_sharp_filter_edges_and_response_scaling():
    g = grid([970, 1070, 1071, 1109, 2030, 3522, 3860, 4500, 5166])
    w = np.array([999., 1071., 1074., 1290., 1989., 2649., 2650., 2888., 3970., 4300.])
    r = np.array([1., .1, .2, .05, 1., .95, 0., 0., .75, .1])
    f = np.array([.3, 8., -1., 2., 1., -.3, 1.1, 7., 9.])
    expected = reference(g.lam, f, w, r)
    for scale in (.0005, 1., 1.e12):
        a = g._weights((w, r * scale), 0)
        assert f @ a == pytest.approx(expected, abs=3e-13)
        assert a[-1] == 0


@pytest.fixture
def custom(monkeypatch):
    monkeypatch.setattr(H, "_ADDED", {})
    monkeypatch.setattr(H, "BANDS", H.BANDS.copy())
    def install(w, r=(0, 1, 0)):
        return H.add_band("custom", w, r, unit="Angstrom")
    return install


def test_filter_wings_count_but_zero_padding_does_not(custom):
    g = grid([2000, 2010, 2020, 2030, 2040])
    for w in ([1995, 2020, 2040], [2000, 2020, 2041]):
        custom(w)
        assert not g.covers("custom", 0)
        with pytest.raises(ValueError, match="unsupported"):
            g.band_matrix(["custom"], 0)
    custom([1990, 2000, 2020, 2040, 2050], [0, 0, 1, 0, 0])
    assert g.covers("custom", 0)
    assert not g.covers("custom", .001)
    assert g.covers("custom", 0)  # same name reused after replacing the curve


@pytest.mark.parametrize("start", [-500., 0.])
def test_filter_requires_positive_wavelengths(custom, start):
    with pytest.raises(ValueError, match="positive"):
        custom([start, 2000, 3000])
    assert "custom" not in H.BANDS


def test_pivot_uses_same_response_interpolation(custom):
    w = np.array([1350., 1975., 4200., 5200.])
    r = np.array([0., .9, .4, 0.])
    band = custom(w, r)
    top, bot = [quad(lambda l: np.interp(l, w, r) * l**p, w[0], w[-1], points=w[1:-1])[0] for p in (1, -1)]
    assert band.lam_um == pytest.approx(np.sqrt(top / bot) * 1e-4, rel=2.e-13)


def test_flat_spectrum_in_all_shipped_stellar_bands():
    g = H.grid()
    for band, b in H.BANDS.items():
        if band in ("wise_w3", "wise_w4"):
            assert not g.covers(band, 0.)
            continue
        w, r = g.filter(b.filt)
        for z in (0., .003, .167, 1., 2.5):
            if g.covers(band, z):
                a = g._weights((w, r), z)
                assert a.min() >= 0
                assert a.sum() == pytest.approx(1., abs=2e-15), (band, z)
