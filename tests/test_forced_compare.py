"""SYNTHETIC same-pixel model comparisons and sensitivity to neighbouring light."""
from itertools import product

import numpy as np
import pytest
from scipy.signal import convolve2d

from sncandler import forced


def setup():
    y, x = np.mgrid[-3:4, -4:5]
    def p(u, w):
        g = np.exp(-.5*((x-u)**2+(y+.2*u)**2)/w**2)
        return g/(2*np.pi*w*w)
    a = np.stack([p(.3, 1.1), p(-2., .83)])
    b = np.stack([p(.1, 1.2), p(2., .91), p(-1.9, .91)])
    z = np.stack([np.ones(x.shape), x, y])
    f = 3.5*a[0] + 18.*a[1] + .8 + x*.17 + y*.08
    iv = 3.3 + x*.25 + y*.05
    mask = (x == -1) & (y >= 2)
    return f, iv, a, b, z, mask


def weights():
    return {"host": ([1., 0.], [1., 0., 0.]), "total": ([1., 1.], [1., 1., 1.]),
            "difference": ([.7, -1.3], [.9, -1.2, 0.])}


def test_same_pixel_covariance_via_explicit_weighted_normal_equations():
    f, iv, a, b, z, mask = setup()
    f[0, 0] = np.nan
    iv[0, 1] = 0.
    ok = np.isfinite(f) & (iv > 0) & ~mask
    w = iv[ok]
    c = weights()
    ans = forced.compare(f, iv, a, b, c, sky="plane", mask=mask)
    assert tuple(ans["names"]) == tuple(c)
    maps = []
    for i, models in enumerate((a, b)):
        m = np.concatenate([models, z])[:, ok]
        inv = np.linalg.solve((m*w)@m.T, m*w)
        maps.append(np.array([q[i] for q in c.values()]) @ inv[:len(models)])
    d = maps[1] - maps[0]
    expected = (d/w) @ d.T
    np.testing.assert_allclose(ans["delta_cov"], expected, atol=1.e-11)
    for i, name in enumerate(c):
        item = ans["contrasts"][name]
        assert item["identifiable"]
        assert item["delta"] == pytest.approx(d[i]@f[ok])
        assert item["err"]**2 == pytest.approx(expected[i, i])
        assert item["cov"] == pytest.approx((maps[1][i]/w)@maps[0][i])
        np.testing.assert_allclose(item["per_before"], d[i] @ a[:, ok].T, atol=1.e-12)
        np.testing.assert_allclose(item["per_after"], d[i] @ b[:, ok].T, atol=1.e-12)
        assert item["per_before"]@[3.5, 18.] == pytest.approx(item["delta"])
        assert ans["after"]["contrasts"][name]["flux"]-ans["before"]["contrasts"][name]["flux"] == pytest.approx(item["delta"])


def test_kernel_and_edges_via_basis_injection():
    f, iv, a, b, _, mask = setup()
    iv[2, 2] = 0.
    mask[0, -1] = True
    kernel = np.array([[-.08, .1, 0.], [.3, .9, .01], [0., 0., .2]])
    c = weights()
    out = forced.compare(f, iv, a, b, c, mask=mask, noise_kernel=kernel)
    buf = np.zeros(np.add(f.shape, np.subtract(kernel.shape, 1)))
    dst = []
    for i, j in product(*map(range, buf.shape)):
        buf[i, j] = 1.
        noise = convolve2d(buf, kernel, mode="valid") / np.sqrt(np.where(iv > 0., iv, 1.))
        buf[i, j] = 0.
        u = forced.solve(noise, iv, a, mask=mask)["flux"]
        v = forced.solve(noise, iv, b, mask=mask)["flux"]
        dst.append([wb@v-wa@u for wa, wb in c.values()])
    dst = np.array(dst)
    np.testing.assert_allclose(out["delta_cov"], dst.T@dst, rtol=1.e-11, atol=1.e-12)
    for i, (name, q) in enumerate(out["contrasts"].items()):
        assert q["err"] == pytest.approx(np.linalg.norm(dst[:, i]))
        var = sum(out[arm]["contrasts"][name]["err"]**2 for arm in ("before", "after"))
        assert q["err"]**2 == pytest.approx(var-2*q["cov"])


@pytest.mark.parametrize("sky", [None, "constant", "plane"])
def test_identical_fits_cancel_exactly(sky):
    f, iv, a, _, _, mask = setup()
    c = {"host": ([1., 0.], [1., 0.])}
    out = forced.compare(f, iv, a, a, c, sky=sky, mask=mask)
    q = out["contrasts"]["host"]
    assert q["delta"] == q["err"] == 0.
    assert q["cov"] > 0.
    assert q["identifiable"]
    np.testing.assert_array_equal(q["per_before"], np.zeros(2))
    np.testing.assert_array_equal(out["delta_cov"], [[0.]])


def test_rank_deficient_individual_does_not_cancel_total():
    f, iv, a, _, _, mask = setup()
    b = np.stack([a[0], a[0], a[1]])
    c = {"host": ([1., 0.], [1., 0., 0.]), "core": ([1., 0.], [1., 1., 0.]),
         "outer": ([0., 1.], [0., 0., 1.])}
    out = forced.compare(f, iv, a, b, c, sky="plane", mask=mask)
    h = out["contrasts"]["host"]
    assert not h["identifiable"]
    for k in ("delta", "err", "cov", "per_before", "per_after"):
        assert np.isnan(h[k]).all()
    cov = out["delta_cov"]
    assert np.isnan(cov[0]).all() and np.isnan(cov[:, 0]).all()
    assert np.isfinite(cov[1:, 1:]).all()
    for name in ("core", "outer"):
        q = out["contrasts"][name]
        assert q["identifiable"] and abs(q["delta"]) < 1.e-10
        assert q["err"] < 1.e-10


def test_difference_changes_sign_on_interchange():
    f, iv, a, b, _, mask = setup()
    c = weights()
    rev = {k: (y, x) for k, (x, y) in c.items()}
    one = forced.compare(f, iv, a, b, c, mask=mask)
    two = forced.compare(f, iv, b, a, rev, mask=mask)
    np.testing.assert_allclose(one["delta_cov"], two["delta_cov"])
    for name in c:
        r, s = one["contrasts"][name], two["contrasts"][name]
        assert r["delta"] == pytest.approx(-s["delta"])
        np.testing.assert_allclose(r["per_before"], -s["per_after"])


@pytest.mark.parametrize("bad", [None, 2, {}, ["x"], {"h": None}, {"h": (1, 2)}, {"h": ([1., 0.],)},
                                 {"h": ([0, 0], [1, 0, 0])}, {"h": ([0, 1], [1, 0])},
                                 {"h": ([1, 0], [np.nan, 0, 1])}, {"h": ([1, 0], np.ma.masked_equal([1, 0, 1], 1))}])
def test_require_explicit_pairs(bad):
    f, iv, a, b, _, _ = setup()
    with pytest.raises(ValueError):
        forced.compare(f, iv, a, b, bad)

def test_bright_neighbour_leakage_and_shared_pixel_error():
    from sncandler import morph
    psf = morph.moffat_psf(2.3, half=12)
    sources = [(18.2, 19.5, 1.1, 1., .68, .3), (20.6, 19.1)]
    before = forced.templates((41, 41), psf, sources)
    after = forced.templates((41, 41), morph.scale_psf(psf, 1.01), sources)
    v = np.ones((41, 41)) * 4.
    truth = np.array([10., 100.])
    f = np.einsum("i,ijk->jk", truth, after) + .3
    c = {"host": ([1., 0.], [1., 0.]), "group": ([1., 1.], [1., 1.])}
    out = forced.compare(f, v, before, after, c)
    h, g = (out["contrasts"][k] for k in c)
    np.testing.assert_allclose(out["after"]["flux"], truth, atol=1.e-10)
    assert h["delta"] == pytest.approx(truth@h["per_after"])
    assert h["err"] < out["before"]["err"][0] / 10
    assert abs(h["per_after"][1]*truth[1]) > abs(h["per_after"][0]*truth[0])
    assert g["delta"] == pytest.approx(truth@g["per_after"])
