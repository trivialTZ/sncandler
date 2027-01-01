"""SYNTHETIC native spectra, unresolved lines and opt-in projected templates."""
import hashlib
import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from sncandler import hostsed as H, query, sedgrids as S
from test_sedgrids import synthetic_raw


def test_projection_conserves_integral_and_first_moment_of_a_narrow_feature():
    from sncandler import _projection as P
    lam = np.array([3450., 3490., 3999., 4000., 4003., 4100., 4900.])
    coarse = np.array([3490., 3840., 4030., 4090., 4350.])
    p = P.matrix(lam, coarse)
    assert p.shape == (len(coarse), len(lam))
    assert p.min() >= 0
    np.testing.assert_allclose(p @ np.ones(len(lam)), 1., atol=1.e-14, rtol=0.)
    line = np.zeros_like(lam)
    line[3] = 7.
    projected = p @ line
    # Triangle area 14. First moment uses the exact centroid, not
    # trapezoids of the quadratic product or the peak wavelength.
    masses = projected * P.widths(coarse)
    assert masses.sum() == pytest.approx(14., rel=2.e-14)
    assert masses @ coarse == pytest.approx(14.*(3999.+4000.+4003.)/3., rel=2.e-14)
    assert np.count_nonzero(projected) == 2


def test_augmented_axis_handles_near_coincident_knots_and_unordered_lines():
    from sncandler import _projection as P
    x = np.array([1000., 1900., 2000., 2010., 3100., 4000.])
    lines = np.array([3999.999, 2010.00001, 2000.000003, 900., 2000., 4300.])
    w = P.nodes(x, lines)
    assert np.all(np.diff(w) > 0.)
    np.testing.assert_array_equal(w[[0, -1]], x[[0, -1]])
    included = np.sort(lines[(lines > x[0]) & (lines < x[-1])])
    j = np.searchsorted(w, included)
    np.testing.assert_array_equal(w[j], included)
    np.testing.assert_allclose(w[j+1] - included, included - w[j-1], atol=1.e-12, rtol=0.)
    assert np.all(np.diff(j) >= 3)


@pytest.mark.parametrize("error", ["covered", "sorted", "finite", "positive"])
def test_projected_knots_are_validated(error):
    from sncandler import _projection as P
    x = np.array([1000., 1900., 2000., 2010., 3100., 4000.])
    n = x.copy()
    n[0] = {"covered":1001., "sorted":1900., "finite":np.nan, "positive":0.}[error]
    with pytest.raises(ValueError):
        P.matrix(n, x)


@pytest.fixture(scope="module")
def small_wheel(tmp_path_factory):
    blob = synthetic_raw(hi=65000.)
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, mode="w", compression=zipfile.ZIP_DEFLATED) as f:
        for k, v in blob.items():
            f.writestr(S.INSIDE+k, v)
    p = tmp_path_factory.mktemp("raw") / "source.whl"
    p.write_bytes(stream.getvalue())
    return p, {k:hashlib.sha256(v).hexdigest() for k,v in blob.items()}


@pytest.fixture
def wheel(monkeypatch, small_wheel):
    p, checks = small_wheel
    monkeypatch.setattr(S, "WHEEL", ("test", hashlib.sha256(p.read_bytes()).hexdigest()))
    monkeypatch.setattr(S, "GRID_SHA", checks.copy())
    return p


@pytest.fixture
def path(tmp_path, wheel):
    return S.build_projected(tmp_path, wheel=wheel)


def test_only_verified_sources_and_explicit_downloads(monkeypatch, tmp_path, wheel):
    monkeypatch.setattr(S, "_installed_grids", lambda: None)
    monkeypatch.setattr(S, "_get", lambda *a: pytest.fail("unexpected network access"))
    for allow in [False, True]:
        with pytest.raises(S.Missing, match="wheel"):
            S.build_projected(tmp_path, download=allow)
    other = tmp_path / "other.whl"
    other.write_bytes(b"unknown")
    with pytest.raises(ValueError, match="checksum"):
        S.build_projected(tmp_path, wheel=other)
    monkeypatch.setitem(S.GRID_SHA, S.STARS, "bad")
    with pytest.raises(ValueError, match="checksum"):
        S.build_projected(tmp_path, wheel=wheel)
    assert not list(tmp_path.glob("*.npz"))


def test_two_resolutions_stay_separate_from_the_default(tmp_path, wheel, path):
    q = S.build_projected(tmp_path, wheel=wheel, resolution=800)
    assert path != q and not (tmp_path / S.SSP).exists()
    g = H.projected_grid(path)
    assert H.projected_grid(path) is g
    assert g.meta["resolution"] == 400 and H.projected_grid(q).meta["resolution"] == 800
    assert len(g.lam) < len(H.projected_grid(q).lam)
    with pytest.raises(query.SourceDown, match="invalid ssp"):
        H.grid(path)
    with pytest.raises(query.SourceDown, match="projected"):
        H.projected_grid(S.path("ssp"))
    with pytest.raises(ValueError, match="resolution"):
        S.build_projected(tmp_path, wheel=wheel, resolution=150)


@pytest.mark.parametrize("problem", ["axis", "line", "source", "shape", "nonfinite", "negative", "revision"])
def test_misaligned_and_incompatible_rebuilds_are_rejected(problem, path):
    import json
    before = H.projected_grid(path)
    with np.load(path, allow_pickle=False) as f:
        a = dict(f)
    if problem == "axis":
        a["lam"][100] += .0001
    elif problem == "line":
        a["line_power"] *= 1.1
    elif problem == "source":
        a["line_list"][0] += 1
    elif problem == "shape":
        a["line_power"] = a["line_power"][:, :, :0]
    elif problem == "negative":
        a["stellar"][0, 0, 1] = -1.
    elif problem == "nonfinite":
        a["nebular"][0, 0, 1] = np.nan
    else:
        a["meta"] = json.dumps(dict(json.loads(str(a["meta"])), resolution=800))
    np.savez_compressed(path, **a)
    with pytest.raises(query.SourceDown, match="projected"):
        H.projected_grid(path)
    assert before.meta["resolution"] == 400


def test_flux_conservation_for_continuum_and_line_in_the_partial_age_bin(path):
    g = H.projected_grid(path, gas="cloudy")
    stars = H.projected_grid(path, gas="off")
    scaled = H.projected_grid(path, gas="sdss")
    # At ages 0 and 10 the nebular continua are 0 and 10.
    partial = (1.e7 - g.edges[10])/(g.edges[11]-g.edges[10])
    w = g.lam * g.dlnlam
    assert w.sum() == pytest.approx(g.lam[-1]-g.lam[0], rel=1.e-13)
    for i, factor in [(0, 1.), (10, partial)]:
        excess = g.ssp[0, i] - stars.ssp[0, i] - i * factor
        j = np.searchsorted(g.lam, 5000.)
        assert excess[j] * w[j] == pytest.approx(5.*factor, rel=1.e-6)
        assert excess @ w == pytest.approx(5.*factor, abs=.04)
        assert g.lam[excess.argmax()] == 5000.
        assert np.allclose(stars.ssp[0, i], stars.ssp[0, i, 0], rtol=1.e-6)
    assert np.all(g.ssp[:, ~g.young] == stars.ssp[:, ~stars.young])
    m = np.eye(len(g.age))[[0, 10]]
    ew = g.line_ew(m, 0.)
    assert ew["oiii"][0] == pytest.approx(5./stars.ssp[4, 0, 0], rel=1.e-6)
    assert ew["oiii"][1] == pytest.approx(5.*partial/(stars.ssp[4, 10, 0]+10.*partial), rel=1.e-6)
    assert all((v==0.).all() for k,v in ew.items() if k!="oiii")
    assert scaled.line_ew(m[:1], 0.)["oiii"][0] == pytest.approx(ew["oiii"][0] * H.GAS_SDSS["oiii"], rel=1.e-6)


@pytest.mark.parametrize("z", [.02, .37, 1.07])
def test_unresolved_line_photon_integral_at_actual_wavelength(path, z):
    from scipy.integrate import quad
    g = H.projected_grid(path, gas="cloudy")
    st = H.projected_grid(path, gas="off")
    x0 = 5000. * (1.+z)
    w = x0 + np.array([-100., -4., 4., 80.])
    r = np.array([0., .2, 1., 0.])
    norm = quad(lambda x: np.interp(x, w, r)/x, w[0], w[-1], points=w[1:-1])[0]
    a = g._weights((w,r),z)
    measured = (g.ssp[4,0] - st.ssp[4,0]) @ (a*g.lam**2)
    assert measured == pytest.approx(5000. * 5. * .6 / norm, rel=2.e-7)


@pytest.mark.parametrize("shared", [True, False])
def test_fit_and_model_use_the_same_grid_and_distinct_provenance(path, shared):
    g = H.projected_grid(path, gas="cloudy")
    names = ["decam_g","decam_r","decam_i","decam_z","wise_w1"]
    z = .04
    tau = .5
    spec = H.GridSpec(logz=(0.,), av=(.3,), log_tau=(np.log10(tau),), dlog_age=10., min_age_gyr=.6)
    mass = H.delayed_bins([spec.min_age_gyr], [tau], g.edges)[0] * 1.e10
    f, expected = H.model_photometry(names, z, z, mass, 0., .3, g=g)
    t = pd.DataFrame(dict(band=names, flux=f[0], err_total=.04*f[0], status="ok", fit=True))
    kw = dict(spec=spec, g=g, family="delayed", prior="flat", ir="off", n_draws=100, systematics=False, ml_check=False)
    o = H.fit(t, z, z, **kw)
    assert o["stellar_grid"] == "projected-v1-R400"
    assert o["gas"] == dict(g.gas)
    assert o["chi2_min"] < 1.e-8
    assert o["logm_p50"] == pytest.approx(expected[0], abs=.02)
    b = H.fit_pz(t, [z,z+.002], [.5,.5], z_cmb=[z,z+.002], discrete=True, same_fluxes=shared, **kw)
    assert b["stellar_grid"] == o["stellar_grid"]
    assert H.fit(t.iloc[:1], z, z, **kw)["stellar_grid"] == o["stellar_grid"]
    assert H.fit(t.iloc[:1], z, z)["stellar_grid"] == "standard-R200"
