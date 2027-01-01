"""SYNTHETIC. Emission infill and shared pixels in the central aperture."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sncandler import dossier, hostcard, hostsed, hostspec as H, hostspectra as HS


def spectrum():
    x = np.arange(3800., 4350., .85)
    f = 2. + .15 * np.tanh((x - 4000.) / 28.) - .4 * np.exp(-.5 * ((x - 4102.) / 3.)**2)
    var = (.03 + .01 * np.sin(x / 13.))**2
    var[0] = f[0] = np.nan
    return x, f, var


def lines(alpha=55., beta=12.):
    labels = ["Halpha", "Hbeta", "NII6584"]
    v = np.array([[.36, -.045, 0.], [-.045, .09, 0.], [0., 0., np.nan]])
    a = pd.DataFrame(dict(flux=[alpha, beta, np.nan], err=np.sqrt(np.diag(v)), det=[True, True, False]), index=labels)
    c = pd.DataFrame(v, index=labels, columns=labels)
    return a, c, H.balmer_ebv(a, c)


@pytest.mark.parametrize("smoothed", [True, False])
def test_continuum_derivative(smoothed):
    x, f, v = spectrum()
    op = H.smoothing_operator(x, 1.5, 3.) if smoothed else None
    r = H.lick(x, f, v, op=op, return_gradient=True)
    g = r["cont_grad"]
    assert not g[0]
    shift = np.random.default_rng(12).normal(size=len(x))
    y = H.lick(x, f + .001 * shift, v, op=op)
    assert y["cont"] == pytest.approx(r["cont"] + .001 * g @ shift, abs=2.e-12)
    assert "cont_grad" not in y


@pytest.mark.parametrize("alpha", [55., 21., np.nan])
def test_joint_infill_variance(alpha):
    x, f, var = spectrum()
    indices = HS._indices(x, f, var, np.isfinite(f))
    a, c, e = lines(alpha)
    result, err, cov, infill = HS._hdelta_measurement(indices, var, a, c, e)
    assert infill > 0. and result == pytest.approx(indices["HdA"]["value"] + infill)

    # Differentiate the complete correction with fixed emission detections.
    # The two line fluxes share noise. The continuum also enters HdA itself.
    def corrected(pixels, alpha, beta):
        h = H.lick(x, pixels, var)
        ebv = lines(alpha, beta)[2]["ebv"]
        return h["value"] + H.hdelta_infill(beta, ebv if np.isfinite(ebv) else 0., h["cont"])

    delta = 1.e-5
    def perturbed(da, db):
        return corrected(f, alpha + da * delta, 12. + db * delta)

    line_grad = np.array([perturbed(1., 0.) - perturbed(-1., 0.), perturbed(0., 1.) - perturbed(0., -1.)]) / (2. * delta)
    line_var = line_grad @ c.to_numpy()[:2, :2] @ line_grad
    grad = np.zeros(len(x))
    for j in np.flatnonzero((x >= 4038.) & (x < 4165.)):
        d = np.zeros(len(f))
        d[j] = delta
        grad[j] = (corrected(f + d, alpha, 12.) - corrected(f - d, alpha, 12.)) / (2. * delta)
    assert err**2 == pytest.approx(line_var + np.nansum(grad**2 * var), rel=5.e-8)
    expected = np.nansum(grad * var * indices["Dn4000"]["grad"])
    assert abs(expected) > 0.
    assert cov == pytest.approx(expected, rel=5.e-8)


def test_hbeta_gap_and_missing_index():
    x, f, v = spectrum()
    a, c, e = lines()
    a.at["Hbeta", "det"] = False
    for good in (np.isfinite(f), x > 3990., x < 4100.):
        idx = HS._indices(x, f, v, good)
        value, err, cov, infill = HS._hdelta_measurement(idx, v, a, c, e)
        assert infill is None
        np.testing.assert_allclose([value, err], [idx["HdA"]["value"], idx["HdA"]["err"]])
        assert np.isfinite(cov) == ("grad" in idx["HdA"] and "grad" in idx["Dn4000"])


def fibre_row(**extra):
    row = dict(dn4000_raw=1.7, dn4000_raw_err=.05, hda_raw=2.1, hda_raw_err=.4, mgfe_raw=2.5, mgfe_raw_err=.25,
               dn4000_hda_raw_cov=-.002, hda_infill_status="corrected", sigma_star=130., z=.05)
    return pd.Series({**row, **extra})


@pytest.fixture
def central(monkeypatch):
    fp = SimpleNamespace(table=pd.DataFrame(dict(band=["sdss_r"], flux=[30.], status=["ok"])))
    monkeypatch.setattr(hostsed, "fibre_photometry", lambda *args: fp)
    calls = []

    def capture(*args, **kw):
        calls.append(kw)
        return dict(log_age_lw_p50=.6, log_age_lw_p16=.3, log_age_lw_p84=.8)

    monkeypatch.setattr(hostsed, "fit", capture)

    def run(row):
        d = dossier.Dossier("SYNTHETIC")
        hostcard._fibre(d, SimpleNamespace(ra=10., dec=20.), row, .05, .05)
        return calls, d

    return run


def test_card_uses_shared_measurement(central):
    calls, d = central(fibre_row())
    fit, = calls
    assert list(fit["indices"]) == ["Dn4000", "HdA", "MgFe"]
    a = fit["index_cov"]
    assert list(a) == list(a.index) == list(fit["indices"])
    assert a.loc["Dn4000", "HdA"] == -.002
    np.testing.assert_allclose(np.diag(a), [.05**2, .4**2, .25**2])
    assert d.get("hostspec_log_age_lw_fibre") == .6
    assert "host_logm" not in d.values


@pytest.mark.parametrize("change", [
    dict(hda_flag="bad"), dict(hda_raw_flag="bad"), dict(hda_raw_err=0.), dict(hda_raw_err=-1.),
    dict(hda_infill_status="unconstrained"), dict(hda_infill_status="unreliable"),
])
def test_card_keeps_only_usable_indices(central, change):
    calls, _ = central(fibre_row(**change))
    fit, = calls
    assert list(fit["indices"]) == ["Dn4000", "MgFe"]
    assert fit.get("index_cov") is None


def test_card_does_not_count_unusable_indices(central):
    calls, d = central(fibre_row(hda_infill_status="unconstrained", mgfe_raw_err=0.))
    assert not calls
    assert "hostspec_log_age_lw_fibre" not in d.values


def test_card_legacy_diagonal_and_bad_dispersion(central):
    row = fibre_row(sigma_star_flag="bad").drop(["dn4000_hda_raw_cov", "hda_infill_status"])
    calls, _ = central(row)
    fit, = calls
    assert fit.get("index_cov") is None
    assert fit["sigma_kms"] is None

@pytest.mark.parametrize("status", ["upper_limit", "missing", "incompatible"])
def test_metal_without_a_two_sided_interval_is_not_an_age_detection(central, status):
    calls, _ = central(fibre_row(mgfe_raw_status=status, mgfe_raw_upper95=4.1))
    fit, = calls
    assert list(fit["indices"]) == ["Dn4000", "HdA"]
    assert fit["index_cov"].shape == (2, 2)


def metal(identifier, status="upper_limit", **kw):
    return dict(survey="SYNTHETIC", id=identifier, **{**dict(
        represents="centre", snr_per_A=12., aperture_arcsec=1.5,
        mgfe=.4, mgfe_err=.2, mgfe_raw=.3, mgfe_raw_err=.1,
        mgfe_raw_status=status, mgfe_raw_upper95=1.5,
        dn4000=1.7, dn4000_err=.08), **kw})


@pytest.mark.parametrize("q", ["mgfe", "mgfe_raw"])
def test_combined_metal_omits_censored_readings_only_for_metal(q):
    a = metal("one")
    b = metal("two", "two_sided", mgfe=2., mgfe_raw=1.9)
    for rows in ([a, b], [b, a]):
        m = HS.combine(pd.DataFrame(rows), quantities=(q, "dn4000")).set_index("quantity")
        assert m.at[q, "used"] == ["SYNTHETIC:two"] and m.at[q, "value"] == pytest.approx(b[q])
        assert "upper_limit" in m.at[q, "left_out"][0]
        assert m.at["dn4000", "n"] == 2


def test_metal_upper_limit_is_regional_and_preserves_other_apertures():
    rows = [metal("one", snr_per_A=15., mgfe_raw_upper95=1.8),
            metal("two", snr_per_A=12., aperture_arcsec=.75, mgfe_raw_upper95=1.2),
            metal("off", represents="off-centre", mgfe_raw_upper95=2.3),
            metal("outside", "incompatible", represents="supernova site"),
            metal("bad", mgfe_raw_flag="bad", represents="whole galaxy")]
    t = pd.DataFrame(rows)
    m = HS.combine(t, quantities=("mgfe",))
    assert not m.n.any()
    d = dossier.Dossier("SYNTHETIC")
    hostcard._combined_values(d, m, t, .05)
    assert d.get("hostspec_mgfe_raw_upper95") == 1.8
    assert d.get("hostspec_mgfe_raw_upper95_off") == 2.3
    centre = [r for r in d.get("hostspec_mgfe_raw_limits") if r["region"] == "centre"]
    assert {(r["aperture_arcsec"], r["upper95"]) for r in centre} == {(1.5, 1.8), (.75, 1.2)}
    assert "hostspec_mgfe" not in d.values and "hostspec_mgfe_raw_upper95_site" not in d.values
    assert "hostspec_mgfe_raw_upper95_whole" not in d.values


def test_detected_metal_wins_over_limit_and_old_rows_keep_values():
    rows = [metal("one"), metal("old", mgfe=2.4)]
    del rows[1]["mgfe_raw_status"]
    t = pd.DataFrame(rows)
    m = HS.combine(t, quantities=("mgfe",))
    d = dossier.Dossier("SYNTHETIC")
    hostcard._combined_values(d, m, t, .05)
    assert d.get("hostspec_mgfe") == pytest.approx(2.4)
    assert "hostspec_mgfe_raw_upper95" not in d.values


def test_censored_coadd_leaves_good_epochs():
    t = pd.DataFrame([metal("coadd"), metal("one", "two_sided", coadd_id="coadd"),
                      metal("two", "two_sided", coadd_id="coadd")])
    r = HS.combine(t, quantities=("mgfe",)).iloc[0]
    assert r.n == 2 and sorted(r.used) == ["SYNTHETIC:one", "SYNTHETIC:two"]
