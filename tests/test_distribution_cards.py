"""Synthetic host photo-z distributions and explicit object association, no archives."""

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from sncandler import dossier as d, hostcard as hc, hostsed as h, query as q

ID = (11010 << 42) | (771 << 22) | 885


def fake_card(requested=ID, measured=ID):
    card = d.Dossier("test")
    card.put("host_bands", ["decam_g"])
    card.extra["host_phot"] = h.Photometry(pd.DataFrame(), [], {}, dict(ls_id=measured))
    card.put("z_phot_ls_id", str(requested))
    card.put("host_ls_id", str(measured))
    return card


@pytest.mark.parametrize("grade", ["ok", "weak", "bad"])
def test_photo_z_card_separates_systematic_sensitivity(monkeypatch, grade):
    card = fake_card()
    card.extra["host_phot"].table = pd.DataFrame([dict(band="decam_g", flux=15., err_total=1., fit=True, status="ok")])
    fit = dict(n_z=3, logm_p50=9.75, grade_logm=grade, p_logm_above={10.: .12}, p_logm_above_sys={10.: .24})
    monkeypatch.setattr(h, "fit_pz", Mock(return_value=fit))
    hc.mass_photoz(card, .04, .02, .08)
    if grade == "bad":
        assert not any(k.startswith("host_p_logm_above_10") for k in card.values)
        assert "host_logm_pz_photometry_hash" not in card.values
    else:
        assert card.get("host_p_logm_above_10_pz") == .12
        assert card.get("host_logm_pz_photometry_hash") == h.photometry_hash(card.extra["host_phot"])
        assert "host_logm_photometry_hash" not in card.values
        assert card.row()["host_p_logm_above_10_pz_sys"] == .24
        assert "host_p_logm_above_10_sed" not in card.values


def test_candidates_take_both_probabilities_from_the_adopted_fit(monkeypatch, tmp_path):
    def build(name, **kw):
        card = d.Dossier(name)
        if name != "phot":
            card.put("host_logm", 9.94, .14)
            card.put("host_logm_grade", "bad" if name == "reject" else "ok")
            card.put("host_logm_scale", "hostsed" if name != "quick" else "taylor11")
            card.put("host_p_logm_above_10", .37)
            if name != "quick":
                card.put("host_p_logm_above_10_sed", .29)
                card.put("host_p_logm_above_10_sed_sys", .35)
        if name in ("phot", "both"):
            card.put("host_logm_pz", 10.21, .26)
            card.put("host_logm_pz_grade", "weak")
            card.put("host_p_logm_above_10_pz", .79)
            card.put("host_p_logm_above_10_pz_sys", .72)
        if name == "folded":
            card.put("host_folded", True)
        return card

    monkeypatch.setattr(d, "build", build)
    t = pd.DataFrame(dict(name=["both", "phot", "quick", "reject", "folded", "other"],
                          kind=["named"] * 5 + ["unseen"], ra=10., dec=20., z=.06))
    t.index = [0, 0, 2, 2, 3, 4]
    t["p_logm_above_10_sed"] = t["p_logm_above_10_sed_sys"] = .999
    a = hc.candidate_masses(t, tmp_path)
    assert a.index.equals(t.index)
    assert a.logm_from.tolist()[:3] == ["z", "photo-z", "z"]
    np.testing.assert_allclose(a.p_logm_above_10_sed, [.29, .79, *([np.nan]*4)], equal_nan=True)
    np.testing.assert_allclose(a.p_logm_above_10_sed_sys, [.35, .72, *([np.nan]*4)], equal_nan=True)
    pd.testing.assert_frame_equal(a, hc.candidate_masses(t, tmp_path))
    assert t.p_logm_above_10_sed.eq(.999).all()


def cdf_at(call, percentiles):
    _, z, density = call.args
    if call.kwargs.get("discrete"):
        p = density
    else:
        step = np.diff(z)
        p = density * (np.r_[step, 0.0] + np.r_[0.0, step])
    return np.array([p[z < v].sum() + 0.5 * p[z == v].sum() for v in percentiles]) / p.sum()


@pytest.mark.parametrize("lo,mid,hi", [(0.051, 0.055, 0.31), (0.11, 0.4, 0.45), (0.00081, 0.003, 0.015)])
def test_asymmetric_limits_specify_a_median_not_a_mode(monkeypatch, lo, mid, hi):
    fit = Mock(return_value={})
    monkeypatch.setattr(h, "fit_pz", fit)
    hc.mass_photoz(fake_card(), mid, lo, hi)
    assert fit.call_count == 1
    np.testing.assert_allclose(cdf_at(fit.call_args, [lo, mid, hi]), [0.025, 0.5, 0.975], atol=0.0003)
    assert fit.call_args.kwargs["same_fluxes"]


def test_keep_a_valid_inner_interval_from_the_pinned_profile(monkeypatch):
    def row(i, low, high):
        return dict(
            ls_id=ID + i,
            ra=10.0,
            dec=20.0,
            sep=0.4 * i,
            type="EXP",
            z_phot_median=0.1,
            z_phot_l95=0.04,
            z_phot_l68=low,
            z_phot_u68=high,
            z_phot_u95=0.35,
        )

    t = pd.DataFrame([row(0, 0.06, 0.24), row(1, 0.095, 0.15)])
    monkeypatch.setattr(q, "legacy_surveys", lambda *a, **k: t)
    hd = hc.given_host(10.0, 20.0, ls_id=ID + 1)
    card = fake_card(ID + 1, ID + 1)
    zp = d._photo_z(card, hd)
    assert card.get("z_phot_68") == [0.095, 0.15]
    assert card.get("z_phot_ls_id") == str(ID + 1)
    fit = Mock(return_value={})
    monkeypatch.setattr(h, "fit_pz", fit)
    hc.mass_photoz(card, *zp)
    np.testing.assert_allclose(cdf_at(fit.call_args, [0.04, 0.095, 0.1, 0.15, 0.35]), [0.025, 0.16, 0.5, 0.84, 0.975], atol=0.0003)
    t.loc[1, "z_phot_l68"] = -99.0
    c = d.Dossier("test")
    assert d._photo_z(c, hd) == zp and "z_phot_68" not in c.values
    t.loc[1, "z_phot_l95"] = -99.0
    assert d._photo_z(d.Dossier("test"), hd) is None


def test_resolved_host_has_only_its_own_quantiles(monkeypatch):
    hd = hc.given_host(10.0, 20.0)
    hd["klass"] = "firm"
    hst = hd["decision"].host
    hst.catalog, hst.source_id = "LS", ID + 1
    hst.zphot_lo, hst.zphot, hst.zphot_hi = 0.01, 0.04, 0.07
    t = pd.DataFrame(
        dict(
            ls_id=[ID, ID + 1],
            ra=[10.0, 10.0],
            dec=[20.0, 20.0],
            type="EXP",
            z_phot_l95=0.01,
            z_phot_median=0.04,
            z_phot_u95=0.07,
            z_phot_l68=[0.022, 0.034],
            z_phot_u68=[0.066, 0.049],
        )
    )
    hd["tables"]["ls"] = t
    c = d.Dossier("test")
    assert d._photo_z(c, hd) == (0.04, 0.01, 0.07)
    assert c.get("z_phot_68") == [0.034, 0.049]
    assert c.get("z_phot_ls_id") == str(ID + 1)
    t.loc[1, "z_phot_median"] = 0.042
    c = d.Dossier("test")
    d._photo_z(c, hd)
    assert "z_phot_68" not in c.values


def test_never_apply_neighbour_photo_z_or_fabricate_an_error(monkeypatch):
    fit = Mock(return_value={})
    monkeypatch.setattr(h, "fit_pz", fit)
    for c in (fake_card(ID, ID + 1), fake_card()):
        if c.get("host_ls_id") == str(ID):
            c.put("host_folded", True)
        hc.mass_photoz(c, 0.04, 0.025, 0.06)
        fit.assert_not_called()
        assert c.asked[-1]["status"] == d.NOT_ASKED
    for lo, hi in ((0.04, 0.05), (0.025, 0.04), (-99.0, 0.1), (0.01, 99.0), (0.042, 0.09)):
        card = fake_card()
        hc.mass_photoz(card, 0.04, lo, hi)
        fit.assert_not_called()


def test_nonpositive_lower_limit_keeps_catalogue_values_and_marks_conditional_fit(monkeypatch):
    t = pd.DataFrame(
        [
            dict(
                ls_id=ID,
                ra=10.0,
                dec=20.0,
                sep=0.01,
                type="EXP",
                z_phot_l95=-0.01,
                z_phot_median=0.025,
                z_phot_u95=0.06,
            )
        ]
    )
    monkeypatch.setattr(q, "legacy_surveys", lambda *a, **kw: t)
    card = fake_card()
    zp = d._photo_z(card, hc.given_host(10.0, 20.0, ls_id=ID))
    assert card.get("z_phot_95_catalogue") == [-0.01, 0.06]
    assert zp == (0.025, 0.0, 0.06)
    fake = Mock(
        return_value=dict(
            n_z=2,
            logm_p50=9.81,
            logm_p16=9.69,
            logm_p84=10.01,
            grade_logm="ok",
            z_weights=[0.7, 0.3],
            pz_unfit=0.012,
            pz_pruned=0.00017,
            p_logm_above={10.0: 0.18},
        )
    )
    monkeypatch.setattr(h, "fit_pz", fake)
    hc.mass_photoz(card, *zp)
    assert card.get("host_pz_quantiles") == [-0.01, 0.025, 0.06]
    assert card.get("host_logm_pz_grade") == "weak"
    assert card.get("host_pz_unfit") == 0.012 and card.get("host_pz_pruned") == 0.00017
    assert (fake.call_args.args[1] > 0).all()


def test_candidates_reject_contradictory_photometry_ids(tmp_path, monkeypatch):
    def build(name, **kw):
        card = d.Dossier(name)
        card.put("host_logm", 10.75, 0.2)
        card.put("host_ls_id", str(ID + 1))
        return card

    monkeypatch.setattr(d, "build", build)
    t = pd.DataFrame([dict(name="a", kind="named", ra=10.0, dec=20.0, z=0.08, catalog="LS", source_id=str(ID))])
    out = hc.candidate_masses(t, tmp_path)
    assert pd.isna(out.logm.iloc[0]) and "identity" in out.logm_from.iloc[0]


def test_public_queries_request_both_intervals(monkeypatch):
    t = pd.DataFrame(dict(release=[11010], brickid=[771], objid=[885], ls_id=[ID]))

    def tap(service, sql, cols, **kw):
        assert {"z_phot_l68", "z_phot_u68"} <= set(cols)
        return t.rename(columns={"ls_id": "ls_id_dr11"}).assign(z_phot_l68=0.01, z_phot_u68=0.08)

    monkeypatch.setattr(q, "tap", tap)
    assert q._legacy_photo_z(t).z_phot_l68.iloc[0] == 0.01


def test_candidate_summary_never_roundtrips_masses_through_csv(monkeypatch, tmp_path):
    def make(name, **kw):
        c = d.Dossier(name)
        c.put("host_logm", np.nextafter(10.0, np.inf), 0.07111)
        c.put("host_logm_grade", "ok")
        c.put("z", 0.0346)
        return c

    monkeypatch.setattr(d, "build", make)
    monkeypatch.setattr(pd, "read_csv", Mock(side_effect=AssertionError("CSV reread")))
    candidate = pd.DataFrame([dict(name="a", kind="named", ra=10.0, dec=2.0, z=0.0346)])
    out = hc.candidate_masses(candidate, tmp_path)
    assert out.logm.iloc[0] == np.nextafter(10.0, np.inf)
    assert out.logm_grade.iloc[0] == "ok" and (tmp_path / "summary.csv").is_file()
    pd.testing.assert_frame_equal(hc.candidate_masses(candidate, tmp_path), out)


@pytest.mark.parametrize("lower", [-0.006, 0.0, 0.004])
def test_signed_inner_limit_is_used_before_conditioning(monkeypatch, lower):
    from scipy.special import ndtr, ndtri

    t = pd.DataFrame(
        [
            dict(
                ls_id=ID,
                type="EXP",
                sep=0.01,
                ra=10.0,
                dec=20.0,
                z_phot_l95=-0.018,
                z_phot_l68=lower,
                z_phot_median=0.012,
                z_phot_u68=0.025,
                z_phot_u95=0.064,
            )
        ]
    )
    monkeypatch.setattr(q, "legacy_surveys", lambda *a, **kw: t)
    card = fake_card()
    zp = d._photo_z(card, hc.given_host(10.0, 20.0, ls_id=ID))
    assert zp == (0.012, 0.0, 0.064)
    assert card.get("z_phot_68") == [lower, 0.025]
    fake = Mock(return_value=dict(n_z=3, logm_p50=9.91, grade_logm="ok", p_logm_above={10.0: 0.35}))
    monkeypatch.setattr(h, "fit_pz", fake)
    hc.mass_photoz(card, *zp)
    assert card.get("host_pz_quantiles") == [-0.018, lower, 0.012, 0.025, 0.064]
    assert card.get("host_logm_pz_grade") == "weak"
    assert card.get("z_phot_95") == [0.0, 0.064]
    left = ndtr(np.interp(0.0, [-0.018, lower, 0.012], ndtri([0.025, 0.16, 0.5])))
    cut = (left - ndtr(-3.5)) / (ndtr(3.5) - ndtr(-3.5))
    assert card.get("host_pz_nonpositive") == pytest.approx(cut)
    np.testing.assert_allclose(
        cdf_at(fake.call_args, [0.012, 0.025, 0.064]), (np.array([0.5, 0.84, 0.975]) - left) / (ndtr(3.5) - left), atol=1e-12
    )
    assert fake.call_args.kwargs == dict(same_fluxes=True, discrete=True)


@pytest.mark.parametrize("inner", [[-0.019, 0.04], [-99.0, 0.04], [0.0, 0.12], [0.0, 0.012], [], [None, 0.04], 0.0])
def test_invalid_or_non_nested_percentiles_fall_back(monkeypatch, inner):
    card = fake_card()
    card.put("z_phot_95_catalogue", [-0.018, 0.064])
    card.put("z_phot_68", inner)
    fake = Mock(return_value={})
    monkeypatch.setattr(h, "fit_pz", fake)
    hc.mass_photoz(card, 0.012, 0.0, 0.064)
    q0, w0 = h.pz_from_quantiles([0.025, 0.5, 0.975], [-0.018, 0.012, 0.064], discrete=True)
    np.testing.assert_equal(fake.call_args.args[1], q0)
    np.testing.assert_equal(fake.call_args.args[2], w0)


@pytest.mark.parametrize("old", [[-0.018, 0.065], [0.0, 0.064], [-99.0, 0.064], [-0.018], ["bad", 0.064], None, 1.2])
def test_signed_percentile_requires_consistent_outer_limits(monkeypatch, old):
    card = fake_card()
    card.put("z_phot_95_catalogue", old)
    card.put("z_phot_68", [-0.006, 0.02])
    fake = Mock(return_value={})
    monkeypatch.setattr(h, "fit_pz", fake)
    hc.mass_photoz(card, 0.012, 0.0, 0.064)
    q0, w0 = h.pz_from_quantiles([0.025, 0.5, 0.975], [0.0, 0.012, 0.064], discrete=True)
    np.testing.assert_equal(fake.call_args.args[1], q0)
    np.testing.assert_equal(fake.call_args.args[2], w0)


@pytest.mark.parametrize("discrete", [True, False])
@pytest.mark.parametrize("mu", [0.0, 0.01, 0.1, 0.2])
def test_nonpositive_share_of_finite_gaussian(discrete, mu):
    from scipy.special import ndtr

    pts = np.array([-2.0, 0.0, 2.0])
    p = ndtr(pts)
    v = mu + 0.04 * pts
    z, w = h.pz_from_quantiles(p, v, discrete=discrete)
    x, y, info = h.pz_from_quantiles(p, v, discrete=discrete, return_info=True)
    np.testing.assert_equal(x, z)
    np.testing.assert_equal(y, w)
    lost = 0.0 if v[0] > 0.0 else (ndtr(-mu / 0.04) - ndtr(-3.5)) / (ndtr(3.5) - ndtr(-3.5))
    assert info["nonpositive"] == pytest.approx(lost)
    assert (x > 0).all()


def test_return_info_is_explicit():
    with pytest.raises(ValueError, match="return_info"):
        h.pz_from_quantiles([0.025, 0.975], [0.01, 0.1], return_info="off")


@pytest.mark.parametrize("item", [[[0.002], 0.032], [False, 0.032], np.array(0.002), [0.002, True]])
def test_malformed_interval_cannot_define_a_redshift_node(item, monkeypatch):
    card = fake_card()
    card.put("z_phot_95_catalogue", [-0.01, 0.05])
    card.put("z_phot_68", item)
    fake = Mock(return_value={})
    monkeypatch.setattr(h, "fit_pz", fake)
    hc.mass_photoz(card, 0.02, 0.0, 0.05)
    q0, w0 = h.pz_from_quantiles([0.025, 0.5, 0.975], [-0.01, 0.02, 0.05], discrete=True)
    np.testing.assert_equal(fake.call_args.args[1], q0)
    np.testing.assert_equal(fake.call_args.args[2], w0)
