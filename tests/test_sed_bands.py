"""Filter curves, LSST and Roman bands and high-redshift rules of hostsed.  SYNTHETIC galaxies, no network."""
import numpy as np
import pandas as pd
import pytest

from sncandler import hostparams, hostsed as H, measure as M

LSST = [f"lsst_{b}" for b in "ugrizy"]
ROMAN = [b for b in H.BANDS if b.startswith("roman_")]
FAST = dict(systematics=False, ml_check=False, n_sfh=400, n_draws=300)


def write_ecsv(path, wave, response, unit):
    path.write_text("# %ECSV 0.9\n# ---\n# datatype:\n# - {name: wavelength, unit: " + unit + ", datatype: float64}\n"
                    "# - {name: response, datatype: float64}\nwavelength response\n"
                    + "".join(f"{w} {r}\n" for w, r in zip(wave, response)))
    return path


@pytest.mark.parametrize("unit,scale", [("Angstrom", 1.0), ("nm", 0.1), ("micron", 1e-4)])
def test_filter_files_are_read_in_their_own_unit(tmp_path, unit, scale):
    # The LSST curves in speclite are in nm.
    w, r = np.linspace(5000.0, 6000.0, 11), np.r_[0, np.ones(9), 0]
    got = M.load_filter(write_ecsv(tmp_path / "f.ecsv", w * scale, r, unit))
    np.testing.assert_allclose(got[0][[0, -1]], [5100.0, 5900.0])


def test_filter_file_with_an_unknown_or_missing_unit_is_refused(tmp_path):
    w, r = np.linspace(0.5, 0.6, 11), np.r_[0, np.ones(9), 0]
    with pytest.raises(ValueError, match="unit"):
        M.load_filter(write_ecsv(tmp_path / "f.ecsv", w, r, "furlong"))
    p = tmp_path / "g.dat"
    p.write_text("# Microns Throughput\n" + "".join(f"{a} {b}\n" for a, b in zip(w, r)))
    with pytest.raises(ValueError, match="micron"):
        M.load_filter(p)


def test_lsst_and_roman_curves():
    g = H.grid()
    # Pivot wavelengths: LSST throughputs 1.9 (micron) and the Roman WFI filter table.
    known = dict(lsst_u=0.371, lsst_g=0.479, lsst_r=0.621, lsst_i=0.755, lsst_z=0.868, lsst_y=0.975, roman_f062=0.629, roman_f087=0.870,
                 roman_f106=1.057, roman_f129=1.290, roman_f146=1.438, roman_f158=1.575, roman_f184=1.839, roman_f213=2.123)
    assert set(known) == set(LSST + ROMAN)
    for b, um in known.items():
        w, r = g.filter(H.BANDS[b].filt)
        assert np.sqrt(np.trapezoid(r * w, w) / np.trapezoid(r / w, w)) * 1e-4 == pytest.approx(um, abs=0.002)
        assert all(g.covers(b, z) for z in (0.01, 0.5, 1.5, 2.5))
        # A flat f_nu source has the same flux in every band.
        assert H.SSPGrid._weights(g, (w, r), 1.0).sum() == pytest.approx(1.0, abs=0.01)


def test_lsst_fluxes_through_combine_and_fit():
    z, g = 0.7, H.grid()
    mass = H.delayed_bins([5.0], [3.0], g.edges)[0] * 10 ** 10.5
    bands = LSST + ["roman_f106", "roman_f158"]
    flux, living = H.model_photometry(bands, z, z, mass, -0.04, 0.3, g=g)
    ebv, meas = 0.1, []
    for b, f in zip(bands, flux[0]):
        njy = 1e3 * f * 10 ** (-0.4 * H.mw_coefficient(b) * ebv)                    # what the survey sees
        meas.append(H.Measurement(b, njy * 1e-3, 0.01 * f, "SYNTHETIC", "total"))
    table, _ = H.combine(meas, ebv)
    np.testing.assert_allclose(table.flux, flux[0], rtol=1e-12)
    out = H.fit(table, z, z, **FAST)
    assert out["n_bands"] == 8 and abs(out["logm_p50"] - living[0]) < 0.15


def test_added_band_gives_the_same_flux_in_any_unit():
    g = H.grid()
    w, r = g.filter("decamDR1-r")
    mass = H.delayed_bins([5.0], [3.0], g.edges)[0]
    try:
        for unit, scale in (("nm", 0.1), ("micron", 1e-4)):
            H.add_band("my_r", w * scale, 7.0 * r, unit=unit, mw=2.165)
            f, _ = H.model_photometry(["decam_r", "my_r"], 0.4, 0.4, mass, 0.0, 0.2)
            assert f[0, 1] == pytest.approx(f[0, 0], rel=2e-3)
        assert H.grid(gas="off").covers("my_r", 0.4)                                 # every grid knows it
        assert H.BANDS["my_r"].lam_um == pytest.approx(0.642, abs=0.01)
        H.add_band("my_r", w, r, unit="Angstrom")
        with pytest.raises(ValueError, match="Milky Way"):
            H.combine([H.Measurement("my_r", 1.0, 0.1, "SYNTHETIC", "total")], 0.05)
        t, _ = H.combine([H.Measurement("my_r", 1.0, 0.1, "SYNTHETIC", "total", mw_transmission=1.0)], 0.05)
        assert t.flux[0] == 1.0
        with pytest.raises(ValueError, match="own bands"):
            H.add_band("lsst_g", w, r, unit="Angstrom")
        with pytest.raises(ValueError, match="unit"):
            H.add_band("my_r", w * 1e-4, r, unit="Angstrom")
    finally:
        H.BANDS.pop("my_r", None)
        H._ADDED.pop("my_r", None)


def test_unknown_band_names_the_way_out():
    t = pd.DataFrame(dict(band=["lsst_g", "lsst_r", "lsst_i", "kids_u"], flux=1.0, err_total=0.1, status="ok", fit=True))
    with pytest.raises(ValueError, match="kids_u.*add_band"):
        H.fit(t, 0.3, 0.3, **FAST)


def test_ordinary_galaxies_beyond_z_1p2_are_not_called_agn():
    # The stellar bump at 1.6 micron lies in W2 at z 1.5-2: W1 - W2 passes 0.8 (Vega) without any AGN.
    g, z = H.grid(), 1.7
    tu = round(float(hostparams.age_universe_gyr(z)), 2)
    bands = ["decam_g", "decam_r", "decam_i", "decam_z", "roman_f158", "wise_w1", "wise_w2"]
    flux, _ = H.model_photometry(bands, z, z, H.continuity_draws(tu, 300)[0] * 1e11, 0.0, 0.5, g=g)
    colour = -2.5 * np.log10(flux[:, 5] / flux[:, 6]) + 0.64
    f = flux[np.argmax(colour)]
    assert colour.max() > 0.85
    t = pd.DataFrame(dict(band=bands, flux=f, err_total=0.05 * f, status="ok", fit=True))
    out = H.fit(t, z, z, **FAST)
    assert "agn_w1w2" not in [x["code"] for x in out["flags"]] and out["grade_log_sfr"] != "bad"
    assert "AGN" not in H.ir_luminosity(t, z, z)["reason"]
    assert "AGN" in H.ir_luminosity(t, 1.0, 1.0)["reason"]                            # the rule still holds where it was made


def test_intergalactic_hydrogen():
    # Inoue+14: Lyman alpha forest at z 2.4 (observed 4133 A) tau 2.354e-3 x 3.4^3.7, at z 0.3 tau 1.690e-2 x 1.3^1.2.
    lam = np.array([1216.0, 1215.0, 1100.0])
    np.testing.assert_allclose(H.igm_transmission(lam, 2.4)[:2], [1.0, np.exp(-2.35379e-3 * (1215.0 * 3.4 / 1215.67) ** 3.7)], rtol=1e-6)
    np.testing.assert_allclose(H.igm_transmission(lam, 0.3)[1], np.exp(-1.68976e-2 * (1215.0 * 1.3 / 1215.67) ** 1.2), rtol=1e-6)
    assert H.igm_transmission([1000.0], 2.4)[0] < H.igm_transmission([1100.0], 2.4)[0]        # Lyman beta adds
    g = H.grid()
    mass = H.delayed_bins([1.0], [30.0], g.edges)[0]
    bright = lambda z: H.model_photometry(["lsst_u", "lsst_g"], z, z, mass, -0.4, 0.3)[0][0]  # noqa: E731
    W = lambda z: g._weights(g.filter("lsst2023-u"), z) * g.lam ** 2  # noqa: E731
    s = mass @ g.at_logz(-0.4)[0] * 10 ** (-0.4 * 0.3 * g.kcal)
    for z, lo, hi in ((1.0, 0.999, 1.0), (2.4, 0.80, 0.90)):
        share = bright(z)[0] / (s @ W(z) * (1 + z) * H.LSUN_CGS / (4 * np.pi * (H.sky.COSMO.luminosity_mpc(z) * H.MPC_CM) ** 2) / 1e-29 / H.C_AA)
        assert lo <= share <= hi + 1e-9


def test_rubin_object_row_to_microjansky():
    # SYNTHETIC row with the column names, units (nJy) and flags of the DP1 Object table.
    row = pd.Series({"g_cModelFlux": 1000.0, "g_cModelFluxErr": 20.0, "g_cModel_flag": False, "r_cModelFlux": -5.0, "r_cModelFluxErr": 9.0,
                     "r_cModel_flag": False, "i_cModelFlux": 9e9, "i_cModelFluxErr": 1.0, "i_cModel_flag": True, "z_cModelFlux": np.nan,
                     "z_cModelFluxErr": np.nan, "z_cModel_flag": True, "ebv": 0.05,
                     "g_sersicFlux": 1100.0, "g_sersicFluxErr": 10.0, "sersic_unknown_flag": False, "sersic_no_data_flag": False})
    t = H.combine(H.lsst_measurements(row), row.ebv)[0].set_index("band")
    assert t.status.to_dict() == dict(lsst_u="no_data", lsst_g="ok", lsst_r="ok", lsst_i="rejected", lsst_z="no_data", lsst_y="no_data")
    assert t.flux["lsst_g"] == pytest.approx(1.0 * 10 ** (0.4 * 3.237 * 0.05)) and t.flux["lsst_r"] < 0
    assert H.lsst_measurements(row, "g", "sersic")[0].flux == pytest.approx(1.1)
    row["sersic_no_data_flag"] = True
    assert H.lsst_measurements(row, "g", "sersic")[0].status == "rejected"


def test_euclid_catalogue_row_to_microjansky():
    # SYNTHETIC row with the column names, units (microJy) and flag bits of the Euclid MER catalogue.
    row = pd.Series({"flux_vis_sersic": 50.0, "fluxerr_vis_sersic": 0.2, "flag_vis": 2, "flux_y_sersic": -0.4, "fluxerr_y_sersic": 0.5, "flag_y": 0,
                     "flux_j_sersic": 90.0, "fluxerr_j_sersic": 0.5, "flag_j": 6, "flux_h_sersic": np.nan, "fluxerr_h_sersic": np.nan, "flag_h": 0,
                     "flux_r_ext_decam_sersic": 40.0, "fluxerr_r_ext_decam_sersic": 0.1, "flag_r_ext_decam": 8})
    t = H.combine(H.euclid_measurements(row), 0.05)[0].set_index("band")
    assert t.status.to_dict() == dict(euclid_vis="ok", euclid_y="ok", euclid_j="rejected", euclid_h="no_data")
    assert t.flux["euclid_vis"] == pytest.approx(50.0 * 10 ** (0.4 * 1.846 * 0.05)) and t.flux["euclid_y"] < 0 and "neighbours" in t["flags"]["euclid_vis"]
    more = {m.band: m.status for m in H.euclid_measurements(row, ground="decam")}
    assert more["decam_r"] == "rejected" and more["decam_g"] == "no_data" and len(more) == 8
    with pytest.raises(ValueError, match="ground"):
        H.euclid_measurements(row, ground="hsc")


@pytest.fixture(scope="module")
def lsst_galaxy():
    z, g = 0.7, H.grid()
    mass = H.delayed_bins([5.0], [2.0], g.edges)[0] * 10 ** 10.5
    bands = LSST + ["roman_f106", "roman_f158"]
    flux, living = H.model_photometry(bands, z, z, mass, -0.04, 0.3, g=g)
    t = pd.DataFrame(dict(band=bands, flux=flux[0], err_total=0.03 * flux[0], status="ok", fit=True))
    return t, z, living[0]


@pytest.mark.parametrize("family,err", [("continuity", 0.1), ("continuity", 0.01), ("delayed", 0.03)])
def test_fit_adds_up_every_model_of_its_grid(lsst_galaxy, family, err):
    # fit() leaves out models that cannot matter.  The same sums over all of them, one by one, with a limit in the bluest band and a dust luminosity.
    t, z, _ = lsst_galaxy
    t = t.assign(err_total=err * t.flux, limit=np.nan)
    t.loc[0, ["status", "limit"]] = "limit", 0.4 * t.flux[0]
    spec = H.GridSpec(logz=(-0.26, 0.18), av=(0.0, 0.3, 0.6, 1.2, 2.4), z_prior="flat", dlog_age=0.1, log_tau=(-0.5, 0.0, 0.5, 1.0))
    out = H.fit(t, z, z, family=family, spec=spec, dust="calzetti", prior="flat", ir=dict(log_lir=10.6, err=0.3, mode="upper"), n_sfh=300, systematics=False, ml_check=False)
    g, tu = H.grid(), float(H.age_universe_gyr(z))
    if family == "continuity":
        M = H.continuity_draws(round(tu, 2), 300)[0]
    else:
        la = np.arange(-1.0, np.log10(tu) + 1e-9, 0.1)
        M = H.delayed_bins(*(x.ravel() for x in np.meshgrid(10 ** la, 10 ** np.array(spec.log_tau), indexing="ij")), g.edges)
    lw, chi = [], []
    for lz in spec.logz:
        for av in spec.av:
            F = H.model_photometry(list(t.band), z, z, M, lz, av, g=g)[0]
            f, s, G = t.flux.to_numpy()[1:], t.err_total.to_numpy()[1:], F[:, 1:]
            a, b = np.sum(G ** 2 / s ** 2, 1), np.sum(G * f / s ** 2, 1)
            chi.append(np.sum(((f - (b / a)[:, None] * G) / s) ** 2, 1))
            light = M @ (g.at_logz(lz)[0] * (1 - 10 ** (-0.4 * av * g.kcal)) @ (g.lam * g.dlnlam))
            with np.errstate(divide="ignore"):
                lir = np.log10(b / a * light)
            lw.append(-0.5 * chi[-1] - np.log(b / np.sqrt(a)) + H.log_ndtr((3 * t.limit[0] - b / a * F[:, 0]) / t.limit[0]) + H.log_ndtr((10.6 - lir) / 0.3))
    lw = np.array(lw)
    w = np.exp(lw - lw.max())
    assert out["chi2_min"] == pytest.approx(np.min(chi), abs=1e-6)
    assert out["log_evidence"] == pytest.approx(lw.max() + np.log(w.mean()), abs=1e-6)
    assert out["ess"] == pytest.approx(w.sum() ** 2 / np.sum(w ** 2), rel=1e-6)


def test_optical_prior_is_used_where_no_band_sees_red_light(lsst_galaxy):
    t, z, _ = lsst_galaxy
    blue = t[t.band.isin(LSST[:5])]
    # The default is 'auto'.  Rest 0.93 micron is seen well: the 'flat' fit, number for number.
    a, b = H.fit(t, z, z, **FAST), H.fit(t, z, z, prior="flat", **FAST)
    assert a["prior"] == "flat" and a["family"] == "continuity" and a["flat_share"] == 1 and a["logm_p50"] == b["logm_p50"]
    # u to z at z 0.7 end at rest 0.51 micron.
    a, b = H.fit(blue, z, z, **FAST), H.fit(blue, z, z, prior="optical", **FAST)
    assert a["prior"] == "optical" and a["family"] == "delayed" and a["flat_share"] == 0 and a["logm_p50"] == b["logm_p50"]
    codes = [f["code"] for f in a["flags"]]
    assert "no_red_band" in codes and "optical_prior" in codes and "population_prior" not in codes
    same = H.fit(blue, z, z, family="delayed", prior="population", spec=H.GridSpec(av_scale="mass"), **FAST)
    assert same["logm_p50"] == a["logm_p50"] and same["log_evidence"] == a["log_evidence"]
    # An own scale for the dust stays, the second fit takes the other history family with the same priors, and errors hold half the difference.
    own = H.fit(blue, z, z, spec=H.GridSpec(av_scale=0.2), **FAST)
    assert own["av_p50"] < a["av_p50"]
    full = H.fit(blue, z, z, **{**FAST, "systematics": True})
    other = H.fit(blue, z, z, family="continuity", prior="population", spec=H.GridSpec(av_scale="mass"), **{**FAST, "n_draws": 500})
    assert full["logm_p50_other_family"] == other["logm_p50"] and full["logm_sys"] >= 0.5 * full["family_mass_dex"]
    # A family that was asked for is kept.
    asked = H.fit(blue, z, z, family="delayed", **FAST)
    assert asked["prior"] == "flat" and asked["family"] == "delayed" and asked["logm_p50"] != a["logm_p50"]
    # In a redshift distribution every redshift decides for itself.
    pz = H.fit_pz(blue, [0.2, 0.3, 0.4, 0.65, 0.7, 0.75], [0.0, 1.0, 0.0, 0.0, 4.0, 0.0], z_cmb=[0.2, 0.3, 0.4, 0.65, 0.7, 0.75], same_fluxes=True, **FAST)
    assert pz["n_z"] == 2 and pz["prior"] == "optical"
    with pytest.raises(ValueError, match="'auto'"):
        H.fit(blue, z, z, prior="lsst", **FAST)
    with pytest.raises(ValueError, match="av_scale"):
        H.fit(blue, z, z, spec=H.GridSpec(av_scale=-1.0), **FAST)


def test_default_mass_does_not_jump_where_red_light_fades(lsst_galaxy):
    # A switch between the priors at rest 0.6 micron, or at 3 sigma in a red band, would move log M by the whole difference of the two.
    t, z, _ = lsst_galaxy
    fast = {**FAST, "n_draws": 4000}
    lsst = t[t.band.isin(LSST)]
    share = lambda out: out["flat_share"]                                                # noqa: E731
    y = H.BANDS["lsst_y"].lam_um
    nodes = [y / um - 1 for um in (0.66, 0.605, 0.595, 0.54)]
    runs = [H.fit(lsst, q, q, **fast) for q in nodes]
    assert [r["prior"] for r in runs] == ["flat", "mixed", "mixed", "optical"] and np.all(np.diff([share(r) for r in runs]) < 0)
    gap = runs[1]["logm_p50_flat"] - runs[1]["logm_p50_optical"]
    assert gap > 0.08 and abs(runs[1]["logm_p50"] - runs[2]["logm_p50"]) < 0.3 * gap
    # A near-infrared band at rest 0.93 micron that grows from 1 to 100 sigma.
    def with_h(sn):
        h = t[t.band == "roman_f158"]
        return H.fit(pd.concat([lsst[lsst.band != "lsst_y"], h.assign(err_total=h.flux / sn)], ignore_index=True), z, z, **fast)
    weak = [with_h(sn) for sn in (1.0, 2.9, 3.1, 7.0, 20.0)]
    assert [r["prior"] for r in weak] == ["optical", "optical", "mixed", "mixed", "flat"]
    assert abs(weak[1]["logm_p50"] - weak[2]["logm_p50"]) < 0.04 and 0.4 < share(weak[3]) < 0.6
    # The mixture: its draws, intervals and evidence lie between those of the two fits.
    m, D = H.fit(lsst, nodes[1], nodes[1], return_draws=True, **{**fast, "systematics": True})
    a, b = (H.fit(lsst, nodes[1], nodes[1], prior=p, **{**fast, "systematics": True}) for p in ("flat", "optical"))
    assert len(D) == 4000 and D.logm.median() == m["logm_p50"] and b["logm_p50"] < m["logm_p50"] < a["logm_p50"]
    assert sorted([a["log_evidence"], b["log_evidence"]])[0] < m["log_evidence"] < max(a["log_evidence"], b["log_evidence"])
    assert min(a["logm_sys"], b["logm_sys"]) <= m["logm_sys"] <= max(a["logm_sys"], b["logm_sys"]) and m["logm_p16_tot"] < m["logm_p16"]
    codes = [f["code"] for f in m["flags"]]
    assert codes.count("optical_prior") == 1 and len(codes) == len(set(codes)) and "logm_p50_other_family" not in m
    # From z 1.6 on red light counts from wavelengths 0.05 micron shorter.
    assert H._red_light(np.array([0.60]), np.array([20.0]), 1.7) == pytest.approx(1) and H._red_light(np.array([0.60]), np.array([20.0]), 1.0) == pytest.approx(0.5)


def test_mean_dust_of_a_mass():
    # Garn & Best 2010: 0.91 mag at H-alpha at 10^10 Msun; the stars see 0.44 of the gas's reddening.
    assert H.mean_av(10.0) == pytest.approx(0.91 * 0.44 * 4.05 / 3.33) and H.mean_av(9.0) == pytest.approx((0.91 - 0.77 + 0.11 + 0.09) * 0.44 * 4.05 / 3.33)
    m = H.mean_av(np.arange(5.0, 13.0, 0.1))
    assert (np.diff(m) > -0.01).all() and m[0] > 0.1 and m[-1] < 1.2


def test_narrow_redshift_distribution_gives_the_plain_fit(lsst_galaxy):
    t, z, _ = lsst_galaxy
    a = H.fit(t, z, z, **FAST)
    for same in (True, False):
        b = H.fit_pz(t, [z - 1e-4, z, z + 1e-4], [0.0, 1.0, 0.0], z_cmb=[z - 1e-4, z, z + 1e-4], same_fluxes=same, **FAST)
        assert b["n_z"] == 1 and b["z_p50"] == z
        assert b["logm_p50"] == pytest.approx(a["logm_p50"], abs=0.03) and set(a) - {"seconds"} <= set(b)


def test_redshift_distribution_is_a_weighted_sum(lsst_galaxy):
    t, z, logm = lsst_galaxy
    nodes, density = np.array([0.2, 0.3, 0.4, 0.65, 0.7, 0.75]), np.array([0.0, 1.0, 0.0, 0.0, 2.0, 0.0])
    # Areas: 0.1 x 1 and 0.05 x 2, so both peaks hold one half.
    out, D = H.fit_pz(t, nodes, density, z_cmb=nodes, same_fluxes=True, return_draws=True, thresholds=(9.0, 10.0), **FAST)
    np.testing.assert_allclose(out["z_weights"], [0.5, 0.5])
    each = [H.fit(t, x, x, seed=k, return_draws=True, **FAST)[1].logm for k, x in ((1, 0.3), (4, 0.7))]
    assert out["p_logm_above"][10.0] == pytest.approx(np.mean([(m > 10).mean() for m in each]))
    assert abs((D.z == 0.3).mean() - 0.5) < 0.1 and np.corrcoef(D.z, D.logm)[0, 1] > 0.9          # nearer means less massive
    assert out["logm_p16"] < each[0].median() + 0.2 < out["logm_p84"]
    # Half the posterior is incompatible with the measured colours. Preserve the requested
    # probabilities for diagnosis, but the mass cannot be used as a weak measurement.
    low = H.fit(t, .3, .3, **FAST)
    assert low["grade_logm"] == "bad" and low["chi2_p"] < 1.e-8
    assert out["grade_logm"] == "bad" and out["pz_bad"]["logm"] == pytest.approx(.5)
    # A distribution that is independent of the fluxes is also weighted with the quality of the fit.
    free = H.fit_pz(t, nodes, density, z_cmb=nodes, same_fluxes=False, **FAST)
    ev = [H.fit(t, x, x, seed=k, **FAST)["log_evidence"] for k, x in ((1, 0.3), (4, 0.7))]
    assert free["z_weights"][-1] == pytest.approx(1 / (1 + np.exp(ev[0] - ev[1])), abs=1e-6) and free["z_weights"][-1] > 0.9
    assert abs(free["logm_p50"] - logm) < 0.15
    assert free["grade_logm"] == "ok" and free["pz_bad"]["logm"] < .025


def test_redshift_distribution_with_systematic_terms(lsst_galaxy):
    t, z, _ = lsst_galaxy
    nodes = np.linspace(0.6, 0.8, 5)
    out = H.fit_pz(t, nodes, np.exp(-0.5 * ((nodes - z) / 0.05) ** 2), z_cmb=nodes, same_fluxes=True, **{**FAST, "systematics": "table"})
    assert out["logm_p84_tot"] - out["logm_p50"] == pytest.approx(np.hypot(out["logm_p84"] - out["logm_p50"], out["logm_sys"]))
    assert out["logm_p84"] - out["logm_p16"] > 0.05


def test_redshift_distribution_input_is_checked(lsst_galaxy):
    t, z, _ = lsst_galaxy
    for nodes, density in (([0.5], [1.0]), ([0.5, 0.4], [1.0, 1.0]), ([0.0, 0.4], [1.0, 1.0]), ([0.3, 0.4], [1.0, np.nan]), ([0.3, 0.4], [0.0, 0.0])):
        with pytest.raises(ValueError):
            H.fit_pz(t, nodes, density, same_fluxes=True, **FAST)
    with pytest.raises(TypeError):
        H.fit_pz(t, [0.3, 0.4], [1.0, 1.0], **FAST)
    # Beyond z 2.56 LSST u starts below 912 A.  It is then left out at every redshift: the weights stay comparable.
    out = H.fit_pz(t, [2.4, 2.8], [1.0, 1.0], z_cmb=[2.4, 2.8], same_fluxes=False, **FAST)
    assert "lsst_u" not in out["bands"] and "outside_grid" in [x["code"] for x in out["flags"]]


def test_colour_mass_check_stops_where_the_colour_mass_fails():
    # A SYNTHETIC blue galaxy at z 1.2.  The fit finds its mass; the colour recipe needs rest i, which lies beyond the z band.
    z, g = 1.2, H.grid()
    bands = ["decam_g", "decam_r", "decam_i", "decam_z", "wise_w1", "wise_w2"]
    blue = H.delayed_bins([4.0], [3.0], g.edges)[0]
    flux, living = H.model_photometry(bands, z, z, blue * 10 ** 11.2, 0.0, 0.1, g=g)
    t = pd.DataFrame(dict(band=bands, flux=flux[0], err_total=0.05 * flux[0], status="ok", fit=True))
    out = H.fit(t, z, z, **{**FAST, "ml_check": True})
    assert abs(out["logm_p50"] - living[0]) < 0.15 and abs(out["logm_colour"] - living[0]) > 0.8
    assert out["grade_logm"] == "ok" and "ml_colour" not in [x["code"] for x in out["flags"]]


def test_a_galaxy_that_is_hardly_seen_has_an_upper_limit():
    z, g = 1.0, H.grid()
    mass = H.delayed_bins([4.0], [3.0], g.edges)[0]
    flux, living = H.model_photometry(LSST, z, z, mass, -0.4, 0.2, g=g)
    flux, living = flux[0] * 10 ** (8.0 - living[0]), 8.0
    codes = {}
    for snr in (3.0, 30.0):
        err = np.linalg.norm(flux) / snr
        t = pd.DataFrame(dict(band=LSST, flux=flux, err_total=err, status="ok", fit=True))
        out = H.fit(t, z, z, **{**FAST, "systematics": "table"})
        assert out["snr"] == pytest.approx(snr, rel=0.02)
        codes[snr] = [x["code"] for x in out["flags"]]
        assert "sys_extrapolated" in codes[snr] and out["logm_p97.5"] > living
    assert "faint" in codes[3.0] and "faint" not in codes[30.0]


def test_exponential_dust_prior_reweights_the_uniform_one(lsst_galaxy):
    t, z, _ = lsst_galaxy
    t = t[t.band.isin(LSST)].assign(err_total=lambda d: 0.3 * d.flux)                  # weak data: the prior shows
    a, D = H.fit(t, z, z, return_draws=True, prior="flat", **{**FAST, "n_draws": 20000})
    b, E = H.fit(t, z, z, return_draws=True, prior="flat", spec=H.GridSpec(av_scale=0.4), **{**FAST, "n_draws": 20000})
    w = np.exp(-D.av / 0.4)
    assert E.av.mean() == pytest.approx(np.average(D.av, weights=w), abs=0.02) and b["av_p50"] < a["av_p50"] - 0.1
    assert E.logm.mean() == pytest.approx(np.average(D.logm, weights=w), abs=0.02)
    # The evidence is the mean likelihood under the prior.
    nodes = np.exp(-np.asarray(H.GridSpec().av) / 0.4)
    assert b["log_evidence"] - a["log_evidence"] == pytest.approx(np.log(w.mean() / nodes.mean()), abs=0.05)
    with pytest.raises(ValueError, match="av_scale"):
        H.fit(t, z, z, spec=H.GridSpec(av_scale=0.0), **FAST)


def test_flag_when_no_band_sees_the_rest_red_light(lsst_galaxy):
    t, z, _ = lsst_galaxy                                                               # z 0.7: LSST y sees rest 0.57 micron
    has = lambda d: "no_red_band" in [x["code"] for x in H.fit(d, z, z, **FAST)["flags"]]  # noqa: E731
    assert has(t[t.band.isin(LSST)]) and not has(t)
    near = 0.3
    flux, _ = H.model_photometry(LSST, near, near, H.delayed_bins([5.0], [2.0], H.grid().edges)[0] * 1e10, 0.0, 0.3)
    d = pd.DataFrame(dict(band=LSST, flux=flux[0], err_total=0.05 * flux[0], status="ok", fit=True))
    assert "no_red_band" not in [x["code"] for x in H.fit(d, near, near, **FAST)["flags"]]


def test_mass_of_the_other_history_family_is_reported(lsst_galaxy):
    t, z, logm = lsst_galaxy
    out = H.fit(t, z, z, **{**FAST, "systematics": True})
    other = H.fit(t, z, z, family="delayed", **FAST)
    assert out["logm_p50_other_family"] == pytest.approx(other["logm_p50"], abs=0.03)
    assert out["logm_sys"] == H.SYS["logm"][("nouv", "sf", "high")]


# ------------------------------------------------------------------ Euclid, dust slope, young light, footing of a sample
def test_euclid_curves():
    g = H.grid()
    # Pivot wavelengths of the Euclid passbands (Schirmer et al. 2022 for Y, J and H).
    for b, um in dict(euclid_vis=0.725, euclid_y=1.080, euclid_j=1.364, euclid_h=1.768).items():
        w, r = g.filter(H.BANDS[b].filt)
        assert np.sqrt(np.trapezoid(r * w, w) / np.trapezoid(r / w, w)) * 1e-4 == pytest.approx(um, abs=0.002)
        assert H.BANDS[b].lam_um == pytest.approx(um, abs=0.001) and all(g.covers(b, z) for z in (0.01, 1.0, 2.5))
        assert H.SSPGrid._weights(g, (w, r), 1.0).sum() == pytest.approx(1.0, abs=0.01)


def test_free_ultraviolet_slope_follows_the_rest_wavelength():
    # LSST u (0.371 micron) sees rest 0.3 micron from z 0.235 on; before, only GALEX counted.
    g, mass = H.grid(), H.delayed_bins([5.0], [5.0], H.grid().edges)[0] * 1e10
    law = {}
    for z in (0.20, 0.30):
        flux, _ = H.model_photometry(LSST, z, z, mass, 0.0, 0.3, g=g)
        t = pd.DataFrame(dict(band=LSST, flux=flux[0], err_total=0.05 * flux[0], status="ok", fit=True))
        law[z] = H.fit(t, z, z, **FAST)
        assert law[z]["rest_blue_um"] == pytest.approx(H.BANDS["lsst_u"].lam_um / (1 + z))
    assert (law[0.20]["dust"], law[0.30]["dust"]) == ("calzetti", "kc13") and "dust_delta_p50" in law[0.30]
    weak = t.assign(err_total=np.where(t.band == "lsst_u", t.flux, t.err_total))                      # u at one sigma is no detection
    out = H.fit(weak, z, z, **FAST)
    assert out["dust"] == "calzetti" and out["rest_blue_um"] == pytest.approx(H.BANDS["lsst_g"].lam_um / (1 + z))
    assert H.fit(t, z, z, dust="calzetti", **FAST)["dust"] == "calzetti"


def test_young_light_limit_moves_with_the_main_sequence():
    assert H.young_light_limit(10.0, [0.01][0]) == H.young_light_limit(10.0, 0.1) == H.YOUNG_LIGHT[0]
    for z in (0.5, 1.0, 2.0):
        assert H.young_light_limit(10.0, z) - H.YOUNG_LIGHT[0] == pytest.approx(H.ms_shift(10.0, z, 0.1))
    # A SYNTHETIC galaxy with log sSFR -8.7: outshone by its young stars today, an ordinary one at z 1.
    g, mass = H.grid(), H.delayed_bins([0.8], [3.0], H.grid().edges)[0]
    codes = {}
    for z in (0.05, 1.0):
        flux, living = H.model_photometry(LSST + ["roman_f158"], z, z, mass, 0.0, 0.1, g=g)
        t = pd.DataFrame(dict(band=LSST + ["roman_f158"], flux=flux[0] * 10 ** (10 - living[0]), status="ok", fit=True)).assign(err_total=lambda d: 0.05 * d.flux)
        out = H.fit(t, z, z, **{**FAST, "systematics": "table"})
        assert -9 < out["log_ssfr_p50"] < -8.2
        codes[z] = "young_light" in [x["code"] for x in out["flags"]], out["logm_sys"]
    assert codes[0.05][0] and codes[0.05][1] > 0.4 and not codes[1.0][0] and codes[1.0][1] < 0.1


def test_mass_error_without_a_red_band_holds_half_the_family_difference(lsst_galaxy):
    t, z, _ = lsst_galaxy
    t = t[t.band.isin(LSST[:5])]
    out = H.fit(t, z, z, **{**FAST, "systematics": True})
    d = abs(out["logm_p50"] - out["logm_p50_other_family"])
    assert out["family_mass_dex"] == d and out["rest_red_um"] < H.REST_RED_UM
    assert out["logm_sys"] == pytest.approx(np.hypot(H.SYS["logm"][("nouv", "sf", "high")], 0.5 * d))
    table = H.fit(t, z, z, **{**FAST, "systematics": "table"})
    assert table["logm_sys"] == pytest.approx(np.hypot(H.SYS["logm"][("nouv", "sf", "high")], 0.5 * H.MASS_FAMILY_TYPICAL))


def test_ultraviolet_light_alone_gives_a_weak_mass(monkeypatch):
    # The default prior makes the interval narrow where nothing older than 1 Gyr is seen: a REAL galaxy with FUV, NUV and u only came out 1 dex low and 'ok'.
    monkeypatch.setattr(H, "WEAK_MASS_DEX", 2.0)                       # so that the width of the interval does not decide
    z, g = 1.0, H.grid()
    flux, _ = H.model_photometry(LSST, z, z, H.delayed_bins([3.0], [2.0], g.edges)[0] * 10 ** 10, -0.04, 0.3, g=g)
    t = pd.DataFrame(dict(band=LSST, flux=flux[0], err_total=0.02 * flux[0], status="ok", fit=True))
    blue, optical = H.fit(t[:3], z, z, **FAST), H.fit(t, z, z, **FAST)
    assert blue["rest_red_um"] < H.BREAK_UM < optical["rest_red_um"]
    assert (blue["grade_logm"], optical["grade_logm"]) == ("weak", "ok")


def test_a_red_band_must_see_the_galaxy(lsst_galaxy):
    t, z, _ = lsst_galaxy
    t = t.assign(err_total=np.where(t.band.str.startswith("roman"), 2.0 * t.flux, t.err_total))        # near-infrared fluxes at half a sigma
    out = H.fit(t, z, z, **FAST)
    assert out["n_bands"] == 8 and out["rest_red_um"] == pytest.approx(H.BANDS["lsst_y"].lam_um / (1 + z))
    assert "no_red_band" in [x["code"] for x in out["flags"]]


def test_catalogue_tables_of_the_redshift_distribution(lsst_galaxy):
    t, z, _ = lsst_galaxy
    # 601 values to z 6 (as Euclid lists them) with a second peak where LSST u, g and r have left the models.
    grid = np.arange(601) * 0.01
    peak = lambda m, s: np.exp(-0.5 * ((grid - m) / s) ** 2) / s / np.sqrt(2 * np.pi)  # noqa: E731
    out = H.fit_pz(t, grid, 0.9 * peak(z, 0.03) + 0.1 * peak(3.0, 0.02), same_fluxes=True, step=0.03, **FAST)
    assert out["n_z"] < 12 and sum(out["z_weights"]) == pytest.approx(1.0)
    assert np.dot(out["z_nodes"], out["z_weights"]) == pytest.approx(0.9 * z + 0.1 * 3.0, abs=0.01)
    assert sum(w for x, w in zip(out["z_nodes"], out["z_weights"]) if x > 2) == pytest.approx(0.1, abs=0.005)
    assert "lsst_u" in out["bands"]                                                              # only the far peak goes without it
    # Merging fine steps does not change the answer beyond the draws.
    fine, coarse = (H.fit_pz(t, grid[60:81], peak(z, 0.03)[60:81], same_fluxes=True, step=s, **FAST) for s in (0.0, 0.01))
    assert coarse["n_z"] < fine["n_z"] and coarse["logm_p50"] == pytest.approx(fine["logm_p50"], abs=0.04)
    with pytest.raises(ValueError, match="at z 0"):
        H.fit_pz(t, grid, np.exp(-grid / 0.05), same_fluxes=True, **FAST)
    with pytest.raises(ValueError, match="step"):
        H.fit_pz(t, grid, peak(z, 0.03), same_fluxes=True, step=-1.0, **FAST)


def test_redshift_distribution_from_percentiles():
    q = H.pz_from_quantiles([0.025, 0.16, 0.5, 0.84, 0.975], [0.7 + 0.05 * x for x in (-1.95996, -0.99446, 0.0, 0.99446, 1.95996)])
    assert np.trapezoid(q[1], q[0]) == pytest.approx(1.0, abs=0.002)
    m = np.sum(q[0] * q[1]) / np.sum(q[1])
    assert m == pytest.approx(0.7, abs=0.001) and np.sqrt(np.sum((q[0] - m) ** 2 * q[1]) / np.sum(q[1])) == pytest.approx(0.05, abs=0.001)
    # A skewed distribution keeps its percentiles.
    p, z = [0.025, 0.16, 0.5, 0.84, 0.975], [0.21, 0.40, 0.50, 0.75, 1.40]
    x, d = H.pz_from_quantiles(p, z)
    cdf = np.cumsum(d) / d.sum()
    np.testing.assert_allclose(np.interp(z, x, cdf), p, atol=0.01)
    assert x[0] >= 0
    for bad in (([0.5], [0.5]), ([0.16, 0.84], [0.7, 0.6]), ([0.0, 0.5], [0.1, 0.2]), ([0.16, 0.84], [np.nan, 0.6])):
        with pytest.raises(ValueError):
            H.pz_from_quantiles(*bad)


def footing(z, red, logm, **more):
    return pd.DataFrame(dict(z_hel=z, rest_red_um=red, logm_p50=logm, **more))


def test_same_footing_of_a_sample():
    # SYNTHETIC: one mass function at every redshift, and masses made too heavy where the reddest band no longer sees rest 0.6 micron.
    rng = np.random.default_rng(4)
    z, true = rng.uniform(0.05, 1.2, 4000), rng.normal(9.9, 0.6, 4000)
    red = H.BANDS["lsst_y"].lam_um / (1 + z)
    seen = true + np.interp(red, H.RED_SHIFT_UM, H.RED_SHIFT_DEX) + np.interp(red, H.RED_SHIFT_UM, H.RED_SHIFT_SCATTER) * rng.standard_normal(4000)
    out = H.same_footing(footing(z, red, seen))
    t = out["table"]
    assert not out["ok"] and len(t) == 5 and out["shift_range"] == pytest.approx(0.27, abs=0.03) and "same rest-frame bands" in out["notes"][0]
    high = true > 10.0
    for i, r in t.iterrows():
        q = (z >= r.z_lo) & (z <= r.z_hi)
        assert r.share_above == pytest.approx((seen[q] > 10).mean()) and r.share_above_expected == pytest.approx(high[q].mean(), abs=0.05)
        assert r.step_kept == pytest.approx(high[q & (seen > 10)].mean() - high[q & (seen <= 10)].mean(), abs=0.07)
    assert t.step_kept.iloc[-1] < 0.8 < 0.95 < t.step_kept.iloc[0] and out["share_range"] > 0.1
    # Null: a near-infrared band for all hosts, no shift, whatever the masses do.
    null = H.same_footing(footing(z, H.BANDS["roman_f158"].lam_um / (1 + z), true + 0.3 * z))
    assert null["ok"] and null["shift_range"] < 0.05 and not null["notes"] and null["table"].step_kept.min() > 0.9 and (null["shift"] < 0.04).all()
    # The far hosts without that band, at the same redshifts: mixed.
    some = np.where(rng.random(4000) < 0.5, red, 1.575 / (1 + z))
    assert any("mixed" in n for n in H.same_footing(footing(z, some, seen))["notes"])


def test_same_footing_knows_the_optical_prior():
    # SYNTHETIC: the same sample fitted with the default prior='auto', whose share of the 'flat' prior falls to 0 between rest 0.65 and 0.55 micron.
    rng = np.random.default_rng(4)
    z, true = rng.uniform(0.05, 1.2, 4000), rng.normal(9.9, 0.6, 4000)
    red = H.BANDS["lsst_y"].lam_um / (1 + z)
    share = np.clip((red - 0.55) / 0.1, 0, 1)
    names = np.where(share == 1, "flat", np.where(share == 0, "optical", "mixed"))
    auto = H.same_footing(footing(z, red, true, prior=names, flat_share=share, family=np.where(share == 1, "continuity", np.where(share == 0, "delayed", "mixed"))))
    flat = H.same_footing(footing(z, red, true, prior="flat", family="continuity"))
    assert np.isfinite(auto["shift"]).all() and np.abs(auto["shift"]).max() < 0.05 and auto["ok"] and 0.2 < flat["shift_range"]
    assert auto["table"].step_kept.iloc[-1] > flat["table"].step_kept.iloc[-1]


def test_same_footing_takes_fits_and_says_what_it_leaves_out(lsst_galaxy):
    t, z, _ = lsst_galaxy
    fits = [H.fit(t, z, z, **FAST), H.fit(t[t.band.isin(LSST)], z, z, prior="flat", **FAST), H.fit(t, z, z, family="delayed", **FAST), H.fit(t.iloc[:2], z, z, **FAST)]
    out = H.same_footing([f for f in fits if "logm_p50" in f], z=[0.2, 0.7, 0.7], edges=[0.1, 0.5, 1.0])
    assert not out["ok"] and out["table"].n.tolist() == [1, 1] and np.isnan(out["shift"][2]) and "delayed" in out["notes"][0]
    assert out["shift"][0] == 0.0 or out["shift"][0] < 0.02 and out["shift"][1] > 0.1
    few = H.same_footing(fits)
    assert few["ok"] is None and "60 are needed" in few["notes"][-1] and "without a mass" in few["notes"][1]
    with pytest.raises(ValueError, match="rest_red_um"):
        H.same_footing(pd.DataFrame(dict(logm_p50=[10.0], z_hel=[0.1])))
    with pytest.raises(ValueError, match="edges"):
        H.same_footing(fits, edges=[0.5, 0.1])

def test_independent_redshift_may_promote_a_rare_prior_mode(lsst_galaxy):
    t, z, _ = lsst_galaxy
    nodes = [.3, z]
    options = dict(discrete=True, z_cmb=nodes, **FAST)
    w = [.9999, .0001]
    independent = H.fit_pz(t, nodes, w, same_fluxes=False, **options)
    reference = H.fit_pz(t, nodes, w, same_fluxes=False, min_share=0., step=0., **options)
    assert reference["z_weights"][1] > .99
    assert independent["z_nodes"] == nodes and independent["pz_pruned"] == 0.
    np.testing.assert_allclose(independent["z_weights"], reference["z_weights"])
    assert independent["logm_p50"] == pytest.approx(reference["logm_p50"], abs=1.e-10)
    assert independent["grade_logm"] == "ok"
    shared = H.fit_pz(t, nodes, w, same_fluxes=True, **options)
    assert shared["z_nodes"] == [.3] and shared["pz_pruned"] == pytest.approx(.0001)
    assert shared["grade_logm"] == "bad"


def test_prior_tails_keep_their_redshift_resolution(lsst_galaxy):
    t, z, _ = lsst_galaxy
    nodes = [.3, .65, z]
    kw = dict(same_fluxes=False, discrete=True, z_cmb=nodes, min_share=0., **FAST)
    out = H.fit_pz(t, nodes, [1., .0002, .0003], **kw)
    np.testing.assert_allclose(out["z_nodes"], nodes)
    assert out["pz_pruned"] == 0.
    full = H.fit_pz(t, nodes, [1., .0002, .0003], step=0., **kw)
    np.testing.assert_allclose(out["z_weights"], full["z_weights"])


def test_deliberate_prior_pruning_reports_conditional_fit(lsst_galaxy):
    t, z, _ = lsst_galaxy
    nodes = [.3, z]
    out = H.fit_pz(t, nodes, [.000001, 1.], same_fluxes=False, discrete=True, z_cmb=nodes, min_share=.001, **FAST)
    assert out["n_z"] == 1 and out["z_nodes"] == [z]
    assert "pz_incomplete" in {flag["code"] for flag in out["flags"]}
    assert out["pz_pruned"] == pytest.approx(1.e-6/1.000001)
    assert out["grade_logm"] == "weak"


def test_prior_and_evidence_combine_before_exponentiation(lsst_galaxy, monkeypatch):
    # A deliberately extreme likelihood ratio. Normalizing in linear space erases the second mode.
    t, z, _ = lsst_galaxy
    original = H.fit
    def fit(*args, **kw):
        result = original(*args, **kw)
        out = result[0] if isinstance(result, tuple) else result
        out["log_evidence"] = 0. if args[1] < .5 else 600. * np.log(10.)
        return result
    monkeypatch.setattr(H, "fit", fit)
    a = H.fit_pz(t, [.3, z], [1.e300, 1.e-300], z_cmb=[.3, z], same_fluxes=False, discrete=True, **FAST)
    np.testing.assert_allclose(a["z_weights"], [.5, .5], rtol=1.e-10)
    assert a["pz_pruned"] == 0.


def test_unequal_node_widths_enter_the_independent_prior_once(lsst_galaxy):
    t, z, _ = lsst_galaxy
    nodes = np.array([.62, .64, z])
    opts = dict(same_fluxes=False, step=0., z_cmb=nodes, **FAST)
    a = H.fit_pz(t, nodes, [1., 1., 1.], **opts)
    b = H.fit_pz(t, nodes, [1., 4., 3.], discrete=True, **opts)
    np.testing.assert_allclose(a["z_weights"], b["z_weights"], rtol=1.e-10)
    assert a["pz_pruned"] == b["pz_pruned"] == 0.


def test_tiny_zero_redshift_mass_is_accounted_for(lsst_galaxy):
    t, z, _ = lsst_galaxy
    out = H.fit_pz(t, [0., z], [1.e-9, 1.], same_fluxes=False, z_cmb=[0., z], discrete=True, **FAST)
    assert out["n_z"] == 1 and out["pz_pruned"] == pytest.approx(1.e-9)
    assert "pz_incomplete" in {flag["code"] for flag in out["flags"]}
    with pytest.raises(ValueError, match="z 0"):
        H.fit_pz(t, [0., z], [1., 1.], same_fluxes=False, z_cmb=[0., z], discrete=True, **FAST)

def test_precompressed_stellar_band_coverage(lsst_galaxy):
    t, _, _ = lsst_galaxy
    g = H.grid()
    w, tr = g.filter(H.BANDS["lsst_u"].filt)
    # The positive support starts at the left end of the first rising segment.
    limit = w[max(0, np.flatnonzero(tr > 0)[0] - 1)] / g.lam[0] - 1.
    nodes = [limit - .001, limit + .0001]
    assert g.covers("lsst_u", np.mean(nodes)) and not g.covers("lsst_u", nodes[1])
    a = H.fit_pz(t, nodes, [1., 1.], z_cmb=nodes, same_fluxes=False, **FAST)
    assert "lsst_u" not in a["bands"] and "outside_grid" in {v["code"] for v in a["flags"]}
    b = H.fit_pz(t, nodes, [1., 1.], z_cmb=nodes, same_fluxes=False, bands=LSST[:3], **FAST)
    assert b["grade_logm"] == "bad" and b["n_z"] == 0
    assert {"outside_grid", "too_few_bands"} <= {v["code"] for v in b["flags"]}


def test_outside_grid_explained_even_if_all_fits_fail(lsst_galaxy):
    t, _, _ = lsst_galaxy
    a = H.fit_pz(t, [2.4, 2.8], [1., 1.], z_cmb=[2.4, 2.8], same_fluxes=False, bands=LSST[:3], **FAST)
    assert a["n_z"] == 0 and a["grade_logm"] == "bad"
    assert {"outside_grid", "too_few_bands"} <= {v["code"] for v in a["flags"]}
