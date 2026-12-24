"""Awkward input for host names, redshift errors, saved tables and archives.  SYNTHETIC unless a line says REAL."""
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sncandler import dossier as D
from sncandler import hostcard as HC
from sncandler import hosts as H
from sncandler import labels, samples


def tractor(rows):
    t = pd.DataFrame(rows)
    for b in "grz":
        t["mw_transmission_" + b] = 1.0
    return H.candidates_from_tractor(t)


@pytest.mark.parametrize("sep", [1.0, 3.0, 4.5])
@pytest.mark.parametrize("z", [np.nan, 0.1])
def test_supernova_light_in_the_catalogue_does_not_beat_the_galaxy(sep, z):
    """The image table holds the supernova itself (r 21, type PSF) and a galaxy of r 19 less than 5 arcsec away; two families, one vote each."""
    gal = dict(ra=150 + sep / 3600, dec=0.0, type="EXP", shape_r=1.5, shape_e1=0.0, shape_e2=0.0, flux_g=15.0, flux_r=25.1, flux_z=35.0, ref_cat="")
    sn = dict(ra=150.0, dec=0.1 / 3600, type="PSF", shape_r=0.0, shape_e1=0.0, shape_e2=0.0, flux_g=4.0, flux_r=4.0, flux_z=4.0, ref_cat="")
    c = tractor([gal, sn])
    d = H.decide(150.0, 0.0, z, [H.Vote("DLR", 150.0, 0.1 / 3600), H.Vote("PROST", gal["ra"], 0.0)], [c], rules=H.NEARBY, z_err=0.001)
    assert d.host.type == "EXP"                 # not the supernova's own light


def test_missing_redshift_errors_written_as_minus_nine_do_not_join_everything():
    t = pd.DataFrame(dict(name=["a", "b"], ra=[10.0, 10.0001], dec=[0.0, 0.0], z=[0.1, 0.9], z_err=[-9.0, -9.0]))
    assert samples.merge_supernovae(t, z_err="z_err")[0].sn_id.nunique() == 2


def test_probability_of_a_saved_row_with_several_assumed_redshifts(tmp_path):
    ev = dict(z=np.nan, z_unknown=(0.3, 0.5, 0.8), depth_r=26.6, d_dlr=1.0, d_other=5.0, p_chance=0.01, spec="none", phot="none", rivals=0.0, profile=True, catalog="LSST")
    pd.DataFrame([ev]).to_csv(tmp_path / "e.csv", index=False)
    assert H.probability(pd.read_csv(tmp_path / "e.csv").iloc[0].to_dict()) == pytest.approx(H.probability(ev))


def test_text_source_ids_as_the_docstring_allows():
    t = pd.DataFrame(dict(ra=[1.0], dec=[1.0], a_arcsec=[1.0], q=[1.0], pa_deg=[0.0], flux=[1e3], source_id=["LSST-12"]))
    try:
        assert len(H.candidates_from_profiles(t, 31.4, catalog="LSST")) == 1
    except ValueError as e:
        assert "source_id" in str(e)


def test_unknown_host_redshift_is_not_evidence_against_the_host():
    assert H.redshift_state(np.nan, 0.5, 0.1) != "inconsistent"


@pytest.mark.parametrize("z", [0.06, 0.1])
def test_distance_error_when_the_redshift_error_is_as_large_as_the_redshift(z):
    """Truth (100,000 draws of z above .001): 0.7 in ln size, 1.6 in ln luminosity."""
    d = SimpleNamespace(err=lambda k: z)
    size, lum, _ = HC._flow_errors(d, z)
    assert size < 1.5 and lum < 3.5             # 4.6-4.8 and 9.5-10.0: set by the arbitrary floor 1e-5


def rubin_csv(path, **more):
    t = pd.DataFrame(dict(diaObjectId="171141216047988777", visit=np.arange(12), midpointMjdTai=61000.0 + np.arange(12), band=list("griz") * 3,
                          psfFlux=[5000.0] * 9 + [0.0] * 3, psfFluxErr=150.0, scienceFlux=9000.0)).assign(**more)
    t.to_csv(path, index=False)
    return path


def test_rubin_csv_drops_or_names_forced_fluxes_of_exactly_zero(tmp_path):
    t, src = D.read_lc(rubin_csv(tmp_path / "a.csv"))
    assert not (t.flux == 0).any()


def test_rubin_csv_uses_the_flags_it_holds(tmp_path):
    t, src = D.read_lc(rubin_csv(tmp_path / "b.csv", psfFlux_flag=[True] + [False] * 11, isDipole=[False, True] + [False] * 10))
    assert len(t) <= 10


def test_position_error_of_the_newer_ztf_objects_is_not_below_their_astrometry():
    """REAL: 39 supernovae with a ZTF and a Rubin mean position in ALeRCE lie 0.17 arcsec apart (median), 14 times the joint stated error."""
    o = dict(sigmara=0.0038, sigmadec=0.0038, ndet=150, meandec=10.0, step_id_corr="27.6.0")
    assert D.alerce_position_error(o) >= 0.05


def test_labels_that_deny_normal():
    for s in ("non-normal Ia", "Ia non-normal", "not a normal Ia", "subnormal Ia", "SNIa/SLSN"):
        assert labels.family(s) != "normal", s


def test_position_with_blanks_on_the_command_line():
    from sncandler import cli
    assert cli._position(["14 03 05.71 -54 16 25.2"]) == pytest.approx((210.773792, -54.273667))


def test_an_empty_reply_does_not_erase_a_stored_light_curve(tmp_path, monkeypatch):
    import json
    import os
    import time
    from sncandler import query as Q
    monkeypatch.setattr(Q, "cache_dir", lambda: tmp_path)
    monkeypatch.setattr(Q, "_turn", lambda host: None)
    now, reply = time.time() / 86400 + 40587, {}
    monkeypatch.setattr(Q, "_read", lambda full, timeout: json.dumps(reply).encode())
    n = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k in (40, 0, 41):
            reply["detections"] = [dict(mjd=now - i) for i in range(k)]
            n.append(len(D.alerce_lightcurve("ZTF26aaaaaaa")["detections"]))
            for p in tmp_path.rglob("*.json"):
                os.utime(p, (time.time() - 3 * 86400,) * 2)
    assert n == [40, 40, 41]


@pytest.mark.parametrize("text, name", [("PS1-16dtm", "PS16dtm"), ("PS1-10jh", "PS1-10jh"), ("PTF13asv", "iPTF13asv"), ("PTF11kx", "PTF11kx")])
def test_names_under_a_survey_that_had_ended(text, name):
    p = D.parse_name(text)
    assert p["name"] == name and bool(p["note"]) == (name != text)


def test_photometric_redshift_keeps_ratios_but_no_luminosity():
    """A spectrum 2.3 sigma from the adopted redshift: it may be the host, yet the distance belongs to its own redshift."""
    from test_hostcard import Spectra
    d, seen = Spectra().run_spectra(0.10, z_err=0.03)[:2]
    assert seen["used"] == ["SDSS"] and any("run again with the spectrum's redshift" in n for n in d.notes)
