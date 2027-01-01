"""Native DESI DR1 and SDSS DR17 quality and class must survive saved and mixed tables."""

import numpy as np
import pandas as pd
import pytest
from sncandler import hosts as H, query as Q
from sncandler._redshifts import host_spec_mask


def row(src, **extra):
    return dict(dict(ra=150.0, dec=0.0, z=0.08, src=src), **extra)


def decision(src, **extra):
    t = pd.DataFrame([row(src, **extra)])
    vote = H.Vote("SURVEY", 150.0, 0.0)
    return Q.decide_tables(150.0, 0.0, 0.08, {src.lower(): t}, extra_votes=[vote])


@pytest.mark.parametrize(
    "src,key,value",
    [
        ("SDSS", "SPECPRIMARY", 0),
        ("SDSS", "sciencePrimary", "false"),
        ("SDSS", "SPECPRIMARY", None),
        ("SDSS", "ZWARNING", pd.NA),
        ("SDSS", "CLASS", "SKY"),
        ("DESI", "ZCAT_PRIMARY", None),
        ("DESI", "ZWARN", np.nan),
        ("DESI", "DELTACHI2", np.inf),
        ("DESI", "DELTACHI2", pd.NA),
        ("DESI", "OBJTYPE", "SKY"),
        ("DESI", "OBJTYPE", "BAD"),
        ("DESI", "OBJTYPE", None),
        ("DESI", "SPECTYPE", "UNKNOWN"),
    ],
)
def test_failed_or_missing_native_quality_cannot_be_rescued_by_old_flag(src, key, value):
    flags = {key: value, "is_spec": True}
    t = pd.DataFrame([row(src, **flags)])
    assert not host_spec_mask(t, default=True).iat[0]
    assert H.SpecZ(t).t.empty
    d = decision(src, **flags)
    assert d.host is not None and np.isnan(d.host.zspec)
    assert d.host.zspec_state == "none"


@pytest.mark.parametrize("primary", ["SPECPRIMARY", "sciencePrimary"])
def test_native_primary_can_be_an_integer_text_or_boolean(primary):
    for value in (1, "1", 1.0, "True", True, "t"):
        assert decision("SDSS", **{primary: value, "class": " GALAXY ", "zWarning": "0"}).host.zspec == 0.08
    d = decision("SDSS", **{primary: True, "is_spec": False})
    assert np.isnan(d.host.zspec)


def test_quality_applies_to_its_own_survey_even_after_concatenation():
    t = pd.DataFrame(
        [
            row("SDSS", SPECPRIMARY=1, CLASS="GALAXY", ZWARNING=0),
            row("DESI", OBJTYPE=b"TGT ", SPECTYPE=b"GALAXY ", ZCAT_PRIMARY="t", ZWARN="0", DELTACHI2=41),
            row("NED", zflag="SLS", is_spec=True),
            row("SDSS", SPECPRIMARY=0, CLASS="GALAXY", ZWARNING=0),
            row("DESI", OBJTYPE="TGT", SPECTYPE="QSO", ZCAT_PRIMARY="t", ZWARN=0, DELTACHI2=None),
        ]
    )
    assert host_spec_mask(t, default=True).tolist() == [True, True, True, False, False]
    assert H.SpecZ(t).t.src.tolist() == ["SDSS", "DESI", "NED"]


def test_minimal_checked_rows_and_other_catalogues_do_not_need_native_columns():
    t = pd.DataFrame([row("DESI"), row("SDSS"), row("NED", is_spec=True, zflag="SLS")])
    assert len(H.SpecZ(t).t) == 3
    assert decision("DESI").host.zspec == 0.08 and decision("SDSS").host.zspec == 0.08
    assert decision("DESI", ZCAT_PRIMARY="t", OBJTYPE=" TGT ", DELTACHI2=41.0, ZWARN=0, SPECTYPE="QSO").host.zspec == 0.08


def test_repeat_cannot_manufacture_a_discordant_spectrum():
    a = row("SDSS", SPECPRIMARY=1, ZWARNING=0, CLASS="GALAXY")
    t = pd.DataFrame([a, dict(a, z=0.23, SPECPRIMARY=0)])
    cat = H.SpecZ(t)
    assert cat.at(150.0, 0.0, "EXP") == (0.08, "SDSS", "ok")
    d = Q.decide_tables(150.0, 0.0, 0.08, dict(sdss=t), extra_votes=[H.Vote("SURVEY", 150.0, 0.0)])
    assert d.host.zspec == 0.08 and "discordant_spectra" not in d.review_flags


@pytest.mark.parametrize("src,key", [("DESI", "SPECTYPE"), ("SDSS", "CLASS"), ("SDSS", "class"), ("DESI", "spectype")])
def test_direct_quasar_redshift_is_preserved_but_cannot_move_the_nucleus(src, key):
    left, right = 150.0, 150.0 + 3 / 3600.0
    ls = pd.DataFrame(
        [
            dict(ra=a, dec=0.0, type="EXP", shape_r=radius, shape_e1=0.0, shape_e2=0.0, flux_r=flux)
            for a, radius, flux in [(left, 4.0, 100.0), (right, 1.0, 70.0)]
        ]
    )
    image = pd.DataFrame([dict(ra=right, dec=0.0, KronRad=4.0, KronMag=19.0)])
    t = pd.DataFrame([row(src, ra=right, **{key: " QSO "})])
    d = Q.decide_tables(left + 0.15 / 3600.0, 0.0, 0.08, dict(ls=ls, ps1=image, **{src.lower(): t}), z_err=0.001)
    assert d.host.ra == left and d.runner_up.ra == right
    assert d.runner_up.zspec == 0.08
    g, h = H.Galaxy(left, 0.0), H.Galaxy(right, 0.0)
    assert not H.SpecZ(t).unique_nucleus(g, h, 0.08, 0.001, H.NEARBY)


def test_tap_aliases_keep_the_quoted_error_and_class(monkeypatch):
    def fetch(url, params, check, **kwargs):
        raw = b"RA,DEC,Z,Z_ERR,SPECTYPE\n150,0,.08,.00017,QSO\n"
        assert check(raw) == ""
        return raw

    monkeypatch.setattr(Q, "fetch", fetch)
    t = Q.desi_redshifts(150.0, 0.0)
    assert t.z_err.iat[0] == 0.00017 and t.spectype.iat[0] == "QSO"
    d = Q.decide_tables(150.0, 0.0, 0.08, dict(desi=t), extra_votes=[H.Vote("local", 150.0, 0.0)])
    assert d.host.zspec_err == 0.00017


@pytest.mark.parametrize("src,key", [("SDSS", "Z_ERR"), ("SDSS", "zErr"), ("DESI", "ZERR"), ("DESI", "Z_ERR")])
def test_native_error_names_reach_decision_and_spectrum_tree(src, key):
    item = row(src, **{key: 0.00017})
    assert H.SpecZ(pd.DataFrame([item])).measurement(150.0, 0.0, "EXP")[3] == 0.00017
    assert decision(src, **{key: 0.00017}).host.zspec_err == 0.00017


def test_error_aliases_survive_mixed_rows_without_borrowing():
    t = pd.DataFrame([row("SDSS", Z_ERR=0.00013), row("DESI", ra=156.0, ZERR=0.00018), row("DESI", ra=160.0, z_err=0.0002)])
    cat = H.SpecZ(t)
    assert [cat.measurement(ra, 0.0, "EXP")[3] for ra in [150.0, 156.0, 160.0]] == [0.00013, 0.00018, 0.0002]


def test_sdss_fits_and_cas_primary_columns_can_share_a_table():
    # One source uses the FITS name, the other the CAS name. Missing both fails.
    t = pd.DataFrame(
        [
            row("SDSS", SPECPRIMARY=1),
            row("SDSS", sciencePrimary="True"),
            row("SDSS", SPECPRIMARY=True, sciencePrimary=0),
            row("SDSS"),
            row("DESI", ZCAT_PRIMARY="t"),
        ]
    )
    assert host_spec_mask(t, default=True).tolist() == [True, True, False, False, True]


def test_nearby_catalogue_quality_and_aliases_survive_a_second_tree():
    big = pd.DataFrame(
        [dict(ra=150.0, dec=0.0, a_arcsec=9.0, z=0.018, Z_ERR=0.00021, z_src="SDSS", SPECPRIMARY=1, CLASS=" QSO ")]
    )
    _, cat = H._nearby_spectra(150.0, 0.0, big, None, ())
    assert cat.measurement(150.0, 0.0, "EXP")[3] == 0.00021
    assert cat.t.spectype.iat[0] == "QSO"
    changed, empty = H._nearby_spectra(150.0, 0.0, big.assign(SPECPRIMARY=0), None, ())
    assert pd.isna(changed.z.iat[0]) and empty is None


def test_invalid_delta_on_one_direct_survey_leaves_other_survey_unchanged():
    t = pd.DataFrame(
        [
            row("DESI", ZWARN=0, ZCAT_PRIMARY=True, DELTACHI2=np.nan, SPECTYPE="GALAXY", OBJTYPE="TGT"),
            row("SDSS", CLASS="GALAXY", ZWARNING=0, SPECPRIMARY=True),
        ]
    )
    assert H.SpecZ(t).at(150.0, 0.0, "EXP") == (0.08, "SDSS", "ok")


def test_merged_case_variants_preserve_explicit_warnings():
    t = pd.DataFrame(
        [
            row("DESI", ZWARN=0, DELTACHI2=55.0, ZCAT_PRIMARY=1),
            row("DESI", zwarn="0", deltachi2=102.0, zcat_primary=True),
            row("DESI", ZWARN=4, zwarn=0, DELTACHI2=89.0, zcat_primary=True),
            row("DESI", ZWARN=0, DELTACHI2=89.0, zcat_primary=1, ZCAT_PRIMARY=0),
            row("DESI", ZWARN=0, deltachi2=np.nan, ZCAT_PRIMARY=1),
            row("SDSS", CLASS="GALAXY"),
        ]
    )
    assert host_spec_mask(t, default=True).tolist() == [True, True, False, False, False, True]
