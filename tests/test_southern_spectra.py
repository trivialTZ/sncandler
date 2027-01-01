"""SYNTHETIC public-schema 6dFGS and 2dFGRS. Never ask an archive."""

import numpy as np
import pandas as pd
import pytest

from sncandler import hosts as H, query as q, sky
from sncandler._redshifts import host_spec_mask

RA, DEC = 12.5, -30.0
CT = sky.C_KMS


def six(**kw):
    return {**dict(ra=RA, dec=DEC, Target=1234, Nm=1, Nz=1, cz=12001, e_cz=45, f_cz=0, r_cz=126, q_cz=4), **kw}


def two(**kw):
    return {**dict(ra=RA, dec=DEC, Name="TGS000Z001", SeqNum="000037", z=0.0401, q_z=4), "z.obs": 0.0400, **kw}


def one(record):
    return pd.DataFrame([record])


def vote(T, z=0.04, **kw):
    return q.decide_tables(RA, DEC, z, T, extra_votes=[H.Vote("SURVEY", RA, DEC)], **kw)


def test_native_combined_velocity_and_error_in_km_s():
    raw = one(six()).rename(columns=dict(ra="_RAJ2000", dec="_DEJ2000"))
    t = q.sixdf_rows(raw)
    assert t.z.iat[0] == 12001 / CT and t.z_err.iat[0] == 45 / CT
    assert t.src.iat[0] == "6dFGS" and t.is_spec.iat[0]
    assert str(t.source_id.iat[0]) == "1234"
    assert raw.columns[0] == "_RAJ2000" and "z" not in raw
    v = vote(dict(sixdf=t))
    assert v.host.zspec_src == "6dFGS" and v.host.zspec == 12001 / CT
    assert v.host.zspec_state == "consistent"
    assert not v.host.voters.count("6dFGS")
    assert vote(dict(sixdf=t), exclude={"6dFGS"}).host.zspec_state == "none"
    assert q.decide_tables(RA, DEC, 0.04, dict(sixdf=t)).host is None


@pytest.mark.parametrize(
    "kw",
    [
        dict(q_cz=9),
        dict(q_cz=6),
        dict(q_cz=2),
        dict(q_cz=None),
        dict(r_cz=392),
        dict(r_cz=250),
        dict(r_cz=17),
        dict(Nz=0),
        dict(Nz=1.5),
        dict(Nz=np.nan),
        dict(e_cz=0),
        dict(e_cz=-99),
        dict(e_cz=np.inf),
        dict(f_cz=1),
        dict(f_cz=4),
        dict(f_cz=65),
        dict(f_cz=-1),
        dict(f_cz=128),
        dict(f_cz=0.5),
        dict(f_cz=np.nan),
        dict(cz=np.nan),
        dict(cz=np.inf),
        dict(cz=-99999),
        dict(is_spec=False),
        dict(ra=np.nan),
        dict(dec=92.0),
    ],
)
def test_non_native_bad_or_conflicted_sixdf_remains_audit_only(kw):
    t = q.sixdf_rows(one(six(**kw)))
    assert len(t) == 1 and not t.is_spec.iat[0]
    assert H.SpecZ(t).at(RA, DEC)[2] == "none"
    assert vote(dict(sixdf=t)).host.zspec_state == "none"


def test_6df_agreement_bits_valid_for_multiple_spectra_and_blueshift():
    t = q.sixdf_rows(pd.DataFrame([six(f_cz=f, q_cz=4, Target=1230 + i, Nz=2, Nm=2, cz=-123) for i, f in enumerate([0, 16, 32, 64])]))
    assert t.is_spec.all() and (t.z < 0).all()
    assert H.SpecZ(t).at(RA, DEC)[0] == -123 / CT


def test_twodf_uses_heliocentric_redshift_and_text_id_only():
    raw = one(two())
    t = q.twodf_rows(raw)
    assert t.is_spec.all() and t.src.iat[0] == "2dFGRS" and t.source_id.iat[0] == "000037"
    assert t.z.iat[0] == 0.0401 and np.isnan(t.z_err.iat[0])
    assert H.SpecZ(t).at(RA, DEC) == (0.0401, "2dFGRS", "ok")
    assert vote(dict(twodf=t)).host.zspec_src == "2dFGRS"
    assert vote(dict(twodf=t), exclude={"2dFGRS"}).host.zspec_state == "none"
    with pytest.raises(ValueError, match="z"):
        q.twodf_rows(raw.drop(columns="z"))


@pytest.mark.parametrize(
    "kw",
    [
        dict(q_z=0),
        dict(q_z=1),
        dict(q_z=2),
        dict(q_z=3.5),
        dict(q_z=6),
        dict(q_z=9),
        dict(q_z=None),
        dict(z=0.0019),
        dict(z=0.0),
        dict(z=None),
        dict(z=-0.001),
        dict(z=99.0),
        dict(is_spec="False"),
        dict(ra=361.0),
        dict(dec=-100.0),
    ],
)
def test_twodf_bad_quality_and_stellar_near_zero_cases_are_not_evidence(kw):
    t = q.twodf_rows(one(two(**kw)))
    assert not t.is_spec.iat[0] and len(t) == 1
    assert vote(dict(twodf=t)).host.zspec_state == "none"


@pytest.mark.parametrize("value", [37, 37.0, None, "", np.nan])
def test_lost_serial_number_requires_reading_the_original(value):
    with pytest.raises(ValueError, match="SeqNum"):
        q.twodf_rows(one(two(SeqNum=value)))


def test_2df_quality_range_and_exact_six_digit_sequential_ids():
    t = q.twodf_rows(pd.DataFrame([two(q_z=q, SeqNum=f"{q:06d}", z=0.002) for q in (3, 4, 5)]))
    assert t.is_spec.tolist() == [False, True, True] and t.source_id.tolist() == ["000003", "000004", "000005"]


@pytest.mark.parametrize("key,t", [("sixdf", q.sixdf_rows(one(six(q_cz=3)))), ("twodf", q.twodf_rows(one(two(q_z=3))))])
def test_lower_confidence_redshifts_retained_for_review_only(key, t):
    assert len(t) == 1 and np.isfinite(t.z.iat[0]) and not t.is_spec.iat[0]
    assert t.review_only.iat[0]
    stale = t.drop(columns="review_only").assign(is_spec=True)
    assert not host_spec_mask(stale, default=True).any()
    assert vote({key: stale}).host.zspec_state == "none"
    desi = one(dict(ra=RA, dec=DEC, z=.09))
    d = vote({key: stale, "desi": desi}, z=.09)
    assert d.host.zspec == .09 and d.host.zspec_state == "consistent"


@pytest.mark.parametrize("row", [six(q_cz=3, r_cz=392), six(q_cz=3, f_cz=1), six(q_cz=4)])
def test_review_only_is_specific_to_an_otherwise_eligible_q3(row):
    assert not q.sixdf_rows(one(row)).review_only.iat[0]
    assert not q.twodf_rows(one(two(q_z=3, z=.0001))).review_only.iat[0]


@pytest.mark.parametrize("fn,row", [("twodf_rows", two()), ("sixdf_rows", six())])
def test_duplicate_native_ids_never_double_an_exposure(fn, row):
    t = getattr(q, fn)(pd.DataFrame([row, row]))
    assert len(t) == 2 and not t.is_spec.any()


def test_replay_rechecks_flags_even_after_combining_tables():
    a = q.sixdf_rows(one(six()))
    b = q.twodf_rows(one(two()))
    c = pd.DataFrame(
        [dict(src="DESI", rank=0, ra=RA, dec=DEC, z=0.04), dict(src="NED", rank=3, ra=RA, dec=DEC, z=0.04, zflag="SLS", is_spec=True)]
    )
    t = pd.concat([a, b, c], ignore_index=True)
    assert host_spec_mask(t, default=True).all()
    t.loc[0, "r_cz"] = 392
    t.loc[1, "q_z"] = 1
    assert host_spec_mask(t, default=True).tolist() == [False, False, True, True]
    assert vote(dict(sixdf=a.assign(r_cz=250), twodf=b.assign(q_z=9))).host.zspec_state == "none"
    assert not host_spec_mask(a.assign(z=0.12), default=True).iat[0]


def test_cross_survey_conflicts_and_hierarchy():
    s = q.sixdf_rows(one(six()))
    b = q.twodf_rows(one(two(z=0.0425)))
    s0 = vote(dict(sixdf=s, twodf=b))
    assert s0.host.zspec_src == "2dFGRS" and s0.klass == "doubtful"
    assert "discordant_spectra" in s0.review_flags
    desi = one(dict(ra=RA, dec=DEC, z=0.0401))
    assert vote(dict(desi=desi, sixdf=s)).host.zspec_src == "DESI"
    assert vote(dict(sdss=desi, twodf=b)).klass == "doubtful"
    assert vote(dict(ned=desi.assign(is_spec=True), sixdf=s)).host.zspec_src == "6dFGS"


def test_ambiguous_conflicts_and_nearby_fibres():
    a = two()
    b = two(SeqNum="009999", z=0.061)
    t = q.twodf_rows(pd.DataFrame([a, b]))
    assert H.SpecZ(t).at(RA, DEC)[2] == "ambiguous"
    assert vote(dict(twodf=t)).host.zspec_state == "ambiguous"
    s = q.sixdf_rows(one(six(dec=DEC + 2.0 / 3600.0)))
    assert vote(dict(sixdf=s)).host.zspec_state == "none"


@pytest.fixture
def archive(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("unexpected network request")

    monkeypatch.setattr(q, "_read", blocked)
    for k in (
        "panstarrs",
        "nearby_galaxies",
        "sdss_redshifts",
        "desi_redshifts",
        "ned_redshifts",
        "vizier_redshifts",
        "gaia",
        "nsc",
        "twomass_xsc",
        "galaxy_atlas",
        "legacy_surveys",
    ):
        monkeypatch.setattr(q, k, lambda *a, **kw: pd.DataFrame())
    calls = []

    def ask(tab, ra, dec, radius, columns, **kw):
        calls.append((tab, radius, columns, kw))
        if tab == "VII/259/6dfgs":
            return one(six())
        if tab == "VII/250/2dfgrs":
            assert "SeqNum" in kw["id_columns"]
            return one(two())
        pytest.fail(tab)

    monkeypatch.setattr(q, "vizier", ask)
    return calls


def test_off_by_default_opt_in_replays_and_never_implies_imaging(archive):
    a, down, T = q.find_host(RA, DEC, 0.04)
    assert archive == [] and "sixdf" not in T and "twodf" not in T
    a, down, T = q.find_host(RA, DEC, 0.04, southern_spectra=True)
    assert not down and len(archive) == 2
    assert a.host is None and T["sixdf"].is_spec.all() and T["twodf"].is_spec.all()
    assert sorted(x[0] for x in archive) == ["VII/250/2dfgrs", "VII/259/6dfgs"]
    assert vote(T).host.zspec_src == "2dFGRS"


def test_cone_radius_and_valid_empty_results(archive, monkeypatch):
    a = q.sixdf_redshifts(RA, DEC + 0.001, 2.0)
    assert not len(a) and "z_err" in a
    monkeypatch.setattr(q, "vizier", lambda *a, **kw: pd.DataFrame())
    for f in (q.sixdf_redshifts, q.twodf_redshifts):
        t = f(RA, DEC)
        assert not len(t) and {"ra", "dec", "z", "src", "z_err", "is_spec", "sep"} <= set(t)


def test_broken_columns_are_unavailable_not_blank(archive, monkeypatch):
    monkeypatch.setattr(q, "vizier", lambda *a, **kw: one(dict(ra=RA, dec=DEC, z=0.04)))
    a, down, T = q.find_host(RA, DEC, 0.04, southern_spectra=True)
    assert a.klass == "incomplete" and {"sixdf", "twodf"} <= set(down)
    assert T["sixdf"] is None and T["twodf"] is None


def test_no_unintentional_southern_calls(archive):
    with pytest.raises(ValueError, match="southern_spectra"):
        q.surroundings(RA, DEC, 0.04, southern_spectra="False")
    assert not archive


@pytest.mark.parametrize("key", ["ned", "glade"])
def test_other_valid_sources_survive_mixed_provenance(key):
    # An unrelated southern fibre should not turn the compilation's is_spec
    # column into an implicit NaN when combining already filtered responses.
    source = one(dict(ra=RA, dec=DEC, z=0.0401, is_spec=True))
    t = q.twodf_rows(one(two(dec=DEC + 0.01)))
    d = vote({key: source, "twodf": t})
    assert d.host.zspec_src == key.upper()
    assert d.host.zspec == 0.0401


def test_southern_conflicting_compilation_has_to_be_reviewed():
    source = one(dict(ra=RA, dec=DEC, z=0.24, is_spec=True))
    t = q.sixdf_rows(one(six()))
    d = vote(dict(glade=source, sixdf=t))
    assert d.host.zspec_src == "6dFGS" and "discordant_spectra" in d.review_flags


def test_explicitly_invalid_merged_data_ignored():
    t = q.twodf_rows(one(two()))
    for item in (t.assign(ra=373.0), t.assign(q_z=1), t.assign(is_spec=False)):
        assert vote(dict(twodf=item)).host.zspec_state == "none"
    assert vote(dict(twodf=t.assign(pedigree="sn_targeted_site_fibre"))).host.independent_z_state == "none"


def test_astrometry_with_lost_catalogue_identifier_is_not_reused():
    t = q.sixdf_rows(one(six()))
    with pytest.raises(ValueError, match="Target"):
        q.sixdf_rows(t.drop(columns=["Target"]))
    with pytest.raises(ValueError, match="source"):
        q.sixdf_rows(t.assign(src="SDSS"))
    assert H.SpecZ(t.assign(z=0.24)).at(RA, DEC)[2] == "none"


@pytest.mark.parametrize("key", ["sixdf", "twodf"])
def test_survey_location_rechecked_after_readback(key):
    row = q.sixdf_rows(one(six())) if key == "sixdf" else q.twodf_rows(one(two()))
    assert vote({key: row.assign(ra=RA + 360.0)}).host.zspec_state == "none"


def test_row_limit_failures_are_not_interpreted_as_no_spectra(monkeypatch):
    monkeypatch.setattr(q, "vizier", lambda *a, **kw: pd.DataFrame([two()] * 2000))
    with pytest.raises(q.SourceDown, match="row limit"):
        q.twodf_redshifts(RA, DEC)


def test_native_flags_survive_an_offline_cutout():
    t = q.twodf_rows(one(two()))
    saved = q.local_tables(RA, DEC, 0.04, None, tables={"twodf": t})
    assert vote(saved).host.zspec_src == "2dFGRS"
    assert t.is_spec.iat[0] and saved["twodf"].SeqNum.iat[0] == "000037"


@pytest.mark.parametrize("reader", [q.sixdf_rows, q.twodf_rows])
def test_empty_southern_list_has_a_boolean_filter_and_numeric_schema(reader):
    t = reader(pd.DataFrame())
    live = t[t.is_spec]
    assert pd.api.types.is_bool_dtype(t.is_spec)
    assert len(live) == 0 and "z_err" in live
    for k in ("ra", "dec", "z", "z_err", "rank"):
        assert live[k].dtype.kind == "f"
    assert t.source_id.str.startswith("0").sum() == 0
