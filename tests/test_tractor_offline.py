"""Synthetic catalogue cutouts only. No archive or dust-service requests allowed."""
import numpy as np
import pandas as pd
import pytest

from sncandler import bigphot, hosts, hostsed, query

D = 1. / 3600
RA, DEC = 0., 0.
LS_ID = (11010 << 42) | (836 << 22) | 3


def galaxy(at=-.2, **kw):
    row = dict(ra=(at*D) % 360, dec=0., shape_r=1., shape_e1=0., shape_e2=0., type="EXP", ref_cat="",
               brick_primary=True, release=11010, brickid=836, objid=3, sep=900.,
               flux_g=4., flux_r=5., flux_z=7., flux_ivar_g=4., flux_ivar_r=1., flux_ivar_z=4.,
               mw_transmission_g=.8, mw_transmission_r=.9, mw_transmission_z=.96)
    row.update(kw)
    return row


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("a local operation tried to access an archive")
    for f in ("fetch", "legacy_surveys", "irsa_ebv", "patient", "tap", "nearby_galaxies"):
        monkeypatch.setattr(query, f, unexpected)
    monkeypatch.setattr(bigphot, "galaxy", unexpected)
    monkeypatch.setattr(bigphot, "assemble", unexpected)


def test_whitespace_endianness_wraparound_and_exact_id():
    # A fitsio-like, big-endian table with vector columns, T/F flags and an invalid position.
    t = np.zeros(5, dtype=[("RA", ">f8"), ("DEC", ">f8"), ("TYPE", "S5"), ("BRICK_PRIMARY", "S1"),
                           ("LS_ID_DR11", ">i8"), ("ALLMASK", ">f4", (3,))])
    t["RA"] = [359.999, .002, 0., .0001, .0002]
    t["DEC"][3] = 1234.
    t["TYPE"] = [b"  EXP", b"DEV ", b"DUP ", b"EXP", b"PSF"]
    t["BRICK_PRIMARY"] = [b"T", b"T", b"T", b"T", b"F"]
    t["LS_ID_DR11"] = LS_ID + np.arange(5)
    orig = t.copy()
    c = query.tractor_rows(RA, DEC, t, radius=5.)
    assert c.type.tolist() == ["DUP", "EXP"] and "allmask" not in c
    assert c.ls_id.tolist() == [LS_ID+2, LS_ID]
    assert np.allclose(c.sep, [0.,3.6])
    assert c.ra.dtype.isnative
    assert np.array_equal(orig,t)


def test_astropy_masked_flags_flux_and_ids():
    from astropy.table import Table
    t = Table(rows=[galaxy(), galaxy(at=3.,objid=7)], masked=True)
    t["brick_primary"].mask[1] = True
    t["flux_r"].mask[0] = True
    t["ls_id_dr11"] = [LS_ID, LS_ID+4]
    t["ls_id_dr11"].mask[1] = True
    c = query.tractor_rows(RA,DEC,t)
    assert c.ls_id.tolist() == [LS_ID] and pd.isna(c.flux_r.iloc[0])


def test_preserve_identity_and_input():
    rows = pd.DataFrame([galaxy(at=6., objid=8), galaxy(type=b"EXP ")])
    before = rows.copy()
    t = query.tractor_rows(RA,DEC,rows)
    assert t.type.tolist() == ["EXP", "EXP"]
    assert t.ls_id.tolist() == [LS_ID, LS_ID+5]
    assert hosts.candidates_from_tractor(t).source_id.tolist() == t.ls_id.tolist()
    pd.testing.assert_frame_equal(rows,before)
    with pytest.raises(ValueError, match="ls_id"):
        query.tractor_rows(RA,DEC,rows.assign(ls_id=[LS_ID+5, LS_ID+1]))
    with pytest.raises(ValueError, match="floating"):
        query.tractor_rows(RA,DEC,rows.assign(ls_id=float(LS_ID)))
    with pytest.raises(ValueError, match="ra"):
        query.tractor_rows(RA,DEC,rows.drop(columns="ra"))
    with pytest.raises(ValueError, match="duplicate"):
        query.tractor_rows(RA,DEC,rows.assign(RA=0))
    with pytest.raises(ValueError, match="radius"):
        query.tractor_rows(RA,DEC,rows,radius=-1)


def test_offline_selection_for_heliocentric_z_and_missing_coverage():
    rows = pd.DataFrame([galaxy(at=72),galaxy(at=122,objid=20)])
    a = query.local_tables(RA,DEC,.01,rows,z_err=.0002)
    assert a["ls"].ls_id.tolist() == [LS_ID] and a["z_err"] == .0002
    assert a["radii"]["images"] == 120
    assert "ps1" in a["down"] and "ls" not in a["down"]
    b = query.local_tables(RA,DEC,.04,rows)
    assert b["ls"].empty and b["radii"]["images"] == 60
    assert query.decide_tables(RA,DEC,.04,b).status == "incomplete"
    assert "ls" in query.local_tables(RA,DEC,.04,None)["down"]
    with pytest.raises(ValueError, match="radius"):
        query.local_tables(RA,DEC,.01,rows,ls_radius=60.)


def test_atlas_outside_image_cone_requires_coverage():
    big = pd.DataFrame([dict(ra=85*D,dec=0.,a_arcsec=120.,q=.9,pa_deg=0.,galaxy="BIG",z=.04)])
    ls = pd.DataFrame([galaxy(at=85.,shape_r=30.,flux_r=1.e4)])
    kw = dict(tables={"sga":big, "sdss":pd.DataFrame()})
    short = query.local_tables(RA,DEC,.04,ls,ls_radius=60.,**kw)
    assert not short["ls_centres"][0][-1] and "ls_centre" in short["down"]
    assert "sdss" not in short["down"]
    assert short["ls"].empty
    full = query.local_tables(RA,DEC,.04,ls,ls_radius=100.,**kw)
    assert full["ls_centres"][0][-1] and "ls_centre" not in full["down"]
    assert full["ls"].fetched.tolist() == ["atlas"]
    extra = query.local_tables(RA,DEC,.04,ls,ls_centres=[(85*D,0.,5.)],**kw)
    pd.testing.assert_frame_equal(full["ls"],extra["ls"])
    assert query.decide_tables(RA,DEC,.04,extra).host is not None


def test_assemble_tractor_only_pinned_large_and_missing_dust():
    t = pd.DataFrame([galaxy(),galaxy(at=1.,objid=8,shape_r=5.,flux_r=130.)])
    t.loc[0,"mw_transmission_g"] = np.nan
    p = hostsed.assemble(RA,DEC,.001,tractor=t,ls_id=LS_ID)
    assert p.host["ls_id"] == LS_ID and p.checks["offline"]
    g = p.table.set_index("band")
    assert g.loc["decam_g","status"] == "rejected"
    assert g.loc["decam_r","flux"] == pytest.approx(5.*3.631/.9)
    assert p.checks["neighbour_flux_frac_2re"] == pytest.approx(26.)
    assert any("size" in m for m in p.checks["warnings"])
    assert hostsed.assemble(RA,DEC,.1,tractor=t,ebv_sfd=.01).host["ls_id"] == LS_ID+5
    p = hostsed.assemble(RA,DEC,.1,tractor=pd.DataFrame(),ls_id=LS_ID)
    assert p.checks["bad"] and not p.table.fit.any()
    for kw in (dict(sources=("ls","galex")),dict(sources="sdss"),dict(large="always")):
        with pytest.raises(ValueError, match="tractor"):
            hostsed.assemble(RA,DEC,.01,tractor=t,**kw)
    with pytest.raises(ValueError, match="tractor"):
        hostsed.assemble(RA,DEC,.01,tractor=None)


def test_offline_assembly_matches_equivalent_live_reply(monkeypatch):
    rows = pd.DataFrame([galaxy(),galaxy(at=3.,objid=8)])
    live = query.tractor_rows(RA,DEC,rows,radius=30.)
    monkeypatch.setattr(hostsed,"_ls_rows",lambda *args: live)
    a = hostsed.assemble(RA,DEC,.2,sources="ls",large="never")
    b = hostsed.assemble(RA,DEC,.2,tractor=rows,large="never")
    pd.testing.assert_frame_equal(a.table,b.table)
    assert a.host==b.host

@pytest.mark.parametrize("tag", ["L3", "L4", b"L4 "])
def test_sga_model_warning_carries_into_fit_even_if_small(tag):
    t = pd.DataFrame([galaxy(ref_cat=tag, shape_r=3.)])
    p = hostsed.assemble(RA, DEC, .05, tractor=t, ls_id=LS_ID)
    assert any("large galaxy" in s for s in p.checks["warnings"])
    out = hostsed.fit(p, .05, n_sfh=60, n_draws=80, systematics=False, ml_check=False)
    flags = [f for f in out["flags"] if f["code"] == "large_galaxy"]
    assert len(flags) == 1 and flags[0]["level"] == "check"


@pytest.mark.parametrize("bad", [0., -1., 1.001, np.inf, -np.inf])
def test_invalid_transmission_is_a_rejected_band_only(bad):
    t = pd.DataFrame([galaxy(mw_transmission_g=bad, ebv=.01)])
    p = hostsed.assemble(RA,DEC,.05,tractor=t,ls_id=LS_ID)
    a = p.table.set_index("band")
    assert a.loc["decam_g","status"] == "rejected" and not a.loc["decam_g","fit"]
    assert "transmission" in a.loc["decam_g","flags"]
    assert a.loc[["decam_r","decam_z"],"fit"].all()
    assert a.loc["decam_r","flux"] == pytest.approx(5.*3.631/.9)


@pytest.mark.parametrize("value", [np.inf, -np.inf, np.nan, 0., -1.])
def test_invalid_weight_cannot_describe_a_perfect_measurement(value):
    f,e = hostsed.nmgy_to_ujy(-3.,value)
    assert f == pytest.approx(-3.*3.631) and np.isnan(e)
    m = hostsed.tractor_measurements(galaxy(flux_ivar_g=value), bands=["g"])[0]
    assert m.status=="no_data" and not np.isfinite(m.err)


@pytest.mark.parametrize("change", [dict(flux_ivar_r=0.), dict(flux_ivar_r=np.inf),
                                    dict(mw_transmission_r=2.), dict(nobs_r=0), dict(nobs_r=np.inf)])
@pytest.mark.parametrize("which", [0,1])
def test_invalid_model_r_never_redirects_a_given_position(which,change):
    rows = [galaxy(nobs_r=2), galaxy(at=1.,objid=8,shape_r=5.,flux_r=130.,nobs_r=2)]
    rows[which].update(change)
    p = hostsed.assemble(RA,DEC,.05,tractor=pd.DataFrame(rows),ebv_sfd=.01)
    assert p.host["ls_id"]==LS_ID and "folded_from_sep_arcsec" not in p.checks
    f=p.checks["neighbour_flux_frac_2re"]
    assert np.isnan(f)
    assert p.checks["neighbour_r_missing_2re"] == (1 if which==1 else 0)
    if which==0:
        assert not p.table.set_index("band").loc["decam_r","fit"]
    assert not any("3x brighter" in w for w in p.checks["warnings"])


def test_an_omitted_band_is_never_required_for_the_neighbour_checks():
    t = pd.DataFrame([galaxy(),galaxy(at=1.,objid=8,shape_r=5.,flux_r=130.)])
    t = t.drop(columns=["flux_r","flux_ivar_r","mw_transmission_r"])
    p = hostsed.assemble(RA,DEC,.05,tractor=t)
    assert p.host["ls_id"]==LS_ID and np.isnan(p.checks["neighbour_flux_frac_2re"])
    assert set(p.table.loc[p.table.fit,"band"])=={"decam_g","decam_z"}


def test_signed_measurements_are_available_but_not_a_reference_for_a_flux_ratio():
    for f in (0., -1.):
        t = pd.DataFrame([galaxy(type="PSF", flux_r=f),galaxy(at=1.,objid=8,shape_r=5.,flux_r=130.)])
        p = hostsed.assemble(RA,DEC,.05,tractor=t)
        assert p.host["ls_id"]==LS_ID and np.isnan(p.checks["neighbour_flux_frac_2re"])
        r=p.table.set_index("band").loc["decam_r"]
        assert r["fit"] and r.flux==pytest.approx(f*3.631/.9)
        assert not any("3x brighter" in w for w in p.checks["warnings"])


def test_quick_mass_uses_the_same_transmission_domain(monkeypatch):
    from sncandler import measure
    r = galaxy(nobs_g=1,nobs_r=1,nobs_z=1,mw_transmission_g=1.3,flux_r=-2.)
    monkeypatch.setattr(measure, "stellar_mass", lambda f,e,*a,**kw: (f,e))
    f,e=measure.mass_from_tractor(r,.04,.04)
    assert set(f)==set(e)=={"r","z"}
    assert f["r"]==pytest.approx(-2./.9)
