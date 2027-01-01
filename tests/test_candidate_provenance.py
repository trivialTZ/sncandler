"""Synthetic alternate hosts, including a close pair and a rerun under the same name."""

import json
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from sncandler import dossier as d, hostcard as hc, hosts, hostsed, query

RA, DEC = 33.0, -1.0
ID = 48422495593693187


def field():
    r = dict(
        ra=RA,
        dec=DEC,
        type="SER",
        sep=0.0,
        shape_r=3.0,
        shape_e1=0.0,
        shape_e2=0.1,
        flux_g=50.0,
        flux_r=100.0,
        flux_i=115.0,
        flux_z=120.0,
        z_phot_median=0.55,
        z_phot_l95=0.43,
        z_phot_u95=0.64,
        ls_id=ID,
    )
    return pd.DataFrame(
        [
            r,
            dict(
                r,
                ra=RA + 0.0001,
                sep=0.36,
                shape_r=0.3,
                flux_r=4.0,
                ls_id=ID + 1,
                z_phot_median=0.03124,
                z_phot_l95=0.021112,
                z_phot_u95=0.047651,
            ),
        ]
    )


def choices():
    return pd.DataFrame(
        [
            dict(
                sn=0,
                name="pair",
                slot=0,
                kind="named",
                catalog="LS",
                source_id=str(ID),
                p=0.8,
                ra=RA,
                dec=DEC,
                z=0.041,
                z_err=0.00031,
                z_source="transient",
            ),
            dict(
                sn=0,
                name="pair",
                slot=1,
                kind="other",
                catalog="LS",
                source_id=str(ID + 1),
                p=0.2,
                ra=RA + 0.0001,
                dec=DEC,
                z=0.03124,
                z_err=np.nan,
                z_source="host_zphot",
            ),
            dict(sn=0, name="pair", slot=2, kind="unseen", catalog=None, source_id=None, p=0.0),
        ]
    )


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def fail(*a, **kw):
        pytest.fail("unexpected external request")

    monkeypatch.setattr(query, "fetch", fail)
    monkeypatch.setattr(d, "_host_centre_z", lambda *a, **kw: None)


def test_candidates_keep_exact_source_and_redshift_kind(tmp_path, monkeypatch):
    seen = []

    def build(name, ra, dec, z=None, z_err=None, host_ls_id=None, **kw):
        seen.append((host_ls_id, z, z_err))
        card = d.Dossier(name)
        if z is None:
            card.put("host_logm_pz", 9.81, 0.32)
            card.put("host_logm_pz_photometry_hash", "ph1:" + "b"*64)
            card.put("host_logm_pz_grade", "weak")
            card.put("z_phot", 0.03124)
        else:
            card.put("z", z)
            card.put("host_logm", 10.002, 0.11)
            card.put("host_logm_photometry_hash", "ph1:" + "a"*64)
            card.put("host_logm_grade", "ok")
            card.put("host_logm_scale", "hostsed")
        return card

    monkeypatch.setattr(d, "build", build)
    c = choices()
    out = hc.candidate_masses(c, tmp_path)
    assert seen == [(ID, 0.041, 0.00031), (ID + 1, None, None)]
    assert out.logm_from.tolist() == ["z", "photo-z", ""]
    assert out.logm_grade.tolist() == ["ok", "weak", ""]
    np.testing.assert_allclose(out.logm_z, [0.041, 0.03124, np.nan], equal_nan=True)
    assert out.logm.tolist()[:2] == [10.002, 9.81]
    assert out.logm_photometry_hash.tolist() == ["ph1:"+"a"*64, "ph1:"+"b"*64, ""]
    assert c.z.iloc[1] == 0.03124 and "logm" not in c
    # Reusing the same positions but replacing an object ID invalidates exactly that measurement.
    hc.candidate_masses(c, tmp_path)
    assert len(seen) == 2
    c.loc[1, "source_id"] = str(ID + 2)
    hc.candidate_masses(c, tmp_path)
    assert seen[-1] == (ID + 2, None, None) and len(seen) == 3


def test_duplicate_index_is_not_a_scientific_identifier(tmp_path, monkeypatch):
    def build(name, ra, **kw):
        card = d.Dossier(name)
        card.put("host_logm", 10.1 if ra == RA else 8.7, 0.3)
        return card

    monkeypatch.setattr(d, "build", build)
    c = choices().set_axis([4, 4, 4])
    out = hc.candidate_masses(c, tmp_path)
    assert list(out.index) == [4, 4, 4]
    np.testing.assert_allclose(out.logm, [10.1, 8.7, np.nan], equal_nan=True)


def test_pinned_quick_card_does_not_measure_a_brighter_neighbour(monkeypatch):
    monkeypatch.setattr(hostsed, "_ls_rows", lambda *a: field())
    q = mock.Mock(return_value=None)
    monkeypatch.setattr(hc, "_quick", q)
    card = d.build("pair", RA, DEC, 0.041, at_host=True, parts=("host",), host_mode="quick", host_ls_id=str(ID + 1))
    assert q.call_args.args[1].ls_id == ID + 1
    assert card.get("host_ls_id") == str(ID + 1)
    assert "host_folded" not in card.values
    for wrong in [field().iloc[:1], pd.concat([field(), field()])]:
        q.reset_mock()
        monkeypatch.setattr(hostsed, "_ls_rows", lambda *a: wrong)
        v = d.build("pair", RA, DEC, 0.041, at_host=True, parts=("host",), host_mode="quick", host_ls_id=ID + 1)
        q.assert_not_called()
        assert "host_logm" not in v.values and "host_ls_id" not in v.values


def test_photo_z_and_standard_sed_are_for_the_same_profile(monkeypatch):
    monkeypatch.setattr(query, "legacy_surveys", lambda *a, **kw: field())
    ph = hostsed.Photometry(
        pd.DataFrame(dict(band=["decam_g"], source=["LS"], status=["ok"], fit=[True])),
        [],
        {},
        dict(ls_id=ID + 1, ra=RA + 0.0001, dec=DEC),
    )
    ass = mock.Mock(return_value=ph)
    monkeypatch.setattr(hostsed, "assemble", ass)
    monkeypatch.setattr(hc, "mass_photoz", mock.Mock())
    o = d.build("pair", RA, DEC, at_host=True, parts=("host",), photo_z=True, host_ls_id=ID + 1)
    assert o.get("z_phot") == 0.03124 and o.get("z_phot_95") == [0.021112, 0.047651]
    assert "z" not in o.values
    assert ass.call_args.kwargs["ls_id"] == ID + 1
    assert o.get("host_ls_id") == str(ID + 1)
    assert o.get("host_phot_ra") == RA + 0.0001
    assert hc.mass_photoz.call_args.args[1:] == (0.03124, 0.021112, 0.047651)
    hd = hc.given_host(RA, DEC, ls_id=ID + 3)
    assert d._photo_z(d.Dossier("pair"), hd) is None


def test_list_ids_are_validated_before_archive_calls(tmp_path):
    path = tmp_path / "in.csv"
    path.write_text(f"name,ra,dec,host_ls_id\npair,{RA},{DEC},{ID}\n")
    assert d.table_rows(path)[0]["host_ls_id"] == ID
    with pytest.raises(ValueError, match="at_host"):
        d.build("pair", RA, DEC, host_ls_id=ID)
    for bad in ("4.8422495593693187e+16", "4.0", "-1", "NaN", str(2**63)):
        path.write_text(f"name,ra,dec,host_ls_id\npair,{RA},{DEC},{bad}\n")
        with pytest.raises(ValueError, match="ls_id"):
            d.table_rows(path)
    with pytest.raises(ValueError, match="ls_id"):
        hc.candidate_masses(choices().assign(source_id=[float(ID), float(ID + 1), np.nan]), tmp_path)


def test_transient_error_follows_only_its_own_redshift():
    raw = dict(
        name="a",
        status="ok",
        host_ra=RA,
        host_dec=DEC,
        host_source_id=str(ID),
        host_catalog="LS",
        others="",
        z=0.041,
        z_err=0.003,
        host_zspec=0.05,
        p_host=0.99,
        p_none=0.01,
    )
    t = pd.DataFrame([raw, dict(raw, name="b", z=-99.0)])
    c = hosts.candidate_table(t)
    np.testing.assert_allclose(c.z_err, [0.003, 0.003, np.nan, np.nan], equal_nan=True)
    assert c.z_source.tolist() == ["transient", "transient", "host_zspec", "missing"]
    assert hosts.candidate_table(t, z=[0.05, 0.06]).z_err.isna().all()
    x = hosts.candidate_table(t, z=[0.05, 0.06], z_err=[0.001, 0.02])
    np.testing.assert_allclose(x.z_err, [0.001, 0.001, 0.02, 0.02])
    with pytest.raises(ValueError, match="z_err"):
        hosts.candidate_table(t, z_err=[0.001])


def test_unreliable_floats_do_not_become_source_ids():
    raw = dict(
        name="a",
        status="ok",
        host_ra=RA,
        host_dec=DEC,
        host_catalog="LS",
        z=0.041,
        p_host=0.8,
        p_none=0.01,
        others=json.dumps(
            [
                dict(ra=RA, dec=DEC, catalog="LS", source_id=float(ID), light=0.2),
                dict(ra=RA, dec=DEC, catalog="LS", source_id=ID + 1, light=0.1),
            ]
        ),
    )
    with pytest.warns(UserWarning, match="floating-point"):
        c = hosts.candidate_table(pd.DataFrame([dict(raw, host_source_id=32.4)]))
    assert c.source_id.isna().tolist() == [True, True, False, True]
    assert c.source_id.iloc[2] == str(ID + 1)
    single = pd.DataFrame([dict(raw, host_source_id=np.float32(2**24 + 1), others="")])
    with pytest.warns(UserWarning, match="floating-point"):
        assert hosts.candidate_table(single).source_id.isna().all()


def test_resume_checks_sed_grids_including_online_cache(tmp_path, monkeypatch):
    from sncandler import sedgrids

    local, default = tmp_path / "local", tmp_path / "default"
    local.mkdir()
    default.mkdir()
    monkeypatch.setenv("SNCANDLER_SED", str(local))
    monkeypatch.setattr(sedgrids, "cache_folder", lambda: default)

    def sig():
        return d._list_signature(dict(name="x", ra=RA, dec=DEC, host_ls_id=ID), dict(at_host=True))

    vals = [sig()]
    for grid in [default / sedgrids.SSP, local / sedgrids.SSP, local / sedgrids.INDEX]:
        grid.write_bytes(b"dummy")
        vals.append(sig())
        grid.write_bytes(b"other")
        vals.append(sig())
        assert vals[-1] == sig()
    assert None not in vals and len(set(vals)) == len(vals)


def test_no_unrelated_z_or_identity_in_a_candidate_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "build", lambda **kw: d.Dossier("test"))
    for k in ("z", "z_err", "host_ls_id"):
        with pytest.raises(ValueError, match=k):
            hc.candidate_masses(choices(), tmp_path, **{k: ID if k == "host_ls_id" else 0.1})


def test_host_convenience_function_accepts_pinned_galaxies(monkeypatch):
    monkeypatch.setattr(d, "build", mock.Mock())
    hc.host(ra=RA, dec=DEC, z=0.04, at_host=True, host_ls_id=str(ID))
    assert d.build.call_args.kwargs["host_ls_id"] == str(ID)
