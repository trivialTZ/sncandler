"""Synthetic nearby alternatives in PS1. All network calls are blocked."""
import json
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from sncandler import bigphot, cli, dossier as D, hostcard as C, hosts, hostsed, query

ID = 101234567890123457
LS = (10000 << 40) + (150 << 20) + 12
RA, DEC = 150., 0.


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def fail(*a, **kw):
        pytest.fail("unexpected lookup")
    for f in ["fetch", "legacy_surveys", "patient", "tap", "_legacy_field"]:
        monkeypatch.setattr(query, f, fail)
    monkeypatch.setattr(D, "_host_centre_z", lambda *a, **kw: None)
    monkeypatch.setattr(D, "_dust", lambda *a, **kw: None)
    monkeypatch.setattr(query, "irsa_ebv", lambda *a, **kw: {"sfd":.01})
    monkeypatch.setattr(bigphot, "galaxy", fail)
    monkeypatch.setattr(hostsed, "_ls_rows", fail)


def ps(oid, dx):
    r = dict(ra=RA+dx/3600., dec=0., objID=oid, primaryDetection=1, rKronRad=3., rPSFMag=18.)
    for b, m in zip("grizy", [17.5,16.8,16.4,16.,15.9]):
        r[b+"KronMag"], r[b+"KronMagErr"] = m, .035
    return r


@pytest.fixture
def field(monkeypatch):
    t = pd.DataFrame([ps(ID+1, .1), ps(ID, .4)])
    monkeypatch.setattr(hostsed, "ps1_kron", lambda *a, **kw:t)
    return t


def test_ps1_galaxy_uses_exact_row_and_records_which_one(field):
    d = D.build("one", RA, DEC, z=.04, parts=("host",), at_host=True, host_ps1_id=str(ID))
    assert d.input["host_ps1_id"] == d.get("host_requested_ps1_id") == d.get("host_ps1_id") == str(ID)
    assert d.get("host_phot_ra") == pytest.approx(field.ra.iloc[1])
    assert not set(d.values)&{"host_ls_id", "host_ls_layer", "z_phot_ls_id"}
    assert d.extra["host_phot"].host["ps1_objid"] == ID
    assert all(k.startswith("ps1_") for k in d.get("host_bands")) and len(d.get("host_bands"))==5
    assert "Kron" in d.values["host_photometry"]["note"]
    assert any("PS1" in s for s in d.notes)
    data = json.loads(json.dumps(d.as_dict()))
    assert D.flat(data)["host_ps1_id"] == str(ID)


def test_missing_requested_ps1_id_is_a_measurement_failure(field):
    d = D.build("one", RA, DEC, z=.04, parts=("host",), at_host=True, host_ps1_id=ID+2)
    assert d.get("host_requested_ps1_id") == str(ID+2)
    assert "host_ps1_id" not in d.values and "host_logm" not in d.values
    assert d.get("host_logm_grade") == "bad"


def test_automatic_decision_keeps_ps1_source_identity_with_a_legacy_layer(field, monkeypatch):
    d = D.Dossier("SN", {"ls_layer":"ls-dr11"})
    # Only the selected row was in the host search. A new, closer entry occurs in the photometric query.
    result = query.decide_tables(RA, DEC, .06, {"ps1":field.iloc[1:]})
    assert result.host.source_id == ID
    monkeypatch.setattr(query, "find_host", lambda *a, **kw: (result, {}, {"ps1":field}))
    hd = D._host(d, RA, DEC, .06, .001, None, False)
    assert d.get("host_requested_ps1_id") == str(ID)
    p,_ = C.body(d, hd, RA, DEC, .06, .06, .15)
    assert d.get("host_ps1_id") == str(ID) and p.host["ps1_objid"] == ID
    assert d.get("host_requested_ps1_id") == d.get("host_ps1_id")


@pytest.mark.parametrize("missing",[None,pd.NA])
def test_ps1_search_without_exact_id_does_not_measure_a_legacy_neighbour(missing):
    d = D.Dossier("one")
    h = hosts.Galaxy(RA,DEC,catalog="PS1",source_id=missing)
    p,o = C._sed(d,h,.07,.07)
    assert p is o is None and d.get("host_logm_grade") == "bad"
    assert any("PS1" in n for n in d.notes)


@pytest.mark.parametrize("mode", ["quick","standard"])
def test_photometric_redshift_and_quick_mass_cannot_come_from_nearby_ls_id(field,mode):
    d = D.build("pair", RA, DEC, parts=("host",), at_host=True, host_mode=mode, photo_z=True, host_ps1_id=ID)
    assert not {"z","z_phot","host_logm","host_logm_pz","host_ls_id"} & set(d.values)
    assert d.get("host_requested_ps1_id") == str(ID)
    if mode=="quick":
        assert "host_ps1_id" not in d.values
    else:
        assert d.get("host_ps1_id") == str(ID)


def table():
    return pd.DataFrame(dict(name=["pair"]*4, kind=["named","other","other","unseen"],catalog=["LS","PS1","PS1",None],
                             source_id=[str(LS),str(ID),None,None],ra=[RA,RA+.001,RA+.002,np.nan],dec=[0.,0.,0.,np.nan],
                             z=.05,z_source="transient",z_err=.001))


def test_alternatives_pass_ids_to_the_correct_route_and_invalidate_changed_id(monkeypatch,tmp_path):
    seen = []
    def build(name,host_ls_id=None,host_ps1_id=None,**kw):
        seen.append((host_ls_id,host_ps1_id))
        d = D.Dossier(name)
        if host_ps1_id:
            d.put("host_ps1_id",str(host_ps1_id))
        if host_ls_id:
            d.put("host_ls_id",str(host_ls_id))
        d.put("z",.05)
        d.put("host_logm",9.7,.12)
        d.put("host_logm_grade","ok")
        return d
    monkeypatch.setattr(D,"build",build)
    t=table()
    c=C.candidate_masses(t,tmp_path)
    assert seen==[(LS,None),(None,ID)]
    assert c.logm[:2].tolist()==[9.7,9.7]
    assert c.logm[2:].isna().all() and "missing PS1 identity" in c.logm_from[2]
    C.candidate_masses(t,tmp_path)
    assert len(seen)==2
    t.loc[1,"source_id"]=str(ID+1)
    C.candidate_masses(t,tmp_path)
    assert seen[-1]==(None,ID+1) and len(seen)==3


@pytest.mark.parametrize("wrong",[str(ID+1),None])
def test_unverified_candidate_mass_is_withheld(wrong,monkeypatch,tmp_path):
    def build(name,**kw):
        d = D.Dossier(name)
        if wrong is not None:
            d.put("host_ps1_id",wrong)
        d.put("host_logm",10.2,.1)
        return d
    monkeypatch.setattr(D,"build",build)
    a=C.candidate_masses(table().iloc[[1]],tmp_path)
    assert a.logm.isna().all() and "PS1 identity" in a.logm_from.iloc[0]


def test_candidate_id_as_a_common_default_or_unsafe_float_fails(tmp_path):
    with pytest.raises(ValueError,match="host_ps1_id"):
        C.candidate_masses(table(),tmp_path,host_ps1_id=ID)
    t=table().iloc[[1]].assign(source_id=float(ID))
    with pytest.raises(ValueError,match="ps1_id"):
        C.candidate_masses(t,tmp_path)


def test_card_validates_before_search_and_preserves_exact_text(tmp_path,monkeypatch):
    with pytest.raises(ValueError, match="at_host"):
        D.build("pair", RA, DEC, host_ps1_id=ID)
    with pytest.raises(ValueError, match="host_ps1_id"):
        D.build("pair", RA, DEC, at_host=True,host_ls_id=LS,host_ps1_id=ID)
    with pytest.raises(ValueError,match="ps1_id"):
        C.given_host(RA, DEC, ls_id=LS, ps1_id=ID)
    raw=tmp_path/"choices.csv"
    raw.write_text(f"name,ra,dec,host_ps1_id\npair,{RA},{DEC},{ID}\n")
    assert D.table_rows(raw)[0]["host_ps1_id"] == ID
    raw.write_text(f"name,ra,dec,host_ps1_id,host_ls_id\npair,{RA},{DEC},{ID},{LS}\n")
    with pytest.raises(ValueError,match="host_ps1_id"):
        D.table_rows(raw)
    raw.write_text(f"name,ra,dec,host_ps1_id\npair,{RA},{DEC},{ID}.0\n")
    with pytest.raises(ValueError,match="ps1_id"):
        D.table_rows(raw)
    call = Mock()
    monkeypatch.setattr(D,"build",call)
    C.host(ra=RA,dec=DEC,z=.04,at_host=True,host_ps1_id=str(ID))
    assert call.call_args.kwargs["host_ps1_id"] == str(ID)


@pytest.mark.parametrize("option,field,value",[("--ps1-id","host_ps1_id",ID),("--ls-id","host_ls_id",LS)])
def test_host_cli_takes_exact_id_only_with_one_galaxy_position(monkeypatch,option,field,value,capsys):
    call=Mock(return_value=D.Dossier("SYNTHETIC"))
    monkeypatch.setattr(D,"build",call)
    with pytest.raises(SystemExit,match="--at-host"):
        cli.main(["host","150","0","--z",".05",option,str(value)])
    with pytest.raises(SystemExit,match="--list"):
        cli.main(["host","--list","missing","--at-host",option,str(value),"--out","unused"])
    cli.main(["host","150","0","--at-host","--z",".05",option,str(value),"--json"])
    assert str(call.call_args.kwargs[field])==str(value)
    capsys.readouterr()


@pytest.mark.parametrize("remove", ["absent","empty","masked"])
def test_named_catalogue_needs_identity_even_when_id_column_was_removed(remove,tmp_path,monkeypatch):
    def forbidden(*a,**kw):
        pytest.fail("cannot identify a missing catalogue row")
    monkeypatch.setattr(D,"run_list",forbidden)
    t = table().iloc[:2]
    if remove == "absent":
        t = t.drop(columns="source_id")
    else:
        t = t.assign(source_id=" " if remove=="empty" else pd.NA)
    a=C.candidate_masses(t,tmp_path)
    assert a.logm.isna().all()
    assert a.logm_from.tolist()==["none: missing LS identity","none: missing PS1 identity"]


def test_cli_marks_simultaneous_ps1_and_legacy_choices_incompatible(monkeypatch):
    def forbidden(*a,**kw):
        pytest.fail("invalid combination")
    monkeypatch.setattr(D,"build",forbidden)
    with pytest.raises(SystemExit,match="--ls-layer"):
        cli.main(["host","150","0","--at-host","--ps1-id",str(ID),"--ls-layer","ls-dr11"])
