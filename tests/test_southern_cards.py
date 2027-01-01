"""SYNTHETIC. Southern spectra must remain opt-in all the way to a host card."""

import numpy as np
import pandas as pd
import pytest

from sncandler import cli, dossier as D, hostcard, query as q, sky

RA, DEC = 12.5, -30.0


def six(**kw):
    row = dict(ra=RA, dec=DEC, Target=1234, Nz=1, cz=12001, e_cz=45, f_cz=0, r_cz=126, q_cz=4)
    return q.sixdf_rows(pd.DataFrame([{**row, **kw}])).assign(sep=0.)


def two(**kw):
    row = dict(ra=RA, dec=DEC, Name="TGS000Z001", SeqNum="000037", z=0.0401, q_z=4)
    return q.twodf_rows(pd.DataFrame([{**row, **kw}])).assign(sep=0.)


def found(t):
    ls = pd.DataFrame([dict(ra=RA, dec=DEC, type="SER", shape_r=2., shape_e1=0., shape_e2=0., flux_r=100.)])
    return q.decide_tables(RA+.0001, DEC, .04, dict(ls=ls, **t), z_err=.001)


@pytest.fixture
def archives(monkeypatch):
    seen = []
    monkeypatch.setattr(D, "_dust", lambda *a: None)
    monkeypatch.setattr(hostcard, "body", lambda *a: None)
    def install(k, frame):
        def result(ra, dec, radius):
            assert (ra, dec, radius) == (RA, DEC, 5.)
            seen.append(k)
            return frame.copy()
        monkeypatch.setattr(q, k + "_redshifts", result)
    for k in ("desi", "sdss", "sixdf", "twodf", "vizier"):
        install(k, pd.DataFrame())
    return seen, install


@pytest.mark.parametrize("at", [True, False])
def test_southern_errors_and_service_notes(archives, at, monkeypatch):
    seen, install = archives
    calls = []
    def lookup(*a, **kw):
        calls.append(kw)
        t = dict(sixdf=six(), twodf=two(q_z=2))
        return found(t), {}, t
    monkeypatch.setattr(q, "find_host", lookup)
    install("sixdf", six())
    install("twodf", two(q_z=2))
    d = D.build(ra=RA, dec=DEC, z=None if at else .04, parts=("host",), at_host=at,
                host_mode="quick", ls_layer="ls-dr11", southern_spectra=True)
    assert d.input["southern_spectra"] is True
    assert d.get("host_zspec") == 12001 / sky.C_KMS
    assert d.err("host_zspec") == 45 / sky.C_KMS
    assert d.values["host_zspec"]["source"].startswith("6dFGS")
    assert any("6dFGS" in v["service"] and v["status"] == D.FOUND for v in d.asked)
    assert any("2dFGRS" in v["service"] for v in d.asked)
    if at:
        assert not calls and seen == ["desi", "sdss", "twodf", "sixdf"]
        assert d.get("z") == d.get("host_zspec")
    else:
        assert not seen and len(calls) == 1 and calls[0]["southern_spectra"] is True
        assert calls[0]["ls_layer"] == "ls-dr11"


def test_centre_opt_in_and_pedigree(archives):
    seen, install = archives
    install("sixdf", six())
    install("twodf", two())
    d = hostcard.host(ra=RA, dec=DEC, at_host=True, mode="quick")
    assert d.get("host_zspec", None) is None and "southern_spectra" not in d.input
    assert seen == ["desi", "sdss", "vizier"]
    seen.clear()
    d = hostcard.host(ra=RA, dec=DEC, at_host=True, mode="quick", southern_spectra=True)
    assert seen == ["desi", "sdss", "twodf", "sixdf"]
    assert d.get("host_zspec") == .0401 and d.err("host_zspec", None) is None
    assert d.values["host_zspec"]["source"].startswith("2dFGRS")
    install("twodf", two().assign(pedigree="sn_transfer"))
    install("sixdf", six(r_cz=392).assign(is_spec=True))
    d = hostcard.host(ra=RA, dec=DEC, at_host=True, mode="quick", southern_spectra=True)
    assert d.get("host_zspec", None) is None
    assert seen[-1] == "vizier"


def test_centre_conflicts_and_leads(archives):
    seen, install = archives
    install("twodf", two(z=.12))
    install("sixdf", six())
    d = D.Dossier("SYN", dict(southern_spectra=True))
    hd = dict(klass="firm", decision=found({}), zspec=None)
    D._host_centre_z(d, hd, .04, .001)
    assert hd["klass"] == "doubtful" and hd["state"] == "ambiguous"
    assert hd["zspec"] is None and d.get("host_zspec", None) is None
    assert D.choose_redshift([], hd)[0] is None
    install("twodf", two(z=.12).assign(sep=1.51, dec=DEC+1.51/3600))
    d = hostcard.host(ra=RA, dec=DEC, at_host=True, mode="quick", southern_spectra=True)
    assert d.get("z") == 12001 / sky.C_KMS
    assert any("2dFGRS" in x for x in d.get("host_nearby_spectra"))


def test_failed_service_does_not_erase_another(archives, monkeypatch):
    seen, install = archives
    install("sixdf", six())
    def down(*a):
        raise q.SourceDown("timeout")
    monkeypatch.setattr(q, "twodf_redshifts", down)
    d = hostcard.host(ra=RA, dec=DEC, at_host=True, mode="quick", southern_spectra=True)
    assert d.get("z") == 12001 / sky.C_KMS
    assert any("2dFGRS" in i["service"] and i["status"] == D.FAILED for i in d.asked)


@pytest.mark.parametrize("flag", ["False", np.nan, 1])
def test_bool_required_before_search(archives, flag):
    with pytest.raises(ValueError, match="southern_spectra"):
        D.build(ra=RA, dec=DEC, parts=("host",), southern_spectra=flag, at_host=True)
    assert not archives[0]


@pytest.mark.parametrize("argv,service", [
    (["host", "12.5", "-30", "--find", "--ls-layer", "ls-dr11"], "find_host"),
    (["host", "12.5", "-30", "--at-host"], "build"),
    (["hosts", "input.csv", "--out", "hosts.csv"], "find_hosts"),
    (["sn", "--ra", "12.5", "--dec", "-30"], "build"),
])
def test_cli_options(monkeypatch, argv, service):
    class Reached(Exception):
        pass
    def inspect(*a, **kw):
        assert kw.get("southern_spectra") is True
        if "--ls-layer" in argv:
            assert kw["ls_layer"] == "ls-dr11"
        raise Reached
    monkeypatch.setattr(D if service == "build" else q, service, inspect)
    with pytest.raises(Reached):
        cli.main(argv + ["--southern-spectra"])
