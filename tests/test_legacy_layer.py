"""When a profile has already been chosen, never re-observe a different release at the same coordinates."""
import pandas as pd
import pytest

from sncandler import bigphot, cli, dossier, hostcard, hosts, hostsed, query as q

RA, DEC = 150., 0.
LAYERS = [(9010, "ls-dr9-south"), (9011, "ls-dr9-north"), (10000, "ls-dr10"),
          (10002, "ls-dr10"), (11010, "ls-dr11"), (11011, "ls-dr11")]


def row(release, offset=0., objid=1105):
    d = dict(release=release, brickid=123, objid=objid, type="EXP", shape_r=3., shape_e1=0., shape_e2=0.,
             ra=RA+offset/3600., dec=DEC, sersic=1., ref_cat="", ebv=.02, sep=abs(offset),
             z_phot_l95=.03, z_phot_l68=.04, z_phot_median=.051, z_phot_u68=.065, z_phot_u95=.08)
    for b,f in zip(["g","r","z","w1","w2"],[150.,310.,550.,300.,210.]):
        d.update({"flux_"+b:f, "flux_ivar_"+b:10., "mw_transmission_"+b:.91, "nobs_"+b:7})
    t = pd.DataFrame([d])
    t["ls_id"] = hosts._tractor_ids(t)
    return t


@pytest.fixture
def archives(monkeypatch):
    def block(*a,**kw):
        pytest.fail("an unmocked archive query")
    for name in ("_read","fetch","tap"):
        monkeypatch.setattr(q,name,block)
    for k in ("panstarrs","nearby_galaxies","sdss_redshifts","desi_redshifts","ned_redshifts","vizier_redshifts","gaia","nsc","twomass_xsc","galaxy_atlas"):
        monkeypatch.setattr(q,k,lambda *a,**kw:pd.DataFrame())
    monkeypatch.setattr(bigphot,"galaxy",lambda *a,**kw:None)
    requests=[]
    def install(release,override=None):
        layer=dict(LAYERS)[release]
        def ask(ra,dec,radius=60.,layers=None,photo_z=False,**kw):
            requests.append((layers,photo_z,kw.get("all_columns",False)))
            chosen=release if layers==(layer,) else 10000
            t=row(chosen if override is None else override,round((ra-RA)*3600.),objid=1105 if abs(ra-RA)<.01 else 7)
            t["layer"]=layers[0] if layers else "ls-dr10"
            return q._cone(t,ra,dec,radius)
        monkeypatch.setattr(q,"legacy_surveys",ask)
        return requests
    return install


@pytest.mark.parametrize("release,layer", LAYERS)
def test_pin_requests_the_release_of_the_measured_object(archives,release,layer):
    asked=archives(release)
    key=int(row(release).ls_id.iat[0])
    p=hostsed.assemble(RA,DEC,.1,ls_id=str(key),ebv_sfd=.02,sources="ls",large="never")
    assert asked==[((layer,),False,True)]
    assert p.host["ls_id"]==key and p.host["layer"]==layer and p.host["release"]==release
    assert p.table.fit.sum()==5


@pytest.mark.parametrize("release,layer", LAYERS)
def test_given_host_photoz_and_quick_follow_id(archives,release,layer):
    asked=archives(release)
    key=int(row(release).ls_id.iat[0])
    hd=hostcard.given_host(RA,DEC,ls_id=key)
    d=dossier.Dossier("SYN",{})
    assert dossier._photo_z(d,hd) is not None
    assert d.get("z_phot_ls_id")==str(key)
    got=hostcard._row_at(d,RA,DEC,key)
    assert got.ls_id==key
    assert asked==[((layer,),True,False),((layer,),False,True)]


def test_keep_large_galaxy_centre_and_cone_on_one_layer(archives,monkeypatch):
    asked=archives(11010)
    sga=pd.DataFrame([dict(name="BIG",galaxy="BIG",ra=RA+70/3600.,dec=DEC,
                           a_arcsec=80.,q=1.,pa_deg=0.,z=.035,z_kind="spec",z_src="SGA")])
    monkeypatch.setattr(q,"galaxy_atlas",lambda *a:sga)
    t,bad=q.gather(RA,DEC,.035,ls_layer="ls-dr11")
    assert not bad and asked==[(("ls-dr11",),True,False),(("ls-dr11",),False,False)]
    assert set(t["ls"].release)=={11010} and set(t["ls"].fetched)=={"cone","atlas"}
    assert t["ls_layer"]=="ls-dr11" and t["ls_centres"][0][-1]


def test_release_selection_propagates_to_find_and_list(archives,tmp_path):
    asked=archives(11010)
    d,problems,t=q.find_host(RA,DEC,.05,ls_layer="ls-dr11")
    assert not problems and d.host.source_id==row(11010).ls_id.iat[0]
    assert t["ls_layer"]=="ls-dr11"
    x=pd.DataFrame([dict(name="A",ra=RA,dec=DEC,z=.05)])
    result=q.find_hosts(x,tmp_path/"a.csv",ls_layer="ls-dr11",verbose=False)
    assert str(result.host_source_id.iat[0])==str(d.host.source_id)
    assert asked==[(("ls-dr11",),True,False)]*2
    q.find_hosts(x,tmp_path/"a.csv",verbose=False)
    assert len(asked)==3 and asked[-1][0] is None


def test_mismatched_release_is_not_an_empty_sky(archives):
    archives(11010,override=10000)
    d,b,t=q.find_host(RA,DEC,.05,ls_layer="ls-dr11")
    assert d.status=="incomplete" and d.host is None and "ls" in b
    assert t["ls"] is None and "release" in b["ls"]


def test_invalid_layer_and_conflict_fail_before_query(archives):
    called=archives(11010)
    for layer in ["ls-dr8","bad","ls-dr10/1",("ls-dr10","ls-dr11")]:
        with pytest.raises(ValueError,match="ls_layer"):
            q.gather(RA,DEC,.1,ls_layer=layer)
    k=int(row(11010).ls_id.iat[0])
    with pytest.raises(ValueError,match="ls_layer"):
        hostsed.assemble(RA,DEC,.1,ls_id=k,ls_layer="ls-dr10")
    with pytest.raises(ValueError,match="ls_layer"):
        dossier.build("x",RA,DEC,.1,host_ls_id=k,at_host=True,ls_layer="ls-dr10",parts=("host",))
    with pytest.raises(ValueError,match="ls_layer"):
        hostsed.assemble(RA,DEC,.1,tractor=row(11010),ls_layer="ls-dr11")
    assert not called


def test_explicit_unpinned_catalogue_and_native_default(archives):
    called=archives(11010)
    opts=dict(large="never",sources="ls")
    a=hostsed.assemble(RA,DEC,.03,ls_layer="ls-dr11",**opts)
    b=hostsed.assemble(RA,DEC,.03,**opts)
    assert a.host["release"]==11010 and b.host["release"]==10000
    assert [x[0] for x in called]==[("ls-dr11",),None]


def test_card_report_layer_at_supplied_galaxy(archives,monkeypatch):
    called=archives(11010)
    monkeypatch.setattr(hostcard,"_quick",lambda *args:None)
    card=dossier.build("SYN",RA,DEC,.1,host_mode="quick",at_host=True,ls_layer="ls-dr11",parts=("host",))
    assert card.input["ls_layer"]==card.get("host_ls_layer")=="ls-dr11"
    assert card.get("host_ls_id")==str(row(11010).ls_id.iat[0])
    assert called==[(("ls-dr11",),False,True)]


def test_cli_reaches_the_same_profile(archives,capsys):
    asked=archives(11010)
    cli.main(["host","150","0","--z",".05","--find","--ls-layer","ls-dr11"])
    assert asked==[(("ls-dr11",),True,False)]
    capsys.readouterr()


def test_a_cached_different_reduction_cannot_win_over_requested_order(monkeypatch):
    calls=[]
    def fake(url,*args,**kw):
        layer=url.split("/")[-2]
        cache_only=getattr(q._LOCAL,"cache_only",False)
        calls.append((layer,cache_only))
        if layer=="ls-dr10" and cache_only:
            raise q.SourceDown("SYNTHETIC missing from cache")
        return b"No catalog sources"
    monkeypatch.setattr(q,"fetch",fake)
    t=q.legacy_surveys(RA,DEC)
    assert t.empty and t.attrs["layer"]=="ls-dr10"
    assert all(layer=="ls-dr10" for layer,_ in calls)


def test_single_layer_string_and_real_outage(monkeypatch):
    asked=[]
    def fake(url,*args,**kw):
        layer=url.split("/")[-2]
        asked.append(layer)
        if layer=="ls-dr10":
            raise q.SourceDown("SYNTHETIC DR10 outage")
        return b"No catalog sources"
    monkeypatch.setattr(q,"fetch",fake)
    t=q.legacy_surveys(RA,DEC,layers="ls-dr11")
    assert t.attrs["layer"]=="ls-dr11" and asked==["ls-dr11"]
    t=q.legacy_surveys(RA,DEC)
    assert t.attrs["layer"]=="ls-dr9-south"
    assert asked==["ls-dr11","ls-dr10","ls-dr9-south"]
    with pytest.raises(q.SourceDown,match="DR10 outage"):
        q.legacy_surveys(RA,DEC,layers=("ls-dr10",))
    with pytest.raises(ValueError,match="layers"):
        q.legacy_surveys(RA,DEC,layers=())


def test_layer_on_cached_empty_field_governs_remote_centre(archives,monkeypatch):
    archives(11010)
    asked=[]
    def lookup(ra,dec,radius,layers=None,**kw):
        asked.append(layers)
        t=pd.DataFrame() if not layers else row(9010,70.)
        t.attrs["layer"]="ls-dr9-south"
        return t
    monkeypatch.setattr(q,"legacy_surveys",lookup)
    sga=pd.DataFrame([dict(name="BIG",galaxy="BIG",ra=RA+70/3600.,dec=DEC,
                           a_arcsec=80.,q=1.,pa_deg=0.,z=.035,z_kind="spec",z_src="SGA")])
    monkeypatch.setattr(q,"galaxy_atlas",lambda *a:sga)
    t,b=q.gather(RA,DEC,.035)
    assert not b and asked==[None,("ls-dr9-south",)]
    assert t["ls_layer"]=="ls-dr9-south"
    assert t["ls"].release.tolist()==[9010]
