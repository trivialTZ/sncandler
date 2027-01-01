"""GALEX GR6/7 detections. A COMPLETE first page may still be a partial cone."""
import json

import numpy as np
import pandas as pd
import pytest

from sncandler import hostsed as H, query as Q


def source(i=0, **k):
    return dict(dict(ra=180.+i/3600., dec=0., survey="AIS", objID=6382596969169163111 + i, fov_radius=.11,
                     fuv_flux=-999., fuv_fluxerr=-999., fuv_exptime=10., fuv_artifact=0,
                     nuv_flux=12., nuv_fluxerr=1., nuv_exptime=100., nuv_artifact=0), **k)


def payload(page=1, n=5, size=2):
    rows = [source(i) for i in range((page-1)*size, min(n, page*size))]
    p = dict(page=page if n else 0, pageSize=size if n else 0, pagesFiltered=(n+size-1)//size,
             rows=len(rows), rowsFiltered=n, rowsTotal=n)
    return dict(status="COMPLETE", data=rows, fields=[dict(name=k) for k in source()], paging=p)


def endpoint(monkeypatch, values):
    seen = []
    def fetch(url, params, check, **kw):
        req = json.loads(params["request"])
        seen.append(req["page"])
        raw = values[req["page"]-1]
        body = raw if isinstance(raw, bytes) else json.dumps(raw).encode()
        reason = check(body)
        if reason:
            raise Q.SourceDown(reason)
        return body
    monkeypatch.setattr(Q, "fetch", fetch)
    return seen


def test_complete_pages_are_assembled_once_in_order(monkeypatch):
    seen = endpoint(monkeypatch, [payload(i) for i in range(1, 4)])
    rows = H.galex_catalog(180., 0.)
    assert seen == [1, 2, 3]
    assert list(map(str, rows.objID)) == [str(source(i)["objID"]) for i in range(5)]


def test_verified_empty_cone_accepts_zero_page_and_size(monkeypatch):
    endpoint(monkeypatch, [payload(n=0)])
    assert H.galex_catalog(180., 0.) is None


@pytest.mark.parametrize("problem", ["bad_json", "not_complete", "no_data", "no_header", "missing_column",
                                     "missing_position", "short", "wrong_page", "lost_metadata", "float_id",
                                     "repeated", "different_size", "different_total", "missing_page", "wrong_count"])
def test_no_partial_cones_or_invalid_cache_entries(monkeypatch, problem):
    values = [payload(i) for i in range(1, 4)]
    s = values[1]
    if problem == "bad_json":
        values[1] = b'{"status":"COMPLETE"'
    elif problem == "not_complete":
        s.update(status="EXECUTING", msg="old query COMPLETE")
    elif problem == "no_data":
        del s["data"]
    elif problem == "no_header":
        values[0] = dict(payload(n=0), fields=[])
    elif problem == "missing_column":
        s["fields"].pop()
    elif problem == "missing_position":
        del s["data"][0]["ra"]
    elif problem == "short":
        s["data"].pop()
    elif problem == "wrong_page":
        s["paging"]["page"] = 1
    elif problem == "lost_metadata":
        del s["paging"]
    elif problem == "float_id":
        s["data"][0]["objID"] = float(source()["objID"])
    elif problem == "repeated":
        s["data"][0] = values[0]["data"][-1].copy()
    elif problem == "different_size":
        s["paging"]["pageSize"] = 3
    elif problem == "different_total":
        values[1] = payload(2, 6)
    elif problem == "missing_page":
        s["paging"]["pagesFiltered"] = 2
    else:
        s["paging"]["rows"] = True
    endpoint(monkeypatch, values)
    with pytest.raises(Q.SourceDown):
        H.galex_catalog(180., 0.)


def uv(*rows):
    return {m.band: m for m in H.galex_measurements(pd.DataFrame(rows), 180., 0.)}


def test_invalid_positions_cannot_make_a_limit_or_hide_a_bright_rejection():
    bad = source(ra=np.nan, nuv_flux=100., nuv_exptime=9000.)
    assert all(x.status == "not_covered" for x in uv(bad).values())
    v = uv(bad, source(1, nuv_flux=100., nuv_artifact=256))
    assert v["galex_nuv"].status == "rejected"
    assert v["galex_fuv"].flags["exptime"] == 10.


def test_nonnumeric_cells_and_nonintegral_flags_are_not_measurements():
    rows = [source(0, nuv_artifact=.5, nuv_flux=100.), source(1, nuv_artifact=None),
            source(2, fuv_flux="---", nuv_flux=4., nuv_exptime=70.)]
    v = uv(*rows)
    assert v["galex_nuv"].flux == 4.
    assert v["galex_fuv"].status == "limit"

@pytest.mark.parametrize("products", [False, True])
def test_image_and_product_lists_page_too(monkeypatch, products):
    from sncandler import bigphot
    data = [payload(page, n=3) for page in (1, 2)]
    for t in data:
        if products:
            rows = [dict(productFilename=str(x["objID"])+".fits", dataURI="mast:GALEX/"+str(x["objID"])) for x in t["data"]]
        else:
            rows = [dict(obsid=x["objID"], s_ra=x["ra"], s_dec=x["dec"], t_exptime=100.) for x in t["data"]]
        t.update(data=rows, fields=[dict(name=k) for k in rows[0]])
    seen = endpoint(monkeypatch, data)
    out = bigphot._mast("Mast.Caom.Products" if products else "Mast.Caom.Filtered.Position", {})
    assert len(out) == 3 and seen == [1, 2]

def test_product_groups_can_share_a_file(monkeypatch):
    from sncandler import bigphot
    t = payload(n=2)
    t.update(data=[dict(productFilename="tile.fits", dataURI="mast:GALEX/file", filters=b) for b in ("NUV", "FUV")],
             fields=[dict(name=k) for k in ["productFilename", "dataURI", "filters"]])
    endpoint(monkeypatch, [t])
    assert len(bigphot._mast("Mast.Caom.Products", {})) == 2

def test_neighbour_on_the_usable_side_of_the_field_edge_cannot_constrain_the_target():
    # 72 arcsec toward the pointing centre. The reference location is 0.56 deg off axis.
    outer = source(72, ra_cent=180.56, dec_cent=0., fov_radius=.54, fuv_exptime=1700.)
    assert uv(outer)["galex_fuv"].status == "not_covered"
    inner = source(50, ra_cent=180.3, dec_cent=0., fov_radius=.286, fuv_exptime=120.)
    m = uv(outer, inner)["galex_fuv"]
    assert m.status == "limit" and m.flags["exptime"] == 120.
    assert m.flags["target_fov_deg"] == pytest.approx(.3)
    assert m.limit == pytest.approx(H.galex_limit("galex_fuv", 120.))


@pytest.mark.parametrize("kw", [dict(ra_cent=179.), dict(ra_cent=0., dec_cent=np.nan),
                                dict(ra_cent=np.inf, dec_cent=0.), dict(ra_cent=180., dec_cent=-91.)])
def test_partial_or_bad_pointing_is_not_a_coverage_map(kw):
    m = uv(source(70, **kw))["galex_fuv"]
    assert m.status == "not_covered" and np.isnan(m.limit)


def test_unlabelled_legacy_rows_keep_the_approximation_explicit():
    a = uv(source(20))["galex_fuv"]
    assert a.status == "limit" and a.flags["coverage_method"] == "neighbour"


def test_field_radius_at_the_target_wraps_at_zero_ra():
    t = pd.DataFrame([source(40, ra=.004, dec=0., ra_cent=.3, dec_cent=0., fov_radius=.296)])
    f, n = H.galex_measurements(t, 359.99, 0.)
    assert f.flags["target_fov_deg"] == pytest.approx(.31)
    assert f.flags["coverage_method"] == n.flags["coverage_method"] == "pointing"


def test_equal_exposures_do_not_imply_one_image_for_uv_pieces():
    base = source(0, ra_cent=180.11, dec_cent=0.)
    other = source(5, ra_cent=180.11, dec_cent=0., objID=base["objID"]+(1<<25), nuv_flux=36.)
    same = source(6, ra_cent=180.11, dec_cent=0., objID=base["objID"]+(2<<20)+2, nuv_flux=1.2)
    t = pd.DataFrame([other, base, same])
    n = H.galex_measurements(t, 180., 0., size_arcsec=9.)[1]
    assert n.flags["pieces_flux_frac"] == pytest.approx(.1)
    assert n.flags["objid"] == str(base["objID"])
    assert n.flags["target_fov_deg"] == pytest.approx(.11)


@pytest.mark.parametrize("value", ["6354632.0", "0", "-99", "18446744073709551616"])
def test_bad_photometric_identifier_never_enters_the_cache(monkeypatch, value):
    p = payload(n=1)
    p["data"][0]["objID"] = value
    endpoint(monkeypatch, [p])
    with pytest.raises(Q.SourceDown, match="identifier"):
        H.galex_catalog(180., 0.)

@pytest.mark.parametrize("arg,x", [("ra", np.inf), ("dec", np.nan), ("dec", -90.5),
                                    ("match_arcsec", np.inf), ("size_arcsec", -1.),
                                    ("max_fov", np.inf), ("max_artifact", -.1)])
def test_invalid_target_cannot_get_a_flux_limit(arg, x):
    fields = dict(ra=180., dec=0.)
    fields[arg] = x
    with pytest.raises(ValueError, match=arg):
        H.galex_measurements(pd.DataFrame([source()]), **fields)


def test_pointing_outside_the_usable_radius_is_not_a_claim_of_no_exposure():
    f = uv(source(72, ra_cent=180.56, dec_cent=0., fov_radius=.54))["galex_fuv"]
    assert "usable" in f.flags["why"]


def test_same_integer_with_padding_is_one_detection(monkeypatch):
    t = payload(n=2)
    t["data"][1]["objID"] = "0" + str(t["data"][0]["objID"])
    endpoint(monkeypatch, [t])
    with pytest.raises(Q.SourceDown, match="duplicate"):
        H.galex_catalog(180., 0.)
