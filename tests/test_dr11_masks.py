"""Released DR11 masking geometry, distinct from SGA isophotal photometry."""
import numpy as np
import pandas as pd
import pytest
from astropy.table import Table, MaskedColumn

from sncandler import hosts as H, query as Q


def item(**kw):
    return dict(dict(ra=20., dec=0., ref_id=2**53 + 5, ref_cat="L4", type="SER",
                     fitmode=1, diam=1.5, ba=.3, pa=90.), **kw)


def test_geometry_and_single_direction_vote():
    x = pd.DataFrame([item(ref_id=str(2**53 + 5), pa=90.)]).rename(columns=str.upper)
    t = Q.dr11_mask_galaxies(x, hemisphere="south")
    assert t.ref_id.iloc[0] == str(2**53 + 5) and t.hemisphere.iat[0] == "south"
    assert t.a_arcsec.iat[0] == 45. and t.q.iat[0] == .3 and t.pa_deg.iat[0] == 90.
    assert t.z.isna().all() and not {"z_leda", "mag", "flux_r", "ls_id"}.intersection(t)
    assert H.isophote_vote(20. + 30. / 3600., 0., t, reach=1.) is not None
    assert H.isophote_vote(20., 30. / 3600., t, reach=1.) is None
    assert "RA" in x and "a_arcsec" not in x


@pytest.mark.parametrize("kw", [
    dict(type="PSF"), dict(type="DUP"), dict(type=""), dict(type="NEW"),
    dict(ref_cat="L3"), dict(ref_cat="G3"), dict(ref_cat=""), dict(ref_cat=None),
    dict(ba=0.), dict(ba=1.1), dict(pa=-99.), dict(pa=181.), dict(pa=np.nan),
    dict(ra=-1.), dict(ra=360.), dict(dec=91.), dict(diam=0.), dict(diam=np.inf),
    dict(ref_id="-1"), dict(ref_id=0), dict(ref_id="3.1"), dict(ref_id=None),
    dict(fitmode=6), dict(fitmode=5), dict(fitmode=8), dict(fitmode=2.3), dict(fitmode=-1),
])
def test_do_not_admit_other_sources_and_invalid_geometry(kw):
    a = Q.dr11_mask_galaxies(pd.DataFrame([item(**kw)]), hemisphere="north")
    assert a.empty and {"ra", "dec", "a_arcsec", "q", "pa_deg", "z"} <= set(a)


def test_native_big_endian_bytes_and_masked_missing_positions():
    dtype = [("RA", ">f8"), ("DEC", ">f8"), ("REF_ID", ">i8"), ("REF_CAT", "S2"), ("TYPE", "S4"),
             ("FITMODE", ">i2"), ("DIAM", ">f4"), ("BA", ">f4"), ("PA", ">f4")]
    rows = np.array([(359.999, -1., 3, b"L4", b"EXP ", 1, 2., .5, 180.),
                     (1., 2., 4, b"L4", b" ", 2, 1., .5, 85.)], dtype=dtype)
    t = Q.dr11_mask_galaxies(rows, hemisphere="north")
    assert t.a_arcsec.tolist() == [60., 30.]
    assert t.pa_deg.tolist() == [0., 85.]
    tab = Table(rows)
    tab["RA"] = MaskedColumn(tab["RA"], mask=[True, False])
    a = Q.dr11_mask_galaxies(tab, hemisphere="north")
    assert a.ref_id.tolist() == ["4"]


def test_one_native_layer_and_exact_identifiers_are_required():
    t = pd.DataFrame([item()])
    for bad, reason in [(t.assign(hem="north"), "hemisphere"), (t.assign(ref_id=float(2**53)), "ref_id"),
                        (t.assign(RA=2.), "ambiguous"), (t.drop(columns="diam"), "diam"),
                        (pd.concat([t, t]), "duplicate")]:
        with pytest.raises(ValueError, match=reason):
            Q.dr11_mask_galaxies(bad, hemisphere="south")
    with pytest.raises(ValueError, match="hemisphere"):
        Q.dr11_mask_galaxies(t, hemisphere="both")
