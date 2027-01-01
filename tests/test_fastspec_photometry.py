"""SYNTHETIC DESI DR1 Iron FastSpecFit VAC v3.0 METADATA, distinct from raw imaging."""
import json

import numpy as np
import pandas as pd
import pytest

from sncandler import hostsed as h

TARGET = 39627946583081361
LSID = (9011 << 40) | (1428 << 16) | 323


def metadata(**kw):
    t = dict(TARGETID=TARGET, LS_ID=LSID, PHOTSYS="N", SURVEY="main", PROGRAM="bright",
             EBV=.3, Z=.04, Z_RR=.04, ZWARN=0, ZWARN_RR=0, SPECTYPE="GALAXY",
             FIBERFLUX_R=200., FLUX_SYNTH_R=100., FLUX_SYNTH_PHOTMODEL_R=300.)
    for b,f in zip(["G","R","Z","W1","W2","W3","W4"],[-2.,20.,24.,32.,4.,0.,-5.]):
        t["FLUX_"+b]=f
        t["FLUX_IVAR_"+b]=4.
        t["MW_TRANSMISSION_"+b]=.5
    return {**t,**kw}


@pytest.mark.parametrize("instrument,expected", [(b"N ",["bass_g","bass_r","mzls_z"]),("S",["decam_g","decam_r","decam_z"])])
def test_already_corrected_total_flux_is_not_corrected_again(instrument,expected):
    row=metadata(PHOTSYS=instrument, LS_ID=LSID if instrument!= "S" else LSID-(1<<40))
    m=h.fastspecfit_measurements(row)
    assert [v.band for v in m]==expected+["wise_w1","wise_w2","wise_w3","wise_w4"]
    for ebv in [0.,.3,np.nan]:
        t,ledger=h.combine(m,ebv)
        np.testing.assert_allclose(t.flux,3.631*np.array([-2.,20.,24.,32.,4.,0.,-5.]))
        np.testing.assert_allclose(t.err,3.631/2.)
        assert all(a["mw"]["transmission"]==1. for a in ledger)
        assert t.mw_mag.eq(0).all() and t.status.eq("ok").all()
        meta=json.loads(t["flags"].iat[0])
        assert meta["targetid"]==str(TARGET) and meta["ls_id"]==str(row["LS_ID"])
        assert meta["input_mw_transmission"]==.5 and meta["dereddened"]
    assert all("FastSpecFit" in v.source and "v3.0" in v.source for v in m)


def test_input_is_compatible_with_exact_fits_numeric_columns_and_single_record():
    from astropy.table import Table
    t=Table(rows=[metadata()],masked=True)
    t["FLUX_R"].mask[0]=True
    t["FLUX_IVAR_W1"].mask[0]=True
    t["MW_TRANSMISSION_Z"].mask[0]=True
    m=h.fastspecfit_measurements(t[0],bands=["r","z","w1"])
    assert [v.status for v in m]==["no_data","ok","no_data"]
    assert m[1].flux==pytest.approx(24.*3.631)
    row=Table(rows=[metadata()]).as_array()[0]
    assert h.fastspecfit_measurements(row,bands=["r"])[0].flux==pytest.approx(20.*3.631)


def test_corrected_flux_equivalent_to_removing_the_screen_from_raw_tractor_once():
    raw=dict(release=9011,flux_g=-1.,flux_r=10.,flux_z=12.,flux_w1=16.)
    for b in ["g","r","z","w1"]:
        raw.update({"flux_ivar_"+b:16., "mw_transmission_"+b:.5,"nobs_"+b:2})
    bands=["g","r","z","w1"]
    a,_=h.combine(h.tractor_measurements(raw,bands),.3)
    src={k.lower():v for k,v in metadata(TARGETID=str(TARGET),LS_ID=str(LSID)).items()}
    b,_=h.combine(h.fastspecfit_measurements(pd.Series(src),bands),.3)
    assert a.band.tolist()==b.band.tolist()
    np.testing.assert_allclose(a[["flux","err","err_total"]],b[["flux","err","err_total"]])
    with pytest.raises(ValueError,match="fastspecfit_measurements"):
        h.tractor_measurements(src,bands)


@pytest.mark.parametrize("bad", [np.inf,0.,-1.,np.nan,None])
def test_invalid_weight_cannot_be_replaced_by_fitted_flux(bad):
    m=h.fastspecfit_measurements(metadata(FLUX_IVAR_R=bad),bands=["r"])
    assert len(m)==1 and m[0].status=="no_data" and np.isnan(m[0].flux)


@pytest.mark.parametrize("key,value", [
    ("TARGETID",float(TARGET)),("LS_ID",float(LSID)),("TARGETID","-1"),
    ("TARGETID",None),("LS_ID",pd.NA),("TARGETID",True),("PHOTSYS",""),
    ("PHOTSYS",None),("PHOTSYS","north"),("PHOTSYS","X")])
def test_require_exact_id_and_filter_system(key,value):
    with pytest.raises(ValueError,match=key):
        h.fastspecfit_measurements(metadata(**{key:value}))


def test_reject_mixed_or_non_metadata_inputs():
    with pytest.raises(ValueError,match="duplicate"):
        h.fastspecfit_measurements(metadata(flux_r=100.))
    with pytest.raises(ValueError,match="one"):
        h.fastspecfit_measurements(pd.DataFrame([metadata()]))
    with pytest.raises(ValueError,match="METADATA"):
        h.fastspecfit_measurements(dict(TARGETID=TARGET, LS_ID=LSID, PHOTSYS="N",FLUX_SYNTH_PHOTMODEL_R=100.))
    with pytest.raises(ValueError,match="band"):
        h.fastspecfit_measurements(metadata(),bands=["i"])
    with pytest.raises(ValueError,match="band"):
        h.fastspecfit_measurements(metadata(),bands=["w1","W1"])

def test_release_id_and_photometric_system_agree_in_iron():
    with pytest.raises(ValueError,match="PHOTSYS"):
        h.fastspecfit_measurements(metadata(PHOTSYS="S",LS_ID=LSID))
    with pytest.raises(ValueError,match="DR9"):
        h.fastspecfit_measurements(metadata(PHOTSYS="S",LS_ID=(10010<<40)+19))
    for r in (9010,9012):
        m=h.fastspecfit_measurements(metadata(PHOTSYS="S",LS_ID=(r<<40)+17),bands=["g"])
        assert m[0].band=="decam_g"


def test_fits_binary_row_and_case_insensitive_single_wise_band():
    import io
    from astropy.io import fits
    from astropy.table import Table
    f=io.BytesIO()
    Table(rows=[metadata()]).write(f,format="fits")
    f.seek(0)
    with fits.open(f) as hd:
        m=h.fastspecfit_measurements(hd[1].data[0],bands="W1")
        assert len(m)==1 and m[0].band=="wise_w1" and m[0].flags["targetid"]==str(TARGET)
        with pytest.raises(ValueError,match="one"):
            h.fastspecfit_measurements(hd[1].data)
