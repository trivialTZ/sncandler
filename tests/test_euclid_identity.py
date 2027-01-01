"""SYNTHETIC IRSA replies. Never join two sky positions by one repeated object_id."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sncandler import dossier, hosts as h, query as q

ID = -530992479280996108
RA, DEC = 74., -53.


def mer(offset, ident=ID):
    return dict(object_id=ident, ra=RA, dec=DEC+offset/3600., flux_detection_total=20., fluxerr_detection_total=.3,
                point_like_prob=.05, gal_ebv=.06, semimajor_axis=10., ellipticity=.08, position_angle=22.)


def phz(ident=ID, **update):
    return dict(dict(object_id=ident, phz_median=.42, phz_95_int_1=.3, phz_95_int_2=.6,
                     phz_70_int_1=.39, phz_70_int_2=.46, phz_flags=1, phz_classification=2), **update)


def run(monkeypatch, sky, photo):
    asked = []

    def tap(service, sql, must_have, **kw):
        asked.append(sql)
        return photo.copy() if "phz" in sql else sky.copy()

    monkeypatch.setattr(q, "tap", tap)
    return q.euclid(RA, DEC), asked


def test_repeated_positions_do_not_inherit_a_single_phz(monkeypatch):
    sky = pd.DataFrame([mer(.3), mer(1.), mer(2., ID+1)])
    t, calls = run(monkeypatch, sky, pd.DataFrame([phz(ID+1)]))
    assert str(ID) not in calls[-1] and str(ID+1) in calls[-1]
    assert t.phz_ambiguous.tolist() == [True, True, False]
    assert t.phz_median.isna().tolist() == [True, True, False]
    assert t.attrs["down"] and "repeated" in " ".join(t.attrs["down"]).lower()
    c = h.candidates_from_euclid(t)
    assert c.zphot.notna().tolist() == [False,False,True]
    assert c.source_id.tolist() == [ID,ID,ID+1]


def test_phz_duplicate_does_not_poison_a_unique_neighbour(monkeypatch):
    sky = pd.DataFrame([mer(.2), mer(1., ID+1)])
    photo = pd.DataFrame([phz(), phz(phz_median=.47), phz(ID+1)])
    t, _ = run(monkeypatch, sky, photo)
    assert t.phz_ambiguous.tolist() == [True, False] and t.attrs["down"]
    assert np.isnan(t.phz_median.iloc[0]) and t.phz_median.iloc[1] == .42


def test_no_unambiguous_image_id_means_no_join(monkeypatch):
    sky = pd.DataFrame([mer(.4),mer(1.4)])
    t, calls = run(monkeypatch,sky,pd.DataFrame([phz(phz_classification=1)]))
    assert len(t) == 2 and len(calls) == 1
    assert t.phz_ambiguous.all() and t.attrs["down"]
    c = h.candidates_from_euclid(t)
    assert not c.is_star.any() and c.zphot.isna().all()


def test_null_id_does_not_corrupt_an_adjacent_large_identifier(monkeypatch):
    sky = pd.DataFrame([mer(.2, str(ID)), mer(1.2, pd.NA)])
    t, calls = run(monkeypatch,sky,pd.DataFrame([phz()]))
    assert str(ID) in calls[1] and t.phz_ambiguous.tolist() == [False,True]
    assert t.object_id.iloc[0] == ID and pd.isna(t.object_id.iloc[1])
    assert t.phz_median.iloc[0] == .42 and np.isnan(t.phz_median.iloc[1])


@pytest.mark.parametrize("key", ["object_id","ls_id","ls_id_dr11"])
def test_exact_csv_reader_for_identifier_columns(monkeypatch, key):
    raw = (key.upper()+",RA\n"+str(ID)+",70\n,71\n"+str(ID+1)+",72\n").encode()
    monkeypatch.setattr(q, "fetch", lambda *a, **k:raw)
    t = q.tap("noirlab","SYNTHETIC",(key,"ra"),id_columns=(key,))
    assert str(t[key].iloc[0]) == str(ID) and str(t[key].iloc[2]) == str(ID+1)
    assert pd.isna(t[key].iloc[1]) and t.ra.tolist() == [70,71,72]


def test_unrequested_responses_cannot_join_a_profile_beyond_the_first_80(monkeypatch):
    sky = pd.DataFrame([mer(.1*i, ID+i) for i in range(81)])
    t, calls = run(monkeypatch,sky,pd.DataFrame([phz(), phz(ID+80)]))
    assert str(ID+80) not in calls[-1] and len(t) == 81 and t.attrs["down"]
    assert t.phz_median.notna().sum() == 1 and t.phz_median.iloc[0] == .42
    assert pd.isna(t.phz_median.iloc[80])


def test_unsafe_mer_or_phz_floats_cannot_become_signed_integers(monkeypatch):
    with pytest.raises(q.SourceDown, match="floating"):
        run(monkeypatch,pd.DataFrame([mer(.4,float(ID))]),pd.DataFrame([phz()]))
    with pytest.raises(ValueError, match="floating"):
        h.candidates_from_euclid(pd.DataFrame([mer(.4,float(ID))]))
    with pytest.warns(UserWarning):
        t,_ = run(monkeypatch,pd.DataFrame([mer(.4)]),pd.DataFrame([phz(float(ID))]))
    assert t.attrs["down"] and t.object_id.iloc[0] == ID
    assert h.candidates_from_euclid(t).zphot.isna().all()


@pytest.mark.parametrize("extra", [dict(phz_95_int_1=-99.),dict(phz_95_int_1=.43),dict(phz_95_int_2=.406),
                                     dict(phz_ambiguous=True,phz_classification=1)])
def test_padding_must_not_rescue_an_invalid_interval_or_use_an_ambiguous_star(extra):
    t = pd.DataFrame([{**mer(.4),**phz(phz_flags=0,**extra)}])
    c = h.candidates_from_euclid(t).iloc[0]
    assert np.isnan(c.zphot) and np.isnan(c.zphot_lo) and np.isnan(c.zphot_hi)
    assert not c.is_star


def test_dossier_never_reinterprets_a_euclid_shortest_interval_as_percentiles():
    host = SimpleNamespace(catalog="EUCLID", zphot=.5, zphot_lo=.2, zphot_hi=1.)
    obj = dossier.Dossier("SYNTHETIC")
    hd = dict(decision=SimpleNamespace(host=host), klass="firm")
    assert dossier._photo_z(obj, hd) is None
    assert obj.get("z_phot", None) is None and obj.get("z_phot_95", None) is None
    assert "phz_pdf" in str(obj.asked)
