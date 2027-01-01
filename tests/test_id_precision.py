"""SYNTHETIC. A rounded identifier must not link two objects, profiles or validation groups."""
import numpy as np
import pandas as pd
import pytest

from sncandler import hosts, query, samples


@pytest.mark.parametrize("dtype, power", [(np.float16,11),(np.float32,24),(np.float64,53)])
def test_float_mantissa_is_checked_before_label_casts(dtype, power):
    limit = 2**power
    v = np.array([limit, limit+1], dtype=dtype)
    assert v[0] == v[1]
    columns = [v, list(v), pd.Series(v), np.ma.array(v), pd.Series(list(v),dtype=object)]
    if power >= 24:  # pandas cannot construct a float16 Index
        columns.append(pd.Index(v))
    for column in columns:
        with pytest.raises(ValueError,match="float"):
            samples.host_key(column)
        with pytest.raises(ValueError,match="float"):
            samples.validation_groups(column, ["first", "second"])
        with pytest.raises(ValueError,match="float"):
            samples.row_labels(column, 2, "survey")
    with pytest.raises(ValueError,match="float"):
        samples.normal_name(v[1])
    assert samples.host_key(np.array([limit-1],dtype=dtype)).tolist() == [str(limit-1)]
    assert len(set(samples.host_key([str(limit), str(limit+1)]))) == 2


@pytest.mark.parametrize("dtype",["float32","Float32","float32[pyarrow]"])
def test_nullable_column_and_survey_identifier_paths(dtype):
    if "pyarrow" in dtype:
        pytest.importorskip("pyarrow")
    # Start from the rounded input a reader can deliver. Arrow protects
    # direct int -> float conversions, but cannot undo rounding in a file.
    ids=pd.Series(np.array([2**24,2**24+1],np.float32),dtype=dtype)
    with pytest.raises(ValueError, match="float"):
        samples.host_key(ids)
    t=pd.DataFrame(dict(name=ids,ra=[10.,20.],dec=0.,z=.025))
    with pytest.raises(ValueError, match="float"):
        samples.merge_supernovae(t)
    with pytest.raises(ValueError, match="float"):
        samples.merge_supernovae(t.assign(name="42",survey=ids),survey="survey")
    with pytest.raises(ValueError, match="float"):
        hosts._source_ids(ids)
    with pytest.warns(UserWarning, match="no host id"):
        labels=samples.host_key(pd.Series([np.nan,42.,np.nan],dtype=dtype))
    assert labels[0]!=labels[2] and labels[1]=="42"


def test_masked_placeholder_is_irrelevant_to_identity():
    v=np.ma.array([2**24+1,3.,4.],mask=[1,0,0],dtype="float32")
    with pytest.warns(UserWarning,match="no host id"):
        k=samples.host_key(v)
    assert k[1:].tolist()==["3","4"]
    assert len(set(samples.validation_groups(v,["a","b","c"])))==3


def test_a_low_precision_tractor_component_is_not_reconstructed():
    t=pd.DataFrame(dict(release=np.array([10000],dtype=np.float16),brickid=[28000],objid=[3]))
    with pytest.raises(ValueError,match="float"):
        hosts._tractor_ids(t)
    assert int(hosts._tractor_ids(t.assign(release=10000))[0])==(10000<<40)|(28000<<20)|3


def test_no_archive_requests_or_output_for_rounded_names(monkeypatch,tmp_path):
    t=pd.DataFrame(dict(name=np.array([2**24,2**24+1],np.float32),ra=[10.,20.],dec=0.,z=.025))
    def offline(*a,**kw):
        pytest.fail("a rounded name must fail before querying any archive")
    monkeypatch.setattr(query,"find_host",offline)
    with pytest.raises(ValueError,match="float"):
        query.find_hosts(t,tmp_path/"sn.csv",verbose=False)
    assert not list(tmp_path.iterdir())


def test_large_integer_host_and_transient_ids_remain_distinct():
    ids=pd.Series([2**60,2**60+1],dtype="Int64")
    assert samples.host_key(ids).tolist()==[str(x) for x in ids]
    assert len(set(samples.validation_groups(ids,["a","b"])))==2
    assert hosts._source_ids(ids).tolist()==ids.tolist()
    assert len(set(samples.merge_supernovae(pd.DataFrame(dict(name=ids,ra=[10.,20.],dec=0.,z=.025)))[0].sn_id))==2

@pytest.mark.parametrize("dtype", ["Float32", "float32[pyarrow]"])
def test_rounded_host_id_is_omitted_from_mass_candidates_and_review(dtype):
    if "pyarrow" in dtype:
        pytest.importorskip("pyarrow")
    ids = pd.Series(np.array([2**24+1], dtype="float32"), dtype=dtype)
    t = pd.DataFrame(dict(name="one", status="ok", host_source_id=ids, host_ra=20., host_dec=-5.,
                          host_catalog="LS", host_class="firm", p_host=.99, p_none=.01, others=""))
    with pytest.warns(UserWarning, match="floating-point"):
        m = hosts.candidate_table(t)
    assert m.source_id.isna().all()
    with pytest.raises(ValueError, match="host_source_id"):
        hosts.compare_reductions(t, t)
