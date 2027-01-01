"""Synthetic ASU TSV replies from mirrors. No network access."""

from urllib.parse import urlsplit
import numpy as np
import pandas as pd
import pytest

from sncandler import query as q

MIRROR = "https://vizier.idia.ac.za"
TAB = "VII/TEST/demo"
HEAD = b"#\n# VizieR Astronomical Server\n#Table\tVII_TEST_demo:\n#Name: VII/TEST/demo\n"
DESC = b"#Column\t_RAJ2000\t(F11.7)\n#Column\t_DEJ2000\t(F11.7)\n#Column\tSeqNum\t(a6)\n#Column\tObject\t(I19)\n#Column\tz\t(F7.4)\n"
DATA = b"_RAJ2000\t_DEJ2000\tSeqNum\tObject\tz\ndeg\tdeg\t \t \t \n------\t------\t------\t------\t------\n"
ROW = b"001.2345000\t-30.1234567\t000016\t9007199254740993\t0.0210\n"
SAVE = HEAD + DESC + DATA + ROW + b"001.2345555\t-30.1000000\t000017\t \t \n"


@pytest.fixture
def network(tmp_path, monkeypatch):
    monkeypatch.setattr(q, "cache_dir", lambda: tmp_path)
    monkeypatch.setattr(q, "_turn", lambda h: None)
    monkeypatch.setattr(q.time, "sleep", lambda t: None)
    monkeypatch.setattr(q, "_down", {})
    seen = []

    def install(fn):
        def read(url, timeout):
            base = urlsplit(url).netloc
            seen.append(base)
            return fn(base)

        monkeypatch.setattr(q, "_read", read)
        return seen

    return install


def call(**kw):
    return q.vizier(TAB, 1.2345, -30.1, 120.0, ("SeqNum", "Object", "z"), **kw)


def test_official_idia_mirror_recovers_while_other_sites_down(network):
    seen = network(lambda m: SAVE if m == "vizier.idia.ac.za" else b"<html>unavailable</html>")
    t = call()
    assert len(t) == 2 and seen[0] == "vizier.idia.ac.za"
    assert np.isclose(t.z.iat[0], 0.021) and np.isnan(t.z.iat[1])


def test_opt_in_ids_never_pass_through_float_or_lose_leading_zeros(network):
    network(lambda m: SAVE)
    t = call(id_columns=("Object", "SeqNum"))
    assert t.SeqNum.tolist() == ["000016", "000017"]
    assert t.Object.iat[0] == "9007199254740993" and pd.isna(t.Object.iat[1])
    assert t.ra.dtype.kind == "f" and t.z.dtype.kind == "f"


def test_use_a_working_cached_mirror_before_a_new_one(network, monkeypatch):
    old = "https://vizier.cfa.harvard.edu"
    monkeypatch.setattr(q, "VIZIER", (old,))
    first = network(lambda m: SAVE)
    call()
    assert first == ["vizier.cfa.harvard.edu"]
    monkeypatch.setattr(q, "VIZIER", (MIRROR, old))
    assert len(call()) == 2
    assert len(first) == 1
    with q._refreshing(True):
        assert len(call()) == 2
    assert first[-1] == "vizier.idia.ac.za"


@pytest.mark.parametrize(
    "bad",
    [
        HEAD,
        HEAD + DESC + DATA.splitlines(keepends=True)[0],
        HEAD + DESC + DATA + b"1.23\t-30.\n",
        SAVE + b"1.26\t-30.1\t000018\n",
        SAVE + b"#INFO\tError=unavailable\n",
        SAVE + b"#ERROR: failed\n",
        SAVE + HEAD + DESC,
        SAVE.replace(b"_RAJ2000", b"_missing"),
        SAVE.replace(b"_RAJ2000", b"_DEJ2000"),
        SAVE.replace(b"001.2345000", b"..........."),
        SAVE.replace(b"-30.1234567", b"-91.1234567"),
        SAVE.replace(b"001.2345000", b"-1.2345000"),
        SAVE.replace(b"001.2345000", b"inf"),
        SAVE.replace(b"------\t------\t------\t------\t------\n", b""),
        SAVE.replace(b"deg\tdeg\t \t \t \n", b"deg\tdeg\n"),
    ],
)
def test_invalid_reply_is_not_cached_as_an_empty_or_incomplete_sky(network, tmp_path, bad):
    network(lambda m: bad)
    with pytest.raises(q.SourceDown):
        call()
    assert not list(tmp_path.glob("*/*.tsv"))


def test_bad_first_table_fields_retry_another_mirror(network, monkeypatch):
    monkeypatch.setattr(q, "VIZIER", (MIRROR, "https://vizier.cfa.harvard.edu"))
    seen = network(lambda m: SAVE.replace(b"_RAJ2000", b"ra_wrong") if m == "vizier.idia.ac.za" else SAVE)
    t = call()
    assert len(t) == 2 and seen[-1] == "vizier.cfa.harvard.edu" and "ra" in t


@pytest.mark.parametrize("empty", [HEAD + DESC, HEAD + DESC + DATA])
def test_empty_coverage_with_column_descriptions_is_real(network, empty):
    seen = network(lambda m: empty)
    assert call().empty and call().empty
    assert len(seen) == 1


def test_row_limit_is_still_visible(network):
    network(lambda m: SAVE)
    with pytest.warns(UserWarning, match="row limit"):
        assert len(call(row_limit=2)) == 2


@pytest.mark.parametrize(
    "bad",
    [
        HEAD + b"#Column\t_foo\t(F11)\n",
        HEAD + DESC.replace(b"_DEJ2000", b"_bad"),
        SAVE.replace(b"deg\tdeg", b"h:m:s\tdeg"),
        SAVE.replace(b"deg\tdeg", b"deg\trad"),
        SAVE + b"#INFO\tQUERY_STATUS=ERROR\n",
        SAVE + b"#INFO\tQUERY_STATUS=OVERFLOW\n",
    ],
)
def test_bad_empty_descriptions_or_status_are_not_valid_coverage(network, bad):
    network(lambda m: bad)
    with pytest.raises(q.SourceDown):
        call()


def test_old_coordinate_names_are_ok(network):
    network(lambda m: SAVE.replace(b"_RAJ2000", b"_RAJ").replace(b"_DEJ2000", b"_DEJ"))
    result = call(id_columns="SeqNum")
    assert result.SeqNum.iat[1] == "000017" and "ra" in result and "dec" in result
