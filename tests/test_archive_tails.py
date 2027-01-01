"""Synthetic archives can fail AFTER sending a valid header and a long prefix of rows."""
import pytest

from sncandler import query as Q, hostspectra as HS

CSV = b"ra,dec,z\n" + b"12.0,-2.0,0.02\n" * 500
ERROR = (b'<?xml version="1.0"?>\n<VOTABLE version="1.3"><RESOURCE type="results">\n'
         b'<INFO name="QUERY_STATUS" value="ERROR">interrupted</INFO></RESOURCE></VOTABLE>')
OVERFLOW = b"<INFO value='OVERFLOW' name='QUERY_STATUS'/>"


@pytest.mark.parametrize("tail", [
    ERROR, OVERFLOW, b"<html><title>no data</title></html>", b"1.,2.\n", b"1.,2.,3.,4.\n",
    b'12.0,2.0,"unfinished\n', b"12.0,-2.0,\x00\n", b'12.0,2.,0.02' + ERROR,
])
def test_csv_tail_rejected(tail):
    assert Q._csv_check("ra", "dec", "z")(CSV + tail)


def test_valid_quoted_table_and_no_records():
    check = Q._csv_check("ra", "dec", "z")
    assert not check(CSV)
    assert not check(b'\r\n"RA","dec","Z"\r\n')
    assert not check(b'\xef\xbb\xbfRA,dec,z,note\r\n1,2,,"> or <, abc\n""def"""\r\n\r\n')


def web(monkeypatch, tmp_path, body):
    monkeypatch.setattr(Q, "cache_dir", lambda: tmp_path)
    monkeypatch.setattr(Q, "_turn", lambda host: None)
    monkeypatch.setattr(Q.time, "sleep", lambda x: None)
    monkeypatch.setattr(Q, "_down", {})
    monkeypatch.setattr(Q, "_read", lambda *args: body)


def test_tap_revalidates_a_preexisting_truncated_cache(monkeypatch, tmp_path):
    web(monkeypatch, tmp_path, CSV + ERROR)
    params = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": "SELECT ra,dec,z FROM test"}
    url = "https://example.org/tap/sync"
    Q.fetch(url, params, suffix="csv")
    entry, = tmp_path.glob("*/*.csv")
    assert entry.read_bytes() == CSV + ERROR
    monkeypatch.setattr(Q._LOCAL, "cache_only", True, raising=False)
    with pytest.raises(Q.SourceDown):
        Q.tap(url, params["QUERY"], "ra")
    monkeypatch.setattr(Q._LOCAL, "cache_only", False)
    clean = b"ra,dec,z\n12.0,-2.0,0.02\n"
    monkeypatch.setattr(Q, "_read", lambda *args: clean)
    assert len(Q.tap(url, params["QUERY"], "ra")) == 1
    assert entry.read_bytes() == clean


@pytest.mark.parametrize("reader", ["tap", "redshifts", "spectra"])
def test_failed_response_never_cached(monkeypatch, tmp_path, reader):
    body = CSV + ERROR if reader == "tap" else b"#Table1\n" + CSV + ERROR
    web(monkeypatch, tmp_path, body)
    with pytest.raises(Q.SourceDown):
        if reader == "tap":
            Q.tap("ned", "synthetic", "ra", tries=1)
        elif reader == "redshifts":
            Q.sdss_redshifts(12., -2.)
        else:
            HS._sql("synthetic", "ra")
    assert not list(tmp_path.glob("*/*.csv"))


def test_skyserver_valid_body_may_cross_a_header_buffer(monkeypatch, tmp_path):
    web(monkeypatch, tmp_path, b"#Table1\r\n" + CSV + b"12,-2,0.02\n")
    assert len(Q.sdss_redshifts(12., -2.)) == 501
    assert len(HS._sql("synthetic", "ra")) == 501


VOT = (b'<?xml version="1.0"?><VOTABLE xmlns="http://www.ivoa.net/xml/VOTable/v1.3"><RESOURCE>'
       b'<INFO name="QUERY_STATUS" value="OK"/><TABLE><DATA><TABLEDATA>' +
       b"<TR><TD>ok</TD></TR>" * 500 + b"</TABLEDATA></DATA></TABLE>")
END = b"</RESOURCE></VOTABLE>"


@pytest.mark.parametrize("tail", [
    b'<INFO name="QUERY_STATUS" value="ERROR">late</INFO>' + END, OVERFLOW + END,
    b'<INFO name="QUERY_STATUS" value="error"/>' + END, b'<INFO ID="Error" value="failed"/>' + END,
    b'<PARAM name="Error" value="failure"/>' + END, b"", END + ERROR,
])
def test_vo_rejects_truncation_and_late_error(tail):
    assert HS._vot_ok(VOT + tail)


def test_vo_long_valid_with_non_status_metadata():
    assert not HS._vot_ok(VOT + b'<INFO name="note" value="error bars"/>'
                          b'<INFO name="QUERY_STATUS" value="OK"/>' + END)

@pytest.mark.parametrize("reader", ["photometry", "fibre", "ps1", "muse"])
def test_photometry_and_spectra_also_check_the_full_reply(monkeypatch, tmp_path, reader):
    from sncandler import hostsed

    if reader in ("photometry", "fibre"):
        stream = b"#Table1\nsep,objID,ra,dec,modelFlux_r\n" + b"0.1,1,12.,-2.,40\n" * 400
    elif reader == "ps1":
        stream = (b"objID,raStack,decStack,primaryDetection,rKronMag,rKronRad,rPSFMag\n"
                  + b"123,12.,-2.,1,22.,.8,23.\n" * 500)
    else:
        stream = b"dp_id,s_ra,s_dec,access_url\n" + b"abc,12,-2,synthetic\n" * 400
    web(monkeypatch, tmp_path, stream + ERROR)
    readers = {"photometry": hostsed.sdss_photometry, "fibre": hostsed.fibre_photometry, "ps1": Q.panstarrs, "muse": lambda a, b: HS._muse(a, b, 60.)}
    with pytest.raises(Q.SourceDown):
        readers[reader](12., -2.)
    assert not list(tmp_path.glob("*/*.csv"))


def test_mast_can_answer_with_empty_bytes(monkeypatch, tmp_path):
    web(monkeypatch, tmp_path, b"")
    assert Q.panstarrs(12., -2.).empty
