"""SYNTHETIC batch and archive tests. All lookups use mocks or the temporary disk cache."""
import json
from contextlib import ExitStack
from dataclasses import replace
from unittest.mock import patch

import pandas as pd
import pytest

from sncandler import cli, dossier as D, hosts as H, query as Q


def fake_card(name, ra=None, dec=None, z=None, z_err=None, **kw):
    d = D.Dossier(name)
    d.put("ra", ra, unit="deg")
    d.put("z", z, z_err)
    return d


def test_card_list_preserves_duplicates_and_current_members_only(tmp_path):
    source, out = tmp_path / "synthetic.csv", tmp_path / "cards"
    head = "name,ra,dec,z,z_err\n"
    rows = ["A B,12,1,.04,.002\n", "A_B,13,1,.05,\n", "A B,14,1,.06,.003\n", "a b,15,1,.07,\n"]
    source.write_text(head + "".join(rows))
    with patch.object(D, "build", side_effect=fake_card) as build:
        assert D.run_list(source, out, z_err=.001) == (4, 4)
        assert D.run_list(source, out, z_err=.001) == (0, 4)
        assert build.call_count == 4
        assert len(list(out.glob("*.json"))) == 4
        result = pd.read_csv(out / "summary.csv")
        assert result.input.tolist() == ["A B", "A_B", "A B", "a b"]
        assert result.ra.tolist() == [12., 13., 14., 15.]
        assert result.z_err.tolist() == [.002, .001, .003, .001]
        for row in result.itertuples():
            saved = json.loads((out / row.list_file).read_text())
            assert saved["input"]["list_name"] == row.input
            assert saved["values"]["ra"]["value"] == row.ra
        (out / "unrelated.json").write_text("not a dossier")
        source.write_text(head + rows[1])
        assert D.run_list(source, out, z_err=.001) == (0, 1)
        assert pd.read_csv(out / "summary.csv").input.tolist() == ["A_B"]
        source.write_text(head)
        assert D.run_list(source, out) == (0, 0)
        assert pd.read_csv(out / "summary.csv").empty


def test_card_resumes_only_complete_matching_inputs_and_options(tmp_path):
    source, out = tmp_path / "synthetic.csv", tmp_path / "cards"
    lc = tmp_path / "synthetic_lightcurve.csv"
    lc.write_text("synthetic")
    with patch.object(D, "build", side_effect=fake_card):
        for row in ["12,3,.04,.001", "14,3,.04,.001", "14,4,.04,.001", "14,4,.05,.001", "14,4,.05,.002", "14,4,,"]:
            source.write_text("name,ra,dec,z,z_err\nSynthetic," + row)
            assert D.run_list(source, out) == (1, 1)
            assert D.run_list(source, out) == (0, 1)
        assert D.run_list(source, out, host_mode="quick") == (1, 1)
        assert D.run_list(source, out, at_host=True) == (1, 1)
        assert D.run_list(source, out, lc=lc) == (1, 1)
        assert D.run_list(source, out, lc=lc) == (0, 1)
        lc.write_text("synthetic changed")
        assert D.run_list(source, out, lc=lc) == (1, 1)
        assert D.run_list(source, out, lc=lc, refresh=True) == (1, 1)
        assert D.run_list(source, out, lc=lc) == (0, 1)
        path = out / "Synthetic.json"
        path.write_text('{"input":{"list_name":"Synthetic"}}')
        assert D.run_list(source, out, lc=lc) == (1, 1)
        path.write_text('{"input":')
        assert D.run_list(source, out, lc=lc) == (1, 1)
        obj = json.loads(path.read_text())
        obj["asked"] += [dict(step="host", status=D.FAILED, service="synthetic outage"),
                         dict(step="host", status=D.FOUND, service="synthetic success")]
        path.write_text(json.dumps(obj))
        assert D.run_list(source, out, lc=lc) == (1, 1)


def test_matching_reuses_only_equivalent_options_and_handles_interruption(tmp_path):
    source, out = tmp_path / "synthetic.csv", tmp_path / "hosts.csv"
    rows = ["001,150.0000003,4,.04,.001\n", "001,150.0000004,4,.04,.001\n", "NA,150,4,,\n"]
    source.write_text("name,ra,dec,z,z_err\n" + "".join(rows + rows[:1]))
    with patch.object(Q, "gather", return_value=({}, {})) as gather:
        result = Q.find_hosts(source, out, verbose=False)
        assert result.name.tolist() == ["001", "001", "NA", "001"]
        assert result.ra.tolist() == [150.0000003, 150.0000004, 150., 150.0000003]
        assert result.z.iat[0] == .04 and pd.isna(result.z.iat[2])
        assert gather.call_count == 3
        Q.find_hosts(source, out, verbose=False)
        assert gather.call_count == 3
        changed = replace(H.NEARBY, dlr_max=4.5)
        for options in [dict(rules=changed), dict(photo_z=False), dict(nearby=False)]:
            gather.reset_mock()
            Q.find_hosts(source, out, verbose=False, **options)
            Q.find_hosts(source, out, verbose=False, **options)
            assert gather.call_count == 3
        gather.reset_mock()
        Q.find_hosts(source, out, verbose=False, nearby=False, refresh=True)
        assert gather.call_count == 3
        with (tmp_path / "hosts.csv.parts.jsonl").open("a") as f:
            f.write('{"name":')
        gather.reset_mock()
        source.write_text("name,ra,dec,z,z_err\n001,151,4,.04,.001\n" + rows[1])
        for _ in range(2):
            with pytest.warns(UserWarning, match="malformed host result"):
                result = Q.find_hosts(source, out, verbose=False, nearby=False)
        assert result.ra.tolist() == [151., 150.0000004]
        assert gather.call_count == 1


def test_refresh_reaches_lookup_workers_mirrors_and_host_centre(tmp_path):
    url = "https://synthetic.invalid/catalogue"
    n = 0

    def read(*args):
        nonlocal n
        n += 1
        return str(n).encode()

    def mock_legacy(*args, **kwargs):
        Q.first_that_works(lambda: Q.fetch(url))
        return pd.DataFrame()

    def mock_spectrum(*args):
        return pd.DataFrame([dict(z=float(Q.fetch(url)) / 100, sep=0.)])

    with ExitStack() as stack:
        for f, mock in [("cache_dir", lambda: tmp_path), ("_turn", lambda *a: None), ("_read", read), ("legacy_surveys", mock_legacy)]:
            stack.enter_context(patch.object(Q, f, mock))
        for f in ("panstarrs", "galaxy_atlas", "sdss_redshifts", "desi_redshifts", "ned_redshifts", "vizier_redshifts",
                  "gaia", "nsc", "twomass_xsc"):
            stack.enter_context(patch.object(Q, f, return_value=pd.DataFrame()))
        assert Q.fetch(url) == b"1"
        Q.find_host(150., 4., .05, nearby=False)
        assert n == 1
        Q.find_host(150., 4., .05, nearby=False, refresh=True)
        assert Q.fetch(url) == b"2"
        stack.enter_context(patch.object(Q, "sdss_redshifts", mock_spectrum))
        stack.enter_context(patch.object(D, "_dust"))
        card = D.build(ra=150., dec=4., at_host=True, parts=(), refresh=True)
        assert card.get("z") == .03
        assert Q.fetch(url) == b"3"


def test_two_threads_can_finish_the_same_reply_without_losing_one(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    from threading import Barrier

    barrier, replace = Barrier(2, timeout=5), Path.replace

    def same_time(path, destination):
        barrier.wait()
        return replace(path, destination)

    monkeypatch.setattr(Q, "cache_dir", lambda: tmp_path)
    monkeypatch.setattr(Q, "_turn", lambda *args: None)
    monkeypatch.setattr(Q, "_read", lambda *args: b"SYNTHETIC reply")
    monkeypatch.setattr(Q, "_down", {})
    monkeypatch.setattr(Path, "replace", same_time)
    url = "https://synthetic.invalid/catalogue"
    with ThreadPoolExecutor(2) as pool:
        replies = list(pool.map(lambda _: Q.fetch(url, tries=1, refresh=True), range(2)))
    assert replies == [b"SYNTHETIC reply"] * 2 and Q.fetch(url) == replies[0]


def test_cli_forwards_refresh_and_row_errors(tmp_path):
    src, out = tmp_path / "synthetic.csv", tmp_path / "cards"
    src.write_text("name,ra,dec,z,z_err\nA,150,4,.05,.001\nB,151,4,.06,\n")
    with patch.object(D, "build", side_effect=fake_card) as build:
        for command in ("sn", "host"):
            cli.main([command, "--list", str(src), "--out", str(out), "--refresh", "--z-err", ".002"])
            assert build.call_args_list[-2].kwargs["z_err"] == .001
            assert build.call_args.kwargs["z_err"] == .002
            assert build.call_args.kwargs["refresh"]
    with patch.object(Q, "find_host", return_value=(None, {}, {})) as lookup:
        cli.main(["host", "150", "4", "--find", "--refresh"])
        assert lookup.call_args.kwargs["refresh"]
    with patch.object(Q, "find_hosts", return_value=pd.DataFrame()) as batch:
        cli.main(["hosts", str(src), "--out", str(tmp_path / "results.csv"), "--refresh"])
        assert batch.call_args.kwargs["refresh"]
    src.write_text("name,ra,dec\nA,150,4\nA,151,4\n")
    with pytest.raises(SystemExit, match="multiple rows"):
        cli.main(["sn", "A", "--table", str(src)])
