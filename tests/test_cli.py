"""Offline CLI integration checks with SYNTHETIC inputs."""
import json
from unittest.mock import Mock

import numpy as np
import pytest

from sncandler import cli, dossier, hosts, query


@pytest.mark.parametrize("args, message", [
    (["sn", "obj", "--list", "names", "--out", "results"], "--list"),
    (["sn", "--table", "a", "--list", "b", "--out", "results"], "--list"),
    (["sn", "--ra", "24", "--dec", "2", "--list", "b", "--out", "results"], "--list"),
    (["host", "obj", "--list", "b", "--out", "results"], "--list"),
    (["host", "20", "3", "--at-host", "--find"], "--find"),
    (["host", "obj", "--full", "--quick"], "--quick"),
    (["sn", "obj", "--band-map", "g=ztfg,g=sdssg"], "--band-map"),
    (["sn", "obj", "--band-map", "no equal sign"], "--band-map"),
    (["host", "20", "3", "--z-err", "nan"], "--z-err"),
    (["hosts", "table", "--workers", "0", "--out", "results"], "--workers"),
    (["data", "--get"], "--get"),
])
def test_conflicting_arguments_fail_before_a_lookup(monkeypatch, args, message):
    for mod, key in ((dossier, "build"), (dossier, "run_list"), (dossier, "table_rows"),
                     (query, "find_host"), (query, "find_hosts")):
        monkeypatch.setattr(mod, key, Mock(side_effect=AssertionError(key)))
    with pytest.raises(SystemExit, match=message):
        cli.main(args)


def test_band_map_and_input_error(monkeypatch):
    build = Mock(side_effect=ValueError("SYNTHETIC malformed observation"))
    monkeypatch.setattr(dossier, "build", build)
    with pytest.raises(SystemExit, match="malformed observation"):
        cli.main(["sn", "obj", "--band-map", "g=ztfg, r = ztfr"])
    assert build.call_args.kwargs["band_map"] == {"g": "ztfg", "r": "ztfr"}


def test_find_json_is_machine_readable(monkeypatch, capsys):
    decision = hosts.decide(10., 15., np.nan, [], [])
    monkeypatch.setattr(query, "find_host", lambda *a, **k: (decision, {"TEST": "SYNTHETIC timeout"}, {}))
    cli.main(["host", "10", "15", "--find", "--json"])
    out = capsys.readouterr()
    result = json.loads(out.out, parse_constant=lambda x: pytest.fail(x))
    assert result["down"] == {"TEST": "SYNTHETIC timeout"}
    assert result["host_class"] == decision.klass and result["host_ra"] is None
    assert dossier.POSITION_NOTICE in out.err


def test_registry_show_obeys_publishable(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SNCANDLER_PRIVATE", str(tmp_path))
    (tmp_path / "sources.tsv").write_text("key\tgroup\twhat\tpolicy\nsynthetic\tg\tlocal only\tinternal\n")
    with pytest.raises(SystemExit, match="publishable"):
        cli.main(["data", "--show", "synthetic", "--publishable"])
    assert not capsys.readouterr().out
    cli.main(["data", "--show", "csp_dr3", "--publishable"])
    assert "csp_dr3" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="not in"):
        cli.main(["data", "--show", "nonexistent"])


def test_archive_ambiguous_or_extra_arguments(tmp_path, monkeypatch):
    from sncandler import closeout
    for action in ("clear", "restore", "pack", "read"):
        monkeypatch.setattr(closeout, action, Mock(side_effect=AssertionError(action)))
    for x in ("first", "second"):
        (tmp_path / "archive" / x / "manifests").mkdir(parents=True)
    monkeypatch.setattr(closeout, "folders", lambda out: ["exp"])
    for action in ("clear", "restore", "list", "show"):
        with pytest.raises(SystemExit, match="multiple archives"):
            cli.main(["archive", action, "exp", "--root", str(tmp_path)])
    for action in ("clear", "pack", "restore"):
        with pytest.raises(SystemExit, match="too many"):
            cli.main(["archive", action, "exp", "other", "--root", str(tmp_path)])
    with pytest.raises(SystemExit, match="pattern"):
        cli.main(["archive", "grep", "--root", str(tmp_path)])


def test_batch_distance_column_is_explicit(monkeypatch):
    find = Mock(return_value=[])
    monkeypatch.setattr(query, "find_hosts", find)
    cli.main(["hosts", "table", "--out", "results", "--z-cmb-column", "redshift_cmb"])
    assert find.call_args.kwargs["z_cmb_column"] == "redshift_cmb"
    cli.main(["hosts", "table", "--out", "results"])
    assert find.call_args.kwargs["z_cmb_column"] is None


def test_pack_without_compression_extra_leaves_original_untouched(tmp_path, monkeypatch):
    import sys
    (tmp_path / "exp").mkdir()
    item = tmp_path / "exp" / "data"
    item.write_text("SYNTHETIC")
    monkeypatch.setitem(sys.modules, "zstandard", None)
    with pytest.raises(SystemExit, match="sncandler\\[archive\\]"):
        cli.main(["archive", "pack", "./exp/", "--root", str(tmp_path), "--archive", str(tmp_path / "archive")])
    assert item.read_text() == "SYNTHETIC"
    assert not (tmp_path / "archive").exists()


def test_sexagesimal_positions_are_positions_not_names(monkeypatch):
    build = Mock(side_effect=ValueError("stop here"))
    monkeypatch.setattr(dossier, "build", build)
    for words, want in ((["14:03:05.71", "-54:16:25.2"], (210.77379, -54.27367)), (["14:03:05.71 +54:16:25.2"], (210.77379, 54.27367)),
                        (["210.5,20.3"], (210.5, 20.3)), (["10.5", "-20.3"], (10.5, -20.3))):
        with pytest.raises(SystemExit, match="stop here"):
            cli.main(["host", *words])
        name, ra, dec = build.call_args.args[:3]
        assert name is None and (ra, dec) == pytest.approx(want, abs=1e-5)
    for words in (["SN", "2011fe"], ["SN 2011fe"], ["2011fe"], ["171141216047988777"]):
        with pytest.raises(SystemExit, match="stop here"):
            cli.main(["host", *words])
        assert build.call_args.args[:3] == (" ".join(words), None, None)
    with pytest.raises(SystemExit, match="stop here"):
        cli.main(["sn", "--ra", "14:03:05.71", "--dec", "-54:16:25.2"])
    assert build.call_args.args[1:3] == pytest.approx((210.77379, -54.27367), abs=1e-5)
    with pytest.raises(SystemExit, match="not between"):
        cli.main(["host", "400", "20"])
