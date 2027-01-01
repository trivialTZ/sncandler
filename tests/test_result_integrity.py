"""A parseable checkpoint is not necessarily a complete copy of the measured result."""
import json
from unittest.mock import patch

import pandas as pd
import pytest

from sncandler import dossier as D, query as Q


def card(name, ra, dec, **kw):
    d = D.Dossier(name, {"ra": ra, "dec": dec})
    d.put("host_logm", 10.123456789012345, .13)
    d.put("host_ls_id", "11111000000000001")
    d.put("host_flags", ["蓝", 0, {"x": 2}])
    d.ask("host", "synthetic", D.FOUND, "")
    return d


@pytest.mark.parametrize("edit", ["mass", "lost_value", "lost_error", "position", "missing_check"])
def test_parseable_manual_edit_preserved_and_rebuilt(tmp_path, edit):
    table, out = tmp_path / "c.csv", tmp_path / "cards"
    table.write_text("name,ra,dec\nG,2,3\n")
    with patch.object(D, "build", side_effect=card) as build:
        D.run_list(table, out)
        file = out / "G.json"
        t = json.loads(file.read_text())
        if edit == "mass":
            t["values"]["host_logm"]["value"] = 8.1
        elif edit == "lost_value":
            del t["values"]["host_logm"]
        elif edit == "lost_error":
            del t["values"]["host_logm"]["err"]
        elif edit == "position":
            t["input"]["ra"] = 4.
        else:
            t.pop("list_checksum", None)
        manual = json.dumps(t)
        file.write_text(manual)
        count, _, summary = D.run_list(table, out, return_summary=True)
        assert count == 1 and build.call_count == 2
        assert file.read_text() == manual and summary.list_file.iat[0] != file.name
        assert summary.host_logm.iat[0] == 10.123456789012345
        assert summary.host_logm_err.iat[0] == .13
        assert summary.host_ls_id.iat[0] == "11111000000000001"
        assert D.run_list(table, out) == (0, 1)


def test_reformatting_a_card_and_adding_notes_do_not_force_a_refit(tmp_path):
    table, out = tmp_path / "c.csv", tmp_path / "cards"
    table.write_text("name,ra,dec\nG,2,3\n")
    with patch.object(D, "build", side_effect=card):
        _, _, original = D.run_list(table, out, return_summary=True)
        file = out / "G.json"
        t = json.loads(file.read_text())
        t["notes"].append("human annotation")
        file.write_text(json.dumps(t, sort_keys=True))
        n, _, current = D.run_list(table, out, return_summary=True)
        assert n == 0 and json.loads(file.read_text())["notes"][-1] == "human annotation"
        pd.testing.assert_frame_equal(original, current, check_like=True)


@pytest.mark.parametrize("edit", ["missing_choice", "new_choice", "missing_check"])
def test_a_changed_host_match_is_requeried_once_and_only_for_that_row(tmp_path, edit):
    source, out = tmp_path / "c.csv", tmp_path / "h.csv"
    source.write_text("name,ra,dec\nX,1,2\nY,3,4\n")
    with patch.object(Q, "gather", return_value=({}, {})) as gather:
        original = Q.find_hosts(source, out, verbose=False)
        path = tmp_path / "h.csv.parts.jsonl"
        records = [json.loads(row) for row in path.read_text().splitlines()]
        if edit == "new_choice":
            records[0]["host_class"] = "firm"
        elif edit == "missing_choice":
            records[0].pop("host_class", None)
        else:
            records[0].pop("_checksum", None)
        path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records))
        repeated = Q.find_hosts(source, out, verbose=False)
        assert gather.call_count == 3
        assert "_checksum" not in repeated
        assert list(repeated.host_class) == list(original.host_class)
        Q.find_hosts(source, out, verbose=False)
        assert gather.call_count == 3

def test_preserve_intact_cards_with_the_same_transient_name(tmp_path):
    table, out = tmp_path / "c.csv", tmp_path / "cards"
    table.write_text("name,ra,dec\nG,2,3\nG,3,4\n")
    with patch.object(D, "build", side_effect=card):
        _, _, first = D.run_list(table, out, return_summary=True)
        path = out / first.list_file.iat[0]
        other = out / first.list_file.iat[1]
        intact = other.read_bytes()
        t = json.loads(path.read_text())
        t["values"]["host_logm"]["value"] = 8.9
        path.write_text(json.dumps(t))
        n, _, second = D.run_list(table, out, return_summary=True)
        assert n == 1
        assert other.read_bytes() == intact
        assert second.list_file.iat[1] == first.list_file.iat[1]
        assert second.list_file.iat[0] != first.list_file.iat[0]
        assert D.run_list(table, out) == (0, 2)
