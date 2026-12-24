"""Offline tests of the dataset registry, and that nothing private ships with the package."""
import os, re, sys, tempfile, unittest; from pathlib import Path
from unittest import mock
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from sncandler import sources

PRIVATE = re.compile(r"/Users/\w|/projectnb/|/global/(cfs|homes|u)|/pscratch/|/project2?/\w+/\w|api_key\s*=\s*['\"]\w{8}|ghp_\w{20}")
NOT_PUBLIC = re.compile(r"internal|unreleased|analysis only", re.I)


class Registry(unittest.TestCase):
    def test_public_and_private_rows(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, SNCANDLER_PRIVATE=d):
            n = len(sources.table()); self.assertGreater(n, 40)
            sources.add("my_set", group="supernovae", what="unreleased light curves", policy="internal", local_path="data/raw/mine")
            t = sources.table(); self.assertEqual(len(t), n + 1); self.assertTrue(t.key.is_unique)
            self.assertIn("data/raw/mine", sources.show("my_set")); self.assertNotIn("my_set", set(sources.find(publishable=True).key))
            self.assertNotIn("my_set", set(sources.table(private=False).key))
            self.assertRaises(ValueError, sources.add, "my_set", group="a", what="b", policy="c"); self.assertRaises(ValueError, sources.add, "x", group="a")
            Path(d, "sources.tsv").write_text("key\tgroup\twhat\tlocal_path\tpolicy\ncsp_dr3\tsupernovae\tmy copy\tdata/raw/csp\tpublic\n")
            t = sources.table(); self.assertEqual(len(t), n); self.assertEqual(t.set_index("key").loc["csp_dr3", "what"], "my copy")

    def test_a_private_row_without_a_policy_does_not_hide_a_public_dataset(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, SNCANDLER_PRIVATE=d):
            Path(d, "sources.tsv").write_text("key\tgroup\twhat\tlocal_path\tpolicy\ncsp_dr3\t\tmy copy\tdata/raw/csp\t\nmine\tg\tw\tdata/x\t\n")
            t = sources.table().set_index("key"); self.assertEqual((t.loc["csp_dr3", "what"], t.loc["csp_dr3", "policy"]), ("my copy", "public")); self.assertEqual(t.loc["mine", "policy"], "")
            with self.assertWarnsRegex(UserWarning, "mine"): self.assertIn("csp_dr3", set(sources.find(publishable=True).key))

    def test_a_cell_of_several_lines_is_read(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, SNCANDLER_PRIVATE=d):
            Path(d, "sources.tsv").write_text('key\tgroup\twhat\tpolicy\nk\tg\t"two\nlines"\tpublic\n\nl\tg\tone\tpublic\n')      # as a spreadsheet writes it
            self.assertEqual(list(sources.find(group="g").what), ["two\nlines", "one"])

    def test_publishable_needs_a_policy_that_says_so(self):
        no = ["internal", "private", "collaboration only", "unreleased", "not public", "proprietary until 2027", "do not publish", "", "data-rights holders", "public in 2028, unreleased now", "ask me", "mixed: part public"]
        yes = ["public", "Public, please cite", "CC BY 4.0", "CC-BY", "free to download and use"]
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, SNCANDLER_PRIVATE=d):
            Path(d, "sources.tsv").write_text("key\tgroup\twhat\tpolicy\n" + "".join(f"k{i}\tg\tw\t{p}\n" for i, p in enumerate(no + yes)))      # SYNTHETIC rows
            with self.assertWarnsRegex(UserWarning, "3 .*k7.*k9.*k10"): t = sources.find(publishable=True, group="g")             # neither yes nor no, or both: said, not guessed
            self.assertEqual(list(t.policy), yes)
        with mock.patch.dict(os.environ, SNCANDLER_PRIVATE="/nonexistent"):
            t = sources.find(publishable=True); self.assertNotIn("data-rights holders", set(t.policy)); self.assertGreater(len(t), 60)

    def test_new_surveys_and_who_may_use_them(self):
        with mock.patch.dict(os.environ, SNCANDLER_PRIVATE="/nonexistent"):
            t = sources.table().set_index("key"); free = set(sources.find(publishable=True).key)
            self.assertIn("CC BY-NC", t.loc["euclid_q1_dr1", "policy"]); self.assertNotIn("rubin_dp1_dp2", free)      # previews: data-rights holders only
            self.assertLessEqual({"rubin_alerts", "roman_wfi", "euclid_q1_dr1"}, free)
            for k in ("roman_hourglass_sim", "openuniverse2024", "elasticc"): self.assertTrue(t.loc[k, "what"].startswith("SYNTHETIC"))

    def test_a_row_added_is_the_row_read(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, SNCANDLER_PRIVATE=d):
            f = Path(d, "sources.tsv"); say = ['"open quote', '"twins" sample, 24" telescope', "it's 5\" off", "plain"]
            for n in (1, 3):                                              # a table made by hand, without a last newline
                f.write_text("key\tgroup\twhat\tlocal_path\tpolicy\n" + "\n".join(f"mine{i}\tg\tmy copy\tdata/x\tinternal" for i in range(n)))
                for i, w in enumerate(say): sources.add(f"new{i}", group="g", what=w, policy="public")
                t = sources.table().set_index("key"); self.assertEqual([t.loc[f"new{i}", "what"] for i in range(4)], say); self.assertEqual([t.loc[f"mine{i}", "policy"] for i in range(n)], ["internal"] * n)
            f.write_text('key\tgroup\twhat\tpolicy\na\tg\t"open\tinternal\nb\tg\tw\tinternal\nc\tg\tends"\tpublic\n')      # by hand: the quote swallows rows
            with self.assertRaisesRegex(ValueError, "sources.tsv.*quote"): sources.table()
            f.write_text('key\tgroup\twhat\tpolicy\na\tg\t"open\tinternal\n')
            with self.assertRaisesRegex(ValueError, "sources.tsv.*quote"): sources.table()

    def test_the_table_is_utf8_whatever_the_locale(self):
        import subprocess
        with tempfile.TemporaryDirectory() as d:
            Path(d, "sources.tsv").write_text("key\tgroup\twhat\tpolicy\nk\tg\t5° field, 空\tpublic\n", encoding="utf-8")
            env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "LC_ALL": "en_US.ISO8859-1", "PYTHONUTF8": "0", "SNCANDLER_PRIVATE": d}
            r = subprocess.run([sys.executable, "-c", "from sncandler import sources as S; S.add('n', group='g', what='\\xb5m', policy='public'); print(ascii(list(S.find(group='g').what)))"], capture_output=True, text=True, timeout=60, env=env)
            self.assertEqual(r.stdout.strip(), ascii(["5° field, 空", "µm"]), r.stderr[-500:])

    def test_the_tests_run_on_this_checkout(self):
        import sncandler
        self.assertEqual(Path(sncandler.__file__).resolve().parents[2], ROOT)

    def test_shipped_tables_and_an_empty_answer(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, SNCANDLER_PRIVATE=d):
            self.assertTrue(any('5" hides' in x for x in sources.traps().trap))      # quotes in the shipped table are read, not shown twice
            t = sources.find("ztf", group="nogroup"); self.assertEqual((len(t), list(t.columns)), (0, sources.COLUMNS))

    def test_nothing_private_ships(self):
        bad = []
        for f in ROOT.rglob("*"):
            if f.is_file() and not {".git", "__pycache__", "build", "dist", "internal"} & set(f.parts) and f.suffix in (".py", ".md", ".tsv", ".toml", ".json", ".csv", ".param", ".ecsv") and f != Path(__file__).resolve():
                bad += [f"{f.relative_to(ROOT)}:{i}" for i, x in enumerate(f.read_text(errors="ignore").splitlines(), 1) if PRIVATE.search(x)]
        self.assertEqual(bad, [])
        self.assertFalse(any(NOT_PUBLIC.search(x) for x in (sources.DATA / "sources.tsv").read_text().splitlines()))

    def test_legacy_env_and_dir_fallback(self):
        import sncandler
        with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as alt:
            clean = {k: "" for k in ("SNCANDLER_PRIVATE", "SNIAKIT_PRIVATE", "SNCANDLER_SFD", "SNIAKIT_SFD")}
            with mock.patch.dict(os.environ, clean):
                for k in clean:
                    os.environ.pop(k, None)
                with mock.patch.object(Path, "home", return_value=Path(home)):
                    # Fresh install defaults to sncandler
                    self.assertEqual(sources.private_dir(), Path(home) / ".config" / "sncandler")
                    # Existing legacy ~/.config/sniakit is picked up when sncandler dir does not exist
                    legacy = Path(home) / ".config" / "sniakit"
                    legacy.mkdir(parents=True)
                    self.assertEqual(sources.private_dir(), legacy)
                    # Explicit ~/.config/sncandler wins over legacy
                    primary = Path(home) / ".config" / "sncandler"
                    primary.mkdir(parents=True)
                    self.assertEqual(sources.private_dir(), primary)
                # Legacy $SNIAKIT_* works when $SNCANDLER_* is unset; $SNCANDLER_* wins when set (even empty)
                with mock.patch.dict(os.environ, {"SNIAKIT_SFD": alt}):
                    self.assertEqual(sncandler._env("SFD"), alt)
                with mock.patch.dict(os.environ, {"SNIAKIT_SFD": alt, "SNCANDLER_SFD": ""}):
                    self.assertEqual(sncandler._env("SFD"), "")


if __name__ == "__main__": unittest.main()


def test_synthetic_registry_headers_and_policies(tmp_path, monkeypatch):
    import pytest
    monkeypatch.setenv("SNCANDLER_PRIVATE", str(tmp_path))
    f = tmp_path / "sources.tsv"
    f.touch()
    sources.add("first", group="g", what="first entry", policy="internal")
    assert sources.table().iloc[0].key == "first"
    f.write_text("group\tkey\tpolicy\twhat\n")
    sources.add("second", group="g", what="second entry", policy="internal")
    assert sources.table().iloc[0].key == "second"
    for contents in ("group\twhat\tpolicy\ng\tw\tp\n", "key\twhat\na\tx\tbad\n", "key\tkey\na\tb\n",
                     "key\twhat\na\tx\na\ty\n", "key\twhat\n\tx\n"):
        f.write_text(contents)
        with pytest.raises(ValueError, match="sources.tsv"):
            sources.table()
    f.write_text("key\tgroup\twhat\tpolicy\n")
    for i, p in enumerate(("publication prohibited", "free to preview", "public after 2030", "public in 2029",
                           "public, restricted", "public, no publication", "public when approved")):
        sources.add(f"hold{i}", group="g", what="placeholder", policy=p)
    with pytest.warns(UserWarning):
        assert sources.find(publishable=True, group="g").empty
    monkeypatch.setattr(sources, "DATA", tmp_path)
    with pytest.raises(ValueError):
        sources.add("rejected", public=True, group="g", what="w", policy="internal")
    with pytest.raises(ValueError):
        sources.add("rejected", public=True, group="g", what="w", policy="public", local_path="local/test")
    with pytest.raises(ValueError):
        sources.add(" ", public=True, group="g", what="w", policy="public")


def test_public_rows_never_take_private_paths(tmp_path, monkeypatch):
    """SYNTHETIC public and private registries, including a public table with optional path columns."""
    import pytest
    public, private = tmp_path / "public", tmp_path / "private"
    public.mkdir()
    monkeypatch.setattr(sources, "DATA", public)
    monkeypatch.setenv("SNCANDLER_PRIVATE", str(private))
    f = public / "sources.tsv"
    f.write_text("\t".join(sources.COLUMNS) + "\n")
    for field in ("local_path", "remote_paths"):
        with pytest.raises(ValueError):
            sources.add("example", public=True, group="g", what="w", policy="public", **{field: "private/location"})
    assert "private/location" not in f.read_text()
    sources.add("example", public=True, group="g", what="w", policy="public")
    assert "example" in sources.show("example", publishable=True)
    assert not private.exists()


def test_conditional_release_is_not_an_unconditional_public_row(tmp_path, monkeypatch):
    import pytest
    import warnings
    monkeypatch.setenv("SNCANDLER_PRIVATE", str(tmp_path))
    sources.add("conditional", group="g", what="SYNTHETIC", policy="public from each image's ipac_pub_date")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert "conditional" not in set(sources.find(publishable=True).key)
    with pytest.raises(ValueError, match="publishable"):
        sources.show("conditional", publishable=True)
    assert "SYNTHETIC" in sources.show("conditional")
    with pytest.raises(KeyError):
        sources.show("unknown_key", publishable=True)
