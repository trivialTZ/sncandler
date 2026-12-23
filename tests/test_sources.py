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
