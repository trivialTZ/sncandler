"""Offline tests of the project close-out tools, on a small made-up tree."""
import os, sys, tempfile, unittest; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sncandler import closeout as C


class CloseOut(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory(); self.root = Path(self.t.name, "proj"); self.out = Path(self.t.name, "arch"); e = self.root / "exp/lane_one"
        (e / "sub").mkdir(parents=True); (e / "__pycache__").mkdir(); (self.root / "exp/lane_two").mkdir()
        (e / "a.txt").write_text("Hello wórld\n" * 50); (e / "sub/空 b.bin").write_bytes(os.urandom(5000)); (e / "empty").write_text(""); (e / "__pycache__/x.pyc").write_bytes(b"1")
        os.symlink("a.txt", e / "link"); os.link(e / "a.txt", e / "hard")
        (self.root / "exp/lane_two/use.py").write_text("import sys\nprint(open(sys.path[0] + '/../lane_one/a.txt').read()[:5])\n")
        (self.root / "exp/lane_two/bad.py").write_text("open(__file__ + '.out', 'w')\n")

    def tearDown(self): self.t.cleanup()

    def test_round_trip(self):
        before = {p: (self.root / "exp/lane_one" / p).read_bytes() for p in C.walk(self.root / "exp/lane_one") if not C.LITTER.search(p)}
        r = C.pack(self.root, "exp/lane_one", self.out); self.assertEqual(r["files"], 5)
        self.assertRaises(FileExistsError, C.pack, self.root, "exp/lane_one", self.out)
        self.assertEqual(C.clear(self.root, "exp/lane_one", self.out, keep=("empty",)), [])
        self.assertEqual(list(C.walk(self.root / "exp/lane_one")), ["empty"])
        self.assertEqual(C.find("b.bin", self.out), [("exp/lane_one", "sub/空 b.bin")]); self.assertEqual(C.grep("w.rld", self.out), [("exp/lane_one", "a.txt", "Hello wórld")])
        self.assertEqual(C.read("exp/lane_one", "a.txt", self.out), before["a.txt"])
        self.assertEqual(C.restore("exp/lane_one", self.out, self.root), (4, []))
        self.assertEqual(before, {p: (self.root / "exp/lane_one" / p).read_bytes() for p in C.walk(self.root / "exp/lane_one")}); self.assertTrue((self.root / "exp/lane_one/link").is_symlink())

    def test_command_line_finds_the_archive(self):
        import contextlib, io
        from unittest import mock
        from sncandler import cli
        def run(*a):
            o, e = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(o), contextlib.redirect_stderr(e):
                cli.main(["archive", *a])
            return o.getvalue(), e.getvalue()
        was = os.getcwd(); C.pack(self.root, "exp/lane_one", self.root / "archive/x"); (Path(self.t.name) / "away").mkdir()
        try:
            os.chdir(self.root / "exp/lane_two")                        # below the project: found by walking up
            self.assertEqual(run("find", "b.bin"), ("exp/lane_one  sub/空 b.bin\n", "")); self.assertRaises(SystemExit, run, "find", "no_such_name")
            self.assertRaises(SystemExit, run, "clear", "exp/lane_one"); self.assertTrue((self.root / "exp/lane_one/a.txt").exists())   # clear never walks up
            (self.root / "exp/lane_one/a.txt").unlink(); run("restore", "exp/lane_one"); self.assertTrue((self.root / "exp/lane_one/a.txt").exists())
            os.chdir(Path(self.t.name) / "away")                        # elsewhere: reading falls back to the package's project, restoring does not
            with mock.patch.object(cli, "__file__", str(self.root / "packages/cli.py")):
                o, e = run("find", "b.bin"); self.assertIn("lane_one", o); self.assertIn("no archive here", e)
                self.assertRaises(SystemExit, run, "restore", "exp/lane_one")
        finally: os.chdir(was)
        self.assertRaises(SystemExit, cli.main, ["zcmb", "150.1", "2.2", "0.05"])

    def test_bundles_on_another_disk(self):
        import shutil
        far, blob = Path(self.t.name, "far"), (self.root / "exp/lane_one/sub/空 b.bin").read_bytes()
        for f in ("exp/lane_one", "exp/lane_two"): C.pack(self.root, f, self.out)
        self.assertEqual(C.keep_text(self.out, workers=2)[0], 3)               # a.txt, use.py, bad.py
        b = C.bundle_path(self.out, "exp/lane_one"); rel = b.relative_to(self.out)
        (self.out / "SHA256SUMS").write_text(f"{C._sha(b)}  {rel}\n"); shutil.copytree(self.out, far); shutil.rmtree(self.out / "bundles")
        self.assertEqual(C.folders(self.out), ["exp/lane_one", "exp/lane_two"]); self.assertEqual(C.find("b.bin", self.out), [("exp/lane_one", "sub/空 b.bin")])
        self.assertEqual(C.grep("w.rld", self.out), [("exp/lane_one", "a.txt", "Hello wórld")]); self.assertEqual(C.grep("w.rld", self.out, within="two"), [])
        self.assertTrue(C.read("exp/lane_one", "a.txt", self.out).startswith(b"Hello")); self.assertFalse(b.exists())
        self.assertRaises(FileNotFoundError, C.read, "exp/lane_one", "sub/空 b.bin", self.out); self.assertRaises(KeyError, C.read, "exp/lane_one", "nope", self.out)
        (self.out / "COPIES.txt").write_text(f"# full copies\n{self.t.name}/gone\n{far}   # second disk\n")
        self.assertEqual(C.read("exp/lane_one", "sub/空 b.bin", self.out), blob); self.assertTrue(b.exists())
        shutil.rmtree(self.out / "bundles"); (far / rel).write_bytes((far / rel).read_bytes()[:-1] + b"x")      # a damaged copy is refused and not kept
        self.assertRaises(FileNotFoundError, C.restore, "exp/lane_one", self.out, self.root); self.assertEqual([p for p in C.walk(self.out) if "bundles" in p], [])

    def test_keep_text_does_not_fork_beside_zstd_threads(self):
        """On Linux a forked child that frees an inherited multi-threaded compressor hangs or crashes."""
        import subprocess
        C.pack(self.root, "exp/lane_one", self.out); script = Path(self.t.name, "run.py")
        script.write_text("""import gc, io, os, sys, zstandard
from sncandler import closeout
if __name__ == "__main__":
    gc.disable()
    w = zstandard.ZstdCompressor(threads=4).stream_writer(io.BytesIO(), closefd=False); w.write(b"x" * 5_000_000)
    loop = [w]; loop.append(loop); del w, loop                  # garbage that a child would collect
    if hasattr(os, "register_at_fork"): os.register_at_fork(after_in_child=gc.collect)
    print(closeout.keep_text(sys.argv[1], workers=2)[0])
""")
        env = {**os.environ, "PYTHONPATH": str(Path(C.__file__).resolve().parents[1])}
        r = subprocess.run([sys.executable, str(script), str(self.out)], capture_output=True, text=True, timeout=60, env=env)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "1"), r.stderr[-800:])

    def test_clear_refuses_changed_files(self):
        C.pack(self.root, "exp/lane_one", self.out); f = self.root / "exp/lane_one/a.txt"; n = len(list(C.walk(self.root / "exp/lane_one")))
        f.unlink(); f.write_text("Hello wurld\n" * 50); (self.root / "exp/lane_one/new").write_text("x")
        self.assertEqual(sorted(C.clear(self.root, "exp/lane_one", self.out)), ["a.txt", "link", "new"][0:1] + ["new"]); self.assertEqual(len(list(C.walk(self.root / "exp/lane_one"))), n + 1)
        self.assertEqual(C.restore("exp/lane_one", self.out, self.root)[1], ["a.txt"])

    def test_clear_respects_read_only_folders(self):
        C.pack(self.root, "exp/lane_one", self.out); d = self.root / "exp/lane_one/sub"; n = len(list(C.walk(self.root / "exp/lane_one"))); os.chmod(d, 0o555)
        try: self.assertEqual(C.clear(self.root, "exp/lane_one", self.out), ["(read-only folder: sub)"]); self.assertEqual(len(list(C.walk(self.root / "exp/lane_one"))), n)
        finally: os.chmod(d, 0o755)

    def test_damaged_bundle_is_noticed(self):
        C.pack(self.root, "exp/lane_one", self.out); rows = {r[0]: r for r in C.manifest(self.out, "exp/lane_one")}
        rows["a.txt"] = (*rows["a.txt"][:3], "0" * 64); self.assertEqual(C._differences(C.bundle_path(self.out, "exp/lane_one"), rows), ["a.txt"])

    def test_trace(self):
        f, rc, text = C.trace(self.root / "exp/lane_two/use.py", self.root); self.assertEqual((f, rc, text.strip()), (["exp/lane_one/a.txt", "exp/lane_two/use.py"], 0, "Hello"))
        f, rc, text = C.trace(self.root / "exp/lane_two/bad.py", self.root); self.assertEqual(rc, 1); self.assertIn("may not change", text); self.assertFalse((self.root / "exp/lane_two/bad.py.out").exists())

    def test_graph(self): self.assertEqual(C.code_graph(self.root, lambda p: p.rsplit("/", p.count("/") - 1)[0]), {"exp/lane_two": {"exp/lane_one": 1}})


if __name__ == "__main__": unittest.main()
