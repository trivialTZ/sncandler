"""Offline tests of the project close-out tools, on a small SYNTHETIC tree."""
import importlib.util
import os, sys, tempfile, unittest; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sncandler import closeout as C


class _Project(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory(); self.root = Path(self.t.name, "proj"); self.out = Path(self.t.name, "arch"); e = self.root / "exp/lane_one"
        (e / "sub").mkdir(parents=True); (e / "__pycache__").mkdir(); (self.root / "exp/lane_two").mkdir()
        (e / "a.txt").write_text("Hello wórld\n" * 50); (e / "sub/空 b.bin").write_bytes(os.urandom(5000)); (e / "empty").write_text(""); (e / "__pycache__/x.pyc").write_bytes(b"1")
        os.symlink("a.txt", e / "link"); os.link(e / "a.txt", e / "hard")
        (self.root / "exp/lane_two/use.py").write_text("import sys\nprint(open(sys.path[0] + '/../lane_one/a.txt').read()[:5])\n")
        (self.root / "exp/lane_two/bad.py").write_text("open(__file__ + '.out', 'w')\n")

    def tearDown(self): self.t.cleanup()


class SpecialFiles(_Project):
    @unittest.skipUnless(hasattr(os, "mkfifo"), "needs named pipes")
    def test_a_named_pipe_stops_the_pack_and_does_not_hang_it(self):
        import signal
        os.mkfifo(self.root / "exp/lane_one/pipe")

        def late(*a):
            raise AssertionError("pack waits for a pipe")
        old = signal.signal(signal.SIGALRM, late)
        signal.alarm(20)
        try:
            self.assertRaisesRegex(ValueError, "pipe", C.pack, self.root, "exp/lane_one", self.out)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)
        self.assertEqual(C.folders(self.out), [])


class PathsAndTrace(_Project):
    def test_only_relative_folders_inside_the_project(self):
        sibling = Path(self.t.name, "other")
        sibling.mkdir()
        (sibling / "note").write_text("SYNTHETIC")
        for folder in ("../other", str(sibling), "exp/../exp/lane_one"):
            with self.subTest(folder=folder):
                self.assertRaises(ValueError, C.pack, self.root, folder, self.out)
        self.assertFalse(self.out.exists())
        self.assertRaises(ValueError, C.pack, self.root, "exp/lane_one", self.out, only=["../lane_two/use.py"])

    def test_archive_never_goes_inside_its_source(self):
        from unittest import mock
        source = self.root / "exp/lane_one"
        alias = self.root / "alias"
        alias.symlink_to(source)
        with mock.patch.object(C, "_left_out", side_effect=AssertionError("must stop before scanning the source")):
            for out in (source / "archive", alias / "archive"):
                with self.subTest(out=out):
                    self.assertRaises(ValueError, C.pack, self.root, "exp/lane_one", out)
        self.assertFalse((source / "archive").exists())

    def test_trace(self):
        f, rc, text = C.trace(self.root / "exp/lane_two/use.py", self.root); self.assertEqual((f, rc, text.strip()), (["exp/lane_one/a.txt", "exp/lane_two/use.py"], 0, "Hello"))
        f, rc, text = C.trace(self.root / "exp/lane_two/bad.py", self.root); self.assertEqual(rc, 1); self.assertIn("may not change", text); self.assertFalse((self.root / "exp/lane_two/bad.py.out").exists())

    def test_trace_guards_the_project_against_every_way_of_writing(self):
        top = self.root / "exp/lane_one"; out = Path(self.t.name, "elsewhere"); out.mkdir(); os.symlink(out, self.root / "outlink")
        ways = {"replace": f"open({str(out / 'x')!r}, 'w').write('new'); os.replace({str(out / 'x')!r}, {str(top / 'a.txt')!r})", "truncate": f"os.truncate({str(top / 'a.txt')!r}, 0)",
                "symlink": f"os.symlink('a.txt', {str(top / 'l2')!r})", "link": f"os.link({str(out / 'y')!r}, {str(top / 'l3')!r})", "mkdir": f"os.mkdir({str(top / 'd')!r})",
                "remove a link that leads out": f"os.remove({str(self.root / 'outlink')!r})", "move": f"import shutil; shutil.move({str(out / 'y')!r}, {str(top / 'l4')!r})"}
        (out / "y").write_text("y"); before = {p: os.lstat(self.root / p).st_mtime_ns for p in C.walk(self.root)}
        s = out / "s.py"; s.write_text("import os\nfor how, code in " + repr(ways) + ".items():\n    try: exec(code); print('DONE', how)\n    except PermissionError as e: print(how, e)\n")
        f, rc, text = C.trace(s, self.root); self.assertEqual((rc, text.count("may not change"), "DONE" in text), (0, len(ways), False), text)
        self.assertEqual({p: os.lstat(self.root / p).st_mtime_ns for p in C.walk(self.root)}, before); self.assertFalse((top / "d").exists())
        s.write_text(f"import os, tempfile, pathlib\nos.chdir({str(top)!r})\npathlib.Path({str(top / 'sub')!r}).mkdir(exist_ok=True)\nwith tempfile.TemporaryDirectory() as d: open(d + '/a.txt', 'w').close(); os.mkdir(d + '/sub')\n")
        self.assertEqual(C.trace(s, self.root)[1], 0, "work outside the project and an existing folder are allowed")
        s.write_text(f"import subprocess\nsubprocess.run(['cp', '/dev/null', {str(top / 'a.txt')!r}])\n")                  # a child process stands for a compiled writer: not refused, but reported
        with self.assertWarnsRegex(UserWarning, "a.txt"): f, rc, text = C.trace(s, self.root)
        self.assertIn("exp/lane_one/a.txt", text)

    def test_graph(self): self.assertEqual(C.code_graph(self.root, lambda p: p.rsplit("/", p.count("/") - 1)[0]), {"exp/lane_two": {"exp/lane_one": 1}})


@unittest.skipUnless(importlib.util.find_spec("zstandard"), "compressed archive tests require sncandler[archive]")
class CloseOut(_Project):
    def test_clear_refuses_an_archive_moved_under_the_source(self):
        src = self.root / "exp/lane_one"
        C.pack(self.root, "exp/lane_one", self.out)
        moved = self.out.rename(src / "__pycache__/archive")
        self.assertRaises(ValueError, C.clear, self.root, "exp/lane_one", moved)
        self.assertTrue(C.bundle_path(moved, "exp/lane_one").is_file())
        self.assertTrue((src / "a.txt").is_file())

    def test_project_folder_now_links_elsewhere(self):
        src, elsewhere = self.root / "exp/lane_one", Path(self.t.name, "other")
        C.pack(self.root, "exp/lane_one", self.out)
        src.rename(elsewhere)
        src.symlink_to(elsewhere)
        self.assertRaises(ValueError, C.clear, self.root, "exp/lane_one", self.out)
        self.assertTrue((elsewhere / "a.txt").is_file())
        self.assertRaises(ValueError, C.restore, "exp/lane_one", self.out, self.root)

    def test_restore_reports_conflicts_without_following_a_link(self):
        src, dst = self.root / "exp/lane_one", Path(self.t.name, "into")
        (src / "plots").mkdir()
        C.pack(self.root, "exp/lane_one", self.out)
        (dst / "a.txt").mkdir(parents=True)
        (dst / "plots").write_text("keep")
        elsewhere = Path(self.t.name, "elsewhere")
        elsewhere.mkdir()
        (dst / "sub").symlink_to(elsewhere)
        n, alone = C.restore("exp/lane_one", self.out, self.root, to=dst)
        self.assertEqual((n, sorted(alone)), (3, ["a.txt", "plots", "sub/空 b.bin"]))
        self.assertEqual(list(elsewhere.iterdir()), [])
        self.assertEqual((dst / "plots").read_text(), "keep")
        self.assertTrue((dst / "a.txt").is_dir() and (dst / "sub").is_symlink())

    def test_restore_keeps_existing_empty_destination_and_empty_top_folder(self):
        empty = self.root / "empty"
        empty.mkdir()
        C.pack(self.root, "empty", self.out)
        self.assertEqual(C.clear(self.root, "empty", self.out), [])
        self.assertFalse(empty.exists())
        self.assertEqual(C.restore("empty", self.out, self.root), (0, []))
        self.assertTrue(empty.is_dir())
        C.pack(self.root, "exp/lane_one", self.out)
        self.assertEqual(C.restore("exp/lane_one", self.out, self.root, only="no_such_file", to=empty), (0, []))
        self.assertTrue(empty.is_dir())

    def test_unreadable_empty_archive_is_not_an_empty_success(self):
        (self.root / "empty").mkdir()
        C.pack(self.root, "empty", self.out)
        C.bundle_path(self.out, "empty").write_bytes(b"")
        self.assertRaises(OSError, C.restore, "empty", self.out, self.root)
        self.assertTrue((self.root / "empty").is_dir())

    def test_clear_requires_a_complete_compression_frame(self):
        src = self.root / "exp/lane_one"
        C.pack(self.root, "exp/lane_one", self.out)
        bundle = C.bundle_path(self.out, "exp/lane_one")
        bundle.write_bytes(bundle.read_bytes()[:-1])
        self.assertTrue(C.clear(self.root, "exp/lane_one", self.out))
        self.assertTrue((src / "a.txt").is_file())

    def test_interrupted_manifest_names_the_problem_before_clearing(self):
        C.pack(self.root, "exp/lane_one", self.out)
        man = self.out / "manifests/exp/lane_one.tsv.gz"
        for data in (man.read_bytes()[:-2], b""):
            with self.subTest(size=len(data)):
                man.write_bytes(data)
                self.assertRaisesRegex(OSError, "manifest", C.clear, self.root, "exp/lane_one", self.out)
                self.assertTrue((self.root / "exp/lane_one/a.txt").is_file())

    def test_clear_stops_before_removing_an_incomplete_source(self):
        src = self.root / "exp/lane_one"
        C.pack(self.root, "exp/lane_one", self.out)
        (src / "empty").unlink()
        self.assertIn("empty", C.clear(self.root, "exp/lane_one", self.out))
        self.assertTrue((src / "hard").is_file())
        C.restore("exp/lane_one", self.out, self.root)
        self.assertEqual(C.clear(self.root, "exp/lane_one", self.out), [])

    def test_explicitly_packed_cache_files_are_checked_too(self):
        src = self.root / "exp/lane_one"
        r = C.pack(self.root, "exp/lane_one", self.out, skip_litter=False)
        self.assertEqual(r["left_out"]["litter"], 0)
        (src / "__pycache__/x.pyc").write_bytes(b"changed")
        self.assertIn("__pycache__/x.pyc", C.clear(self.root, "exp/lane_one", self.out))
        self.assertTrue((src / "a.txt").is_file())

    def test_partial_pack_takes_a_single_filename(self):
        C.pack(self.root, "./exp/lane_one/", self.out, only="a.txt")
        self.assertEqual([r[0] for r in C.manifest(self.out, "exp/lane_one")], ["a.txt"])
        self.assertEqual(C.clear(self.root, "exp/lane_one", self.out, leave_others=True), [])
        self.assertTrue((self.root / "exp/lane_one/empty").is_file())

    def test_restore_preserves_a_file_created_during_verification(self):
        from unittest import mock
        src = self.root / "exp/lane_one"
        C.pack(self.root, "exp/lane_one", self.out)
        (src / "a.txt").unlink()
        real = C._sha
        def meanwhile(path):
            digest = real(path)
            if Path(path).name == "a.txt" and Path(path).parent != src:
                (src / "a.txt").write_text("a result of today")
            return digest
        with mock.patch.object(C, "_sha", meanwhile):
            self.assertEqual(C.restore("exp/lane_one", self.out, self.root), (0, ["a.txt"]))
        self.assertEqual((src / "a.txt").read_text(), "a result of today")

    def test_pack_cannot_replace_a_bundle_published_while_it_was_running(self):
        from unittest import mock
        bundle = C.bundle_path(self.out, "exp/lane_one")
        check = C._differences
        def meanwhile(*args):
            result = check(*args)
            bundle.write_bytes(b"SYNTHETIC other writer")
            return result
        with mock.patch.object(C, "_differences", meanwhile):
            self.assertRaises(FileExistsError, C.pack, self.root, "exp/lane_one", self.out)
        self.assertEqual(bundle.read_bytes(), b"SYNTHETIC other writer")
        self.assertEqual(C.folders(self.out), [])

    def test_clear_checks_the_parent_before_removing_the_source_tree(self):
        from unittest import mock
        src = self.root / "exp/lane_one"
        C.pack(self.root, "exp/lane_one", self.out)
        access = os.access
        with mock.patch.object(C.os, "access", lambda p, mode: Path(p) != src.parent and access(p, mode)):
            self.assertIn("(read-only folder: ..)", C.clear(self.root, "exp/lane_one", self.out))
        self.assertTrue((src / "a.txt").exists())

    def test_clear_checks_nested_empty_folders_before_unlinking_files(self):
        from unittest import mock
        src = self.root / "exp/lane_one"
        (src / "refs/heads").mkdir(parents=True)
        C.pack(self.root, "exp/lane_one", self.out)
        access = os.access
        with mock.patch.object(C.os, "access", lambda p, mode: Path(p) != src / "refs" and access(p, mode)):
            self.assertIn("(read-only folder: refs)", C.clear(self.root, "exp/lane_one", self.out))
        self.assertTrue((src / "a.txt").exists())

    def test_interrupted_fetch_does_not_remove_an_existing_partial_copy(self):
        from unittest import mock
        C.pack(self.root, "exp/lane_one", self.out)
        b = C.bundle_path(self.out, "exp/lane_one")
        (self.out / "SHA256SUMS").write_text(f"{C._sha(b)}  {b.relative_to(self.out)}\n")
        (self.out / "COPIES.txt").write_text(f"{self.t.name}/other-disk\n")
        part = b.rename(str(b) + ".part")
        with mock.patch.object(C.subprocess, "run", return_value=mock.Mock(returncode=1, stderr="interrupted")):
            self.assertRaises(FileNotFoundError, C.fetch, "exp/lane_one", self.out)
        self.assertTrue(part.is_file())

    def test_text_cache_rebuild_preserves_other_work_in_progress(self):
        C.pack(self.root, "exp/lane_one", self.out)
        part = self.out / "texts.tar.zst.part"
        part.write_bytes(b"SYNTHETIC other writer")
        C.keep_text(self.out, workers=1)
        self.assertTrue(part.exists())
        self.assertEqual(part.read_bytes(), b"SYNTHETIC other writer")

    def test_grep_respects_the_size_limit_with_or_without_kept_text(self):
        C.pack(self.root, "exp/lane_one", self.out)
        self.assertEqual(C.grep("Hello", self.out, max_bytes=12), [])
        C.keep_text(self.out, workers=1)
        self.assertEqual(C.grep("Hello", self.out, max_bytes=12), [])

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
            # TMPDIR may itself live below a real archive. Limit discovery to our synthetic project.
            archives = cli._archives
            def lookup(d):
                return archives(d) if Path(d).is_relative_to(self.root.resolve()) else []
            with mock.patch.object(cli, "__file__", str(self.root / "packages/cli.py")), mock.patch.object(cli, "_archives", lookup):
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
        shutil.rmtree(self.out / "bundles"); x = bytearray((far / rel).read_bytes()); x[-1] ^= 1; (far / rel).write_bytes(x)      # a damaged copy is refused and not kept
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
        rows["a.txt"] = (*rows["a.txt"][:3], "0" * 64); self.assertEqual(C._differences(C.bundle_path(self.out, "exp/lane_one"), rows), (["a.txt"], set()))

    # ---------------------------------------------------- nothing is lost and nothing damaged is handed out
    def damaged(self, folder="exp/lane_one"):
        """Two damaged forms of the packed bundle, both without a checksum error on the way: cut off, and one file changed."""
        import io, tarfile, zstandard
        b = C.bundle_path(self.out, folder); whole = b.read_bytes()
        raw = zstandard.ZstdDecompressor(max_window_size=2 ** 31).stream_reader(io.BytesIO(whole)).read()
        at = raw.index(b"Hello w"); flipped = raw[:at] + b"Jello w" + raw[at + 7:]
        ends = [m.offset for m in tarfile.open(fileobj=io.BytesIO(raw)).getmembers()]
        return {"empty": b"", "cut": whole[:len(whole) // 2], "short": zstandard.ZstdCompressor().compress(raw[:ends[-1]]), "flipped": zstandard.ZstdCompressor().compress(flipped)}

    def test_clear_looks_into_the_bundle_first(self):
        C.pack(self.root, "exp/lane_one", self.out); b = C.bundle_path(self.out, "exp/lane_one"); src = self.root / "exp/lane_one"; n = len(list(C.walk(src)))
        for how, data in self.damaged().items():
            with self.subTest(how):
                b.write_bytes(data); self.assertTrue(C.clear(self.root, "exp/lane_one", self.out)); self.assertEqual(len(list(C.walk(src))), n)

    def test_clear_keep_names_what_stays(self):
        C.pack(self.root, "exp/lane_one", self.out); src = self.root / "exp/lane_one"; n = len(list(C.walk(src)))
        self.assertIn("a.tx", C.clear(self.root, "exp/lane_one", self.out, keep=("a.tx",))[0]); self.assertEqual(len(list(C.walk(src))), n)       # a slip in the name deletes nothing
        for k in (str(src / "a.txt"), "A.txt", "../lane_one/a.txt", ".", "a.txt/x"):                      # another spelling of the file would not protect it
            self.assertIn("keep", C.clear(self.root, "exp/lane_one", self.out, keep=k)[0], k); self.assertEqual(len(list(C.walk(src))), n)
        self.assertEqual(C.clear(self.root, "exp/lane_one", self.out, keep=("./a.txt", "sub/")), []); self.assertEqual(sorted(C.walk(src)), ["a.txt", "sub/空 b.bin"])

    def test_restore_and_read_check_every_file(self):
        import shutil
        C.pack(self.root, "exp/lane_one", self.out); b = C.bundle_path(self.out, "exp/lane_one"); src = self.root / "exp/lane_one"; blob = (src / "sub/空 b.bin").read_bytes()
        whole = b.read_bytes(); bad = self.damaged(); shutil.rmtree(src); b.write_bytes(bad["flipped"])
        self.assertRaisesRegex(OSError, "a.txt", C.restore, "exp/lane_one", self.out, self.root); self.assertFalse((src / "a.txt").exists())
        self.assertEqual((src / "sub/空 b.bin").read_bytes(), blob); self.assertEqual([p for p in C.walk(src) if ".restore" in p], [])        # the sound files are back
        self.assertRaises(OSError, C.read, "exp/lane_one", "a.txt", self.out); self.assertEqual(C.read("exp/lane_one", "sub/空 b.bin", self.out), blob)
        for how in ("empty", "cut", "short"):
            with self.subTest(how):
                b.write_bytes(bad[how]); self.assertRaises(OSError, C.restore, "exp/lane_one", self.out, self.root)
        b.write_bytes(whole); C.restore("exp/lane_one", self.out, self.root); self.assertTrue((src / "a.txt").read_text().startswith("Hello"))

    def test_pack_never_replaces_the_record_of_a_moved_bundle(self):
        import shutil
        C.pack(self.root, "exp/lane_one", self.out); C.clear(self.root, "exp/lane_one", self.out, keep=("a.txt",)); shutil.move(self.out / "bundles", Path(self.t.name, "far"))
        self.assertRaises(FileExistsError, C.pack, self.root, "exp/lane_one", self.out); self.assertEqual(C.find("b.bin", self.out), [("exp/lane_one", "sub/空 b.bin")])
        self.assertRaisesRegex(FileExistsError, "cut short.*lane_one.tsv.gz", C.pack, self.root, "exp/lane_one", self.out)      # a list without any bundle: what to delete is named
        (self.out / "manifests/exp/lane_one.tsv.gz").unlink(); (self.out / "SHA256SUMS").write_text("0" * 64 + "  bundles/exp/lane_one.tar.zst\n")
        self.assertRaises(FileExistsError, C.pack, self.root, "exp/lane_one", self.out)
        self.assertEqual(C.pack(self.root, "exp/lane_one", Path(self.t.name, "arch2"))["files"], 1)            # the way out: another archive folder

    def test_a_failed_pack_leaves_no_record(self):
        from unittest import mock
        with mock.patch.object(C, "_differences", lambda *a: (["a.txt"], set())): self.assertRaises(OSError, C.pack, self.root, "exp/lane_one", self.out)
        self.assertEqual((C.folders(self.out), C.find("a.txt", self.out)), ([], [])); self.assertEqual(C.pack(self.root, "exp/lane_one", self.out)["files"], 5)

    def test_grep_covers_folders_packed_after_keep_text(self):
        import shutil, warnings
        two = self.root / "exp/lane_two"; (two / "note.md").write_text("the unicorn result\n"); (two / "t.json").write_text('{"x": "unicorn"}\n')
        three = self.root / "exp/lane_three"; three.mkdir(); (three / "only.bin").write_bytes(b"\0unicorn")
        C.pack(self.root, "exp/lane_one", self.out); C.keep_text(self.out, workers=1); C.pack(self.root, "exp/lane_two", self.out); C.pack(self.root, "exp/lane_three", self.out)
        with warnings.catch_warnings():
            warnings.simplefilter("error"); hit = [("exp/lane_two", "note.md", "the unicorn result")]
            self.assertEqual(C.grep("unicorn", self.out), hit); self.assertEqual(C.grep("w.rld", self.out), [("exp/lane_one", "a.txt", "Hello wórld")])
            self.assertEqual(C.grep("unicorn", self.out, names=r"\.json$"), [("exp/lane_two", "t.json", '{"x": "unicorn"}')])
        b = C.bundle_path(self.out, "exp/lane_two"); far = Path(self.t.name, "far.zst"); shutil.move(b, far)
        with self.assertWarnsRegex(UserWarning, "1 .*lane_two"): self.assertEqual(C.grep("unicorn", self.out), [])            # nothing found, and why that proves nothing
        with self.assertWarnsRegex(UserWarning, "lane_two"): self.assertEqual(C.keep_text(self.out, workers=1)[0], 1)
        shutil.move(far, b); C.bundle_path(self.out, "exp/lane_one").unlink()
        self.assertEqual(C.keep_text(self.out, workers=1)[0], 4)                                                            # lane_one from the old file, lane_two (3) from its bundle
        shutil.rmtree(self.out / "bundles"); self.assertEqual(C.grep("unicorn", self.out), hit); self.assertEqual(len(C.grep("w.rld", self.out)), 1)

    def test_clear_leaves_a_git_folder_whole(self):
        """Git does not accept a repository whose empty folders (refs/heads, refs/tags) are gone."""
        e = self.root / "exp/lane_one"; (e / ".git/refs/tags").mkdir(parents=True); (e / ".git/HEAD").write_text("x"); (e / "plots").mkdir()
        C.pack(self.root, "exp/lane_one", self.out); self.assertEqual(C.clear(self.root, "exp/lane_one", self.out, keep=("plots",)), [])
        self.assertEqual(sorted(p.name for p in e.iterdir()), [".git", "plots"]); self.assertTrue((e / ".git/refs/tags").is_dir())

    def test_pack_says_what_it_left_out(self):
        e = self.root / "exp/lane_one"; (e / ".git").mkdir(); (e / ".git/HEAD").write_text("x"); (e / "plots").mkdir()
        r = C.pack(self.root, "exp/lane_one", self.out); self.assertEqual(r["left_out"], dict(folders=[".git"], litter=1)); self.assertEqual(r["files"], 5)
        self.assertEqual(C.clear(self.root, "exp/lane_one", self.out), []); self.assertTrue((e / ".git/HEAD").exists())

    def test_empty_folders_come_back(self):
        """A bare git repository with packed refs has empty folders without which git does not open it."""
        e = self.root / "exp/lane_one"; (e / "bare.git/refs/heads").mkdir(parents=True); (e / "bare.git/HEAD").write_text("x"); (e / "plots").mkdir()
        C.pack(self.root, "exp/lane_one", self.out); self.assertEqual(C.clear(self.root, "exp/lane_one", self.out), []); self.assertFalse(e.exists())
        self.assertEqual(C.restore("exp/lane_one", self.out, self.root), (6, [])); self.assertTrue((e / "bare.git/refs/heads").is_dir() and (e / "plots").is_dir())
        self.assertEqual(C.restore("exp/lane_one", self.out, self.root), (0, [])); self.assertEqual(C.clear(self.root, "exp/lane_one", self.out), [])

    def test_an_empty_folder_the_bundle_does_not_hold_stays(self):
        """Bundles made by version 0.8 hold no empty folders, and one may be new since packing: clear() must not lose them."""
        e = self.root / "exp/lane_one"; (e / "bare.git/refs/heads").mkdir(parents=True); (e / "bare.git/HEAD").write_text("x"); real = C._left_out
        from unittest import mock
        with mock.patch.object(C, "_left_out", return_value=(real(e)[0], [])): C.pack(self.root, "exp/lane_one", self.out)
        self.assertEqual(C.clear(self.root, "exp/lane_one", self.out), []); self.assertEqual(sorted(str(p.relative_to(e)) for p in e.rglob("*")), ["bare.git", "bare.git/refs", "bare.git/refs/heads"])
        self.assertEqual(C.restore("exp/lane_one", self.out, self.root), (6, [])); self.assertTrue((e / "bare.git/HEAD").exists())

    def test_a_folder_with_only_caches_comes_back_empty(self):
        e = self.root / "exp/lane_one"; (e / "refs").mkdir(); (e / "refs/.DS_Store").write_bytes(b"1")
        C.pack(self.root, "exp/lane_one", self.out); self.assertEqual(C.clear(self.root, "exp/lane_one", self.out), []); self.assertFalse(e.exists())
        C.restore("exp/lane_one", self.out, self.root); self.assertTrue((e / "refs").is_dir()); self.assertFalse((e / "__pycache__").exists())

    def test_a_read_only_file_comes_back_read_only(self):
        e = self.root / "exp/lane_one"; os.chmod(e / "a.txt", 0o444); os.chmod(e / "empty", 0o755)
        C.pack(self.root, "exp/lane_one", self.out); C.clear(self.root, "exp/lane_one", self.out); C.restore("exp/lane_one", self.out, self.root)
        self.assertEqual([(e / p).stat().st_mode & 0o777 for p in ("a.txt", "empty")], [0o444, 0o755])

    def test_a_file_written_while_clear_reads_the_bundle_is_not_deleted(self):
        from unittest import mock
        C.pack(self.root, "exp/lane_one", self.out); src = self.root / "exp/lane_one"; n = len(list(C.walk(src))); real = C._differences
        def meanwhile(*a): bad = real(*a); (src / "empty").write_text("a result of today"); (src / "new").write_text("n"); return bad
        with mock.patch.object(C, "_differences", meanwhile): self.assertEqual(C.clear(self.root, "exp/lane_one", self.out), ["empty", "new"])
        self.assertEqual(((src / "empty").read_text(), len(list(C.walk(src)))), ("a result of today", n + 1))

    def test_a_linked_folder_is_emptied_not_removed(self):
        C.pack(self.root, "exp/lane_one", self.out); os.rename(self.root / "exp/lane_one", self.root / "real"); os.symlink(self.root / "real", self.root / "exp/lane_one")
        self.assertEqual(C.clear(self.root, "exp/lane_one", self.out), []); self.assertEqual(list((self.root / "real").iterdir()), []); self.assertEqual(C.restore("exp/lane_one", self.out, self.root), (5, []))

    def test_names_under_another_locale(self):
        """The list of a pack made where the locale is not UTF-8 is the same list."""
        import subprocess
        env = {**os.environ, "PYTHONPATH": str(Path(C.__file__).resolve().parents[1]), "LC_ALL": "en_US.ISO8859-1", "PYTHONUTF8": "0"}
        r = subprocess.run([sys.executable, "-c", "import sys; from sncandler import closeout as C; C.pack(*sys.argv[1:4])", str(self.root), "exp/lane_one", str(self.out)], capture_output=True, text=True, timeout=60, env=env)
        self.assertEqual(r.returncode, 0, r.stderr[-500:]); self.assertEqual(C.find("b.bin", self.out), [("exp/lane_one", "sub/空 b.bin")])

    @unittest.skipUnless(os.name == "posix", "Unix file names are byte strings")
    def test_restore_from_a_different_locale(self):
        import subprocess
        src = self.root / "exp/lane_one"
        (src / "café").mkdir()
        os.symlink("sub/空 b.bin", src / "unicode-link")
        original = (src / "unicode-link").read_bytes()
        C.pack(self.root, "exp/lane_one", self.out, threads=0)
        env = {**os.environ, "PYTHONPATH": str(Path(C.__file__).resolve().parents[1]),
               "LC_ALL": "en_US.ISO8859-1", "PYTHONUTF8": "0"}
        program = """import sys
from sncandler import closeout as C
root, out = sys.argv[1:]
assert C.clear(root, "exp/lane_one", out) == []
assert C.restore("exp/lane_one", out, root) == (6, [])
"""
        r = subprocess.run([sys.executable, "-c", program, str(self.root), str(self.out)],
                           capture_output=True, timeout=60, env=env)
        self.assertEqual(r.returncode, 0, r.stderr[-500:])
        self.assertEqual(os.readlink(src / "unicode-link"), "sub/空 b.bin")
        self.assertEqual((src / "unicode-link").read_bytes(), original)
        self.assertIn("café", os.listdir(src))

    @unittest.skipUnless(os.name == "posix", "Unix file names are byte strings")
    def test_file_name_bytes_round_trip(self):
        from unittest.mock import patch
        # ISO-8859-1 is not installed on every test machine. Exercise its filesystem mapping here too.
        with patch("os.fsencode", lambda s: s.encode("latin1")), patch("os.fsdecode", lambda b: b.decode("latin1")):
            for raw in ("sub/空.txt".encode(), b"sub/\xff.txt"):
                stored = C._archive_text(os.fsdecode(raw))
                self.assertEqual(stored, raw.decode("utf-8", "surrogateescape"))
                self.assertEqual(os.fsencode(C._disk_text(stored)), raw)


if __name__ == "__main__": unittest.main()
