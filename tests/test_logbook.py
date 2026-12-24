"""Offline tests of the experiment log: a block ends at its own END line and nowhere else.  All blocks are SYNTHETIC."""
import os, sys, tempfile, unittest; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sncandler import logbook as L


class Log(unittest.TestCase):
    def setUp(self): self.t = tempfile.TemporaryDirectory(); self.p = Path(self.t.name, "log.md")
    def tearDown(self): self.t.cleanup()

    def test_another_tag_that_starts_the_same_does_not_end_the_block(self):
        L.append(self.p, "LANE_1", "first line\nsee END_LANE_10 and END_LANE_1 in the text\nresult: gamma = 0.05"); L.append(self.p, "LANE_10", "sequel")
        self.assertEqual((list(L.index(self.p).tag), list(L.index(self.p).closed)), (["LANE_1", "LANE_10"], [True, True]))
        self.assertIn("gamma", L.show("LANE_1", self.p)); self.assertEqual(list(L.search("gamma", self.p).tag), ["LANE_1"])

    def test_spacing_of_the_end_line(self):
        self.p.write_text("<!-- BEGIN_A -->\nx\n  <!--END_A-->\n<!-- BEGIN_B -->\ny\n<!-- END_B -->  \n<!-- BEGIN_C -->\nnever closed\n")
        self.assertEqual(list(L.index(self.p).closed), [True, True, False])

    def test_text_with_a_marker_line_is_refused(self):
        for text in ("a\n<!-- BEGIN_Y -->\nquoted", "a\n<!-- END_X -->\nb", "a\r<!-- END_X -->\rb", "a\u2028<!-- BEGIN_Y -->"):
            self.assertRaises(ValueError, L.append, self.p, "X", text)
        self.assertFalse(self.p.exists()); L.append(self.p, "X", "wrapped in `<!-- BEGIN_Y -->` and so on"); self.assertEqual(list(L.index(self.p).tag), ["X"])

    def test_latest_entry_first_on_the_same_day(self):
        for tag in ("A_20110101", "B_20110101", "C_20101231"):
            L.append(self.p, tag, "SYNTHETIC flux")
        self.assertEqual(list(L.search("flux", self.p).tag), ["B_20110101", "A_20110101", "C_20101231"])

    @unittest.skipUnless(os.name == "posix", "fcntl locking")
    def test_check_and_append_share_the_writer_lock(self):
        import fcntl
        from concurrent.futures import ThreadPoolExecutor, TimeoutError
        with ThreadPoolExecutor(1) as pool, self.p.open("a", encoding="utf-8") as first:
            fcntl.flock(first, fcntl.LOCK_EX)
            second = pool.submit(L.append, self.p, "X", "SYNTHETIC duplicate")
            try:
                self.assertRaises(TimeoutError, second.result, timeout=0.1)
                first.write("<!-- BEGIN_X -->\nSYNTHETIC first\n<!-- END_X -->\n")
                first.flush()
            finally:
                fcntl.flock(first, fcntl.LOCK_UN)
            self.assertRaises(ValueError, second.result, timeout=5)
        self.assertEqual(list(L.index(self.p).tag), ["X"])


if __name__ == "__main__": unittest.main()
