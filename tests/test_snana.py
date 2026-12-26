"""Offline tests of sncandler.snana on small SYNTHETIC fixtures (no SNANA needed: a stand-in executable plays snlc_fit).
Run: python -m pytest -q tests/test_snana.py"""
import os, stat, subprocess, sys, tempfile, unittest, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from sncandler import snana as S

NML = """CONFIG:
  VERSION:
  OUTDIR:
#END_YAML

   &SNLCINP
     PRIVATE_DATA_PATH  = '$SNDATA_ROOT/lcmerge/X'
     VERSION_PHOTOMETRY = 'X_DATA'
     TEXTFILE_PREFIX  = 'CHANGEME'      ! changed by pippin
    !ROOTFILE_OUT     = 'CHANGEME.ROOT'
     USE_MINOS      = T
     SNCCID_LIST    = 'a', 'b',
                      'c'
     EPCUT_SNRMIN = 'g  -8.00  r  -8.00'
     SNCCID_IGNORE='SN2017dez'
     cutwin_redshift   = 0.01, 2.0
  &END

  &FITINP
      FITMODEL_NAME= '$SNDATA_ROOT/models/SALT3/SALT3.DES5YR'
      RESTLAMBDA_FITRANGE= 3500.0,  8000.0
      PRIOR_MJDSIG      =  10        ! Gauss prior
  &END
"""

FAKE_FIT = r'''#!{py}
"""SYNTHETIC stand-in for snlc_fit.exe: fits nothing, writes one FITRES row per listed CID (drops CID 'drop_me')."""
import re, sys
t = open(sys.argv[1]).read()
pre = re.search(r"^\s*TEXTFILE_PREFIX = '([^']+)'", t, re.M).group(1)
ids = [s for s in open(re.search(r"SNCID_LIST_FILE = '([^']+)'", t).group(1)).read().split() if s]
kept = [i for i in ids if i != "drop_me"]
with open(pre + ".FITRES.TEXT", "w") as f:
    f.write("# SNANA_VERSION: fake-1 \nVARNAMES: CID zHD x1 x1ERR c cERR mB mBERR PKMJD\n")
    for k, i in enumerate(kept):
        f.write(f"SN: {{i}} {{0.01 * (k + 1):.5f}} {{0.1 * k:.4f}} 0.1 {{0.01 * k:.4f}} 0.03 {{15 + 0.1 * k:.4f}} 0.02 {{57000 + k:.2f}}\n")
print("CUTSTAT:  CID          %d %d" % (len(ids), len(ids)))
print("    Finished processing %d SN after fitter cuts" % len(kept))
print("    ENDING PROGRAM GRACEFULLY.")
sys.exit(3 if "fail_me" in ids else 0)
'''

FITRES_A = """# SNANA_VERSION: v1
VARNAMES: CID IDSURVEY zHD x1 x1ERR c cERR mB mBERR PKMJD FIELD
SN: 2004ef 64 0.03 -1.7203 0.0766 0.0595 0.0113 16.5776 0.0145 53264.66 VOID
SN: 2005el 64 0.015 -1.2500 0.0500 -0.0100 0.0200 14.8000 0.0200 53646.10 VOID
SN: 2006X 64 0.006 -0.1000 0.0400 0.9000 0.0300 15.0000 0.0300 53786.20 VOID
"""
FITRES_B = FITRES_A.replace("-1.7203", "-1.7303").replace("2006X", "2007af")

M0DIF = """# Reference cosmology params for MUDIF:
#   REF Omega_L     :  0.685 
#   FIT alpha0      :  0.1405 +- 0.0100 
VARNAMES: ROW  zHDMIN zHDMAX   zHD        MUDIF  MUDIFERR   MUREF  NFIT
""" + "".join(f"ROW: {i+1} {0.1*i:.5f} {0.1*(i+1):.5f} {0.1*i+0.05:.5f} {0.01*i:.5f} {0.02+0.002*i:.5f} 36.0 {0 if i == 5 else 20+i}\n" for i in range(8))


def write(p, s):
    Path(p).write_text(s)
    return str(p)


class Namelist(unittest.TestCase):
    def test_removing_one_array_element_does_not_keep_its_old_assignment(self):
        nml = "&FITINP\n A( 1 ) = 3\n A(2) = 5\n&END\n"
        result = S.edit_namelist(nml, {"FITINP": {"a(1)": None}})
        self.assertEqual(S.read_namelist(result)["FITINP"], {"A(2)": "5"})
        result = S.edit_namelist(nml, {"FITINP": {"a": None}})
        self.assertEqual(S.read_namelist(result)["FITINP"], {})

    def test_read_last_wins_and_continuation(self):
        n = S.read_namelist(NML)
        self.assertEqual(n["SNLCINP"]["SNCCID_LIST"], "'a', 'b', 'c'")
        self.assertEqual(n["SNLCINP"]["CUTWIN_REDSHIFT"], "0.01, 2.0")
        self.assertNotIn("ROOTFILE_OUT", n["SNLCINP"])
        self.assertEqual(n["FITINP"]["PRIOR_MJDSIG"], "10")

    def test_edit(self):
        t = S.edit_namelist(NML, {"snlcinp": {"use_minos": False, "SNCCID_LIST": None, "KCOR_FILE": S.quote("$K/k.fits")},
                                  "FITINP": {"RESTLAMBDA_FITRANGE": (3000.0, 7000.0)}})
        n = S.read_namelist(t)
        self.assertEqual(n["SNLCINP"]["USE_MINOS"], "F")
        self.assertNotIn("SNCCID_LIST", n["SNLCINP"])                  # continuation line went with it
        self.assertEqual(n["SNLCINP"]["KCOR_FILE"], "'$K/k.fits'")
        self.assertEqual(n["FITINP"]["RESTLAMBDA_FITRANGE"], "3000.0, 7000.0")
        self.assertTrue(t.startswith("CONFIG:"))
        self.assertFalse(S.edit_namelist(NML, {}, drop_yaml=True).startswith("CONFIG"))
        self.assertIn("! [sncandler removed] USE_MINOS      = T", t)

    def test_refusals(self):
        for ov in ({"NOPE": {"A": 1}}, {"SNLCINP": {"KCOR_FILE": "/path/k.fits"}}, {"SNLCINP": {"KCOR_FILE": "$X/k"}}):
            with self.assertRaises(ValueError):
                S.edit_namelist(NML, ov)
        with self.assertRaises(ValueError):
            S.edit_namelist(NML.replace("USE_MINOS      = T", "USE_MINOS = T, NFIT_ITERATION = 3"), {"SNLCINP": {"USE_MINOS": True}})
        self.assertEqual(S.nml_value("1e-5, 2"), "1e-5, 2")
        self.assertEqual(S.nml_value("'g -8 r -8'"), "'g -8 r -8'")


def fake_exe(d):
    p = Path(d) / "fake_snlc_fit"
    p.write_text(FAKE_FIT.format(py=sys.executable))
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


class Chunks(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.ids = [f"SN{i:03d}" for i in range(11)]

    def test_split(self):
        c = S.split_ids(self.ids, 3)
        self.assertEqual(sorted(sum(c, [])), sorted(self.ids))
        self.assertEqual([len(x) for x in c], [4, 4, 3])
        with self.assertRaises(ValueError):
            S.split_ids(["a", "a"], 2)
        for missing in (None, np.nan, pd.NA):
            with self.assertRaises(ValueError):
                S.split_ids(["a", missing], 2)

    def test_merge_checks_cid_by_name_and_counts_only_readable_rows(self):
        plan = S.prepare_fit(NML, self.d, ["001", "002"])
        row = plan["chunks"][0]
        Path(row["log"]).write_text("ENDING PROGRAM GRACEFULLY\n")
        f = Path(row["prefix"] + ".FITRES.TEXT")
        f.write_text("VARNAMES: IDSURVEY CID x1\nSN: 9 001 0.5\nSN: 9 002 -0.2\n")
        t, rep = S.merge_fits(plan)
        self.assertTrue(rep["ok"], rep["problems"])
        self.assertEqual((t.CID.tolist(), rep["missing"]), (["001", "002"], []))
        f.write_text("VARNAMES: CID x1\nSN: 001 0.5\nSN: 002\n")
        t, rep = S.merge_fits(plan)
        self.assertFalse(rep["ok"])
        self.assertEqual((len(t), rep["n_rows"], rep["missing"]), (1, 1, ["002"]))

    def test_merge_ignores_comments_when_counting_columns(self):
        plan = S.prepare_fit(NML, self.d, ["001", "002"])
        row = plan["chunks"][0]
        Path(row["log"]).write_text("ENDING PROGRAM GRACEFULLY\n")
        text = "  VARNAMES: CID x1  # SYNTHETIC\n  SN: 001 .5\n  SN: 002 # x1 missing\n"
        Path(row["prefix"] + ".FITRES.TEXT").write_text(text)
        t, rep = S.merge_fits(plan)
        self.assertEqual((len(t), rep["n_rows"], rep["missing"]), (1, 1, ["002"]))
        self.assertFalse(rep["ok"])
        clean = "VARNAMES: CID x1\nSN: 001 .5\n"
        self.assertFalse(S.compare_fitres(clean + "SN: 002\n", clean, all_columns=True)[0]["identical"])

    def test_repeat_preserves_chunk_inputs_and_unrelated_files(self):
        src = Path(self.d) / "lc"
        src.mkdir()
        (src / "a.DAT").write_text("SNID: A\n")
        work = Path(self.d) / "w"
        first = S.prepare_fit(NML, work, ["a.DAT"], kind="text", text_dir=src)
        old = Path(first["chunks"][0]["ids_file"]).parent
        (old / "notes.txt").write_text("SYNTHETIC accompanying notes")
        second = S.prepare_fit(NML, work, ["a.DAT"], kind="text", text_dir=src)
        self.assertIsNotNone(second["moved_aside"])
        saved = Path(second["moved_aside"]) / old.relative_to(work)
        self.assertEqual((saved / "notes.txt").read_text(), "SYNTHETIC accompanying notes")
        self.assertEqual((saved / "a.DAT").read_text(), "SNID: A\n")
        with self.assertRaises(ValueError):
            S.prepare_fit(NML, work, ["a.DAT"], kind="text", text_dir=src, name="../bad")
        (src / "FIT_c000.README").write_text("SYNTHETIC source documentation\n")
        with self.assertRaises(ValueError):
            S.prepare_fit(NML, work, ["FIT_c000.README"], kind="text", text_dir=src)

    def test_stale_plan_and_batch_script_do_not_use_replacement_inputs(self):
        work = Path(self.d) / "w"
        exe = fake_exe(self.d)
        old = S.prepare_fit(NML, work, ["first"])
        job, _ = S.job_script(old, exe=exe)
        new = S.prepare_fit(NML, work, ["second"])
        ran = subprocess.run(["bash", job], env={**os.environ, "SLURM_ARRAY_TASK_ID": "1"}, capture_output=True)
        self.assertNotEqual(ran.returncode, 0)
        self.assertFalse(Path(new["chunks"][0]["log"]).exists())
        with self.assertRaisesRegex(ValueError, "stale"):
            S.run_local(old, exe=exe)
        S.run_local(new, exe=exe)
        with self.assertRaisesRegex(ValueError, "stale"):
            S.merge_fits(old)
        self.assertEqual(S.merge_fits(work)[0].CID.tolist(), ["second"])

    def test_selected_chunks_can_be_an_iterator(self):
        plan = S.prepare_fit(NML, self.d, self.ids, 3)
        done = S.run_local(plan, exe=fake_exe(self.d), chunks=iter([0, 2]))
        self.assertEqual(done.chunk.tolist(), [0, 2])

    def test_prepare_run_merge(self):
        plan = S.prepare_fit(NML, Path(self.d) / "w", self.ids, 3, data_path="/data", version="V1", overrides={"FITINP": {"PRIOR_MJDSIG": 20}})
        n = S.read_namelist(Path(plan["chunks"][1]["nml"]))
        self.assertEqual(n["SNLCINP"]["VERSION_PHOTOMETRY"], "'V1'")
        self.assertNotIn("SNCCID_LIST", n["SNLCINP"])
        self.assertTrue(n["SNLCINP"]["SNCID_LIST_FILE"].endswith("c001.cids'"))
        r = S.run_local(plan, exe=fake_exe(self.d), workers=2)
        self.assertTrue((r.rc == 0).all())
        out = Path(self.d) / "merged.FITRES.TEXT"
        t, rep = S.merge_fits(plan, out=out)
        self.assertTrue(rep["ok"], rep["problems"])
        self.assertEqual(sorted(t.CID), sorted(self.ids))
        self.assertEqual(len(S.read_fitres(out)), 11)
        self.assertEqual(rep["chunks"].n_cid.tolist(), [4, 4, 3])

    def test_losses_are_reported(self):
        ids = self.ids + ["drop_me", "fail_me"]
        plan = S.prepare_fit(NML, Path(self.d) / "w", ids, 2, data_path="/data", version="V1")
        S.run_local(plan, exe=fake_exe(self.d))
        os.remove(plan["chunks"][1]["log"])                            # a chunk whose log vanished
        t, rep = S.merge_fits(plan, expect=ids + ["never_asked"])
        self.assertFalse(rep["ok"])
        self.assertEqual(rep["missing"], ["drop_me", "never_asked"])
        txt = " ".join(rep["problems"])
        self.assertIn("no log", txt)
        self.assertIn("FIT_c000: rc=3", txt)
        self.assertIn("FIT_c001: no log", txt)

    def test_job_scripts(self):
        plan = S.prepare_fit(NML, Path(self.d) / "w", self.ids, 3, data_path="/data", version="V1")
        exe = fake_exe(self.d)
        for sched, var in (("slurm", "SLURM_ARRAY_TASK_ID"), ("sge", "SGE_TASK_ID")):
            p, cmd = S.job_script(plan, sched, setup="export X=1", exe=exe, mem="2G", account="acct", max_parallel=2, extra=["--qos=debug"] if sched == "slurm" else ["-l mem_per_core=2G"])
            txt = Path(p).read_text()
            self.assertIn("--array=1-3%2" if sched == "slurm" else "#$ -t 1-3", txt)
            self.assertTrue(cmd.startswith("sbatch" if sched == "slurm" else "qsub"))
            self.assertEqual(subprocess.run(["bash", "-n", p]).returncode, 0)
            for i in (1, 2, 3):                                         # run the tasks as the scheduler would
                subprocess.run(["bash", p], env={**os.environ, var: str(i)}, check=True, capture_output=True)
            t, rep = S.merge_fits(plan)
            self.assertTrue(rep["ok"], rep["problems"])
            self.assertEqual(len(t), 11)


    def test_text_data_and_command_script(self):
        src = Path(self.d) / "lc"
        src.mkdir()
        for i in range(5):
            (src / f"SN{i}.DAT.gz").write_bytes(b"")
        (src / "X.README").write_text("DOCUMENTATION:\nDOCUMENTATION_END:\n")
        plan = S.prepare_fit(NML, Path(self.d) / "w", [f"SN{i}.DAT.gz" for i in range(5)], 2, kind="text", text_dir=src)
        V = Path(plan["workdir"]) / "data" / "FIT_c000"
        self.assertEqual(sorted(p.name for p in V.iterdir()), ["FIT_c000.LIST", "FIT_c000.README", "SN0.DAT.gz", "SN2.DAT.gz", "SN4.DAT.gz"])
        self.assertEqual((V / "FIT_c000.LIST").read_text().split(), ["SN0.DAT", "SN2.DAT", "SN4.DAT"])
        n = S.read_namelist(Path(plan["chunks"][0]["nml"]))["SNLCINP"]
        self.assertEqual(n["VERSION_PHOTOMETRY"], "'FIT_c000'")
        self.assertNotIn("SNCID_LIST_FILE", n)
        p, cmd = S.command_script(["echo", "hello world"], Path(self.d) / "job.sh", "sge", name="sim", walltime="1:00:00")
        subprocess.run(["bash", p], check=True, capture_output=True)
        lg = S.read_log(Path(self.d) / "job.LOG")
        self.assertEqual(lg["rc"], 0)
        self.assertIn("hello world", (Path(self.d) / "job.LOG").read_text())

    def test_preparing_again_never_returns_the_earlier_fit(self):
        exe, W = fake_exe(self.d), Path(self.d) / "w"
        def prepare(sig, n=3): return S.prepare_fit(NML, W, self.ids, n, data_path="/data", version="V1", overrides={"FITINP": {"PRIOR_MJDSIG": sig}})
        S.run_local(prepare(10), exe=exe); plan = prepare(20, 2); t, rep = S.merge_fits(plan)                       # prepared, not run
        self.assertEqual((len(t), rep["ok"], len(rep["missing"])), (0, False, 11)); self.assertIn("no FITRES table", " ".join(rep["problems"]))
        old = Path(plan["moved_aside"]); self.assertEqual(len(list(old.rglob("*.FITRES.TEXT"))), 3); self.assertIn("= 10", (old / "nml/FIT_c002.nml").read_text())     # kept, with the settings that made it
        S.run_local(plan, exe=exe); self.assertTrue(S.merge_fits(plan)[1]["ok"]); self.assertIsNone(S.prepare_fit(NML, Path(self.d) / "w2", self.ids, 1)["moved_aside"])
        os.utime(plan["chunks"][0]["prefix"] + ".FITRES.TEXT", (1e9, 1e9)); t, rep = S.merge_fits(plan)                 # a table older than its namelist
        self.assertEqual((len(t), rep["ok"], len(rep["missing"])), (5, False, 6)); self.assertIn("older than its namelist", " ".join(rep["problems"]))

    def text_run(self, heads):
        """SYNTHETIC text light curves with these headers; the stand-in fit drops every supernova whose file name holds 'lost'."""
        import gzip
        src = Path(self.d) / "lc"; src.mkdir(); names = []
        for i, h in enumerate(heads):
            fn = h[0] + (".DAT.gz" if i % 2 else ".DAT"); names.append(fn); body = h[1] + "RA: 1.0\nVARLIST: MJD FLT FLUXCAL\nOBS: 57000 g 1.0\n"
            (src / fn).write_bytes(gzip.compress(body.encode()) if i % 2 else body.encode())
        exe = Path(self.d) / "fake_text"
        exe.write_text(f"#!{sys.executable}\n" + r"""
import gzip, re, sys
from pathlib import Path
t = open(sys.argv[1]).read(); g = lambda k: re.findall(r"^ *" + k + r" = '([^']+)'", t, re.M)[-1]
V = Path(g("PRIVATE_DATA_PATH"), g("VERSION_PHOTOMETRY")); pre = g("TEXTFILE_PREFIX")
n = [x for x in (V / (V.name + ".LIST")).read_text().split() if "lost" not in x]
def cid(x):
    p = V / x; b = p.read_text() if p.exists() else gzip.open(str(p) + ".gz", "rt").read()
    return (re.findall(r"SNID: *(\S+)", b) or [x[:-4]])[0]
open(pre + ".FITRES.TEXT", "w").write("VARNAMES: CID x1 c\n" + "".join(f"SN: {cid(x)} 0.1 0.0\n" for x in n)); print("ENDING PROGRAM GRACEFULLY")
"""); exe.chmod(0o755)
        plan = S.prepare_fit(NML.replace("USE_MINOS      = T", "SNCID_LIST_FILE = '/old/list.cids'"), Path(self.d) / "w", names, 2, kind="text", text_dir=src)
        self.assertNotIn("SNCID_LIST_FILE", S.read_namelist(Path(plan["chunks"][0]["nml"]))["SNLCINP"]); S.run_local(plan, exe=str(exe))
        return plan

    def test_text_run_names_the_lost_supernovae(self):
        plan = self.text_run([(f"f{i}{'lost' if i in (1, 4) else ''}", f"SURVEY: X\nSNID:   SN{i}\n") for i in range(6)])
        t, rep = S.merge_fits(plan); self.assertEqual((rep["missing"], rep["n_expected"], len(t), rep["unexpected"]), (["SN1", "SN4"], 6, 4, [])); self.assertTrue(rep["ids_checked"])

    def test_text_run_without_ids_says_that_rows_are_missing(self):
        plan = self.text_run([(f"f{i}{'lost' if i in (1, 4) else ''}", f"SNID: SN{i}\n" if i else "") for i in range(6)])
        t, rep = S.merge_fits(plan); self.assertEqual((rep["ids_checked"], rep["ok"], rep["missing"]), (False, False, ["SN1", "SN4"])); self.assertIn("6 files gave 4 rows", " ".join(rep["problems"]))

    def test_chunks_with_other_columns_are_joined_by_name(self):
        plan = S.prepare_fit(NML, Path(self.d) / "w", self.ids[:4], 2, data_path="/data", version="V1")
        for r, cols in zip(plan["chunks"], ("CID x1 c mB", "CID c x1 zHD")):
            Path(r["prefix"] + ".FITRES.TEXT").write_text(f"VARNAMES: {cols}\n" + "".join(f"SN: {i} " + " ".join({"x1": "1.5", "c": "0.1", "mB": "15", "zHD": "0.02"}[q] for q in cols.split()[1:]) + "\n" for i in Path(r["ids_file"]).read_text().split()))
        out = Path(self.d) / "m.txt"; t, rep = S.merge_fits(plan, out=out)
        for x in (t, S.read_fitres(out)): self.assertEqual((x.x1.tolist(), x.c.tolist(), "mB" in x), ([1.5] * 4, [0.1] * 4, False))
        self.assertFalse(rep["ok"]); self.assertIn("VARNAMES differ", " ".join(rep["problems"])); self.assertIn("mB", " ".join(rep["problems"]))

    def test_refusals_that_were_silent(self):
        with self.assertRaises(ValueError): S.prepare_fit(NML, Path(self.d) / "w", [], 3)
        for v in ("/my data/x", "$ROOT/my data"):
            with self.assertRaises(ValueError): S.quote(v)
        self.assertEqual(S.quote("g -8 r -8"), "'g -8 r -8'")                                                   # text, not a path
        for f in (S.read_namelist, S.read_bbc_params, S.read_genpdf, S.read_m0dif, S.check_genpdf, lambda x: S.edit_sim_input(x, {"A": 1}), lambda x: S.prepare_fit(x, self.d, ["a"])):
            with self.assertRaises(FileNotFoundError): f("no_such_file.input")

    def test_command_script_with_a_relative_path(self):
        was = os.getcwd()
        try:
            os.chdir(self.d); os.mkdir("jobs"); p, _ = S.command_script(["echo", "hi"], "jobs/sim.sh"); os.chdir("/")
            self.assertEqual(subprocess.run(["bash", p], capture_output=True).returncode, 0); self.assertEqual(S.read_log(Path(self.d) / "jobs/sim.LOG")["rc"], 0)
        finally: os.chdir(was)

    def test_the_log_of_a_finished_simulation_is_graceful(self):
        f = Path(self.d, "sim.LOG")                                              # the last lines snlc_sim v12_02i writes, then the job's own
        f.write_text(" WR_SNFITSIO_END: wrote 381 events and 0 spectra to FITS format\n\n DONE with snlc_sim.\nSNCANDLER_CHUNK sim rc=0 sec=8\n")
        lg = S.read_log(f)
        self.assertEqual((lg["rc"], lg["graceful"], lg["fatal"]), (0, True, False))


class Tables(unittest.TestCase):
    def test_fitres_outliers_use_finite_pairs_and_positive_uncertainties(self):
        a = pd.DataFrame({"CID": ["a", "b"], "x1": [1., np.nan], "x1ERR": [.12, .1], "c": [0, .1], "mB": [12., 13.]})
        b = a.assign(x1=[.5, .1], x1ERR=[0, .2])
        rec, _ = S.compare_fitres(a, b)
        self.assertEqual(rec["d_x1"]["n"], 1)
        self.assertEqual(rec["outlier_frac"]["dx1>0.1"], 1.)
        self.assertEqual(rec["ratio_x1ERR"], .5)
        self.assertEqual(rec["n_ratio_x1ERR"], 1)

    def test_compare_fitres_respects_integer_ids_and_column_sets(self):
        a = pd.DataFrame({"CID": ["A", "B"], "HOST_OBJID": pd.array([2**53, None], dtype="Int64")})
        b = a.copy()
        b.loc[0, "HOST_OBJID"] += 1
        result, rows = S.compare_fitres(a, b, all_columns=True)
        self.assertFalse(result["identical"])
        self.assertEqual(rows.HOST_OBJID_delta.iloc[0], -1)
        self.assertEqual(int(rows.HOST_OBJID_b.iloc[0]), 2**53 + 1)
        self.assertTrue(S.compare_fitres(a, a, all_columns=True)[0]["identical"])
        self.assertFalse(S.compare_fitres(a, a[["CID"]], all_columns=True)[0]["identical"])
        with self.assertRaises(ValueError):
            S.compare_fitres(a, a.assign(CID=["A", None]))

    def test_m0dif_compares_bins_by_position_even_with_pandas_indices(self):
        old = S.read_m0dif(M0DIF)
        new = old.copy()
        new.index += 17
        out = S.compare_m0dif(old, new)
        self.assertEqual(out["table"].delta_mmag.abs().max(), 0)
        with self.assertRaisesRegex(ValueError, "bin edges"):
            S.compare_m0dif(old, old.iloc[::-1])
        new = S.read_m0dif(M0DIF.replace("0.685", "0.7"))
        new.loc[1, "MUREF"] = np.nan
        with self.assertRaisesRegex(ValueError, "MUREF"):
            S.compare_m0dif(old, new)

    def test_compare_fitres(self):
        rec, rows = S.compare_fitres(FITRES_A, FITRES_B, all_columns=True)
        self.assertEqual((rec["n_common"], rec["n_only_ours"], rec["n_only_ref"]), (2, 1, 1))
        self.assertAlmostEqual(rec["d_x1"]["max_abs"], 0.01, 9)
        self.assertEqual(rec["d_x1"]["n_identical_to_4dp"], 1)
        self.assertFalse(rec["identical"])
        same, _ = S.compare_fitres(FITRES_A, FITRES_A, all_columns=True)
        self.assertTrue(same["identical"])
        dup = FITRES_A + "SN: 2004ef 15 0.03 0 0 0 0 0 0 0 X\n"
        r2, _ = S.compare_fitres(dup, FITRES_A, on=("CID", "IDSURVEY"))
        self.assertEqual((r2["n_ours"], r2["n_dup_ours"], r2["n_only_ours"]), (4, 0, 1))
        for a, b in ((dup, FITRES_A), (FITRES_A, dup)):                                                   # a supernova twice, with other values
            self.assertFalse(S.compare_fitres(a, b, all_columns=True)[0]["identical"])

    def test_m0dif(self):
        t = S.read_m0dif(M0DIF)
        self.assertEqual(len(t), 8)
        self.assertFalse(t.ok[5])
        self.assertEqual(t.attrs["header"], {"REF Omega_L": (0.685, None), "FIT alpha0": (0.1405, 0.01)})       # as SALT2mu writes it: blanks before the colon
        new = M0DIF.replace(" 0.07000 ", " 0.08000 ")              # bin 8 moves by +10 mmag
        o = S.compare_m0dif(M0DIF, new, near=slice(0, 3), far=(0.6, 0.8))
        self.assertAlmostEqual(o["table"].delta_mmag.iloc[7], 10.0, 6)
        w = 1 / np.array([0.032, 0.034]) ** 2
        self.assertAlmostEqual(o["delta_q_mmag"], 10.0 * w[1] / w.sum(), 6)
        with self.assertRaises(ValueError):
            S.compare_m0dif(M0DIF, new, near=slice(4, 6), far=slice(6, 8))   # bin 6 is empty
        with self.assertRaisesRegex(ValueError, "both near and far"):
            S.m0dif_contrast(M0DIF.replace(" 0\n", " 25\n"), slice(0, 5), slice(3, 8))

    def test_m0dif_with_another_reference_cosmology(self):
        from astropy.cosmology import FlatLambdaCDM
        def m0(om, z=np.arange(8) * 0.1 + 0.05, head="Omega_L     ", muref=True, moved=0.0):               # SYNTHETIC: the same distances (Om .315, plus 'moved' in the last bin)
            mu, ref = FlatLambdaCDM(70, 0.315).distmod(z).value, FlatLambdaCDM(70, om).distmod(z).value; mu[-1] += moved
            return (f"#   REF {head}:  {1 - om:.3f} \n#   REF w0          :  -1.000 \n" if head else "") + f"VARNAMES: ROW  zHDMIN zHDMAX zHD MUDIF MUDIFERR {'MUREF ' * muref}NFIT\n" + "".join(
                f"ROW: {i + 1} {0.1 * i:.5f} {0.1 * (i + 1):.5f} {z[i]:.5f} {mu[i] - ref[i]:.5f} 0.02 {f'{ref[i]:.5f} ' * muref}30\n" for i in range(8))
        two = dict(near=slice(0, 2), far=slice(5, 8)); z2 = np.arange(8) * 0.1 + 0.05 + 0.001
        for head in ("Omega_L     ", "  Omega_DE", ""):                                                                # told by the header, or by MUREF at the same redshifts
            o = S.compare_m0dif(m0(0.315, head=head), m0(0.35, head=head), **two); self.assertAlmostEqual(o["delta_q_mmag"], 0.0, 1); self.assertLess(o["table"].delta_mmag.abs().max(), 0.05); self.assertIn("MUREF", o["reference"])
        self.assertAlmostEqual(S.compare_m0dif(m0(0.315), m0(0.35, moved=0.03), **two)["table"].delta_mmag.iloc[-1], 30.0, 1)
        for bad in (m0(0.35, muref=False), m0(0.35, z=z2), m0(0.35, z=z2, head="  Omega_DE")):                                       # no MUREF, or other mean redshifts: MUREF would differ for that reason too
            with self.assertRaisesRegex(ValueError, "reference"): S.compare_m0dif(m0(0.315), bad)
        o = S.compare_m0dif(m0(0.315), m0(0.315, z=z2), **two); self.assertEqual(o["reference"], "same"); self.assertAlmostEqual(o["delta_q_mmag"], 0.0, 1)    # one reference: MUDIF as it is

    def test_a_blinded_reference_is_not_read_as_the_open_one(self):
        import re
        blind = lambda t: t.replace("0.685", "0.6850 + 0.0600*cos(23434.000000)")                              # SYNTHETIC numbers in the words of a blinded SALT2mu run
        h = S.read_m0dif(blind(M0DIF)).attrs["header"]; self.assertEqual(h["REF Omega_L"], ("0.6850 + 0.0600*cos(23434.000000)", None)); self.assertEqual(h["FIT alpha0"], (0.1405, 0.01))
        self.assertEqual(S.compare_m0dif(blind(M0DIF), blind(M0DIF))["reference"], "same")
        self.assertIn("different", S.compare_m0dif(M0DIF, blind(M0DIF))["reference"])                          # MUDIF + MUREF, at equal mean redshifts
        with self.assertRaisesRegex(ValueError, "different reference cosmologies"): S.compare_m0dif(M0DIF, re.sub(r"(ROW: \d+ \S+ \S+ 0\.\d)5", r"\g<1>6", blind(M0DIF)))

    def test_bbc_params(self):
        p = S.read_bbc_params("#  alpha0         =    0.15200 +-  0.00800  \n# FITPAR:  sigint = 0.10000 +- 0.00000 \n#  M0_01-<M0avg>  =  0.1 +- 0.2 (0.01 < z < 0.02, N=3)\n")
        self.assertEqual(p["alpha0"], (0.152, 0.008))
        self.assertEqual(p["sigint"][0], 0.1)
        self.assertIn("M0_01-<M0avg>", p)


SIM = """# SYNTHETIC test input
NGENTOT_LC:    500
GENVERSION:   TEST
GENMODEL:    $SNDATA_ROOT/models/SALT3/SALT3.DES5YR
GENPDF_FILE: $SNDATA_ROOT/pop.DAT
SIMLIB_FILE: $SNDATA_ROOT/simlib/x.SIMLIB
KCOR_FILE: $SNDATA_ROOT/kcor/k.fits
GENFILTERS: griz
GENRANGE_PEAKMJD:  57000.0  57480.0
GENRANGE_REDSHIFT:  0.007   0.11
RANSEED: 128473       # random number seed
CUTWIN_SNRMAX:   7.0  gri  2   -20. 80.
CUTWIN_SNRMAX:   9.0  gri  1   -20. 80.
"""


class Refused(unittest.TestCase):
    def test_a_refused_plan_leaves_the_earlier_fit_in_place(self):
        with tempfile.TemporaryDirectory() as d:                                # SYNTHETIC ids and fitter
            exe = Path(d, "fake"); exe.write_text(FAKE_FIT.format(py=sys.executable)); exe.chmod(0o755); W = Path(d, "w")
            S.run_local(S.prepare_fit(NML, W, ["a", "b", "c"], n_chunks=2, drop_yaml=True), exe=str(exe))
            for bad, err in ((dict(overrides={"SNLCINP": {"X": "bare"}}), ValueError), (dict(kind="text"), ValueError), (dict(kind="text", text_dir=d), FileNotFoundError), (dict(data_path="/a b"), ValueError)):
                self.assertRaises(err, S.prepare_fit, NML, W, ["x", "y", "z"], n_chunks=2, drop_yaml=True, **bad)
                t, r = S.merge_fits(W); self.assertEqual((sorted(t.CID), r["ok"], (W / "old").exists()), (["a", "b", "c"], True, False), bad)

    def test_a_template_without_the_block(self):
        self.assertRaisesRegex(ValueError, "SNLCINP", S.edit_namelist, "a header\nand no block\n", {"SNLCINP": {"X": 1}})


class Simulation(unittest.TestCase):
    def test_genpdf_comments_and_nonphysical_map_inputs(self):
        text = "VARNAMES: c PROB\nPDF: 0 1\n# SYNTHETIC\nPDF: 0.1 1\n"
        self.assertEqual(S.check_genpdf(text), [])
        self.assertEqual(S.read_genpdf(text)["maps"][0].c.tolist(), [0, .1])
        for malformed in (text.replace("0.1", "nan"), "VARNAMES:\nPDF: 0 1\n"):
            self.assertTrue(S.check_genpdf(malformed))
        with self.assertRaises(ValueError):
            S.asym_gauss_map("c", -.2, .2, .1, 0, -.1, .1)
        for p in (pd.DataFrame({"c": [0, 0], "PROB": [1, 1]}), pd.DataFrame({"c": [0, .1], "PROB": [0, 0]}),
                  pd.DataFrame({"c": [0, .1], "mass": [8, 9], "PROB": [1, 1]})):
            with self.assertRaises(ValueError):
                S.population_check([.02, .05], p)

    def test_external_truth_cannot_replace_the_fit_or_its_errors(self):
        # SYNTHETIC. The external file contains both truth and a different fit to the same events.
        fr = pd.DataFrame({"CID": ["a", "b", "c"], "x1": [1., 2., 3.], "x1ERR": [.1, .2, 0], "SIM_x1": [.4, .7, 0]})
        truth = pd.DataFrame({"CID": ["c", "b", "a"], "x1": [9., 10., 11.], "x1ERR": [1., 1., 1.],
                              "SIM_SALT2x1": [2., 1., .5]})
        for tr in (truth, truth.rename(columns={"SIM_SALT2x1": "SIM_x1"})):
            rows, result = S.truth_residuals(fr, tr)
            np.testing.assert_allclose(rows.d_x1, [.5, 1., 1.])
            self.assertEqual((result["x1"]["n"], result["x1"]["n_pull"], result["x1"]["pull_mean"]), (3, 2, 5.))
        with self.assertRaises(ValueError):
            S.truth_residuals(fr.assign(CID=["a", "b", None]), truth.assign(CID=[None, "b", "a"]))

    def test_ids_read_as_floats(self):
        # pandas turns an integer CID column with an empty cell into floats: 101.0 is the CID 101 for SNANA and for a join
        a = pd.DataFrame(dict(CID=[101, 102, 103], IDSURVEY=[1, 1, 2], x1=[.1, .2, .3], x1ERR=.1, SIM_x1=0.))
        b = a.assign(CID=a.CID.astype(float), IDSURVEY=a.IDSURVEY.astype(float))
        self.assertEqual(S.compare_fitres(a, b, on=("CID", "IDSURVEY"))[0]["n_common"], 3)
        self.assertEqual(S.compare_fitres(a.astype({"CID": str}), b)[0]["n_common"], 3)
        self.assertEqual(S.truth_residuals(a, b)[1]["x1"]["n"], 3)
        self.assertEqual(S.split_ids(b.CID, 1), [["101", "102", "103"]])
        self.assertEqual(S.split_ids(["2004ef", "007", " 12 "], 1), [["2004ef", "007", "12"]])
        with self.assertRaises(ValueError):
            S.split_ids([1.2345678901234567e18], 1)

    def test_peak_date_under_both_names_and_codes_for_no_truth(self):
        # SYNTHETIC. snlc_fit writes SIM_PKMJD, the HEAD file SIM_PEAKMJD; a core-collapse event has -9 for x1.
        fr = pd.DataFrame({"CID": list("abcd"), "x1": [1., 2., 3., 0.], "x1ERR": .1, "PKMJD": [11., 21., 31., 41.], "PKMJDERR": .5,
                           "SIM_x1": [.9, 2.1, 3.1, -9.], "SIM_PKMJD": [10., 20., 30., 40.]})
        head = fr.rename(columns={"SIM_x1": "SIM_SALT2x1", "SIM_PKMJD": "SIM_PEAKMJD"})[["CID", "SIM_SALT2x1", "SIM_PEAKMJD"]]
        for args in ((fr,), (fr.drop(columns=["SIM_x1", "SIM_PKMJD"]), head), (fr, None, (("x1", "SIM_x1"), ("PKMJD", "SIM_PEAKMJD")))):
            rows, result = S.truth_residuals(*args)
            self.assertEqual(rows.d_PKMJD.tolist(), [1.] * 4)
            self.assertNotIn("PKMJD", rows.attrs["pairs_skipped"])
            self.assertTrue(np.isnan(rows.d_x1[3]))
            self.assertEqual((rows.attrs["n_placeholder"], result["x1"]["n"], result["x1"]["n_pull"]), ({"x1": 1}, 3, 3))
            self.assertLess(result["x1"]["pull_sd"], 2)
            self.assertAlmostEqual(result["x1"]["pull_nmad"], 0, places=6)

    def test_sim_input(self):
        env = {"SNDATA_ROOT": "/x"}
        self.assertEqual(S.check_sim_input(SIM, env=env), [])
        t = S.edit_sim_input(SIM, {"NGENTOT_LC": 50, "GENRANGE_REDSHIFT": (0.01, 0.08), "RANSEED": None, "PATH_SNDATA_SIM": "/sim",
                                   "CUTWIN_SNRMAX": [(5.0, "gri", 2, -20.0, 80.0)]})
        d = {k: v for k, v, _ in S.read_sim_input(t)}
        self.assertEqual((d["NGENTOT_LC"], d["GENRANGE_REDSHIFT"], d["PATH_SNDATA_SIM"]), ("50", "0.01 0.08", "/sim"))
        self.assertEqual([v for k, v, _ in S.read_sim_input(t) if k == "CUTWIN_SNRMAX"], ["5.0 gri 2 -20.0 80.0"])
        p = S.check_sim_input(t, env=env)
        self.assertEqual(p, ["missing RANSEED"])
        self.assertIn("$SNDATA_ROOT is not set", " ".join(S.check_sim_input(SIM, env={})))
        self.assertIn("given 2 times", " ".join(S.check_sim_input(SIM + "GENFILTERS: gr\n", env=env)))
        self.assertIn("both given", " ".join(S.check_sim_input(SIM + "GENPEAK_SALT2x1: 0.5\n", env=env)))
        with self.assertRaises(ValueError):
            S.edit_sim_input(SIM, {"CUTWIN_SNRMAX": 5})
        self.assertEqual(S.sim_command("in.input", {"GENVERSION": "V", "GENRANGE_REDSHIFT": [0.01, 0.1]}),
                         ["snlc_sim.exe", "in.input", "GENVERSION", "V", "GENRANGE_REDSHIFT", "0.01", "0.1"])

    def test_included_files_and_newer_key_names(self):
        # SYNTHETIC inputs in the layout of the public LSST and Roman examples of SNANA: the survey in one included file, the
        # model in another, CALIB_FILE for KCOR_FILE, a rate per redshift range, "!" comments and a list below SIMGEN_DUMP
        with tempfile.TemporaryDirectory() as d:
            model, survey = Path(d, "MODEL.INPUT"), Path(d, "SURVEY+HOST.INPUT")
            model.write_text("GENMODEL: $SNDATA_ROOT/models/SALT3/SALT3.P22-NIR\nDNDZ: POWERLAW2 2.6E-5 1.5 0.0 1.0\nDNDZ: POWERLAW2 7.4E-5 0.0 1.0 3.0\n")
            survey.write_text("SIMLIB_FILE: $SNDATA_ROOT/simlib/ROMAN/A.SIMLIB\nCALIB_FILE: $SNDATA_ROOT/kcor/ROMAN/calib_ROMAN.fits\nGENFILTERS: RZYJHF ! no K\n"
                              "GENRANGE_PEAKMJD: 54980 55750\nFORMAT_MASK: 32  ! 2=TEXT  32=FITS\nTAKE_SPECTRUM(WIDE/10): TREST(-5:5)\n"
                              "SIMGEN_DUMP: 4\n  CID ZCMB  # redshift\n  MU PEAKMJD\nRANSEED: 5\n")
            main = f"GENVERSION: ROMAN+HOST_TEST\nNGENTOT_LC: 50\nGENRANGE_REDSHIFT: 0.1 2.95\nINPUT_INCLUDE_FILE: {d}/MODEL.INPUT\nINPUT_INCLUDE_FILE: $HERE/SURVEY+HOST.INPUT\n"
            env = {"SNDATA_ROOT": "/x", "HERE": d}
            self.assertEqual(S.check_sim_input(main, env=env), [])
            self.assertEqual(S.check_sim_input(main + "RANSEED: 7\n", env=env), ["RANSEED given 2 times"])
            self.assertIn("missing SIMLIB_FILE (perhaps in the included file that was not read)", S.check_sim_input(main, env={**env, "HERE": "/none"}))
            survey.write_text(survey.read_text().replace("CALIB_FILE", "OTHER_FILE"))
            self.assertEqual(S.check_sim_input(main, env=env), ["missing KCOR_FILE / CALIB_FILE"])
            kv = {k: v for k, v, _ in S.read_sim_input(survey)}
            self.assertEqual((kv["FORMAT_MASK"], kv["GENFILTERS"], kv["TAKE_SPECTRUM(WIDE/10)"]), ("32", "RZYJHF", "TREST(-5:5)"))
            self.assertEqual(kv["SIMGEN_DUMP"].split(), ["4", "CID", "ZCMB", "MU", "PEAKMJD"])
            t = S.edit_sim_input(survey, {"SIMGEN_DUMP": (2, "CID", "MU"), "TAKE_SPECTRUM(WIDE/10)": "TREST(0:1)"})
            self.assertFalse(any(ln.split()[:1] in (["CID"], ["MU"]) for ln in t.split("\n")))      # no name of the old list left behind
            self.assertEqual({k: v for k, v, _ in S.read_sim_input(t)}["SIMGEN_DUMP"], "2 CID MU")
        t = S.edit_sim_input("DNDZ: POWERLAW 1E-5 1.5\nDNDZ: POWERLAW2 7E-5 0 1 2\n", {"DNDZ": ["POWERLAW 3E-5 1.7"]})
        self.assertEqual([v for k, v, _ in S.read_sim_input(t)], ["POWERLAW 3E-5 1.7"])

    def test_dust_in_the_simulation_is_not_an_error_of_the_fit(self):
        # SYNTHETIC: SNANA's SIM_c is the intrinsic colour; the fitted colour holds the host dust as well
        n = 400
        r = np.random.default_rng(1)
        av, rv = r.exponential(.2, n), np.full(n, 2.5)
        t = pd.DataFrame({"CID": np.arange(n).astype(str), "SIM_c": r.normal(-.05, .04, n), "SIM_AV": av, "SIM_RV": rv, "cERR": .02})
        t["c"] = t.SIM_c + av / rv + r.normal(0, .02, n)
        with self.assertWarnsRegex(UserWarning, "400 of 400 events have simulated host dust"):
            rows, s = S.truth_residuals(t)
        self.assertEqual(rows.attrs["n_dusty"], n)
        self.assertGreater(s["c"]["median"], .04)
        self.assertLess(abs(np.median(rows.d_c - rows.SIM_EBV)), .005)
        with warnings.catch_warnings():
            warnings.simplefilter("error")                                       # no dust, no warning
            rows, s = S.truth_residuals(t.assign(SIM_AV=0., c=t.SIM_c))
        self.assertEqual((rows.attrs["n_dusty"], s["c"]["median"], "SIM_EBV" in rows), (0, 0., False))

    def test_a_dump_with_a_blank_field_is_not_an_empty_truth_table(self):
        # SYNTHETIC rows in the layout SNANA writes for a simulation without fields: nothing stands under FIELD
        rows = ["VARNAMES:  CID FIELD ZCMB MU", "SN:  1  2.6 46.6", "SN:  2  2.4 46.5"]
        with tempfile.TemporaryDirectory() as d:
            f = Path(d, "TEST.DUMP")
            f.write_text("\n".join(rows) + "\n")
            with self.assertRaisesRegex(ValueError, "2 of 2 rows.*FIELD"):
                S.read_sim_truth(f)
            f.write_text("\n".join(rows + ["SN:  3 DEEP 1.1 44.3"]) + "\n")
            with self.assertWarnsRegex(UserWarning, "2 of 3 rows"):
                self.assertEqual(S.read_sim_truth(f).CID.tolist(), ["3"])

    def test_indented_keys_are_keys(self):
        t = SIM.replace("GENVERSION:   TEST", "  GENVERSION:   TEST"); self.assertEqual(S.check_sim_input(t, env={"SNDATA_ROOT": "/x"}), [])
        self.assertEqual([v for k, v, _ in S.read_sim_input(S.edit_sim_input(t, {"GENVERSION": "NEW"})) if k == "GENVERSION"], ["NEW"])

    def test_genpdf_blank_line_and_uneven_step(self):
        t = "VARNAMES: SALT2c PROB\n\nPDF: 0 1\nPDF: 0.1 2\nPDF: 0.2 1\n\n"; self.assertEqual((S.check_genpdf(t), [len(m) for m in S.read_genpdf(t)["maps"]]), ([], [3]))
        with self.assertRaises(ValueError): S.asym_gauss_map("SALT2x1", -3, 3, 0.7, 0, 1, 1)

    def test_genpdf_round_trip_and_checks(self):
        x1 = S.asym_gauss_map("SALT2x1", -3, 3, 0.1, 0.4, 1.4, 0.7)
        g = pd.DataFrame([(c, m, np.exp(-0.5 * ((c + 0.08) / 0.05) ** 2)) for m in (8.0, 9.0, 10.0, 11.0) for c in np.round(np.arange(-0.3, 0.30001, 0.01), 10)],
                         columns=["SALT2c", "LOGMASS", "PROB"])
        f = Path(tempfile.mkdtemp()) / "pop.DAT"
        S.write_genpdf(f, [x1, g], keys={"GENPEAK_SALT2ALPHA": 0.15}, doc="PURPOSE: SYNTHETIC test")
        r = S.read_genpdf(f)
        self.assertEqual(r["keys"]["GENPEAK_SALT2ALPHA"], "0.15")
        self.assertEqual([list(m.columns) for m in r["maps"]], [["SALT2x1", "PROB"], ["SALT2c", "LOGMASS", "PROB"]])
        self.assertEqual(len(r["maps"][1]), 61 * 4)
        np.testing.assert_allclose(r["maps"][0].PROB.max(), 1.0)
        txt = f.read_text()
        bad = {"uniform": txt.replace("PDF: -2.9 ", "PDF: -2.91 "), "rows for": "\n".join(l for l in txt.split("\n") if not l.startswith("PDF: 0.1 9 ")),
               "SIM_": txt.replace("VARNAMES: SALT2x1", "VARNAMES: SIM_x1"), "characters": txt.replace("PDF: 3 ", "PDF: 3 " + " " * 200),
               "inside a map": txt.replace("PDF: 3 0.", "PDF: 3 0.").replace("\n\nVARNAMES: SALT2c", "\nMAG_OFFSET: 0.1\n\nVARNAMES: SALT2c"),
               "outside a map": txt + "\n\nPDF: 1 1 1\n", ">= 0": txt.replace("PDF: 0 0.", "PDF: 0 -0.")}
        for what, t in bad.items():
            self.assertTrue(any(what in p for p in S.check_genpdf(t)), (what, S.check_genpdf(t)))
        self.assertEqual(S.check_genpdf(txt), [])

    def test_population_check(self):
        m = S.asym_gauss_map("SALT2c", -0.3, 0.5, 0.005, -0.05, 0.04, 0.10)
        rng = np.random.default_rng(3)                                  # SYNTHETIC draws from the same asymmetric Gaussian
        side = rng.random(4000) < 0.04 / 0.14
        v = np.where(side, -0.05 - np.abs(rng.normal(0, 0.04, 4000)), -0.05 + np.abs(rng.normal(0, 0.10, 4000)))
        r = S.population_check(np.r_[v, [-9.0] * 30], m)
        self.assertEqual((r["n"], r["n_placeholder"]), (4000, 30))
        self.assertGreater(r["ks_p"], 0.01)
        self.assertAlmostEqual(r["pdf_mean"], -0.05 + np.sqrt(2 / np.pi) * 0.06, 3)
        self.assertLess(S.population_check(v + 0.02, m)["ks_p"], 1e-6)

    def test_population_check_on_a_coarse_map(self):
        from scipy import integrate
        rng = np.random.default_rng(5); x = np.arange(9) * 0.1; tri = np.array([-0.3, 0.0, 0.3])
        for x, p in ((x, np.exp(-x / 0.1)), (tri, np.array([0.0, 1.0, 0.0])), (np.arange(-6, 7) * 0.05, np.exp(-0.5 * np.arange(-6, 7) ** 2.0))):
            u, w = rng.uniform(x[0], x[-1], 400000), rng.uniform(0, p.max(), 400000); v = u[w < np.interp(u, x, p)][:6000]     # SYNTHETIC draws by rejection from the linear PROB
            order = rng.permutation(len(x)); r = S.population_check(v, pd.DataFrame({"c": x[order], "PROB": p[order]}))         # the order of the rows does not matter
            I = [integrate.quad(lambda q: q ** k * np.interp(q, x, p), x[0], x[-1], points=list(x[1:-1]), limit=200)[0] for k in range(3)]
            self.assertGreater(r["ks_p"], 0.02); self.assertAlmostEqual(r["pdf_mean"], I[1] / I[0], 7); self.assertAlmostEqual(r["pdf_sd"], np.sqrt(I[2] / I[0] - (I[1] / I[0]) ** 2), 7)
            self.assertLess(S.population_check(v + 0.02, pd.DataFrame({"c": x, "PROB": p}))["ks_p"], 1e-4)

    def test_truth(self):
        d = tempfile.mkdtemp()
        fr = write(Path(d) / "sim.FITRES", "VARNAMES: CID x1 x1ERR c cERR mB mBERR SIM_x1 SIM_c SIM_mB\n" +
                   "".join(f"SN: {i} {0.1*i + 0.05:.3f} 0.1 {0.01*i:.3f} 0.02 {15+0.1*i:.3f} 0.03 {0.1*i:.3f} {0.01*i:.3f} {15+0.1*i:.3f}\n" for i in range(10)))
        tr = S.read_sim_truth(fr)
        self.assertEqual(list(tr.columns), ["CID", "SIM_x1", "SIM_c", "SIM_mB"])
        rows, s = S.truth_residuals(fr)
        self.assertAlmostEqual(s["x1"]["median"], 0.05, 9)
        self.assertAlmostEqual(s["x1"]["pull_mean"], 0.5, 9)
        self.assertAlmostEqual(s["c"]["nmad"], 0.0, 9)
        from astropy.io import fits                                    # SYNTHETIC HEAD file, big-endian as SNANA writes
        cols = [fits.Column("SNID", "16A", array=np.array(["7", "8"])), fits.Column("SIM_SALT2x1", "E", array=np.array([0.5, -1.0], ">f4")),
                fits.Column("REDSHIFT_FINAL", "E", array=np.array([0.02, 0.03], ">f4"))]
        fits.BinTableHDU.from_columns(cols).writeto(Path(d) / "V_HEAD.FITS")
        h = S.read_sim_truth(d)
        self.assertEqual(h.CID.tolist(), ["7", "8"])
        np.testing.assert_allclose(h.SIM_SALT2x1, [0.5, -1.0])
        rows, s = S.truth_residuals(write(Path(d) / "f.FITRES", "VARNAMES: CID x1 x1ERR\nSN: 7 0.6 0.1\nSN: 8 -1.1 0.1\n"),
                                    truth=h.rename(columns={"SIM_SALT2x1": "SIM_x1"}))
        np.testing.assert_allclose(rows.d_x1, [0.1, -0.1], atol=1e-6)

    def test_truth_from_head_files_and_repeated_ids(self):
        fr = "VARNAMES: CID x1 x1ERR c cERR mB mBERR zHD\nSN: 1 0.5 0.1 0.0 0.03 20 0.1 0.10\nSN: 2 0.7 0.1 0.1 0.03 21 0.1 0.20\nSN: 3 0.7 0.1 0.0 0.03 22 0.1 0.30\n"          # SYNTHETIC
        head = pd.DataFrame({"CID": ["1", "2"], "SIM_SALT2x1": [0.4, 0.6], "SIM_SALT2c": [0.0, 0.1], "SIM_SALT2mB": [20.0, 21.0], "SIM_REDSHIFT_CMB": [0.1, 0.2]})
        with self.assertWarnsRegex(UserWarning, "1 .*no truth"): rows, s = S.truth_residuals(fr, head)
        self.assertEqual(sorted(s), ["c", "mB", "x1", "zHD"]); np.testing.assert_allclose(rows.d_x1, [0.1, 0.1]); self.assertEqual(rows.attrs["n_no_truth"], 1)
        with self.assertRaisesRegex(ValueError, "twice"): S.truth_residuals(fr, pd.concat([head, head.iloc[:1]]))
        with self.assertWarnsRegex(UserWarning, "no truth"): r2, _ = S.truth_residuals(fr, pd.concat([head] + [head.iloc[:1].assign(CID="0")] * 2))      # a repeat among events that were never fitted
        np.testing.assert_allclose(r2.d_x1, rows.d_x1)


if __name__ == "__main__":
    unittest.main()
