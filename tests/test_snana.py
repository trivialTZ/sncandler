"""Offline tests of sncandler.snana on small SYNTHETIC fixtures (no SNANA needed: a stand-in executable plays snlc_fit).
Run: python -m pytest -q tests/test_snana.py"""
import os, stat, subprocess, sys, tempfile, unittest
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
#   REF   Omega_DE:  0.685
#   FIT         M0:  -30.0 +- 0.01
VARNAMES: ROW  zHDMIN zHDMAX   zHD        MUDIF  MUDIFERR   MUREF  NFIT
""" + "".join(f"ROW: {i+1} {0.1*i:.5f} {0.1*(i+1):.5f} {0.1*i+0.05:.5f} {0.01*i:.5f} {0.02+0.002*i:.5f} 36.0 {0 if i == 5 else 20+i}\n" for i in range(8))


def write(p, s):
    Path(p).write_text(s)
    return str(p)


class Namelist(unittest.TestCase):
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


class Tables(unittest.TestCase):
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

    def test_m0dif(self):
        t = S.read_m0dif(M0DIF)
        self.assertEqual(len(t), 8)
        self.assertFalse(t.ok[5])
        self.assertEqual(t.attrs["header"]["FIT M0"], (-30.0, 0.01))
        new = M0DIF.replace(" 0.07000 ", " 0.08000 ")              # bin 8 moves by +10 mmag
        o = S.compare_m0dif(M0DIF, new, near=slice(0, 3), far=(0.6, 0.8))
        self.assertAlmostEqual(o["table"].delta_mmag.iloc[7], 10.0, 6)
        w = 1 / np.array([0.032, 0.034]) ** 2
        self.assertAlmostEqual(o["delta_q_mmag"], 10.0 * w[1] / w.sum(), 6)
        with self.assertRaises(ValueError):
            S.compare_m0dif(M0DIF, new, near=slice(4, 6), far=slice(6, 8))   # bin 6 is empty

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


class Simulation(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
