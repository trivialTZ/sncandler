"""Offline tests of sncandler.cosmoshift on SYNTHETIC Hubble diagrams.  Run: python -m pytest -q tests/test_cosmoshift.py

Real published fits (DES-SN5YR, Pantheon+, DESI DR1 / DR2, DESI + CMB + DES-SN5YR) are in tests/validate_cosmoshift.py.
"""
import gzip, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from scipy.integrate import quad
from sncandler import cosmoshift as cs


def synthetic_sn(n=300, seed=0, err=0.12, zmax=1.1):
    """SYNTHETIC: redshifts like a deep survey plus a low-z anchor, diagonal errors, no measured mu (Asimov)."""
    r = np.random.default_rng(seed)
    z = np.sort(np.concatenate([r.uniform(0.015, 0.1, n // 4), r.uniform(0.1, zmax, n - n // 4)]))
    return cs.SNSample(z, z * (1 + r.normal(0, 1e-4, n)), None, err=np.full(n, err), name="SYNTHETIC")


class Background(unittest.TestCase):
    def test_distance_against_quadrature(self):
        for p in (dict(cs.PLANCK18), dict(cs.PLANCK18, Om=0.25, w0=-0.8, wa=-0.9), dict(cs.PLANCK18, Om=0.4, w0=-1.2, wa=0.5)):
            D = cs.Distances(2.6)
            for z in (0.01, 0.3, 1.0, 2.5):
                ref = quad(lambda x: 1 / np.sqrt(cs.E2(x, p)), 0, z, epsabs=0, epsrel=1e-12)[0]
                self.assertLess(abs(D.dc(np.array([z]), p)[0] / ref - 1), 1e-9)
            ref = quad(lambda x: 1 / np.sqrt(cs.E2(x, p)), 0, 1090, epsabs=0, epsrel=1e-12, limit=500)[0]
            self.assertLess(abs(cs.dc_single(1090, p) / ref - 1), 1e-7)

    def test_cmb_prior_calibration_fixes_lA(self):
        self.assertLess(np.abs(cs.planck18_distance_prior().pull_at_reference()).max(), 1.0)
        self.assertGreater(cs.planck18_distance_prior("hs96").pull_at_reference()[1], 3.0)
        self.assertAlmostEqual(cs.rd_mpc(cs.PLANCK18), 147.05, delta=0.15)

    def test_bao_blocks(self):
        for rel, n in (("dr1", 12), ("dr2", 13)):
            b = cs.desi_bao(rel)
            self.assertEqual(len(b.val), n)
            self.assertTrue(np.all(np.linalg.eigvalsh(b.cov) > 0))


class Shift(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sn = synthetic_sn()
        cls.cmb, cls.bao = cs.planck18_distance_prior(), cs.desi_bao("dr2")

    def test_asimov_returns_fiducial(self):
        f = cs.Likelihood("w0wa", self.sn, self.cmb, self.bao, asimov=True).fit()
        for k in ("Om", "w0", "wa", "h", "ob"):
            self.assertAlmostEqual(f["params"][k], cs.PLANCK18[k], delta=1e-6)
        self.assertLess(f["chi2"], 1e-8)

    def test_constant_shift_moves_nothing(self):
        r = cs.shift(np.full(self.sn.n, 0.05), self.sn, self.cmb, self.bao, asimov=True)
        p = r[~r.param.str.startswith("ellipse")]
        self.assertLess(np.abs(p["shift"]).max(), 1e-6)
        self.assertLess(np.abs(p.shift_linear).max(), 1e-8)

    def test_small_shift_linear_equals_refit_and_sign(self):
        dmu = 0.005 * (self.sn.zhd > 0.5)          # far supernovae 5 mmag fainter: more acceleration, lower Om
        r = cs.shift(dmu, self.sn, self.cmb, self.bao, asimov=True)
        p = r[~r.param.str.startswith("ellipse")]
        cpl = (p.data == "SN") & (p.model == "w0wa")          # barely constrained: nonlinear even at 5 mmag
        self.assertLess(np.abs(p.linear_minus_refit_over_sigma[~cpl]).max(), 0.005)
        self.assertLess(np.abs(p.linear_minus_refit_over_sigma[cpl]).max(), 0.1)
        self.assertEqual(r.attrs["warnings"][:1], ["SN w0wa: SN-only CPL is barely constrained; shifts and sigma are local and prior-dependent"])
        om = p[(p.data == "SN") & (p.model == "lcdm")].iloc[0]
        self.assertLess(om["shift"], 0)
        self.assertTrue(np.isfinite(p.shift_over_sigma).all())

    def test_large_shift_is_flagged(self):
        dmu = 0.08 * (self.sn.zhd < 0.1)
        r = cs.shift(dmu, self.sn, models=("wcdm",), asimov=True, tol=0.05)
        self.assertTrue(r.flag.any())
        self.assertTrue(any("quote the refit" in w for w in r.attrs["warnings"]))

    def test_bins_and_covariance(self):
        edges = [0, 0.1, 0.5, 2.0]
        d, Z = cs.expand_bins([0.0, 0.01, 0.02], edges, self.sn.zhd)
        self.assertTrue(np.allclose(d, np.where(self.sn.zhd < 0.1, 0, np.where(self.sn.zhd < 0.5, 0.01, 0.02))))
        C = np.diag([1e-4, 1e-4, 4e-4])
        r = cs.shift([0.0, 0.01, 0.02], self.sn, models=("lcdm",), edges=edges, cov_dmu=C, asimov=True).iloc[0]
        L = cs.Likelihood("lcdm", self.sn, asimov=True)
        K, _ = L.response(L.fit())
        self.assertAlmostEqual(r.err_shift, float(np.sqrt(K @ Z @ C @ Z.T @ K.T)[0, 0]), places=10)
        self.assertAlmostEqual(r.shift_linear, float((K @ d)[0]), places=10)

    def test_full_covariance_equals_diagonal_when_diagonal(self):
        a = cs.SNSample(self.sn.zhd, self.sn.zhel, None, err=np.full(self.sn.n, 0.12))
        b = cs.SNSample(self.sn.zhd, self.sn.zhel, None, cov=np.diag(np.full(self.sn.n, 0.0144)))
        c = cs.SNSample(self.sn.zhd, self.sn.zhel, None, inv_cov=np.diag(np.full(self.sn.n, 1 / 0.0144)))
        dmu = 0.01 * self.sn.zhd
        s = [cs.shift(dmu, x, models=("wcdm",), asimov=True)["shift"].iloc[:2].to_numpy() for x in (a, b, c)]
        self.assertTrue(np.allclose(s[0], s[1], atol=1e-8) and np.allclose(s[0], s[2], atol=1e-8))


class Readers(unittest.TestCase):
    def test_des_and_pantheon_formats(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "HD.csv").write_text("CID,IDSURVEY,zCMB,zHD,zHEL,MU,MUERR_FINAL\n1,10,0.2,0.2,0.2,40.0,0.1\n2,10,0.5,0.5,0.5,42.3,0.1\n3,10,0.8,0.8,0.8,43.5,0.2\n")
            with gzip.open(d / "SYS.txt.gz", "wt") as f:
                f.write("3\n" + "\n".join(str(v) for v in (0.01 * np.eye(3)).ravel()))
            s = cs.read_des_sn5yr(d / "HD.csv", d / "SYS.txt.gz")
            self.assertEqual(s.n, 3)
            self.assertTrue(np.allclose(s.W @ np.ones(3), 0, atol=1e-12))           # offset marginalised
            Ct = np.diag([0.02, 0.02, 0.05])                                       # sys + MUERR_FINAL^2
            P = np.linalg.inv(Ct)
            Pm = P - np.outer(P.sum(1), P.sum(0)) / P.sum()
            self.assertTrue(np.allclose(s.W.T @ s.W, Pm, atol=1e-10))
            (d / "P.dat").write_text("CID zHD zHEL MU_SH0ES\na 0.005 0.005 33.0\nb 0.05 0.05 36.7\nc 0.3 0.3 41.0\n")
            (d / "P.cov").write_text("3\n" + "\n".join(str(v) for v in (0.02 * np.eye(3)).ravel()))
            p = cs.read_pantheon(d / "P.dat", d / "P.cov")
            self.assertEqual(p.n, 2)
            (d / "V.csv").write_text("# comment\nVARNAMES: CID IDSURVEY zHD zHEL MU MUERR\nSN: a 10 0.2 0.2 40.0 0.1\nSN: b 10 0.5 0.5 42.3 0.1\n")
            P = np.diag([100.0, 100.0])
            np.savez(d / "S.npz", nsn=np.array([2]), cov=P[np.triu_indices(2)])
            v = cs.read_des_sn5yr(d / "V.csv", d / "S.npz")
            self.assertEqual(v.n, 2)


if __name__ == "__main__":
    unittest.main()
