"""Offline tests of sncandler.cosmoshift on SYNTHETIC Hubble diagrams.  Run: python -m pytest -q tests/test_cosmoshift.py

Real published fits (DES-SN5YR, Pantheon+, DESI DR1 / DR2, DESI + CMB + DES-SN5YR) are in tests/validate_cosmoshift.py.
"""
import gzip, sys, tempfile, unittest, warnings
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
    def test_rejects_invalid_grid_and_prior_choices(self):
        with self.assertRaises(ValueError):
            cs.Distances(1).dc(-0.1, cs.PLANCK18)
        with self.assertRaises(ValueError):
            cs.dc_single(0.7, cs.PLANCK18, n=5)  # Simpson's rule needs an even number of intervals
        with self.assertRaises(ValueError):
            cs.planck18_distance_prior("calibrated_typo")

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

    def test_named_models_fix_their_dark_energy_parameters(self):
        fid = dict(w0=-0.8, wa=0.4)
        for model, expected in (("lcdm", (-1, 0)), ("wcdm", (-0.8, 0)), ("w0wa", (-0.8, 0.4))):
            likelihood = cs.Likelihood(model, self.sn, fiducial=fid, asimov=True)
            p = likelihood.params(likelihood.x0())
            self.assertEqual((p["w0"], p["wa"]), expected)

    def test_data_labels_require_the_named_data(self):
        d = np.zeros(self.sn.n)
        for combo in ("SN+BAO", "SN+CMB", "SN+BAO+CMB", "SN+TYPO"):
            with self.assertRaises(ValueError, msg=combo):
                cs.shift(d, self.sn, models=["lcdm"], combos=[combo], asimov=True)
        # A missing SN mu must not silently replace other supplied measurements with a noiseless model.
        with self.assertRaisesRegex(ValueError, "asimov"):
            cs.Likelihood("lcdm", self.sn, self.cmb)
        t = cs.shift(d, self.sn, self.cmb, models="lcdm", combos="SN+CMB", asimov=True)
        self.assertEqual(t.data.tolist(), ["SN+CMB"])
        self.assertTrue(t.attrs["asimov"])

    def test_input_shape_and_covariance_checks(self):
        z = [.05, .2, .6]
        C = np.eye(3)
        asymmetric = C.copy()
        asymmetric[0, 2] = 0.2
        for kw in (dict(err=[.1, 0, .1]), dict(err=[.1, -.1, .1]), dict(err=z, cov=C),
                   dict(err=z, mu=[1]), dict(err=z, zhel=[.05]), dict(err=z, zhel=[.1, .1, np.nan]),
                   dict(cov=asymmetric), dict(inv_cov=asymmetric)):
            with self.assertRaises(ValueError, msg=kw):
                cs.SNSample(z, **kw)
        with self.assertRaises(ValueError):
            cs.SNSample([.05, .2, 0], err=z)
        sn = cs.SNSample(z, err=z)
        for cov in (-C, asymmetric, C * 2 - np.ones_like(C)):
            with self.assertRaises(ValueError):
                cs.shift(z, sn, models=["lcdm"], cov_dmu=cov)
        # Perfect correlation is valid: a common offset disappears after marginalisation.
        r = cs.shift(np.zeros(3), sn, models=["lcdm"], cov_dmu=np.full_like(C, .01))
        self.assertAlmostEqual(r.err_shift.iloc[0], 0, places=8)
        with self.assertRaises(ValueError):
            cs.expand_bins([0, 0], [0, .1, .08], z)

    def test_two_redshift_frames_and_correlated_response_against_quadrature(self):
        """SYNTHETIC. Differentiate the distance integral analytically and project out the offset independently."""
        rng = np.random.default_rng(20261224)
        z = rng.uniform(.015, 1.2, 12)
        zhel = z + rng.normal(0, .001, 12)
        A = rng.normal(0, .01, (12, 12))
        C = A @ A.T + np.diag(rng.uniform(.05, .20, 12) ** 2)
        P = np.linalg.inv(C)
        P0 = P - np.outer(P.sum(1), P.sum(0)) / P.sum()
        L = cs.Likelihood("lcdm", cs.SNSample(z, zhel, cov=C), asimov=True)
        om = cs.PLANCK18["Om"]
        b = 2.5e4 * cs.H_SN_ONLY ** 2 * (cs.T_CMB / 2.7) ** -4
        # Radiation is om / (1 + b*om). The derivative with respect to om is (1 + b*om)^-2.
        def e2(x):
            return 1 + om * ((1 + x) ** 3 - 1) + om / (1 + b * om) * ((1 + x) ** 4 - 1)

        def derivative(x):
            de2 = (1 + x) ** 3 - 1 + ((1 + x) ** 4 - 1) / (1 + b * om) ** 2
            return -.5 * de2 / e2(x) ** 1.5

        dc = np.array([quad(lambda x: 1 / np.sqrt(e2(x)), 0, zi)[0] for zi in z])
        J = 5 / np.log(10) * np.array([quad(derivative, 0, zi)[0] for zi in z]) / dc
        np.testing.assert_allclose(L.data, 5 * np.log10((1 + zhel) * dc), rtol=0, atol=1e-9)
        for K in L.response(L.fit()):
            np.testing.assert_allclose(K[0], J @ P0 / (J @ P0 @ J), rtol=0, atol=1e-6)

    def test_degenerate_sample_quotes_no_error_or_shift(self):
        for z, model in (([.2], "lcdm"), ([.2] * 3, "lcdm"), ([.01, .2], "w0wa")):
            sn = cs.SNSample(z, err=np.full(len(z), .1))
            with self.assertWarnsRegex(UserWarning, "no proper minimum"):
                r = cs.shift(np.zeros(len(z)), sn, models=[model], cov_dmu=np.eye(len(z)))
            self.assertTrue(r.flag.all())
            self.assertTrue(r[["sigma", "shift", "err_shift", "shift_over_sigma"]].isna().all().all())

    def test_constant_shift_moves_nothing(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")          # the standing remark on SN-only w0wa is listed, not raised
            r = cs.shift(np.full(self.sn.n, 0.05), self.sn, self.cmb, self.bao, asimov=True)
        self.assertTrue(len(r.attrs["warnings"]) == 1 and "barely constrained" in r.attrs["warnings"][0])
        p = r[~r.param.str.startswith("ellipse")]
        self.assertLess(np.abs(p["shift"]).max(), 1e-6)
        self.assertLess(np.abs(p.shift_linear).max(), 1e-8)

    def test_small_shift_linear_equals_refit_and_sign(self):
        dmu = 0.005 * (self.sn.zhd > 0.5)          # far supernovae 5 mmag fainter: more acceleration, lower Om
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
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
        with self.assertWarnsRegex(UserWarning, "quote the refit"):
            r = cs.shift(dmu, self.sn, models=("wcdm",), asimov=True, tol=0.05)
        self.assertTrue(r.flag.any())
        ellipse = r[r.param.str.startswith("ellipse")].iloc[0]
        self.assertGreater(abs(ellipse.linear_minus_refit_over_sigma), 0.05)
        self.assertTrue(ellipse.flag)
        self.assertTrue(any("quote the refit" in w for w in r.attrs["warnings"]))

    def test_error_where_the_fisher_matrix_is_nearly_singular(self):
        """SN-only w0wa near (0.16, -0.88, 0.89): a step tied to the Fisher error gave a negative curvature at a true minimum."""
        r = np.random.default_rng(2)
        z = np.r_[r.uniform(.015, .1, 80), r.uniform(.1, 1.1, 220)]
        mu = 5 * np.log10((1 + z) * cs.Distances(1.3).dc(z, cs.PLANCK18)) + 43 + np.random.default_rng(106).normal(0, .12, 300)
        L = cs.Likelihood("w0wa", cs.SNSample(z, None, mu, err=np.full(300, .12)))
        f = L.fit()
        chi2 = lambda d: np.sum(L.resid(f["x"] + d) ** 2)  # noqa: E731
        w, v = np.linalg.eigh(f["H"])
        self.assertTrue(f["ok"] and w[0] > 0 and np.isfinite(f["cov"]).all())
        t = 2e-3                                    # second difference of chi-square itself along the weakest direction
        self.assertAlmostEqual((chi2(t * v[:, 0]) + chi2(-t * v[:, 0]) - 2 * f["chi2"]) / (2 * t * t) / w[0], 1.0, delta=.02)

    def test_error_along_a_nearly_degenerate_direction(self):
        """SN + CMB w0wa near (0.33, -1.35, 1.22), a true minimum: a step of 1e-3 sigma gave a negative curvature, so no shift was quoted."""
        r = np.random.default_rng(11); n = int(r.integers(150, 500)); z = np.sort(r.uniform(.01, 1.1, n))
        mu = 5 * np.log10((1 + z) * cs.Distances(1.2).dc(z, dict(cs.PLANCK18, Om=.32))) + 43 + r.normal(0, .15, n)
        L = cs.Likelihood("w0wa", cs.SNSample(z, None, mu, err=np.full(n, .15)), cs.planck18_distance_prior()); dmu = .02 * np.sin(3 * z)
        f = L.fit(dmu, L.fit()["x"]); self.assertTrue(f["ok"] and not f["at_bound"])
        C, t = f["cov"], 3e-4; v = C[:, 2] / np.sqrt(C[2, 2])                      # chi-square itself rises by t^2 at t sigma of wa
        chi2 = lambda d: np.sum(L.resid(f["x"] + d, dmu) ** 2)  # noqa: E731
        self.assertAlmostEqual((chi2(t * v) + chi2(-t * v) - 2 * f["chi2"]) / (2 * t * t), 1.0, delta=.02)

    def test_no_minimum_is_flagged(self):
        class Saddle(cs.Likelihood):
            def hessian_obs(self, x, dmu=None, F=None, rel=1e-5):
                return super().hessian_obs(x, dmu, F, rel) * np.array([[1, 1], [1, -1]])
        real, cs.Likelihood = cs.Likelihood, Saddle
        try:
            with self.assertWarnsRegex(UserWarning, "no proper minimum"):
                r = cs.shift(.01 * (self.sn.zhd < .1), self.sn, models=("wcdm",), asimov=True)
        finally:
            cs.Likelihood = real
        self.assertTrue(r.flag.all() and np.isnan(r[["sigma", "shift", "shift_linear", "shift_over_sigma"]].to_numpy(float)).all())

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
    def test_keep_selects_the_same_rows_and_marginal_covariance(self):
        # SYNTHETIC legacy DES and Dovekie with correlated errors.  Selecting a submatrix of the
        # precision would condition on the omitted SN, producing artificially small errors.
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "HD.csv").write_text("CID,zHD,zHEL,MU,MUERR_FINAL\n001,.1,.11,38,.1\n002,.2,.21,40,.1\n003,.3,.31,41,.1\n")
            C = np.array([[.04, .01, .01], [.01, .05, -.02], [.01, -.02, .06]])
            (d / "C.txt").write_text("3\n" + " ".join(map(str, (C - np.eye(3) * .01).ravel())))
            np.savez(d / "P.npz", nsn=[3], cov=np.linalg.inv(C)[np.triu_indices(3)])
            for filename in ("C.txt", "P.npz"):
                for keep, indices in (([True, False, True], [0, 2]), ([2, 0], [2, 0])):
                    sn = cs.read_des_sn5yr(d / "HD.csv", d / filename, keep=keep)
                    self.assertEqual(sn.n, 2)
                    np.testing.assert_allclose(sn.mu, np.array([38, 40, 41])[indices])
                    np.testing.assert_allclose(sn.zhel, np.array([.11, .21, .31])[indices])
                    self.assertEqual(sn.hd.CID.tolist(), [["001", "002", "003"][i] for i in indices])
                    self.assertEqual(sn.hd.index.tolist(), indices)
                    P = np.linalg.inv(C[np.ix_(indices, indices)])
                    expected = P - np.outer(P.sum(1), P.sum(0)) / P.sum()
                    np.testing.assert_allclose(sn.W.T @ sn.W, expected, atol=1e-12)
                for bad in ([True, False], [1, 1], [1, 3], [False] * 3):
                    with self.assertRaises(ValueError):
                        cs.read_des_sn5yr(d / "HD.csv", d / filename, keep=bad)

    def test_pantheon_rejects_an_oversized_covariance_before_the_cut(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "HD.dat").write_text("CID zHD zHEL MU_SH0ES\n001 .005 .005 32\n002 .2 .2 40\n")
            (d / "C.txt").write_text("3\n" + " ".join(map(str, np.eye(3).ravel())))
            with self.assertRaisesRegex(ValueError, "size"):
                cs.read_pantheon(d / "HD.dat", d / "C.txt")

    def test_dovekie_never_aligns_a_truncated_table_to_precision_rows(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            hd = "  VARNAMES: CID zHD zHEL MU\nSN: 001 .05 .052 36.1\nSN: 002 .10 .11 38.0\n"
            np.savez(d / "P.npz", nsn=[2], cov=np.eye(2)[np.triu_indices(2)])
            for extra in ("", "SN: 003 .2 .21\n"):
                with gzip.open(d / "HD.csv.gz", "wt") as f:
                    f.write(hd + extra)
                if extra:
                    with self.assertRaisesRegex(ValueError, "short"):
                        cs.read_des_sn5yr(d / "HD.csv.gz", d / "P.npz")
                else:
                    sn = cs.read_des_sn5yr(d / "HD.csv.gz", d / "P.npz")
                    self.assertEqual(sn.hd.CID.tolist(), ["001", "002"])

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
