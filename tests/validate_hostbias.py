"""Long checks behind the numbers quoted in hostbias.py and in the forecast part of cosmoshift.py.  Offline, about 3 minutes, one core.

    python tests/validate_hostbias.py [draws | world | fisher | published | photoz]

All supernovae are SYNTHETIC.  fisher and published use their own distances (scipy quadrature) and their own algebra, not those of cosmoshift.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from scipy.integrate import quad

from sncandler import cosmoshift, hostbias, popfit
from sncandler.sky import COSMO


def draws(copies=150000, m=6):
    """The closed form against popfit.simulate, supernova by supernova, for eight kinds of selection."""
    window = (-0.3, 0.3)
    cases = [(1, 0, dict(width=0.3, c_window=window, x1_window=(-3, 3))), (1, 1, dict(width=0.05, c_window=(-0.15, 0.2), x1_window=(-3, 3))),
             (2, 1, dict(width=0.3, k_c=0.5, c_window=window, x1_window=(-1, 1))), (1, 0, dict(width=0.0, k_c=-0.4, x1_window=(-3, 3))),
             (3, 0, dict(width=0.4, c_window=window, x1_window=(-3, np.inf))), (1, 1, dict(width=0.3, k_c=1.0, c_window=(-np.inf, 0.1))),
             (1, 0, dict(width=0.3, c_window=window, x1_window=(-2, 3))), (2, 0, dict(width=0.2, x1_window=(-3, 3)))]
    rng, pull = np.random.default_rng(1), []
    truth = popfit.TRUTH | dict(gamma=0.05, r=1.1, lt=0.4, mx=0.6, mc=-0.02, lsi0=np.log(0.12))
    for i, (shape, continuous, sel) in enumerate(cases):
        z, A = np.sort(rng.uniform(0.1, 0.6, m)), rng.normal(size=(m, 3, 3)) * np.array([0.05, 0.35, 0.04])[None, :, None]
        d = dict(cov=A @ A.transpose(0, 2, 1) / 2 + np.diag([0.03, 0.2, 0.02])[None] ** 2, mu=COSMO.mu(z) + rng.uniform(-0.3, 0.5, m), sigma_mu=np.full(m, 0.05))
        d |= dict(host=rng.normal(0, 0.7, m), host_err=np.full(m, 0.2), host_prior="flat") if continuous else dict(p_low=rng.uniform(0, 1, m))
        d["selection"] = sel | dict(m_lim=23.3)
        b = hostbias.distance_bias(truth, d, z=z, edges=[0, 1.0], alpha=0.13, beta=3.1, dust_shape=shape)["per_sn"]
        s = popfit.simulate(truth, {k: np.repeat(v, copies, 0) if isinstance(v, np.ndarray) else v for k, v in d.items()}, seed=i, dust_shape=shape)
        r = (s["mB"] - s["mu"] + 0.13 * s["x1"] - 3.1 * s["c"]).reshape(m, copies)
        pull += [((b - b.mean()) - (r.mean(1) - r.mean())) / (r.std(1) / np.sqrt(copies))]
    print(f"draws: {m * len(cases)} supernovae, rms pull {np.std(pull):.2f}, largest {np.abs(pull).max():.1f}")


def world(samples=20, n=12000):
    """The bias of the model against the residuals of popfit.world, which has its own code for hosts, noise and cuts."""
    edges = np.array([0.08, 0.25, 0.35, 0.45, 0.55, 0.65, 0.85])
    dust = dict(r=1.1, lt=-0.2)
    for name, truth, kw in (("dust cost 3.9 / 2.8", dust, {}), ("same, no noise", dust, dict(noise=1e-9)), ("grey step 0.05", dict(gamma=0.05), {}),
                            ("no host effect", {}, {}), ("dust cost, no limit", dust, dict(limit=False)), ("dust cost, k_c -0.5", dust, dict(k_c=-0.5))):
        got, want = [], []
        for i in range(samples):
            s = popfit.world(n, "deep", seed=1000 + i, **truth, **kw)
            j = np.minimum(np.digitize(s["z"], edges) - 1, 5)
            r = np.bincount(j, s["mB"] - s["mu"] + 0.15 * s["x1"] - 3.2 * s["c"]) / np.bincount(j)
            got.append(r - r[1])
            want.append(hostbias.distance_bias(popfit.TRUTH | truth, s, edges=edges, alpha=0.15, beta=3.2, reference=1)["dmu"])
        got = np.array(got)
        print(f"world, {name}: samples {(1000 * got.mean(0)).round(1)} +- {(1000 * got.std(0, ddof=1) / samples ** 0.5).round(1)}, model {(1000 * np.mean(want, 0)).round(1)} mmag")


K, THETA = 5 / np.log(10), 2.7255 / 2.7


def model(p, z, bao):
    """mu of the supernovae, then R, l_A, omega_b, then the BAO distances; p = Om, w0, wa, h, omega_b, M."""
    O, w, a, h, ob, M = p
    om = O * h * h
    rad = om / (1 + 2.5e4 * om / THETA ** 4) / h ** 2
    E = lambda x: np.sqrt(O * (1 + x) ** 3 + rad * (1 + x) ** 4 + (1 - O - rad) * (1 + x) ** (3 * (1 + w + a)) * np.exp(-3 * a * x / (1 + x)))  # noqa: E731
    D = lambda x: quad(lambda q: 1 / E(q), 0, x, epsrel=1e-11, limit=500)[0]                                                                 # noqa: E731

    def decoupling(ob, om):
        g1, g2 = 0.0783 * ob ** -0.238 / (1 + 39.5 * ob ** 0.763), 0.56 / (1 + 21.1 * ob ** 1.81)
        return 1048 * (1 + 0.00124 * ob ** -0.738) * (1 + g1 * om ** g2)
    zs = 1089.95 * decoupling(ob, om) / decoupling(0.02236, 0.3166 * 0.6727 ** 2)
    far = quad(lambda u: np.exp(u) / E(np.expm1(u)), 0, np.log1p(zs), epsrel=1e-11, limit=500)[0]
    sound = quad(lambda s: 1 / (E(1 / s - 1) * s * s * np.sqrt(3 * (1 + 31500 * ob / THETA ** 4 * s))), 1e-12, 1 / (1 + zs), epsrel=1e-11, limit=500)[0]
    nu = 0.06 / 93.14
    c = 2997.92458 / h / (55.154 * np.exp(-72.3 * (nu + 0.0006) ** 2) / ((om - nu) ** 0.25351 * ob ** 0.12807))
    d = [D(x) for x in bao.z]
    b = [c * {"DM": q, "DH": 1 / E(x), "DV": (x * q * q / E(x)) ** (1 / 3)}[k] for x, q, k in zip(bao.z, d, bao.qty)]
    return np.r_[[K * np.log((1 + x) * D(x)) + M for x in z], np.sqrt(O) * far, np.pi * far / sound, ob, b]


def fisher():
    """requirement and the forecast errors against a Fisher matrix of its own."""
    sn, cmb, bao = cosmoshift.forecast_sample(), cosmoshift.planck18_distance_prior(), cosmoshift.desi_bao("dr2")
    n, p, step = sn.n, np.array([0.3166, -1, 0, 0.6727, 0.02236, 0]), np.array([1e-4, 1e-3, 1e-3, 1e-4, 1e-6, 1e-3])
    J = np.array([(model(p + step * e, sn.zhd, bao) - model(p - step * e, sn.zhd, bao)) / (2 * step[i]) for i, e in enumerate(np.eye(6))]).T
    C = np.zeros((n + 3 + len(bao.z),) * 2)
    C[:n, :n], C[n:n + 3, n:n + 3], C[n + 3:, n + 3:] = np.diag(sn.hd.err ** 2) + sn.modes @ sn.modes.T, cmb.cov, bao.cov
    W = np.linalg.inv(C)
    V = np.linalg.inv(J.T @ W @ J)
    print(f"fisher: sigma(w0) {V[1, 1] ** 0.5:.4f}, sigma(wa) {V[2, 2] ** 0.5:.4f}")
    z = sn.zhd
    shapes = {"young share": 1 / (1 + (1 + z) ** -2.8 / 0.87), "z up to 1": np.minimum(z, 1), "z < 0.1": 1.0 * (z < 0.1), "Roman": 1.0 * sn.hd.survey.str.startswith("roman").to_numpy()}
    for name, s in shapes.items():
        d = V @ (J.T @ (W @ np.r_[s, np.zeros(len(C) - n)]))
        both = 100 / np.sqrt(d[1:3] @ np.linalg.solve(V[1:3, 1:3], d[1:3]))
        t = cosmoshift.requirement(s, sn, cmb, bao, models="w0wa", combos="SN+BAO+CMB").set_index("param")
        print(f"  {name}: mmag for a tenth of the error, w0 {100 * V[1, 1] ** 0.5 / abs(d[1]):.3f}, together {both:.3f}; requirement "
              f"{t.amplitude_mmag['w0']:.3f}, {t.amplitude_mmag['w0,wa']:.3f} (sigma {t.sigma['w0']:.4f}, {t.sigma['wa']:.4f})")


def published():
    """Forecast errors of the papers behind forecast_sample, from the numbers of supernovae alone: shift parameter of the CMB, no systematics."""
    def errors(z, err, sigma_R, k):
        E = lambda x, O, w, a: np.sqrt(O * (1 + x) ** 3 + (1 - O) * (1 + x) ** (3 * (1 + w + a)) * np.exp(-3 * a * x / (1 + x)))              # noqa: E731
        D = lambda x, p: quad(lambda q: 1 / E(q, *p), 0, x, epsrel=1e-10, limit=400)[0]                                                     # noqa: E731
        f = lambda p: np.array([K * np.log((1 + x) * D(x, p)) for x in z] + [np.sqrt(p[0]) * D(1090.0, p)])                                 # noqa: E731
        p, h = np.array([0.315, -1.0, 0.0]), np.array([1e-4, 1e-3, 1e-3])
        J = np.column_stack([*[(f(p + h * e) - f(p - h * e)) / (2 * h[i]) for i, e in enumerate(np.eye(3)[:k])], np.r_[np.ones(len(z)), 0]])
        return np.linalg.inv((J.T / np.r_[err, sigma_R] ** 2) @ J)[1:k, 1:k]
    F = cosmoshift.FORECAST
    row = lambda k, total=None: (np.asarray(F[k]["z"]), np.asarray(F[k]["n"], float) * (total / np.sum(F[k]["n"]) if total else 1), np.broadcast_to(F[k]["scatter"], len(F[k]["z"])))  # noqa: E731
    join = lambda *t: (lambda z, n, s: (z, s / np.sqrt(n)))(*[np.concatenate(q) for q in zip(*t)])                                          # noqa: E731
    lsst = (np.array([0.068, 0.15, 0.25, 0.35, 0.45]), np.array([820, 205, 610, 1100, 1660.0]), np.array([0.105, 0.11, 0.11, 0.12, 0.136]))
    C = errors(*join(lsst, row("roman_wide", 6180), row("roman_deep", 4007)), 0.0044, 3)
    print(f"published: Kessler et al. 2025, figure of merit {np.linalg.det(C) ** -0.5:.0f} (theirs, statistical: 680)")
    C = errors(*join((np.array([0.068]), np.array([477.0]), np.array([0.103])), row("rubin_deep")), 0.006, 3)
    print(f"published: Mitra et al. 2025, sigma(w0) {C[0, 0] ** 0.5:.3f}, sigma(wa) {C[1, 1] ** 0.5:.3f} (theirs 0.063, 0.267)")
    wide = join(row("lowz"), row("rubin_wide"))
    print(f"published: Frohmaier et al. 2025, sigma(w) {errors(*wide, 0.0044, 2)[0, 0] ** 0.5:.4f} (theirs 0.012), figure of merit without the CMB "
          f"{np.linalg.det(errors(*wide, 1e3, 3)) ** -0.5:.0f}, with it {np.linalg.det(errors(*wide, 0.0044, 3)) ** -0.5:.0f} (theirs 85; the prior is not stated there)")


def photoz(n=20_000_000):
    """photoz_dmu against redshifts that are drawn and then binned in the photometric one."""
    rng = np.random.default_rng(5)
    zt = rng.gamma(4.0, 0.15, n)
    zt = zt[(zt > 0.03) & (zt < 2.9)]
    g = np.linspace(0.01, 3.5, 20000)
    mu = K * np.log((1 + g) * cosmoshift.Distances(4.0).dc(g, cosmoshift.PLANCK18))
    for scatter, bias, response in ((0.01, 0, 0), (0.02, 0, 0), (0.03, 0, 0), (0.03, 0.002, 2.0), (0.05, 0, 0)):
        zp = zt + (1 + zt) * (bias + scatter * rng.normal(size=len(zt)))
        ok = zp > 0.02
        r, zp = np.interp(zt[ok], g, mu) + response * (zp - zt)[ok] - np.interp(zp[ok], g, mu), zp[ok]
        at, z = np.arange(0.2, 1.61, 0.2), np.arange(0.1, 1.81, 0.02)
        p = cosmoshift.photoz_dmu(z, bias * (1 + z), scatter * (1 + z), density=z ** 3 * np.exp(-z / 0.15), response=response)["dmu"]
        print(f"photoz: scatter {scatter}, bias {bias}, response {response}: drawn {[round(1000 * float(r[np.abs(zp - q) < 0.01].mean()), 1) for q in at]}, "
              f"formula {[round(1000 * float(np.interp(q, z, p)), 1) for q in at]} mmag")


if __name__ == "__main__":
    for name in sys.argv[1:] or ("draws", "world", "fisher", "published", "photoz"):
        dict(draws=draws, world=world, fisher=fisher, published=published, photoz=photoz)[name]()
