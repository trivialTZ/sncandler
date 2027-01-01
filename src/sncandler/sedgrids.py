"""Star-population grids and galaxy templates that sncandler uses but may not pass on.

Nothing here ships with the package.  Each set is fetched once from the place where its authors publish it, checked against
a fixed checksum, and built into <cache>/templates.  Results do not depend on when or where that happens.

  ssp    Bruzual & Charlot 2003 (2016 version, MILES stars), Kroupa IMF, with Cloudy nebular light: hostsed.fit.  The authors
         give the models away on bruzual.org but reserve all rights.  Taken from the grids inside the Bagpipes 1.3.6 package
         (Carnall+18, GPL-3) on PyPI: 248 MB to fetch, 1.2 MB kept.  An installed Bagpipes with the same grids is used instead.
  index  band integrals of Dn4000 and Lick-type indices of the same spectra: hostsed.fit(indices=...).  Built with ssp.
  eazy   twelve EAZY galaxy templates fsps_QSF_12_v3 (Brammer+08; made with FSPS, Conroy+09): measure.mass_from_tractor.
         Their repository states no licence.  1.9 MB.

    sncandler data --sed --get        fetch and build everything now (do this before going to a machine without network)
    $SNCANDLER_SED                    a folder that holds the files already, for example one copied from another machine
    $SNCANDLER_NO_DOWNLOAD=1          never fetch; raise Missing instead

Cite Bruzual & Charlot 2003, Carnall et al. 2018 and Ferland et al. 2017 for ssp and index; Brammer et al. 2008 for eazy.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import time
import zipfile
import zlib
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError

import numpy as np

SSP = "ssp_bc03_kroupa_bagpipes.npz"
INDEX = "index_bc03_miles_kroupa.npz"
EAZY = "templates_eazy_fsps_QSF_12_v3"
SETS = {"ssp": SSP, "index": INDEX, "eazy": EAZY}

WHEEL = ("https://files.pythonhosted.org/packages/b5/b2/db1a431c7bbce20059c08f7daf580323446eab59f818726fb26843e778e6/"
         "bagpipes-1.3.6-py2.py3-none-any.whl", "1249248d0180826bba1979d4f6a455fc406b3ad5486cfb941ea0cc5ed79ad296")
INSIDE = "bagpipes/models/grids/"
STARS = "bc03_miles_stellar_grids.fits"
CONTINUUM = "bc03_miles_nebular_cont_grids_extended_logU_nograins_cloudy25.fits"
LINES = "bc03_miles_nebular_line_grids_extended_logU_nograins_cloudy25.fits"
LINE_WAVES = "cloudy_linewavs.txt"
GRID_SHA = {STARS: "00e79d843ef00703271d0fb9d7a158998c9232e6f53c2dffab7fa3bdbd52d8b5",
            CONTINUUM: "61a5e7522a40cc2f2b1494cbf94a6dab1f86bd52ad7f8c0e4ee7dced87ac78a3",
            LINES: "96a42bc4d4cdadf9e8bd7eab015184e6b115d3f460ad13fe88b86fcbdb36b280",
            LINE_WAVES: "a79846bf7f67ccefe33b1e0f73bee59b6b0908e9cbc7f9185f6170b93763a417"}

EAZY_URL = "https://raw.githubusercontent.com/gbrammer/eazy-photoz/dce0363322a41b2f93be92b54a0a16cd7245389d/templates/fsps_full/"
EAZY_SHA = ("aaf6ef4c75e7e2ce3e2fcdfba97b09302cd29fdd91d4a0e613b1b66aa2fd2cb4", "a380be11c5b17cdc1e75ea3960557d778b64fa2e7aea8d6d2a83816a612144d5",
            "9fbc8af133091e5f1148153f063cc4b065e8f9f1ed5150d5e2c11ac649bf519e", "8c15ec8f21ae7ab7026889c6e4de354bebfb6494f680df03cb0e27e7bba0651c",
            "61db4837c0c6dbb6f4f6525e5392778945408be4a17e9429071917d10146688c", "ea6af81502a1e670e858821d621b3dbc6692b662a6cbcfc9750eb77424950ea0",
            "3809c5b4c088b3553346f6fc782374ffb40e7a61ac32c84b8e308f289fc29349", "8c06319b69b5240420203d1566bea4818396e82be387eefc2cc42e3c78257114",
            "0dec8388ea47fa2f797ef32c6061db069a9f431c4dcf2a607c0cd1232e6683bd", "47e8148584a067e914527786862d0858939995f47f5c8cc30e9b953d429bf7ff",
            "020ac8a26e41d30546368d4587935aceda8cc71c3b9f2fb8ecaf34ad07f095d6", "b93158705d4855c385b2cb78f1c8f1fd937549c8ee771b29fe31c99f93c2b002")

METALS = np.array([0.005, 0.02, 0.2, 0.4, 1.0, 2.5, 5.0])       # Z / Zsun of the seven grids
LOG_U = np.arange(-4.0, 0.01, 0.5)                              # ionisation parameters of the nebular grids
SIGMAS = (0.0, 75.0, 150.0, 225.0, 300.0)
_DN_UNITS = "mean F_lambda * lam^2 (c * F_nu with c in Angstrom/s)"


class Missing(FileNotFoundError):
    """A template set is not on this machine and may not be fetched."""


# ------------------------------------------------------------------ where the files are
def cache_folder():
    from . import query
    return query.cache_dir() / "templates"


def _digest(p, stamp):
    digest = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.digest()


_stable_digest = lru_cache(maxsize=64)(_digest)


def _file_key(filename):
    """Path and inexpensive change indicator for one in-memory template entry."""
    p = Path(filename).expanduser().resolve()
    s = p.stat()
    stamp = (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    # Some shared file systems only record whole seconds. An in-place
    # rewrite of the same length can then leave every field unchanged.
    # Once that second has passed (with margin for clock skew), cache
    # the digest as well so each galaxy need not read the templates.
    if s.st_mtime_ns % 10**9 == s.st_ctime_ns % 10**9 == 0:
        recent = time.time_ns() <= max(s.st_mtime_ns, s.st_ctime_ns) + 5 * 10**9
        stamp += ((_digest if recent else _stable_digest)(p, stamp),)
    return p, stamp


def _grid_key(what, filename=None):
    """Identify an SSP or index grid, including grids supplied by explicit filename."""
    p, stamp = _file_key(path(what) if filename is None else filename)
    _check_cached(what, p, None, stamp)
    return p, stamp


def find(what):
    """Path of a set if present, else None. Reject an incompatible local copy before using its spectra."""
    from . import _env
    env = _env("SED")
    for d in (env, None) if env else (None,):
        p = (Path(d).expanduser() if d else cache_folder()) / SETS[what]
        files = [(p / eazy_name(i), sha) for i, sha in enumerate(EAZY_SHA, 1)] if what == "eazy" else [(p, None)]
        if all(f.is_file() for f, _ in files):
            for f, sha in files:
                filename, stamp = _file_key(f)
                _check_cached(what, filename, sha, stamp)
            return p
    return None


@lru_cache(maxsize=64)
def _check_cached(what, filename, sha, stamp):
    """Check a copied grid once per file revision. EAZY has no model metadata, so use its pinned file digests."""
    try:
        if what == "eazy":
            digest = stamp[-1] if isinstance(stamp[-1], bytes) else _digest(filename, stamp)
            if digest.hex() != sha:
                raise ValueError("template version or order differs")
        else:
            with np.load(filename, allow_pickle=False) as a:
                _check_bc03(what, a)
    except (ValueError, OSError, KeyError, TypeError, EOFError, zipfile.BadZipFile, zlib.error) as e:
        from . import query
        if what == "projected":
            raise query.SourceDown(f"{filename}: invalid projected template ({e}). Rebuild with sedgrids.build_projected.") from e
        raise query.SourceDown(f"{filename}: invalid {what} template ({e}). Replace this copy or move it aside and run "
                               "`sncandler data --sed --get`") from e


def path(what, download=True):
    """Path of a set; fetched and built on first use.  Raises Missing, or query.SourceDown when the download fails."""
    from . import _env
    p = find(what)
    if p is not None:
        return p
    size = "1.9 MB" if what == "eazy" else "248 MB, of which 1.4 MB is kept"
    if not download or _env("NO_DOWNLOAD"):
        raise Missing(f"{SETS[what]} is not in {cache_folder()}.  Where there is network, run `sncandler data --sed --get` ({size}), "
                      "or copy the file from another machine and set $SNCANDLER_SED to its folder")
    with _alone():
        p = find(what)                                          # another process may have built it while we waited
        if p is None:
            print(f"sncandler: first use of the '{what}' templates, fetching them once ({size})", file=sys.stderr, flush=True)
            _fetch_eazy() if what == "eazy" else _fetch_bc03()
            p = find(what)
            if p is None:
                from . import query
                raise query.SourceDown(f"incomplete {what} templates after download")
    return p


@contextmanager
def _alone():
    """One process at a time per cache folder, so parallel workers do not all fetch.  No lock on Windows."""
    d = cache_folder()
    d.mkdir(parents=True, exist_ok=True)
    with open(d / ".sedgrids.lock", "w") as f:
        try:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX)
        except ImportError:
            pass
        yield


def eazy_name(i):
    return f"fsps_QSF_12_v3_{i:03d}.dat"


def _get(url, sha, timeout):
    from . import query
    # Short gateway outages can interrupt a single member of the EAZY set.
    # Leave an explicit Retry-After to the caller instead of retrying too soon.
    for delay in (2, 8, None):
        try:
            b = query._read(url, timeout)
            break
        except Exception as e:
            if isinstance(e, HTTPError):
                e.close()
                if e.headers and e.headers.get("Retry-After"):
                    raise query.SourceDown(f"{url}: {e} (Retry-After: {e.headers['Retry-After']})") from e
                if delay and e.code in (502, 503, 504):
                    time.sleep(delay)
                    continue
            raise query.SourceDown(f"{url}: {type(e).__name__}: {e}") from e
    if hashlib.sha256(b).hexdigest() != sha:
        raise query.SourceDown(f"{url}: the content is not the expected version (checksum differs)")
    return b


def _fetch_eazy():
    d = cache_folder() / EAZY
    d.mkdir(parents=True, exist_ok=True)
    for i, sha in enumerate(EAZY_SHA, 1):
        _write(d / eazy_name(i), lambda t, b=_get(EAZY_URL + eazy_name(i), sha, 60): t.write_bytes(b))


def _write(dst, how):
    with TemporaryDirectory(dir=dst.parent) as d:
        tmp = Path(d) / dst.name
        how(tmp)
        tmp.replace(dst)


def _expected_version(raw):
    return all(n in raw and hashlib.sha256(raw[n]).hexdigest() == h for n, h in GRID_SHA.items())


def _installed_grids():
    """The raw grid files of an installed Bagpipes, or None when there is none or its grids are another version."""
    import importlib.util
    s = importlib.util.find_spec("bagpipes")
    if s is None or not s.origin:
        return None
    d = Path(s.origin).parent / "models" / "grids"
    try:
        raw = {n: (d / n).read_bytes() for n in GRID_SHA}
    except OSError:
        return None
    return raw if _expected_version(raw) else None


def _fetch_bc03():
    raw = _installed_grids()
    if raw is None:
        with zipfile.ZipFile(io.BytesIO(_get(*WHEEL, 1800))) as z:
            raw = {n: z.read(INSIDE + n) for n in GRID_SHA}
    _build_verified(raw, cache_folder())   # verified by _installed_grids or by the wheel checksum


# ------------------------------------------------------------------ building the two BC03 files
def age_bins():
    """Bagpipes' 42 age bins (years): centres every 0.1 dex from 1 Myr, edges halfway in log age, first edge 0, last edge the
    age of a flat H0 70, Om 0.3 universe."""
    from astropy.cosmology import FlatLambdaCDM
    t0 = 1e9 * FlatLambdaCDM(H0=70.0, Om0=0.3).age(0.0).value
    x = np.arange(6.0, np.log10(t0), 0.1)
    edges = 10 ** np.concatenate([[x[0]], 0.5 * (x[1:] + x[:-1]), [x[-1]]])
    edges[0], edges[-1] = 0.0, t0
    return 10 ** x, edges


def _age_weights(raw_ages, edges):
    """[new bin, raw age]: each raw spectrum stands for the time from halfway to the previous raw age to halfway to the next;
    a new bin averages them by the time they share, that is, at constant star-formation rate."""
    lo = np.concatenate([[0.0], 0.5 * (raw_ages[1:] + raw_ages[:-1])])
    hi = np.concatenate([lo[1:], [max(1.5 * raw_ages[-1] - 0.5 * raw_ages[-2], edges[-1])]])
    W = np.clip(np.minimum(hi, edges[1:, None]) - np.maximum(lo, edges[:-1, None]), 0.0, None)
    return W / W.sum(1, keepdims=True)


class _Raw:
    def __init__(self, raw):
        from astropy.io import fits
        n = len(METALS)
        with fits.open(io.BytesIO(raw[STARS])) as h:
            self.lam, self.ages = np.asarray(h[-1].data, float), np.asarray(h[-2].data, float)
            self.live = np.asarray(h[-3].data, float)[:, 1:]                               # [raw age, Z]
            self.flux = [np.asarray(h[i + 1].data, float) for i in range(n)]               # each [raw age, wavelength]
        k = n * int(np.argmin(np.abs(LOG_U + 3.0))) + 1                                    # first metallicity at logU -3
        with fits.open(io.BytesIO(raw[CONTINUUM])) as c, fits.open(io.BytesIO(raw[LINES])) as e:
            self.neb_lam = np.asarray(c[1].data, float)[0, 1:]
            self.continuum = [np.asarray(c[k + i].data, float)[1:, 1:] for i in range(n)]  # each [age bin, wavelength]
            self.lines = [np.asarray(e[k + i].data, float)[1:, 1:] for i in range(n)]      # each [age bin, line]
        self.line_lam = np.atleast_1d(np.loadtxt(io.BytesIO(raw[LINE_WAVES])))
        self.age, self.edges = age_bins()
        self.W = _age_weights(self.ages, self.edges)

    def stars(self, lam):
        """[Z, age bin, wavelength], Lsun / A per Msun formed in the bin."""
        return np.stack([self.W @ np.stack([np.interp(lam, self.lam, y, left=0.0, right=0.0) for y in f]) for f in self.flux])

    def nebular(self, lam, t_bc):
        """[Z, young age bin, wavelength]: continuum plus lines put into the nearest pixel, for ages below t_bc years."""
        n = int((self.edges < t_bc).sum())
        out = np.stack([np.stack([np.interp(lam, self.neb_lam, y, left=0.0, right=0.0) for y in c[:n]]) for c in self.continuum])
        for j, w in enumerate(self.line_lam):
            i = int(np.abs(lam - w).argmin())
            if 0 < i < len(lam) - 1:
                out[:, :, i] += np.stack([e[:n, j] for e in self.lines]) / (0.5 * (lam[i + 1] - lam[i - 1]))
        out[:, n - 1] *= (t_bc - self.edges[n - 1]) / (self.edges[n] - self.edges[n - 1])   # the bin that t_bc cuts
        return out


def build(raw, folder):
    """Write both BC03 files into folder. raw: name -> bytes of the four Bagpipes 1.3.6 grid files."""
    if not _expected_version(raw):
        raise ValueError("expected all four Bagpipes version 1.3.6 grids (checksum mismatch or missing file)")
    _build_verified(raw, folder)


def build_projected(folder, *, wheel=None, resolution=400, download=False):
    """Build a separate, experimental SED library and return its path.

    Use a local Bagpipes 1.3.6 wheel or verified installed grids. Set
    download=True to allow fetching the pinned wheel when needed. The
    environment's no-download switch takes precedence. Load the result
    with hostsed.projected_grid. Standard caches are never replaced.
    """
    from . import _env

    if not isinstance(resolution, (int, np.integer)) or resolution not in (400, 800):
        raise ValueError("resolution must be 400 or 800")
    if not isinstance(download, bool):
        raise ValueError("download must be True or False")
    raw = _installed_grids() if wheel is None else None
    if raw is None:
        if wheel is None:
            if not download or _env("NO_DOWNLOAD"):
                raise Missing("Supply the Bagpipes 1.3.6 wheel or installed grids, or enable the optional 248 MB download.")
            archive = io.BytesIO(_get(*WHEEL, 1800))
        else:
            archive, stamp = _file_key(wheel)
            if _digest(archive, stamp).hex() != WHEEL[1]:
                raise ValueError("Bagpipes wheel checksum differs")
        with zipfile.ZipFile(archive) as z:
            raw = {n: z.read(INSIDE + n) for n in GRID_SHA}
    if not _expected_version(raw):
        raise ValueError("Bagpipes source grid checksum differs")
    contents = _projected(_Raw(raw), raw[LINE_WAVES], int(resolution))
    _check_bc03("projected", contents)
    dst = Path(folder).expanduser() / f"ssp_bc03_projected_v1_R{resolution}.npz"
    dst.parent.mkdir(parents=True, exist_ok=True)
    _write(dst, lambda t: np.savez_compressed(t, **contents))
    return dst


def _build_verified(raw, folder):
    folder, r = Path(folder), _Raw(raw)
    folder.mkdir(parents=True, exist_ok=True)
    ssp, index = _ssp(r), _index(r)
    _write(folder / INDEX, lambda t: np.savez_compressed(t, **index))
    _write(folder / SSP, lambda t: np.savez_compressed(t, **ssp))


def _wavelengths(R=200.0):
    return np.exp(np.arange(np.log(912.0), np.log(60000.0) + 1e-9, 1 / R))


def _ssp_meta(R=200.0, t_bc=1e7):
    meta = dict(source=f"BC03 2016 version (MILES), Kroupa 2001 IMF, from the grids of Bagpipes 1.3.6; Cloudy nebular light at logU -3 below {t_bc/1e6:g} Myr",
                units=f"stellar, nebular: Lsun per Angstrom per Msun formed in the age bin; lam: rest Angstrom (log spaced R={R:g}); age: yr; Z: solar units",
                mass="live_frac: mass in LIVING stars per formed mass, 0.46 at 10 Gyr for solar Z; remnants are not included (about 0.1 dex more for an old population)",
                built="by sncandler.sedgrids")
    return json.dumps(meta)


def _projected_meta(resolution):
    meta = json.loads(_ssp_meta())
    meta.update(resolution=resolution, sampling=f"projected-v1-R{resolution}",
                units="stellar, nebular continuum: Lsun per Angstrom per Msun formed in each age bin; "
                      "line_power: Lsun per Msun formed; lam: rest Angstrom, nonuniform; age: yr; Z: solar units")
    return meta


def _projected(r, line_list, resolution):
    from . import _projection as P

    lam = P.nodes(_wavelengths(resolution), r.line_lam)
    m = P.matrix(r.lam, lam)
    stellar = np.stack([(m @ (r.W @ f).T).T for f in r.flux])
    n = int((r.edges < 1.e7).sum())
    share = (1.e7 - r.edges[n-1]) / (r.edges[n] - r.edges[n-1])
    cont = P.matrix(r.neb_lam, lam)
    neb = np.stack([(cont @ c[:n].T).T for c in r.continuum])
    lines = np.stack([v[:n] for v in r.lines])
    neb[:, -1] *= share
    lines[:, -1] *= share
    live = np.stack([np.interp(r.age, r.ages, r.live[:, i]) for i in range(len(METALS))])
    result = dict(lam=lam, age=r.age, age_edges=r.edges, Z=METALS, stellar=stellar.astype(np.float32),
                  nebular=neb.astype(np.float32), line_power=lines.astype(np.float32),
                  line_list=np.frombuffer(line_list, dtype=np.uint8), live_frac=live.astype(np.float32))
    result["meta"] = json.dumps(dict(_projected_meta(resolution), digest=P.digest(result)))
    return result


def _ssp(r, R=200.0, t_bc=1e7):
    lam = _wavelengths(R)
    live = np.stack([np.interp(r.age, r.ages, r.live[:, i]) for i in range(len(METALS))])
    return dict(meta=_ssp_meta(R, t_bc), lam=lam.astype(np.float32), age=r.age, age_edges=r.edges, Z=METALS, stellar=r.stars(lam).astype(np.float32),
                nebular=r.nebular(lam, t_bc).astype(np.float32), live_frac=live.astype(np.float32))


def _index(r, sigmas=SIGMAS):
    """Band integrals of the absorption indices for every age bin and metallicity, at the library's own resolution (2.5 A FWHM)
    broadened by a velocity dispersion. They add linearly over populations: for Dn4000 the means of c * F_nu in each band; for each
    Lick-type index the side-band means of F_lambda and the moments int F (lam - centre)^k over the feature, k 0-2, with
    hostspec's 101-point band rule.  Stars only."""
    from scipy.ndimage import gaussian_filter1d
    from . import hostspec as H
    from .hostsed import LICK_NAMES
    lam = r.lam[(r.lam > 3700) & (r.lam < 5600)]
    F0 = r.stars(lam)
    good = np.ones(lam.size, bool)
    ops = {k: H._mean_op(lam, good, *H.DN4000[i], fnu=True) for i, k in enumerate(("dn_b", "dn_r"))}
    for nm in LICK_NAMES:
        feat, blue, red = H.INDEX[nm]
        ops[f"{nm}_mb"], ops[f"{nm}_mr"] = H._mean_op(lam, good, *blue), H._mean_op(lam, good, *red)
        g, j0, j1, t = H._band(lam, good, *feat)
        h = np.full(g.size, (feat[1] - feat[0]) / (g.size - 1))
        h[[0, -1]] *= 0.5
        for k in range(3):
            w, m = np.zeros(lam.size), h * (g - 0.5 * (feat[0] + feat[1])) ** k
            np.add.at(w, j0, m * (1 - t))
            np.add.at(w, j1, m * t)
            ops[f"{nm}_s{k}"] = w
    lnl = np.arange(np.log(lam[0]), np.log(lam[-1]), 10.0 / 299792.458)                    # 10 km/s pixels
    A = {k: np.zeros((len(sigmas),) + F0.shape[:2], np.float32) for k in ops}
    for i, s in enumerate(sigmas):
        F = F0
        if s > 0:
            F = np.apply_along_axis(lambda f: np.interp(lam, np.exp(lnl), gaussian_filter1d(np.interp(np.exp(lnl), lam, f), s / 10.0, mode="nearest")), 2, F0)
        for k, w in ops.items():
            A[k][i] = F @ w
    return dict(meta=_index_meta(), sigma=np.asarray(sigmas, float), Z=METALS, age=r.age, **A)


def _index_meta():
    from . import hostspec as H
    from .hostsed import LICK_NAMES
    meta = dict(source="BC03 2016 version (MILES, 2.5 A FWHM), Kroupa IMF, stars only, in Bagpipes' 42 age bins; rest air wavelengths",
                units=f"dn_b, dn_r: {_DN_UNITS} over the Balogh+99 bands; <idx>_mb, _mr: mean F_lambda (Lsun/A per Msun formed) of the side "
                      "bands; _s0, _s1, _s2: int F_lambda (lam - lam_c)^k dlam over the feature",
                sigma="Gaussian broadening in velocity (km/s) on top of the library resolution", indices=list(LICK_NAMES),
                bands={nm: H.INDEX[nm] for nm in LICK_NAMES}, dn4000=H.DN4000, built="by sncandler.sedgrids")
    return json.dumps(meta)


def _check_bc03(what, a):
    """Both libraries use the same mass per age bin. Check the axes, units and band definitions."""
    age, edges = age_bins()
    axes = dict(age=age, Z=METALS)
    nz, nt = len(METALS), len(age)
    meta = json.loads(str(a["meta"]))
    if not isinstance(meta, dict):
        raise ValueError("invalid meta")
    if what == "projected":
        from . import _projection as P
        resolution = meta.get("resolution")
        if not isinstance(resolution, int) or resolution not in (400, 800):
            raise ValueError("invalid resolution")
        expected = _projected_meta(resolution)
        raw = a["line_list"].tobytes()
        if hashlib.sha256(raw).hexdigest() != GRID_SHA[LINE_WAVES]:
            raise ValueError("different line list")
        lines = np.atleast_1d(np.loadtxt(io.BytesIO(raw)))
    else:
        expected = json.loads(_ssp_meta() if what == "ssp" else _index_meta())
    # Older index grids have the same values. Their description left the factor c implicit.
    if what == "index" and meta.get("units") == expected["units"].replace(_DN_UNITS, "hostspec's F_nu band means"):
        meta["units"] = expected["units"]
    if any(meta.get(k) != v for k, v in expected.items() if k != "built"):
        raise ValueError("meta differs from the expected model or band definitions")
    if what in ("ssp", "projected"):
        lam = _wavelengths() if what == "ssp" else P.nodes(_wavelengths(resolution), lines)
        axes.update(age_edges=edges, lam=lam)
        nw, ny = len(lam), int((edges < 1e7).sum())
        shapes = dict(stellar=(nz, nt, nw), nebular=(nz, ny, nw), live_frac=(nz, nt))
        if what == "projected":
            shapes["line_power"] = (nz, ny, len(lines))
    else:
        axes["sigma"] = np.asarray(SIGMAS)
        keys = ["dn_b", "dn_r"] + [f"{nm}_{k}" for nm in expected["indices"] for k in ("mb", "mr", "s0", "s1", "s2")]
        shapes = dict.fromkeys(keys, (len(SIGMAS), nz, nt))
    for key, axis in axes.items():
        x = a[key]
        if x.shape != axis.shape or x.dtype.kind not in "fi" or not np.allclose(x, axis, rtol=1e-6, atol=0):
            raise ValueError(f"{key} axis differs")
    for key, shape in shapes.items():
        x = a[key]
        if x.shape != shape or x.dtype.kind not in "fi" or not np.isfinite(x).all():
            raise ValueError(f"invalid {key} array")
        if key == "live_frac" and np.any((x < 0) | (x > 1)):
            raise ValueError("invalid live_frac mass fraction")
        if what == "projected" and (x < 0).any():
            raise ValueError(f"negative {key}")
    if what == "projected":
        if not np.allclose(a["lam"], lam, rtol=4.e-14, atol=0.):
            raise ValueError("different projected wavelengths")
        if meta.get("digest") != P.digest(a):
            raise ValueError("projected grid digest differs")
