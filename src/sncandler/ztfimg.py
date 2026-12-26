"""Supernova photometry on public ZTF difference images at IRSA, and fake supernovae to measure the bias of any such measurement.

What this is: the IPAC forced-photometry form (Masci+2019, 2023) that the ZTF SN Ia DR2 light curves rest on: the exposure's difference-image
PSF (diffimgpsf, 25 x 25, unit sum) is spline-shifted to the sub-pixel position and its amplitude fitted by unweighted least
squares over its footprint, no background term.  Flux is put on one zero point through the header MAGZP (science-image ZP):
flux = flux_DN 10^(0.4 (zp - MAGZP)); ZTF DR2 uses zp = 30 (AB).

Checks (docs/VALIDATION.md, 2026-12-23):
- 6 DR2 SNe (seed 20261217), 125 exposures at -15..+45 d: with DR2's baseline offset, ztfimg / DR2 median
  0.9995, robust SD 0.0018, every SN 0.9990-1.0014 (105 epochs with DR2 S/N >= 5; with the cubic shift of version 0.8.0 1.0039,
  0.0040, 1.0030-1.0057); robust SD of (ztfimg - DR2)/err_DR2 0.03-0.09 (same pixels); errors 0.81-1.20 x DR2's.  With its own
  baseline (20 nearest epochs per band) every SN within 1 % (0.995-1.005), baselines within 1.8 sigma of DR2's.  SALT2-T21 on
  these light curves minus the same fit on DR2's flux of the same exposures: x1 +0.05 (NMAD 0.12, |d| <= 0.21 = 0.60 sigma), c
  -0.006 (NMAD 0.011, |d| <= 0.05 = 0.77 sigma).  centroid(): DR2 header positions 0.02-0.11" from the best, costing <= 0.28 %.
- SYNTHETIC injections (18, 19, 20 mag at zp 30) into 240 of those difference images without the SN: blank sky 0.9993 +-
  0.0004 (2,856; 0.9976 +- 0.0010 at 20 mag), pull SD 0.94; host sites 1.0000 +- 0.0004 (3,397), pull SD 1.18.
- SN 2021hpr (14 mag) minus the ZTF alerts, median mag: g -0.005 (17 epochs), r at seeing above 1.8" 0.000 (7), r below 1.8"
  -0.030 (10).  Same-night repeats (7 pairs) scatter by 0.8-1.3 % per epoch; quoted error 1.4 %, rms pull 1.0 (g) and 0.6 (r).

Lessons:
- Position: use the position the light curve was photometered at (DR2: the light-curve header '# ra,dec'), not a catalogue's.
  0.61" moved one SN's ratio from 1.004 to 0.88.  centroid() finds the best position on the SN's own images.
- Fill pixels: IPAC writes a near-constant value over masked regions of the difference image, also inside the cut-out.  Masking
  only regions that touch the border is not enough: a plateau 11" from one SN, inside the PSF footprint, made it 15 % faint
  (0.854 -> 1.006 once masked by mask_edges(fill=True)).
- Baseline: 8 epochs spread over the years left two of 6 SNe 3.5 % and 9 % off DR2 (the level drifts between years, e.g.
  yearly medians -225 to +713 counts in one SN); 20 nearest epochs per band brought all within 1 %.  An error scale from 8
  baseline points read 0.26-1.56 against DR2's ~1: it is applied only from 15 points on.
- IRSA serves 0.2-1.2 files/s (1.0-1.3 here) and answers HTTP 503 to a second request in flight from one client: one request
  at a time, cut-outs only, every reply cached (query.fetch), 404s remembered, nothing asked twice; jobs resume from the
  cache.  NoImage (404/403, or the position off the image) is not SourceDown (the service did not answer).  A cut-out
  centred off the image returns HTTP 500 'Cutout does not overlap image', which looks like a dead service: positions are
  checked against the image corners first.
- Images become public on ipac_pub_date; epochs() marks later ones 'not public'.
- Reference images (references()): depth (nframes, maglimit) sets part of the difference-image noise, and one built from
  exposures holding the SN leaves a constant negative ghost of it in every difference image (light_curve reports
  ref_holds_sn).  The baseline removes any constant term; a missing baseline leaves it.  Whether every archived difference
  image used the reference listed today was not checked.  Reference cut-outs are 1.0"/pix (science 1.012"): using 1.012
  makes a 2" host flux 2.4 % low; host_light() reads the scale from the WCS.
- Gain: the difference image is in science-image DN (its MAGZP and GAIN, about 6.2 e-/DN, are the science image's); inject()
  and the source Poisson term use it.  ZOGY whitening redistributes the source noise, so injected noise is approximate;
  measured pulls on real images are the number to trust.
- Host cores: the image's own residual (recover() column flux_0) under host light brighter than 21 mag/arcsec^2 was a median
  -1,160 counts at zp 30 (to -7,300 in one r-band core) and changed from epoch to epoch by 1.6 x the quoted error (0.7-3.1;
  21-22: 1.2 x; fainter: 1.0 x).  A baseline removes its mean, not its scatter.  Quoted errors came
  out 1.20-1.45 x too small.
- chi2dof includes the source Poisson term; without it 9-11 % of real-SN epochs exceeded 3 where DR2's chi2
  flag was never set.  It includes the PSF-model error too: without that every epoch of S/N > 300 exceeded 3 (median 19).
- One pixel can spoil a flux and leave the mean chi2 of the 100-200 core pixels below its limit.  quality 'bad pixel': the flux moves by more than
  5 errors when one pixel is left out.  At the positions of the 7 supernovae the largest move in 552 real images is 3.2 errors.
- The difference-image PSF is a little broader than the supernova on sharp images: a 7-pixel aperture on SN 2021hpr holds a
  median 0.972 of the PSF flux in r below 1.6" (0.95-0.99), 1.011 above 1.8" (0.97-1.03).  So PSF fluxes of sharp r images come
  out about 3 % brighter than those of soft ones, a bias in time and colour that follows the seeing.  Neither injections
  nor the comparison with DR2 can see it: all three use the same PSF.  light_curve gives the ratio per epoch (ap_ratio) and
  warns when it depends on seeing; it corrects nothing.  One supernova only; why the PSF is too broad was not found.
- Injection uses the PSF and the shift the fit uses: an error of either is not tested by it.
- Not done: IPAC's uncertainty image; its mask image (kind='mask' fetches it, nothing uses it); DR2's recalibration and
  colour term (CLRCOEFF); nightly averages (lightcurves.nightly).

Pixels are [y, x], 0-based, pixel centres at integers.  Positions in degrees (ICRS), times in MJD = obsjd - 2400000.5
(exposure start, as in DR2).  Bands: zg zr zi (IRSA) map to ztfg ztfr ztfi (sncosmo, DR2).
"""
from __future__ import annotations

import io
import re
import sys
import time
import urllib.parse
import warnings

import numpy as np
import pandas as pd

from . import query
from ._arrays import floats

IBE = "https://irsa.ipac.caltech.edu/ibe"
HOST = "irsa.ipac.caltech.edu"
PIXSCALE = 1.012                       # arcsec per science / difference pixel (reference images: 1.0)
BAND = {"zg": "ztfg", "zr": "ztfr", "zi": "ztfi"}
EPOCH_COLUMNS = ("field,ccdid,qid,rcid,filtercode,filefracday,obsjd,seeing,maglimit,infobits,ipac_pub_date,expid,exptime,"
                 "airmass,ra1,dec1,ra2,dec2,ra3,dec3,ra4,dec4")
PRODUCT = {"diff": "_scimrefdiffimg.fits.fz", "sci": "_sciimg.fits", "mask": "_mskimg.fits"}
PRODUCT_PSF = {"diff": "_diffimgpsf.fits", "sci": "_sciimgdaopsfcent.fits"}
RATE = (0.2, 1.2)                      # files per second IRSA served in December 2026
PSF_ERR = 0.03                         # relative error of the PSF model (fit_psf): same-night repeats of a 14 mag supernova ask for
                                       # 0.025 (68 %: 0.020-0.034), a median chi2 of 1 at S/N > 300 for 0.025, at S/N 100-300 for 0.03-0.05
PSF_ERR_MAX = 0.10                     # a misfit that a PSF model wrong by this much explains does not make an epoch unusable
PIXEL_SHIFT_MAX = 5.0                  # errors: a flux that one pixel moves by more is not usable
AP_RADIUS = 7.0                        # pixels: the 14-pixel aperture of the last APCOR in the headers
_sleep = time.sleep                    # tests replace it


class NoImage(LookupError):
    """IRSA says this image or cut-out does not exist (HTTP 404 / 403) or the position is off it.  Not a dead service."""


# ------------------------------------------------------------------ requests
def _fits_check(b):
    return "" if b[:6] == b"SIMPLE" else "not FITS: " + b[:120].decode("utf-8", "replace")


def _key(url, params=None):
    import hashlib
    full = url + ("?" + urllib.parse.urlencode(params) if params else "")
    return query.cache_dir() / urllib.parse.urlsplit(full).netloc, hashlib.sha1(full.encode()).hexdigest()


def _absent(d):
    """Keys IRSA answered 404 / 403 for (the negative cache, d/NOIMAGE.txt: key, code, time)."""
    f = d / "NOIMAGE.txt"
    return {x.split()[0]: x.split()[1] for x in f.read_text().splitlines() if x.strip()} if f.exists() else {}


def _cached(url, params=None, suffix="fits"):
    """True if the reply, or IRSA's 'no such file', is already on disk (same key rule as query.fetch)."""
    d, k = _key(url, params)
    return (d / f"{k}.{suffix}").exists() or k in _absent(d)


def _get(url, params=None, check=_fits_check, suffix="fits", timeout=90, retries=3, waits=(10, 30, 90), refresh=False):
    """One IRSA request through the package cache.  404/403 raise NoImage and are remembered (never asked twice; refresh=True
    asks again); an IRSA usage error raises ValueError; 5xx and time-outs are asked again after `waits` seconds (IRSA 503s
    under load), then raise query.SourceDown."""
    d, key = _key(url, params)
    if not refresh and not (d / f"{key}.{suffix}").exists() and key in _absent(d):
        raise NoImage(f"IRSA {_absent(d)[key]} (remembered): {url}")
    for k in range(retries + 1):
        try:
            return query.fetch(url, params, check, timeout=timeout, tries=2, suffix=suffix, refresh=refresh)
        except query.SourceDown as e:
            s = str(e)
            m = re.search(r"HTTP Error (\d{3})", s)
            code = int(m.group(1)) if m else None
            if code in (403, 404):
                d.mkdir(parents=True, exist_ok=True)
                with open(d / "NOIMAGE.txt", "a") as f:
                    f.write(f"{key} {code} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
                raise NoImage(f"IRSA {code}: {url}") from e
            if (code is not None and 400 <= code < 500 and code != 429) or "usagefault" in s.lower() or "bad_request" in s.lower():
                raise ValueError(f"IRSA refused the request: {s[:200]}") from e
            if k == retries:
                raise query.SourceDown(f"IRSA gave no usable answer after {retries + 1} attempts (dead or overloaded service; "
                                       f"nothing was learned about the image): {s[:200]}") from e
            query._down.pop(HOST, None)        # waiting on purpose: let the next attempt through
            _sleep(waits[min(k, len(waits) - 1)])


# ------------------------------------------------------------------ what exists
def epochs(ra, dec, start=None, end=None, bands="gri", public_by="today", min_maglimit=19.3, max_seeing=4.0, refresh=False):
    """Every ZTF science exposure covering (ra, dec) in degrees, from IRSA's metadata table (one request, cached).

    start, end: MJD limits (None: all).  bands: any of 'gri'.  Returns a DataFrame sorted by time: field, ccdid, qid, rcid,
    filtercode, band, filefracday, obsjd, mjd, seeing (FWHM, arcsec), maglimit (5 sigma), infobits, exptime, pub_date, the
    image corners ra1..dec4, and quality: '' = usable, else reasons joined by ';' ('infobits' = IPAC's image warnings,
    'maglimit' below min_maglimit, 'seeing' above max_seeing, 'not public' after public_by). Missing or invalid
    time, filter, limiting magnitude and seeing are also flagged. The DR2 fits dropped
    infobits != 0 and maglimit < 19.3.  A cached table does not see later exposures: refresh=True asks again.
    """
    where = [f"filtercode IN ({','.join(repr('z' + b) for b in bands)})"]
    if start is not None:
        where.append(f"obsjd>={float(start) + 2400000.5:.6f}")
    if end is not None:
        where.append(f"obsjd<={float(end) + 2400000.5:.6f}")
    p = dict(POS=f"{ra:.6f},{dec:.6f}", ct="csv", COLUMNS=EPOCH_COLUMNS, WHERE=" AND ".join(where))
    b = _get(f"{IBE}/search/ztf/products/sci", p, query._csv_check("filefracday"), suffix="csv", timeout=180, refresh=refresh)
    t = pd.read_csv(io.BytesIO(b))
    t = t.drop(columns=[c for c in ("in_row_id", "in_ra", "in_dec") if c in t])
    for c in ("maglimit", "seeing", "obsjd"):
        t[c] = pd.to_numeric(t[c], errors="coerce")
    t["band"] = t.filtercode.map(BAND)
    t["mjd"] = t.obsjd - 2400000.5
    t["pub_date"] = pd.to_datetime(t.pop("ipac_pub_date").astype(str).str[:10], errors="coerce")
    when = pd.Timestamp.now("UTC").tz_localize(None).normalize() if public_by == "today" else pd.Timestamp(public_by)
    reasons = [t.infobits.ne(0).map({True: "infobits", False: ""}),
               (~np.isfinite(t.obsjd)).map({True: "obsjd", False: ""}),
               t.band.isna().map({True: "filtercode", False: ""}),
               (~np.isfinite(t.maglimit) | (t.maglimit < min_maglimit)).map({True: "maglimit", False: ""}),
               (~np.isfinite(t.seeing) | (t.seeing <= 0) | (t.seeing > (max_seeing or np.inf))).map({True: "seeing", False: ""}),
               ((t.pub_date > when) | t.pub_date.isna()).map({True: "not public", False: ""})]
    t["quality"] = [";".join(x for x in r if x) for r in zip(*reasons)]
    return t.sort_values("obsjd", kind="stable").reset_index(drop=True)


def references(ra, dec, refresh=False):
    """Reference images covering (ra, dec): field, ccdid, qid, filtercode, nframes, maglimit, start_mjd, end_mjd (dates of the
    earliest and latest exposure co-added), pub_date.  One request, cached."""
    b = _get(f"{IBE}/search/ztf/products/ref", dict(POS=f"{ra:.6f},{dec:.6f}", ct="csv"), query._csv_check("nframes"), suffix="csv",
             timeout=180, refresh=refresh)
    t = pd.read_csv(io.BytesIO(b))
    out = t[["field", "ccdid", "qid", "filtercode", "nframes", "maglimit"]].copy()
    for a, c in (("start_mjd", "startobsdate"), ("end_mjd", "endobsdate")):
        d = pd.to_datetime(t[c].astype(str).str[:19], errors="coerce")
        out[a] = (d - pd.Timestamp("1858-11-17")) / pd.Timedelta(days=1)
    out["pub_date"] = pd.to_datetime(t.ipac_pub_date.astype(str).str[:10], errors="coerce")
    return out


def _on_image(e, ra, dec):
    """Inside the image corners ra1..dec4 (tangent plane at the point); True when the corners are not given."""
    try:
        c = np.array([[float(e[f"ra{i}"]), float(e[f"dec{i}"])] for i in range(1, 5)])
    except (KeyError, TypeError, ValueError):
        return True
    if not np.isfinite(c).all():
        return True
    x = (((c[:, 0] - ra + 180) % 360) - 180) * np.cos(np.radians(dec))
    y = c[:, 1] - dec
    a = np.sort(np.arctan2(y, x))
    return bool(np.all(np.diff(np.append(a, a[0] + 2 * np.pi)) < np.pi))      # inside a convex polygon: no gap of 180 deg


def _sci_base(e):
    f = str(int(e["filefracday"]))
    return (f"{IBE}/data/ztf/products/sci/{f[:4]}/{f[4:8]}/{f[8:]}/"
            f"ztf_{f}_{int(e['field']):06d}_{e['filtercode']}_c{int(e['ccdid']):02d}_o_q{int(e['qid'])}")


def _ref_base(e):
    f = int(e["field"])
    return (f"{IBE}/data/ztf/products/ref/{f // 1000:03d}/field{f:06d}/{e['filtercode']}/ccd{int(e['ccdid']):02d}/q{int(e['qid'])}/"
            f"ztf_{f:06d}_{e['filtercode']}_c{int(e['ccdid']):02d}_q{int(e['qid'])}_refimg.fits")


def _urls(e, ra, dec, size_pix, kind):
    if kind == "ref":
        img = _ref_base(e)
    elif kind in PRODUCT:
        img = _sci_base(e) + PRODUCT[kind]
    else:
        raise ValueError(f"kind must be diff, sci, ref or mask, not {kind!r}")
    p = dict(center=f"{ra:.6f},{dec:.6f}", size=f"{int(size_pix)}pix", gzip="false")
    return (img, p), ((_sci_base(e) + PRODUCT_PSF[kind], None) if kind in PRODUCT_PSF else None)


def cutout(epoch, ra, dec, size_pix=64, kind="diff", psf=True, timeout=90, retries=3):
    """Cut-out of one exposure around (ra, dec): (data [y, x] float, header, psf or None).

    epoch: a row of epochs() (filefracday, field, filtercode, ccdid, qid; corners optional).  kind: 'diff' (difference image,
    PSF = diffimgpsf), 'sci' (science image, PSF = sciimgdaopsfcent), 'ref' (reference image of the quadrant, 1.0"/pix, no
    PSF), 'mask' (science mask bits).  PSFs are normalised to unit sum.  IRSA returns size_pix + 1 pixels for even sizes and
    fewer at an image edge; use the header WCS, never the cut-out centre.  Raises NoImage when the file does not exist or the
    position is off the image, query.SourceDown when IRSA does not answer.
    """
    from astropy.io import fits
    if kind != "ref" and not _on_image(epoch, ra, dec):
        raise NoImage("position off this image (corners from the metadata)")
    (u, p), pu = _urls(epoch, ra, dec, size_pix, kind)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with fits.open(io.BytesIO(_get(u, p, timeout=timeout, retries=retries))) as h:
            hdu = next(x for x in h if x.data is not None)
            data, hdr = np.asarray(hdu.data, float), hdu.header.copy()
        P = None
        if psf and pu is not None:
            with fits.open(io.BytesIO(_get(pu[0], None, timeout=timeout, retries=retries))) as h:
                P = np.asarray(next(x for x in h if x.data is not None).data, float)
            P = P / P.sum()
    return data, hdr, P


def dr2_position(hdr):
    """(ra, dec) from a ZTF DR2 light-curve header (lightcurves.read_ztf_dr2): the position DR2's forced photometry used."""
    a, b = str(hdr["ra,dec"]).split(",")[:2]
    return float(a), float(b)


# ------------------------------------------------------------------ PSF photometry
def _wcs(header):
    """WCS of a header with TPV distortion.  Building it takes about 10 ms, 3 times a PSF fit: build it once per image."""
    from astropy.wcs import WCS, FITSFixedWarning
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        return WCS(header)


def pixel(header, ra, dec):
    """0-based (x, y) of a sky position through the header WCS (ZTF headers carry TPV distortion).  header: a FITS header or an astropy WCS."""
    w = header if hasattr(header, "all_world2pix") else _wcs(header)
    x, y = w.all_world2pix(np.atleast_1d(ra), np.atleast_1d(dec), 0)
    return float(x[0]), float(y[0])


def placed(psf, x, y, shape, order=5, psf_oversample=1, psf_has_pixel=True):
    """Full-size image with the PSF centred at (x, y): spline shift of the stamp (order 5; order=3 is the cubic one used up to
    version 0.8.0), renormalised to unit sum.  None when the stamp's footprint leaves the image.

    Why not cubic: it broadens an undersampled stamp, so the flux comes out too bright, the more the farther the source is from
    a pixel centre.  SYNTHETIC noise-free pixel-integrated Gaussian and Moffat (beta 4) stars at random sub-pixel phases, mean
    flux error for a stamp FWHM of 1.9-2.0 pixels: cubic +0.3 to +0.7 %, quintic -0.2 to +0.05 %; at 2.6: +0.2 against 0.02 %.
    Below 1.85 pixels no order is better than 0.5-1 % (real stamps: 1.74 and up, 97 % above 1.85).  REAL: against the published
    DR2 fluxes of 93 exposures (S/N >= 8) the median ratio - 1 is -0.05 % with a robust SD of 0.18 % (cubic: +0.36, 0.40 %).

    psf_oversample k > 1: the stamp is on a grid k times finer than the image, the source at the middle of the array (odd or even size).
    Needed for Roman and other cameras with sharp images.  psf_has_pixel: the stamp already holds the response of the image's pixel;
    False (the oversampled stamps of STPSF / WebbPSF): it is summed over each pixel here.  The names are those of morph.fit_sersic.
    SYNTHETIC stars at random places on Roman's 0.11 arcsec pixels (obstructed mirror, charge diffusion, no noise; tests/validate_undersampled.py),
    flux error of fit_psf, mean and SD: -8 and 3.5 % in F087, -1.4 and 0.6 % in F158 with a stamp on the image's pixels; below 0.1 and
    0.04 % in all bands with k = 4."""
    from scipy.ndimage import shift
    if not np.isfinite(x) or not np.isfinite(y):
        return None
    psf = np.asarray(psf, float)
    if psf_oversample != 1:
        return _placed_fine(psf, x, y, shape, order, psf_oversample, psf_has_pixel)
    if psf.ndim != 2 or psf.shape[0] != psf.shape[1] or psf.shape[0] % 2 == 0 or not np.isfinite(psf).all() or not psf.sum() > 0:
        raise ValueError("PSF must be a finite odd square stamp with positive sum")
    h = psf.shape[0] // 2
    xi, yi = int(np.round(x)), int(np.round(y))
    if xi - h < 0 or yi - h < 0 or xi + h + 1 > shape[1] or yi + h + 1 > shape[0]:
        return None
    ps = shift(psf, (y - yi, x - xi), order=order, mode="constant", cval=0.0)
    ps *= 1.0 / ps.sum()
    m = np.zeros(shape)
    m[yi - h:yi + h + 1, xi - h:xi + h + 1] = ps
    return m


def _placed_fine(psf, x, y, shape, order, k, has_pixel):
    """placed for a stamp on a grid k times finer than the image."""
    from scipy.ndimage import map_coordinates
    if not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("psf_oversample must be a positive integer")
    if psf.ndim != 2 or psf.shape[0] != psf.shape[1] or not np.isfinite(psf).all() or not psf.sum() > 0:
        raise ValueError("PSF must be a finite square stamp with positive sum")
    n = psf.shape[0]
    h = n // 2 // k
    xi, yi = int(np.round(x)), int(np.round(y))
    if xi - h < 0 or yi - h < 0 or xi + h + 1 > shape[1] or yi + h + 1 > shape[0]:
        return None
    cell = np.zeros(1) if has_pixel else (np.arange(k) + 0.5) / k - 0.5            # points in a pixel
    at = np.arange(-h, h + 1)[:, None] + cell
    gy, gx = ((n - 1) / 2 + k * (at - d).ravel() for d in (y - yi, x - xi))
    ps = map_coordinates(psf, np.meshgrid(gy, gx, indexing="ij"), order=order, mode="constant", cval=0.0)
    ps = ps.reshape(2 * h + 1, cell.size, 2 * h + 1, cell.size).sum(axis=(1, 3))
    m = np.zeros(shape)
    m[yi - h:yi + h + 1, xi - h:xi + h + 1] = ps / ps.sum()
    return m


def robust_sigma(data, min_pix=50):
    """1.4826 x MAD of the finite pixels; nan below min_pix."""
    v = floats(data)
    v = v[np.isfinite(v)]
    return 1.4826 * float(np.median(np.abs(v - np.median(v)))) if v.size >= min_pix else np.nan


def _noise_values(data, flat=0.2, gap=10.0):
    """The finite pixels without a fill value that holds a large share of them.  The MAD of a cut-out that is half fill is the
    distance between fill and sky, and nothing would look like fill any more.  Two populations: an empty interval wider than
    `gap` spreads between the 2 % and 98 % quantiles, one side flatter than flat x the other's spread: that side is fill."""
    v = floats(data)
    v = np.sort(v[np.isfinite(v)])
    for _ in range(3):                                          # more than one fill value
        lo, hi = int(0.02 * v.size), int(0.98 * v.size)
        if v.size < 50 or hi - lo < 2:
            break
        j = lo + int(np.argmax(np.diff(v[lo:hi])))
        a, b = v[:j + 1], v[j + 1:]
        sa, sb = (float(np.median(np.abs(u - np.median(u)))) for u in (a, b))
        if not (v[j + 1] - v[j] > gap * max(sa, sb) and min(sa, sb) < flat * max(sa, sb)):
            break
        v = a if sa > sb else b
    return v


def mask_edges(data, nsig=20.0, grow=2, fill=True, min_fill=4, flat=0.2):
    """NaN on IPAC fill pixels, dilated by grow pixels.  Two kinds: regions below -nsig sigma that touch the cut-out border
    (image edges), and, with fill=True, flat plateaus anywhere: connected regions beyond +-nsig/2 sigma of
    at least min_fill pixels whose robust spread is below flat x sigma (a constant written over masked pixels; real residuals
    carry pixel noise).  One such plateau 11" from a DR2 SN, inside the PSF footprint, made the flux 15 % low.  Compact noisy
    negative residuals (over-subtracted cores) are kept.  sigma is that of the pixels that are not fill, so a cut-out that is
    mostly fill (a position beside an uncovered area) is masked too."""
    from scipy.ndimage import binary_dilation, label
    data = floats(data)
    s = robust_sigma(_noise_values(data, flat), min_pix=10)
    if not np.isfinite(s):
        return data
    d = np.asarray(data, float)
    keep = np.zeros(d.shape, bool)
    lab, _ = label(np.isfinite(d) & (d < -nsig * s))
    edge = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    if edge:
        keep |= np.isin(lab, list(edge))
    if fill:
        lab, n = label(np.isfinite(d) & (np.abs(d) > 0.5 * nsig * s))
        for i in range(1, n + 1):
            v = d[lab == i]
            if v.size >= min_fill and 1.4826 * np.median(np.abs(v - np.median(v))) < flat * s:
                keep |= lab == i
    if not keep.any():
        return data
    d = np.array(d, float)
    d[binary_dilation(keep, iterations=grow) if grow > 0 else keep] = np.nan
    return d


def fit_psf(data, psf, xy, others_xy=(), sigma=None, gain=None, poisson=True, psf_err=PSF_ERR, order=5, psf_oversample=1, psf_has_pixel=True):
    """Amplitudes (DN) of the PSF at xy and at others_xy, fitted jointly by unweighted least squares over the pixels where any
    shifted PSF is positive and data are finite.  Returns dict(amp, cov, cov_stat, chi2dof, chi2dof_max, pixel_shift, masked, n_pix,
    sigma_pix, n_others, model) or None when the target's footprint leaves the image (others off the image, on masked pixels or within 0.3 pixel
    of the target or of each other are dropped: they cannot be told apart).  amp and cov are nan when 98 % of the target's PSF
    lies on masked pixels or the unmasked pixels cannot separate the sources.

    Errors: Cov = G^-1 A^T V A G^-1 with V = sigma^2 + model / gain + psf_err^2 sum_k M_k max(M_k), M_k = the fitted image of
    source k.  The second term is the source's Poisson noise (poisson=False or gain=None leaves it out), the third the error of
    the PSF model: the stamp is not the supernova's image to better than a few per cent of its peak, which without this term made
    the quoted error of a 14 mag supernova 0.2 % where repeats of one night differ by 1.2 % per epoch.  With psf_err = 0.03 the
    flux error is about 1.4 % on a bright source (REAL images: 1.0-1.7 %, larger in good seeing); below S/N 25 it grows by less
    than 8 %.  It holds the part that changes from epoch to epoch, not a bias common to all sharp images.  cov_stat: without the third term.
    sigma: pixel noise, default robust_sigma of the cut-out.  chi2dof over the target's core (PSF > 1e-3 of its peak);
    chi2dof_max: the same if the PSF model were wrong by PSF_ERR_MAX.  pixel_shift: the largest change of the target's flux when one
    pixel is left out, in flux errors (psf_err at least PSF_ERR).  masked: share of the target PSF's weight on NaN pixels.
    psf_err=0, order=3 give the fluxes and errors of version 0.8.0.
    psf_oversample, psf_has_pixel: a stamp on a finer grid than the image, see placed.  Use it where stars are narrower than about 1.8
    pixels, as in the Roman bands from F062 to F184: with a stamp on the image's own pixels the flux is up to 9 % low and nothing here says so."""
    data = floats(data)
    sig = robust_sigma(data) if sigma is None else float(sigma)
    fine = dict(psf_oversample=psf_oversample, psf_has_pixel=psf_has_pixel)
    m0 = placed(psf, xy[0], xy[1], data.shape, order, **fine)
    if m0 is None or not np.isfinite(sig) or sig <= 0 or (poisson and gain is not None and not 0 < gain < np.inf):
        return None
    ok = np.isfinite(data)

    def hidden(m):
        return float(1 - m[ok & (m > 0)].sum() / m[m > 0].sum())
    masked, models, at = hidden(m0), [m0], [tuple(xy)]
    for x, y in others_xy:
        m = placed(psf, x, y, data.shape, order, **fine)
        if m is not None and min(np.hypot(x - a, y - b) for a, b in at) > 0.3 and hidden(m) < 0.98:
            models.append(m), at.append((x, y))
    n = len(models)
    out = dict(amp=np.full(n, np.nan), cov=np.full((n, n), np.nan), cov_stat=np.full((n, n), np.nan), chi2dof=np.nan, chi2dof_max=np.nan,
               pixel_shift=np.nan, masked=masked, n_pix=0, sigma_pix=sig, n_others=n - 1, model=None)
    if masked > 0.98:
        return out
    good = ok & np.any([m > 0 for m in models], axis=0)
    A = np.column_stack([m[good] for m in models])
    # The remaining pixels can leave two shifted profiles indistinguishable.
    # Solve on A directly so forming A.T @ A does not square its condition number.
    if n > 1 and np.linalg.matrix_rank(A) < n:
        return out
    B = np.linalg.pinv(A).T
    amp = B.T @ data[good]
    model = A @ amp
    V = np.full(model.size, sig ** 2)
    if poisson and gain:
        V = V + np.clip(model, 0, None) / float(gain)
    shape = (np.clip(A, 0, None) * A.max(0)) @ amp ** 2                  # sum_k M_k max(M_k): also for a negative ghost
    core = (m0 > 1e-3 * m0.max())[good]
    r = data[good] - model
    r2 = r[core] ** 2
    cov = [(B.T * v) @ B for v in (V, V + psf_err ** 2 * shape, V + max(psf_err, PSF_ERR) ** 2 * shape)]
    moved = B[:, 0] * r / np.clip(1 - np.sum(B * A, axis=1), 1e-9, None)      # leave one pixel out of a linear fit: exact, no refit
    chi2 = [float(np.sum(r2 / (V + e ** 2 * shape)[core]) / max(core.sum() - n, 1)) for e in (psf_err, max(psf_err, PSF_ERR_MAX))]
    out.update(amp=amp, cov=cov[1], cov_stat=cov[0], chi2dof=chi2[0], chi2dof_max=chi2[1],
               pixel_shift=float(np.abs(moved).max() / np.sqrt(cov[2][0, 0])), n_pix=int(good.sum()),
               model=[a * m for a, m in zip(amp, models)])
    return out


def _aperture_ratio(d, f, x, y, gain, radius=AP_RADIUS):
    """Light inside `radius` pixels over what the fitted PSF holds there, and its error (pixel, sky and source noise): 1 where the
    PSF model has the supernova's width.  The other fitted sources and the median sky beyond the stamp are taken off.  nan below
    S/N 5, with a masked pixel in the aperture, or without 100 sky pixels."""
    from .imphot import ellipse_weights
    amp, err = f["amp"][0], np.sqrt(f["cov_stat"][0, 0])
    if not amp > 5 * err:
        return np.nan, np.nan
    yy, xx = np.mgrid[:d.shape[0], :d.shape[1]]
    r = np.hypot(xx - x, yy - y)
    D = d - sum(f["model"][1:], np.zeros(d.shape))
    far = (r > 13.0) & np.isfinite(D)
    w = ellipse_weights(d.shape, x, y, radius, sub=9)
    if far.sum() < 100 or not np.isfinite(D[w > 0]).all():
        return np.nan, np.nan
    D = np.where(w > 0, D - np.median(D[far]), 0.0)
    held, light = float(np.sum(w * f["model"][0])), float(np.sum(w * D))
    var = f["sigma_pix"] ** 2 * (np.sum(w ** 2) + w.sum() ** 2 * np.pi / 2 / far.sum()) + (max(light, 0.0) / gain if gain else 0.0)
    return light / held, float(np.sqrt(var)) / held


def _magzp(header):
    """Header MAGZP, or nan where it is missing or a placeholder (-999)."""
    z = float(header.get("MAGZP", np.nan))
    return z if 0 < z < 100 else np.nan


def psf_flux(data, header, psf, ra, dec, others=(), zp=30.0, sigma=None, gain=None, poisson=True, edges=True, fill=True,
             joint_within=16.0, max_chi2=3.0, max_masked=0.2, psf_err=PSF_ERR, order=5, wcs=None):
    """Fixed-position PSF flux at (ra, dec) on a difference cut-out, on zero point zp (flux = DN x 10^(0.4 (zp - MAGZP))).

    others: (ra, dec) of other sources (the real SN when measuring a site near it) fitted jointly when within joint_within
    pixels; without it a site 3" from the SN picks up 4-13 % of the SN's flux.  gain: e-/DN, default the header GAIN.
    edges, fill: mask_edges switches (edges=False masks nothing; fill=False masks only regions that touch the border).
    psf_err, order: see fit_psf and placed (psf_err=0, order=3: as in version 0.8.0).
    wcs: the astropy WCS of header, if you measure several positions on one image (it is most of the time of a call).
    Returns dict(flux, flux_err, flux_err_stat, flux_dn, err_dn, chi2dof, masked, x, y, sigma_pix, gain, magzp, zp, quality,
    usable, ap_ratio, ap_ratio_err, others_flux).  flux_err holds the PSF-model error, flux_err_stat only pixel and source noise.
    quality: '' or reasons: 'off image', 'no MAGZP', 'noise' (too few pixels, invalid noise or gain), 'masked' (> max_masked of the PSF weight on
    NaN pixels), 'degenerate' (unresolved joint fit), 'bad pixel' (one pixel moves the flux by more than 5 errors: a cosmic ray on the source), 'chi2' (> max_chi2, DR2's
    outlier flag).  Select rows by usable, not by quality == '': 'chi2' alone is a warning.  usable is False for the other
    reasons, and for 'chi2' only if a PSF model wrong by 10 % (PSF_ERR_MAX) does not explain the misfit: a second source 3 pixels
    away does that (chi2 4-10 at S/N 6 in one DR2 SN), good epochs of a bright supernova do not (chi2 3-13 in 6 of 32).
    What still passes as usable (SYNTHETIC): at S/N 100 a bad pixel that adds 10 % or a second source 1.5 pixels away that adds
    15 %; at S/N 20 up to 30 and 40 %.
    ap_ratio: light inside 7 pixels over the light of the fitted PSF there (_aperture_ratio); flux x ap_ratio is the aperture flux.
    """
    out = dict(flux=np.nan, flux_err=np.nan, flux_dn=np.nan, err_dn=np.nan, chi2dof=np.nan, masked=np.nan, x=np.nan, y=np.nan,
               sigma_pix=np.nan, gain=np.nan, magzp=np.nan, zp=zp, quality="", others_flux=[], flux_err_stat=np.nan, usable=False,
               ap_ratio=np.nan, ap_ratio_err=np.nan)
    d = mask_edges(data, fill=fill) if edges else floats(data)
    wcs = _wcs(header) if wcs is None else wcs
    x, y = pixel(wcs, ra, dec)
    g = float(header.get("GAIN", 6.2)) if gain is None else float(gain)
    oxy = []
    for r_, d_ in others:
        xo, yo = pixel(wcs, r_, d_)
        if np.hypot(xo - x, yo - y) < joint_within:
            oxy.append((xo, yo))
    out.update(x=x, y=y, gain=g)
    f = fit_psf(d, psf, (x, y), oxy, sigma, g, poisson, psf_err, order)
    if f is None:
        out["quality"] = "off image" if placed(psf, x, y, d.shape, order) is None else "noise"
        return out
    mz = _magzp(header)
    if not np.isfinite(mz):
        out["quality"] = "no MAGZP"
        return out
    k = 10 ** (0.4 * (zp - mz))
    e = np.sqrt(np.diag(f["cov"]))
    q = [w for w, bad in (("masked", f["masked"] > max_masked), ("bad pixel", f["pixel_shift"] > PIXEL_SHIFT_MAX),
                          ("chi2", f["chi2dof"] > max_chi2)) if bad]
    if not q and f["model"] is None:
        q.append("degenerate")
    out.update(flux=f["amp"][0] * k, flux_err=e[0] * k, flux_dn=f["amp"][0], err_dn=e[0], chi2dof=f["chi2dof"], masked=f["masked"],
               sigma_pix=f["sigma_pix"], magzp=mz, quality=";".join(q),
               others_flux=[(a * k, s * k) for a, s in zip(f["amp"][1:], e[1:])], flux_err_stat=np.sqrt(f["cov_stat"][0, 0]) * k)
    out["usable"] = bool(not {"masked", "bad pixel"} & set(q) and np.isfinite(out["flux"]) and 0 < out["flux_err"] < np.inf
                         and f["chi2dof_max"] <= max_chi2)
    if np.isfinite(out["flux"]):
        out["ap_ratio"], out["ap_ratio_err"] = _aperture_ratio(d, f, x, y, g)
    return out


def centroid(images, ra, dec, half_arcsec=1.6, step_arcsec=0.1, fine_arcsec=0.02, min_snr=10.0, min_images=3, order=5):
    """Best point-source position near (ra, dec) on the SN's own difference images: offsets east / north on a grid
    of +-half_arcsec in step_arcsec, then +-6 fine steps, maximising sum_e (sum P D)^2 / (sum P^2 sigma_e^2) over images whose
    PSF S/N at (ra, dec) is >= min_snr.  images: dicts (or tuples) with data, header, psf.

    Returns dict(ok, n, ra, dec, d_east, d_north, offset_arcsec, ratio): ratio = median flux at the given position over flux at
    the best one (what the given position loses).  DR2 header positions sit a median 0.06" from the best
    (1.5 % beyond 0.3", 2 mmag lost on average), DR2 table positions 0.16".
    """
    ims = []
    for im in images:
        D, H, P = (im["data"], im["header"], im["psf"]) if isinstance(im, dict) else im
        D, H = mask_edges(D), _wcs(H)
        x, y = pixel(H, ra, dec)
        f = fit_psf(D, P, (x, y), poisson=False, psf_err=0.0, order=order)
        if f is None or not f["amp"][0] / np.sqrt(f["cov"][0, 0]) >= min_snr:
            continue
        xe, ye = pixel(H, ra + 1 / 3600 / np.cos(np.radians(dec)), dec)
        xn, yn = pixel(H, ra, dec + 1 / 3600)
        ims.append((D, P, f["sigma_pix"], x, y, (xe - x, ye - y), (xn - x, yn - y)))
    if len(ims) < min_images:
        return dict(ok=False, n=len(ims))

    def at(D, P, x, y, E, N, de, dn):
        return placed(P, x + de * E[0] + dn * N[0], y + de * E[1] + dn * N[1], D.shape, order)

    def score(de, dn):
        s = 0.0
        for D, P, sig, x, y, E, N in ims:
            M = at(D, P, x, y, E, N, de, dn)
            if M is None:
                return -np.inf
            g = np.isfinite(D) & (M > 0)
            s += np.sum(M[g] * D[g]) ** 2 / np.sum(M[g] ** 2) / sig ** 2
        return s
    best, bs = (0.0, 0.0), score(0.0, 0.0)
    for step, half in ((step_arcsec, half_arcsec), (fine_arcsec, 6 * fine_arcsec)):
        cx, cy = best
        for de in np.arange(cx - half, cx + half + 1e-9, step):
            for dn in np.arange(cy - half, cy + half + 1e-9, step):
                s = score(de, dn)
                if s > bs:
                    bs, best = s, (de, dn)
    rat = []
    for D, P, sig, x, y, E, N in ims:
        a0 = fit_psf(D, P, (x, y), poisson=False, order=order)["amp"][0]
        a1 = fit_psf(D, P, (x + best[0] * E[0] + best[1] * N[0], y + best[0] * E[1] + best[1] * N[1]), poisson=False, order=order)["amp"][0]
        rat.append(a0 / a1)
    return dict(ok=True, n=len(ims), ra=ra + best[0] / 3600 / np.cos(np.radians(dec)), dec=dec + best[1] / 3600, d_east=best[0], d_north=best[1],
                offset_arcsec=float(np.hypot(*best)), ratio=float(np.median(rat)))


# ------------------------------------------------------------------ light curve
def _spread(t, n):
    """n rows evenly spread in time (all if fewer)."""
    t = t.sort_values("mjd")
    return t if len(t) <= n else t.iloc[np.unique(np.linspace(0, len(t) - 1, n).round().astype(int))]


def _nearest(t, n, lo, hi):
    """n rows nearest in time to the window [lo, hi], alternating before and after while both sides have rows."""
    b, a = t[t.mjd < lo].sort_values("mjd", ascending=False), t[t.mjd > hi].sort_values("mjd")
    nb = min(len(b), max(n - len(a), (n + 1) // 2))
    return pd.concat([b.iloc[:nb], a.iloc[:n - nb]])


def _baseline(f, e, nmin):
    """Inverse-variance mean of baseline fluxes after an iterated 3-sigma clip (as lightcurves.clean_ztf_forced), its error,
    the robust SD of the baseline pulls (nan below 5 points) and the number kept."""
    ok = np.isfinite(f) & np.isfinite(e) & (e > 0)
    f, e = f[ok], e[ok]
    if len(f) < nmin:
        return np.nan, np.nan, np.nan, len(f)
    keep = np.ones(len(f), bool)
    for _ in range(10):
        med = np.median(f[keep])
        sd = 1.4826 * np.median(np.abs(f[keep] - med)) or np.median(e)
        new = np.abs(f - med) <= 3 * sd
        if new.sum() < max(nmin, len(f) // 2) or np.array_equal(new, keep):
            break
        keep = new
    w = 1 / e[keep] ** 2
    b = float((w * f[keep]).sum() / w.sum())
    pull = (f[keep] - b) / e[keep]
    k = 1.4826 * float(np.median(np.abs(pull - np.median(pull)))) if keep.sum() >= 5 else np.nan
    return b, float(np.sqrt(1 / w.sum())), k, int(keep.sum())


def _seeing_check(t, min_snr=50.0, min_n=8):
    """Per band: does the aperture-to-PSF flux ratio of the bright epochs depend on seeing?  A straight line through ap_ratio with
    weights 1 / (ap_ratio_err^2 + 0.01^2); slope error from the scatter about it.  change: slope x (90 % - 10 % quantile of the
    seeing).  depends: |slope| > 3 errors and |change| > 0.01.  A constant ratio other than 1 is not flagged (part of the zero point).
    False alarms (SYNTHETIC, a ratio that scatters by 2-3 % but does not depend on seeing): 2 % at 8 epochs, 0.5 % at 25."""
    out = {}
    for b, x in t[~t.is_baseline & t.usable].groupby("band"):
        x = x[(x.flux_raw > min_snr * x.flux_err_stat) & np.isfinite(x.ap_ratio) & np.isfinite(x.seeing.astype(float))]
        if len(x) < min_n:
            out[b] = dict(n=len(x), depends=None)
            continue
        z, y, w = x.seeing.to_numpy(float), x.ap_ratio.to_numpy(float), 1 / (x.ap_ratio_err.to_numpy(float) ** 2 + 0.01 ** 2)
        zc, ym = z - np.average(z, weights=w), np.average(y, weights=w)
        sxx = np.sum(w * zc ** 2)
        k = np.sum(w * zc * y) / sxx if sxx > 0 else np.nan
        e = np.sqrt(max(np.sum(w * (y - ym - k * zc) ** 2) / (len(x) - 2), 1.0) / sxx) if sxx > 0 else np.nan
        ch = k * float(np.subtract(*np.quantile(z, [0.9, 0.1])))
        out[b] = dict(n=len(x), ratio=float(ym), slope=float(k), slope_err=float(e), change=float(ch),
                      depends=bool(abs(k) > 3 * e and abs(ch) > 0.01) if np.isfinite(e) else None)
    return out


def _repeat_check(t, keys, gap=0.2, min_snr=25.0):
    """Per band: rms pull (difference over its quoted error) and rms relative difference / sqrt 2 of consecutive epochs of one
    group less than gap days apart, both above min_snr.  The only test of the quoted errors at maximum: err_scale rests on faint epochs."""
    rows = []
    x = t[~t.is_baseline & t.usable & (t.flux_raw > min_snr * t.flux_err_stat)]
    for k, g in x.sort_values("mjd").groupby(keys):
        d = np.diff(g.mjd) < gap
        f, e = g.flux_raw.to_numpy(float), g.flux_err.to_numpy(float)
        rows += [dict(band=BAND[k[-1]], pull=p, rel=r) for p, r, near in zip(np.diff(f) / np.hypot(e[1:], e[:-1]), 2 * np.diff(f) / (f[1:] + f[:-1]), d) if near]
    r = pd.DataFrame(rows, columns=["band", "pull", "rel"])
    return {b: dict(n=len(v), pull_rms=float(np.sqrt(np.mean(v.pull ** 2))), scatter=float(np.sqrt(np.mean(v.rel ** 2) / 2))) for b, v in r.groupby("band")}


def light_curve(ra, dec, sn_window, start=None, end=None, bands="gr", group="all", max_epochs=None, n_baseline=20, pick="nearest",
                min_baseline=3, size_pix=41, zp=30.0, others=(), rescale=True, min_rescale=15, max_files=150, with_references=True,
                verbose=True, images=None, psf_err=PSF_ERR, order=5, **quality):
    """Forced PSF photometry of a source at (ra, dec) on every good ZTF difference image, in the column layout of
    sncandler.lightcurves (mjd, band ztfg/ztfr/ztfi, flux, flux_err, zp, plus quality and usable).

    The table also holds rows that no fit may see (missing files, masked pixels, groups without a baseline) and the baseline
    epochs.  Give a fit t[t.usable & ~t.is_baseline]; quality says why a row is not usable.  Do not select quality == '':
    'chi2' alone is a warning that good epochs of a bright supernova carry (psf_flux).

    sn_window: (first, last) MJD that may hold SN light.  Measured: usable epochs between start and end (default sn_window),
    at most max_epochs in total, spread evenly in time within each band.  Baseline: up to n_baseline usable epochs per field / CCD / quadrant /
    filter outside sn_window, excluding epochs selected above, the nearest in time on both sides (pick='nearest'), or evenly over all years ('spread': the
    level can drift, e.g. yearly medians -225 to +713 counts in one DR2 SN, and 8 spread epochs put one of 6 DR2 SNe 9 %
    low).  Their clipped inverse-variance mean is subtracted from that group (column baseline; its error baseline_err is
    common to the group and NOT added to flux_err).  Keep baseline_err and the group columns when passing the selected
    rows to lightcurves.fit_salt or nightly.  Groups with fewer than min_baseline baseline points keep flux
    unsubtracted, with quality 'no baseline' and usable False.  err_scale: robust SD of a group's baseline pulls (DR2's e_scale); with
    rescale, flux_err_stat and baseline_err are multiplied by it when it exceeds 1 and rests on >= min_rescale points (8 points
    read 0.26-1.56 in 12 groups where DR2's 100+ read about 1).  flux_err = flux_err_stat and the PSF-model error (psf_err,
    fit_psf) in quadrature.  group='main': only the field / CCD / quadrant with most epochs.  DR2 counts its SN range
    as t0 - 100 ... t0 + 450 d (observer frame).
    ap_ratio, ap_ratio_err: light in a 7-pixel aperture over the fitted PSF's light there, per epoch.  A UserWarning says when it
    depends on seeing at S/N > 50 (report 'seeing_check'): then the PSF fluxes of sharp and soft images are probably not on one scale
    (r band of SN 2021hpr: median ratio 0.972 below 1.6", 1.011 above 1.8").  Nothing is corrected; flux_raw x ap_ratio is the
    aperture flux.  report 'repeats': same-night repeats against the quoted errors.
    others: positions fitted jointly.  psf_err, order: fit_psf, placed.  quality keywords go to epochs().  images: a list to
    which each measured cut-out is appended as dict(data, header, psf, epoch) for centroid() or recover().

    Downloads: 2 files per epoch (cut-out and PSF), one at a time.  Before fetching, the number of files not yet cached and
    the time at 0.2-1.2 files/s are printed; more than max_files raises RuntimeError (raise max_files on purpose).  A dead
    service raises query.SourceDown: run again, finished files come from the cache.  A missing file gives quality 'no image'.
    Returns the table; .attrs['report'] holds files fetched, groups, reference depth and dates, seeing_check, repeats.
    """
    lo, hi = sn_window
    start, end = lo if start is None else start, hi if end is None else end
    if not (lo <= hi and start <= end):
        raise ValueError("sn_window and the measurement window must each be in increasing MJD order")
    if group not in ("all", "main") or pick not in ("nearest", "spread"):
        raise ValueError("use group='all' or 'main' and pick='nearest' or 'spread'")
    budgets = (n_baseline, min_baseline) if max_epochs is None else (n_baseline, min_baseline, max_epochs)
    if any(not isinstance(n, (int, np.integer)) or n < 0 for n in budgets) or min_baseline < 1:
        raise ValueError("epoch budgets must be nonnegative integers and min_baseline at least one")
    E = epochs(ra, dec, bands=bands, **quality)
    ok = E[E.quality == ""].copy()
    sn = ok[(ok.mjd >= start) & (ok.mjd <= end)]
    if group == "main" and len(sn):
        k = sn.groupby(["field", "ccdid", "qid"]).size().idxmax()
        sn = sn[(sn.field == k[0]) & (sn.ccdid == k[1]) & (sn.qid == k[2])]
    if max_epochs is not None and len(sn) > max_epochs:
        n_b = sn.band.value_counts()
        # Reserve one per band when possible. Allocate the remaining places by largest remainder.
        counts = n_b.to_numpy()
        slots = (np.arange(len(counts)) < max_epochs).astype(int)
        if max_epochs > len(counts):
            share = (max_epochs - len(counts)) * (counts - 1) / (len(sn) - len(counts))
            slots += share.astype(int)
            slots[np.argsort(-(share % 1), kind="stable")[:max_epochs - slots.sum()]] += 1
        sn = pd.concat([_spread(sn[sn.band == b], n) for b, n in zip(n_b.index, slots)])
    keys = ["field", "ccdid", "qid", "filtercode"]
    gk = set(map(tuple, sn[keys].to_numpy().tolist()))
    out_win = ok[((ok.mjd < lo) | (ok.mjd > hi)) & ~ok.index.isin(sn.index)
                 & np.array([tuple(r) in gk for r in ok[keys].to_numpy().tolist()], bool)]
    choose = (lambda x: _spread(x, n_baseline)) if pick == "spread" else (lambda x: _nearest(x, n_baseline, lo, hi))
    base = pd.concat([choose(x) for _, x in out_win.groupby(keys)]) if len(out_win) else out_win
    todo = pd.concat([sn.assign(is_baseline=False), base.assign(is_baseline=True)]).sort_values("mjd").reset_index(drop=True)
    if not len(todo):
        t = pd.DataFrame(columns=["mjd", "band", "flux", "flux_err", "zp", "quality", "usable", "is_baseline"])
        t = t.astype({"usable": bool, "is_baseline": bool})
        t.attrs["report"] = dict(position=(ra, dec), epochs=0, files=0, fetched=0, groups=[], usable=len(ok), listed=len(E))
        return t
    urls = []
    for _, e in todo.iterrows():
        (u, p), (pu, _) = _urls(e, ra, dec, size_pix, "diff")
        urls += [(u, p), (pu, None)]
    new = sum(not _cached(u, p) for u, p in urls)
    if verbose:
        print(f"ztfimg: {len(todo)} epochs ({len(sn)} in the window, {len(base)} baseline), {new} of {len(urls)} files to fetch from IRSA, "
              f"about {new / RATE[1] / 60:.0f}-{new / RATE[0] / 60:.0f} min", file=sys.stderr)
    if new > max_files:
        raise RuntimeError(f"{new} files to download, more than max_files={max_files}: raise max_files on purpose, or cut the epochs")
    refs = references(ra, dec) if with_references else None
    rows, t0, got = [], time.time(), 0
    for i, e in todo.iterrows():
        r = dict(mjd=e.mjd, band=e.band, field=int(e.field), ccdid=int(e.ccdid), qid=int(e.qid), rcid=int(4 * (e.ccdid - 1) + e.qid - 1),
                 filtercode=e.filtercode, filefracday=int(e.filefracday), seeing=e.seeing, maglimit=e.maglimit, is_baseline=bool(e.is_baseline))
        fresh = sum(not _cached(u, p) for u, p in urls[2 * i:2 * i + 2])
        try:
            D, H, P = cutout(e, ra, dec, size_pix, "diff")
        except NoImage as x:
            rows.append(r | dict(flux_raw=np.nan, flux_err=np.nan, flux_err_stat=np.nan, ap_ratio=np.nan, ap_ratio_err=np.nan, quality="no image",
                                 usable=False, note=str(x)[:120]))
            continue
        got += fresh
        if verbose and fresh and got % 20 < 2:
            print(f"ztfimg: {got}/{new} files, {got / max(time.time() - t0, 1e-9):.2f} files/s", file=sys.stderr)
        m = psf_flux(D, H, P, ra, dec, others=others, zp=zp, psf_err=psf_err, order=order)
        if images is not None:
            images.append(dict(data=D, header=H, psf=P, epoch=e.to_dict()))
        rows.append(r | dict(flux_raw=m["flux"], magzp=m["magzp"]) | {c: m[c] for c in (
            "flux_err", "flux_err_stat", "chi2dof", "masked", "x", "y", "ap_ratio", "ap_ratio_err", "quality", "usable")})
    t = pd.DataFrame(rows)
    t["zp"] = zp
    t["flux"], t["baseline"], t["baseline_err"], t["err_scale"] = t.flux_raw, np.nan, np.nan, np.nan
    rep = dict(position=(ra, dec), epochs=len(todo), files=len(urls), fetched=new, groups=[])
    for k, x in t.groupby(keys):
        b = x[x.is_baseline & x.usable]
        bl, be, ks, nb = _baseline(b.flux_raw.to_numpy(float), b.flux_err.to_numpy(float), min_baseline)
        g = dict(zip(keys, k), n=len(x), n_base=nb, baseline=bl, baseline_err=be, err_scale=ks)
        if refs is not None:
            rr = refs[(refs.field == k[0]) & (refs.ccdid == k[1]) & (refs.qid == k[2]) & (refs.filtercode == k[3])]
            if len(rr):
                first, last = float(rr.start_mjd.iloc[0]), float(rr.end_mjd.iloc[0])
                g.update(ref_nframes=int(rr.nframes.iloc[0]) if pd.notna(rr.nframes.iloc[0]) else None,
                         ref_maglimit=float(rr.maglimit.iloc[0]), ref_start=first, ref_end=last,
                         ref_holds_sn=bool(first <= hi and last >= lo) if np.isfinite([first, last]).all() and first <= last else None)
        rep["groups"].append(g)
        if not np.isfinite(bl):
            t.loc[x.index, "quality"] = [";".join(filter(None, (q, "no baseline"))) for q in x.quality]
            t.loc[x.index, "usable"] = False
            continue
        s = max(ks, 1.0) if rescale and np.isfinite(ks) and nb >= min_rescale else 1.0
        t.loc[x.index, ["flux", "baseline", "baseline_err", "err_scale"]] = np.column_stack(
            [x.flux_raw - bl, np.full(len(x), bl), np.full(len(x), be * s), np.full(len(x), ks)])
        g["baseline_err"] = be * s
        # the baseline scatter measures pixel noise and host residuals, not the PSF-model error: that part is not scaled
        t.loc[x.index, "flux_err"] = np.sqrt((s ** 2 - 1) * x.flux_err_stat ** 2 + x.flux_err ** 2)
        t.loc[x.index, "flux_err_stat"] = s * x.flux_err_stat
    rep["seeing_check"], rep["repeats"] = _seeing_check(t), _repeat_check(t, keys)
    for b, c in rep["seeing_check"].items():
        if c["depends"]:
            warnings.warn(f"ztfimg: in {b} the aperture-to-PSF flux ratio changes by {c['change']:+.3f} between sharp and soft images "
                          f"({c['slope']:+.3f} +- {c['slope_err']:.3f} per arcsec, {c['n']} epochs): PSF fluxes of sharp and soft images may not be on "
                          "one scale, or host light left in the difference image lies in the aperture; see ap_ratio", stacklevel=2)
    lead = ["mjd", "band", "flux", "flux_err", "zp", "quality", "usable", "is_baseline"]
    t = t[lead + [c for c in t if c not in lead]]
    t.attrs["report"] = rep
    return t


# ------------------------------------------------------------------ fake supernovae (SYNTHETIC)
def inject(data, psf, x, y, flux, gain=None, rng=None, order=5, psf_oversample=1, psf_has_pixel=True):
    """SYNTHETIC: data + flux x PSF centred at pixel (x, y), plus the source's Poisson noise in the Gaussian approximation
    (variance flux P / gain, DN^2; none if gain or rng is None).  flux in DN of this image.  The PSF is the one the fit uses
    (spline-shifted stamp): injection and measurement share it, so a wrong PSF model or shift is NOT tested here (ap_ratio of
    psf_flux does that on a bright source).  psf_oversample, psf_has_pixel: see placed."""
    m = placed(psf, x, y, np.shape(data), order, psf_oversample, psf_has_pixel)
    if m is None:
        raise ValueError("injection footprint leaves the image")
    src = flux * m
    if gain is None or rng is None:
        return floats(data) + src
    noise = rng.normal(0, 1, np.shape(data)) * np.sqrt(np.clip(src, 0, None) / gain)
    return floats(data) + src + np.where(m > 0, noise, 0.0)


def recover(images, sites, fluxes, rng=None, zp=30.0, others=(), keep=("mjd", "band", "filefracday", "field", "ccdid", "qid", "seeing"),
            order=5):
    """SYNTHETIC: inject point sources of each flux (on zero point zp) at each site of each image and measure them with psf_flux.

    images: dicts with data, header, psf (and optionally epoch: a row of epochs() whose `keep` fields are copied); use
    epochs without the real SN, or pass the SN in others.  sites: DataFrame with ra, dec and any columns to carry (e.g.
    host_sb from host_light, d_host in arcsec, kind 'blank' / 'host').  rng: numpy Generator for the Poisson draws.
    Returns one row per image x site x flux: flux_inj, flux_0 (measured with nothing injected: the image's own residual at the
    site), flux_rec, ratio = (flux_rec - flux_0) / flux_inj (the estimator's response), ratio_raw = flux_rec / flux_inj (what a
    light curve without a baseline would read), pull = (flux_rec - flux_inj) / flux_err (image noise, host residual and the
    source's noise against the quoted error), quality, usable.  Zero-flux injections keep their pulls and have undefined
    ratios (NaN).  Column SYNTHETIC.
    The error here leaves out the PSF-model term (psf_err=0): the fake has exactly the PSF of the fit, so the pulls test the
    pixel and source noise only.  The error of a real source is larger (fit_psf).
    """
    rng = np.random.default_rng() if rng is None else rng
    rows = []
    for im in images:
        D, H, P = im["data"], im["header"], im["psf"]
        meta = {k: im.get("epoch", {}).get(k) for k in keep if k in im.get("epoch", {})}
        g = float(H.get("GAIN", 6.2))
        k = 10 ** (0.4 * (zp - _magzp(H)))
        w, clean = _wcs(H), mask_edges(D)
        for _, s in sites.iterrows():
            m0 = psf_flux(D, H, P, s.ra, s.dec, others=others, zp=zp, psf_err=0.0, order=order, wcs=w)
            base = meta | {c: s[c] for c in sites.columns} | dict(flux_0=m0["flux"], chi2_0=m0["chi2dof"])
            if m0["quality"] == "off image" or not np.isfinite(k):
                continue
            for f in np.atleast_1d(fluxes):
                Dj = inject(clean, P, m0["x"], m0["y"], f / k, g, rng, order)
                m1 = psf_flux(Dj, H, P, s.ra, s.dec, others=others, zp=zp, edges=False, psf_err=0.0, order=order, wcs=w)
                rows.append(base | dict(flux_inj=float(f), flux_rec=m1["flux"], flux_err=m1["flux_err"], chi2dof=m1["chi2dof"],
                                        masked=m1["masked"], quality=m1["quality"], usable=m1["usable"],
                                        ratio=(m1["flux"] - m0["flux"]) / f if f else np.nan, ratio_raw=m1["flux"] / f if f else np.nan,
                                        pull=(m1["flux"] - f) / m1["flux_err"] if m1["flux_err"] > 0 else np.nan))
    t = pd.DataFrame(rows)
    t["SYNTHETIC"] = True
    t.attrs["SYNTHETIC"] = True
    return t


def bias_table(rec, by="flux_inj", bins=None, good_only=True):
    """SYNTHETIC summary of recover(): per bin of `by` (or per value when bins is None): n, mean ratio and its error, median
    ratio, median ratio_raw, robust SD of the pulls (1 = errors right), median flux_0 over flux_inj (additive residual).
    good_only: rows with an empty quality.  An empty table when nothing was measured."""
    cols = [by, "n", "ratio_mean", "ratio_err", "ratio_median", "ratio_raw_median", "pull_rsd", "flux0_over_inj"]
    if not len(rec):
        return pd.DataFrame(columns=cols + ["SYNTHETIC"])
    r = rec[rec.quality == ""] if good_only else rec
    key = pd.cut(r[by], bins) if bins is not None else r[by]
    out = []
    for k, x in r.groupby(key, observed=True):
        p = x.pull.to_numpy(float)
        y = x[x.flux_inj != 0]
        n = y.ratio.count()
        out.append({by: k, "n": len(x), "ratio_mean": y.ratio.mean(), "ratio_err": y.ratio.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan,
                    "ratio_median": y.ratio.median(), "ratio_raw_median": y.ratio_raw.median(),
                    "pull_rsd": 1.4826 * float(np.median(np.abs(p - np.median(p)))), "flux0_over_inj": (y.flux_0 / y.flux_inj).median()})
    t = pd.DataFrame(out, columns=cols)
    t["SYNTHETIC"] = True
    return t


def host_light(ref, header, ra, dec, fwhm_arcsec=2.0, sky=None):
    """Host light at (ra, dec) on a reference cut-out (cutout(kind='ref')): dict(flux_nmgy, sb, sky).

    flux_nmgy: least-squares amplitude of a unit-sum Gaussian of FWHM fwhm_arcsec,
    AB nanomaggies through the reference MAGZP.  sb: surface brightness of the Gaussian-weighted mean pixel, mag/arcsec^2 on
    that ZP (nan where not positive).  sky: DN, or 'border' (3-sigma-clipped border median; biased high where
    the host fills the cut-out), default the header GLOBMED (median of the whole reference quadrant: reference images keep
    their sky), else 'border'.  No Milky Way extinction correction.
    """
    R = floats(ref)
    if sky is None:
        sky = float(header["GLOBMED"]) if "GLOBMED" in header else "border"
    if isinstance(sky, str):
        b = np.concatenate([R[:2].ravel(), R[-2:].ravel(), R[:, :2].ravel(), R[:, -2:].ravel()])
        b = b[np.isfinite(b)]
        for _ in range(3):
            if not len(b):
                break
            m, s = np.median(b), 1.4826 * np.median(np.abs(b - np.median(b)))
            if s == 0:
                break
            b = b[np.abs(b - m) < 3 * s]
        sky = float(np.median(b)) if len(b) else np.nan
    from astropy.wcs import WCS
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ps = float(np.sqrt(abs(np.linalg.det(WCS(header).celestial.pixel_scale_matrix))) * 3600)
    x, y = pixel(header, ra, dec)
    s = fwhm_arcsec / ps / 2.3548
    yy, xx = np.mgrid[:R.shape[0], :R.shape[1]]
    G = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s))
    G[np.hypot(xx - x, yy - y) > 4 * s] = 0
    g = (G > 0) & np.isfinite(R)
    zpm = _magzp(header)
    if not g.any() or not np.isfinite(zpm):
        return dict(flux_nmgy=np.nan, sb=np.nan, sky=sky)
    G /= G.sum()
    a = np.sum(G[g] * (R[g] - sky)) / np.sum(G[g] ** 2)
    mean = np.sum(G[g] * (R[g] - sky)) / np.sum(G[g])
    return dict(flux_nmgy=float(a * 10 ** (-0.4 * (zpm - 22.5))), sb=float(zpm - 2.5 * np.log10(mean / ps ** 2)) if mean > 0 else np.nan, sky=sky)


def blank_sites(ref, header, n=4, avoid=(), min_sep_arcsec=6.0, margin_pix=14, nsig=1.5, clear_arcsec=3.0):
    """Blank-sky positions on a reference cut-out: grid points whose 2"-Gaussian-smoothed reference light stays below nsig x its
    noise within clear_arcsec (no source the deep reference sees), at least min_sep_arcsec from `avoid` (ra, dec) and from each
    other, margin_pix from the border.  Returns DataFrame(ra, dec), at most n rows, ordered from the cut-out centre outwards."""
    from astropy.wcs import WCS
    from scipy.ndimage import gaussian_filter, maximum_filter
    from .sky import separation
    R = floats(ref)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w = WCS(header).celestial
        ps = float(np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix))) * 3600)
    good = np.isfinite(R)
    if n <= 0 or not good.any():
        return pd.DataFrame(columns=["ra", "dec"])
    sm = gaussian_filter(np.where(good, R - np.median(R[good]), 0), 2.0 / ps / 2.3548)
    noise = robust_sigma(sm[good])
    if not np.isfinite(noise):
        return pd.DataFrame(columns=["ra", "dec"])
    hot = maximum_filter(~good | (sm > nsig * noise), size=2 * int(clear_arcsec / ps) + 1)
    yy, xx = np.mgrid[margin_pix:R.shape[0] - margin_pix:2, margin_pix:R.shape[1] - margin_pix:2]
    c = np.array([(x, y) for x, y in zip(xx.ravel(), yy.ravel()) if not hot[y, x]], float)
    if not len(c):
        return pd.DataFrame(columns=["ra", "dec"])
    c = c[np.argsort(np.hypot(c[:, 0] - R.shape[1] / 2, c[:, 1] - R.shape[0] / 2))]
    rd = np.column_stack(w.all_pix2world(c[:, 0], c[:, 1], 0))
    keep = []
    av = [tuple(a) for a in avoid]
    for r_, d_ in rd:
        near = [separation(r_, d_, a, b) for a, b in av + keep]
        if not near or min(near) >= min_sep_arcsec:
            keep.append((float(r_), float(d_)))
        if len(keep) >= n:
            break
    return pd.DataFrame(keep, columns=["ra", "dec"])
