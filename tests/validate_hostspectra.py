"""REAL public spectra through sncandler.hostspectra: what the measurements are worth (network; not part of the offline suite).

Samples (seeded; reference values saved beside them in $VAL_DIR, default ./hostspectra_validation):
A  140 SDSS DR17 galaxies with MPA-JHU DR8 values (SkyServer galSpec*, specObjID % 997 = 211, seed 20261218): line ratios,
   fluxes, Dn4000, HdA, Lick Hb, [MgFe]', EW(Ha), sigma, fibre SFR, class; the three continuum methods on the same spectra.
B  340 galaxies with both an SDSS/BOSS and a DESI DR1 spectrum (Data Lab x1p5 crossmatch, |dz| < 0.0015, random_id < 2,
   seed 20261218): the same quantities from two surveys and apertures (3" or 2" against 1.5"); the error floors of
   combine() are chosen on half A of the pairs and quoted on half B.
C  140 DESI DR1 main/bright galaxies in three random healpix (seed 20261219) against FastSpecFit DR1 v3.0 (per-healpix
   files, put in $VAL_DIR/fsf; the full catalogue is several GB): line fluxes, decrement, Dn4000, sigma.
D  320 MaNGA DR17 galaxies (Pipe3D QCFLAG 0) with an SDSS fibre spectrum (seed 20261218): the fibre against the IFU's
   central values.  D2: 1,200 more of them (seed 20261222), built-in fit only.  Section T calibrates fibre_to_total
   (whole-galaxy SFR, gas metallicity at R_e) on D + D2 half A and quotes half B.
cube  24 MaNGA LOGCUBEs of D galaxies (seed 20261220; 40-210 MB each, put in $VAL_DIR/cubes): reader, a 1.5" radius
   aperture at the SDSS fibre position measured like the fibre, and site() at a position 4" east of the centre.
E  readers on real files: LAMOST DR10, 6dFGS, OzDES (Data Central); the DESI coadd FITS against the SPARCL record.

usage:  python tests/validate_hostspectra.py sample A|B|C|D
        python tests/validate_hostspectra.py download A|B|C|D            (sequential, through the sncandler cache)
        python tests/validate_hostspectra.py measure A|B|C|D TASK NTASK  (one chunk of an array job; pPXF ~60 s a spectrum)
        python tests/validate_hostspectra.py d2 | fsf | cube TASK | readers
        python tests/validate_hostspectra.py report ABCDT                (tables to stdout and $VAL_DIR/out/report_*.csv)
Templates: hostspectra.templates("emiles", download=True) once (13 MB from the pPXF data repository), or $SNCANDLER_TEMPLATES.
Statistics: median offset, NMAD, outlier fraction (> 3 NMAD), and the share of |difference| / quoted error below 1 and 2.
"""
import glob, json, os, sys, time, traceback, warnings
from pathlib import Path
import numpy as np, pandas as pd
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sncandler import hostspec as H, hostspectra as HS, query
from sncandler.query import SourceDown
warnings.simplefilter("ignore")
V = os.environ.get("VAL_DIR", "hostspectra_validation").rstrip("/") + "/"
OUT = V + "out"
TPL = os.environ.get("SNCANDLER_TEMPLATES") or "emiles"


# ------------------------------------------------------------------ samples
def sample(which):
    """draw one sample and save its reference rows"""
    if which == "A":
        cols = ("s.specObjID, s.plate, s.mjd, s.fiberID, s.run2d, s.ra, s.dec, s.z, s.zErr, s.snMedian, s.velDisp, s.velDispErr, g.e_bv_sfd, g.v_disp, g.v_disp_err, "
                "l.h_alpha_flux, l.h_alpha_flux_err, l.h_beta_flux, l.h_beta_flux_err, l.nii_6584_flux, l.nii_6584_flux_err, l.oiii_5007_flux, l.oiii_5007_flux_err, "
                "l.sii_6717_flux, l.sii_6717_flux_err, l.sii_6731_flux, l.sii_6731_flux_err, l.h_alpha_eqw, l.h_alpha_eqw_err, l.h_alpha_cont, "
                "i.d4000_n, i.d4000_n_err, i.lick_hd_a, i.lick_hd_a_err, i.lick_hd_a_sub, i.lick_hb, i.lick_hb_err, i.lick_mgb, i.lick_mgb_err, i.lick_fe5270, i.lick_fe5270_err, i.lick_fe5335, i.lick_fe5335_err, "
                "e.bptclass, e.sfr_fib_p16, e.sfr_fib_p50, e.sfr_fib_p84, e.oh_p16, e.oh_p50, e.oh_p84, e.lgm_tot_p50, e.sfr_tot_p50, e.specsfr_tot_p50")
        q = (f"SELECT TOP 3000 {cols} FROM SpecObj s JOIN galSpecLine l ON l.specObjID = s.specObjID JOIN galSpecIndx i ON i.specObjID = s.specObjID "
             "JOIN galSpecExtra e ON e.specObjID = s.specObjID JOIN galSpecInfo g ON g.specObjID = s.specObjID "
             "WHERE s.class = 'GALAXY' AND s.zWarning = 0 AND s.z BETWEEN 0.01 AND 0.3 AND g.reliable = 1 AND (s.specObjID % 997) = 211")
        t = HS._sql(q, "specObjID")
        print(len(t))
        rng = np.random.default_rng(20261218)
        t = t.iloc[np.sort(rng.choice(len(t), 140, replace=False))].reset_index(drop=True)
        t["specObjID"] = t.specObjID.astype("int64").astype(str)
        t.to_csv(V + "A_mpa.csv", index=False); print(t[["z", "snMedian", "bptclass"]].describe(include="all"))
    if which == "B":
        P = pairs()
        rng = np.random.default_rng(20261218)
        t = P.iloc[np.sort(rng.choice(len(P), 340, replace=False))].reset_index(drop=True)
        t.to_csv(V + "B_pairs.csv", index=False); print(t[["z_desi", "snmedian"]].describe(), t.instrument.value_counts())
    if which == "D":
        cols = ("p.plateifu, p.objra, p.objdec, p.log_SFR_Ha, p.e_log_SFR_Ha, p.FoV, p.Re_arc, p.Re_kpc, p.DL, p.log_Mass, p.QCFLAG, p.nsa_redshift, p.nsa_inclination, "
                "p.OH_Pet04_O3N2_Re_fit, p.e_OH_Pet04_O3N2_Re_fit, p.OH_Pet04_O3N2_alpha_fit, p.OH_Pet04_N2_lin_Re_fit, p.e_OH_Pet04_N2_lin_Re_fit, p.OH_O3N2_cen, p.e_OH_O3N2_cen, "
                "p.log_NII_Ha_cen, p.e_log_NII_Ha_cen, p.log_OIII_Hb_cen, p.e_log_OIII_Hb_cen, p.Ha_Hb_cen, p.e_Ha_Hb_cen, p.EW_Ha_cen, p.e_EW_Ha_cen, p.F_Ha_cen, p.e_F_Ha_cen, "
                "p.vel_disp_ssp_cen, p.D4000_Re_fit1, p.Hd_Re_fit, p.Age_LW_Re_fit, p.ZH_LW_Re_fit, p.log_SFR_SF, p.log_SFR_D_C, p.g_r_color, p.u_g_color, "
                "d.ifudesignsize, d.rfwhm, d.nsa_elpetro_flux_r, d.nsa_elpetro_th50_r, d.nsa_elpetro_ba, d.nsa_sersic_flux_r, d.drp3qual, "
                "s.specObjID, s.plate, s.mjd, s.fiberID, s.run2d, s.ra, s.dec, s.z, s.snMedian, s.velDisp, ph.fiberMag_r, ph.cModelMag_r, ph.petroMag_r, ph.modelMag_r, "
                "ph.fiberMag_g, ph.cModelMag_g, ph.petroR50_r, ph.extinction_r")
        q = (f"SELECT {cols} FROM mangaPipe3D p JOIN mangaDrpAll d ON d.plateifu = p.plateifu "
             "CROSS APPLY dbo.fGetNearbySpecObjEq(p.objra, p.objdec, 0.03) n JOIN SpecObj s ON s.specObjID = n.specObjID JOIN PhotoObj ph ON ph.objID = s.bestObjID "
             "WHERE s.class = 'GALAXY' AND s.zWarning = 0 AND s.sciencePrimary = 1 AND s.run2d = '26' AND p.QCFLAG = 0")
        t = HS._sql(q, "plateifu")
        print(len(t))
        t = t.drop_duplicates("plateifu")
        t.to_csv(V + "D_manga_all.csv", index=False)
        rng = np.random.default_rng(20261218)
        t = t.iloc[np.sort(rng.choice(len(t), min(320, len(t)), replace=False))].reset_index(drop=True)
        t["specObjID"] = t.specObjID.astype("int64").astype(str)
        t.to_csv(V + "D_manga.csv", index=False); print(t[["z", "snMedian", "Re_arc", "FoV"]].describe())
        out = []                                            # MPA-JHU total SFR of the same galaxies (a second, non-independent reference)
        for k in range(0, len(t), 60):
            ids = ",".join(t.specObjID.iloc[k:k + 60])
            out.append(HS._sql(f"SELECT CAST(specObjID AS VARCHAR(20)) AS sid, sfr_tot_p50, sfr_fib_p50, bptclass, lgm_tot_p50 FROM galSpecExtra WHERE specObjID IN ({ids})", "sid"))
        pd.concat(out, ignore_index=True).to_csv(V + "D_mpa.csv", index=False)
    if which == "C":
        P = pairs()
        hp = sorted(set(P.loc[(P.survey == "main") & (P.program == "bright"), "healpix"]))
        rng = np.random.default_rng(20261219)
        pick = [int(x) for x in rng.choice(hp, 3, replace=False)]
        print("healpix", pick)
        t = query.tap("noirlab", "SELECT targetid, mean_fiber_ra AS ra, mean_fiber_dec AS dec, z, zerr, healpix, survey, program, random_id FROM desi_dr1.zpix WHERE "
                      f"healpix IN ({','.join(map(str, pick))}) AND survey = 'main' AND program = 'bright' AND zcat_primary = 't' AND zwarn = 0 AND spectype = 'GALAXY' AND z > 0.005 AND z < 0.33", "targetid", timeout=300)
        print(len(t), t.healpix.value_counts().to_dict())
        t = t.iloc[np.sort(rng.choice(len(t), 140, replace=False))].reset_index(drop=True)
        t["targetid"] = t.targetid.astype("int64").astype(str)
        ids = ",".join(t.targetid)
        em = query.tap("noirlab", f"SELECT * FROM desi_dr1.emfit WHERE targetid IN ({ids})", "z", timeout=300)
        sm = query.tap("noirlab", f"SELECT * FROM desi_dr1.stellar_mass_emline WHERE targetid IN ({ids})", "z", timeout=300)
        em.to_csv(V + "C_emfit.csv", index=False); sm.to_csv(V + "C_smemline.csv", index=False)
        t.to_csv(V + "C_desi.csv", index=False); print(len(em), len(sm)); print(list(em.columns)[:80]); print(list(sm.columns)[:80])



def pairs():
    """every DESI DR1 / SDSS DR17 pair of one galaxy with random_id < 2 (about 7,000), from the Data Lab crossmatch table"""
    f = V + "pairs_desi_sdss.csv"
    if os.path.exists(f):
        return pd.read_csv(f)
    q = ("SELECT d.targetid, d.random_id, d.mean_fiber_ra AS ra, d.mean_fiber_dec AS dec, d.z AS z_desi, d.zerr AS zerr_desi, d.survey, d.program, d.healpix, x.distance, "
         "s.specobjid, s.plate, s.mjd, s.fiberid, s.run2d, s.z AS z_sdss, s.zerr AS zerr_sdss, s.snmedian, s.instrument "
         "FROM desi_dr1.x1p5__zpix__sdss_dr17__specobj AS x JOIN desi_dr1.zpix AS d ON d.id = x.id1 JOIN sdss_dr17.specobj AS s ON s.specobjid = x.id2 "
         "WHERE d.zcat_primary = 't' AND d.zwarn = 0 AND d.spectype = 'GALAXY' AND s.zwarning = 0 AND s.class = 'GALAXY' AND s.scienceprimary = 1 "
         "AND d.z < 0.33 AND d.z > 0.005 AND d.z - s.z BETWEEN -0.0015 AND 0.0015 AND d.random_id < 2.0")
    t = query.tap("noirlab", q, "targetid", timeout=600)
    t.to_csv(f, index=False)
    return t


def ebv_table(which):
    """Milky Way E(B-V) (0.86 x SFD) for the DESI targets of B or C, from the DR1 photometry table"""
    T = pd.read_csv(V + ("B_pairs.csv" if which == "B" else "C_desi.csv"), dtype={"targetid": str})
    out = []
    for k in range(0, len(T), 80):                      # longer IN lists come back as HTTP 400
        ids = ",".join(T.targetid.iloc[k:k + 80])
        out.append(query.tap("noirlab", f"SELECT targetid, ebv FROM desi_dr1.photometry WHERE targetid IN ({ids})", "targetid", timeout=300))
    e = pd.concat(out, ignore_index=True).rename(columns={"targetid": "key"})
    e["ebv_sf11"] = 0.86 * e.ebv
    old = pd.read_csv(V + "ebv.csv") if os.path.exists(V + "ebv.csv") else pd.DataFrame()
    pd.concat([old, e[["key", "ebv", "ebv_sf11"]]]).drop_duplicates("key").to_csv(V + "ebv.csv", index=False)


# ------------------------------------------------------------------ spectra
def sdss_row(p, m, f, run2d):
    boss = str(run2d).startswith("v")
    return dict(survey="BOSS" if boss else "SDSS", release="DR17", kind="fibre", id=f"spec-{int(p):04d}-{int(m)}-{int(f):04d}", aperture_arcsec=1.0 if boss else 1.5,
                url=f"/sas/dr17/{'eboss' if boss else 'sdss'}/spectro/redux/{str(run2d).strip()}/spectra/lite/{int(p):04d}/spec-{int(p):04d}-{int(m)}-{int(f):04d}.fits", flux_calibrated=True)


def desi_row(ra, dec, tid, release="DR1"):
    t = HS._sparcl_find(ra, dec, 1.5, releases=(f"DESI-{release}",))
    t = t[t.targetid.astype("int64") == int(tid)]
    if not len(t):
        return None
    r = t.sort_values("specprimary", ascending=False).iloc[0]
    return dict(survey="DESI", release=release, kind="fibre", id=r.sparcl_id, url=r.sparcl_id, aperture_arcsec=0.75, flux_calibrated=True)


def download(which):
    rows = []
    if which in ("A", "D"):
        T = pd.read_csv(V + ("A_mpa.csv" if which == "A" else "D_manga.csv"))
        for r in T.itertuples():
            rows.append((str(r.specObjID), sdss_row(r.plate, r.mjd, r.fiberID, r.run2d)))
    if which == "B":
        T = pd.read_csv(V + "B_pairs.csv")
        for r in T.itertuples():
            rows.append((f"{r.targetid}:sdss", sdss_row(r.plate, r.mjd, r.fiberid, r.run2d)))
            rows.append((f"{r.targetid}:desi", ("desi", r.ra, r.dec, r.targetid)))
    if which == "C":
        T = pd.read_csv(V + "C_desi.csv")
        for r in T.itertuples():
            rows.append((f"{r.targetid}:desi", ("desi", r.ra, r.dec, r.targetid)))
    out, t0 = [], time.time()
    for k, (key, row) in enumerate(rows):
        try:
            if isinstance(row, tuple):
                row = desi_row(*row[1:])
                if row is None:
                    out.append(dict(key=key, status="not in SPARCL")); continue
            t = HS.fetch(row)
            out.append(dict(key=key, status="ok", n=len(t), **{k_: v for k_, v in row.items() if k_ in ("survey", "release", "id", "url", "aperture_arcsec")}))
        except (SourceDown, Exception) as e:
            out.append(dict(key=key, status=f"{type(e).__name__}: {str(e)[:150]}"))
        if k % 25 == 0:
            print(k, len(rows), f"{time.time() - t0:.0f}s", out[-1]["status"], flush=True)
    pd.DataFrame(out).to_csv(V + f"{which}_files.csv", index=False)
    print(pd.DataFrame(out).status.value_counts())


def measure(which, task, ntask):
    """pPXF (E-MILES), the built-in NNLS and the local continuum on every spectrum of one chunk"""
    files = pd.read_csv(V + f"{which}_files.csv")
    files = files[files.status == "ok"].reset_index(drop=True)
    METHODS = os.environ.get("METHODS", "ppxf,nnls,local").split(",")      # e.g. nnls,local for a fast pass
    if os.environ.get("ONLY"):                                              # a file of keys to measure (one per line)
        only = set(open(os.environ["ONLY"]).read().split())
        files = files[files.key.astype(str).isin(only)].reset_index(drop=True)
    OFFSET = int(os.environ.get("TASK_OFFSET", "0"))                        # keeps the output names of a second pass apart
    ebv = pd.read_csv(V + "ebv.csv").set_index("key")["ebv_sf11"].to_dict() if os.path.exists(V + "ebv.csv") else {}
    S = {"A": ("A_mpa.csv", "specObjID", "z"), "B": ("B_pairs.csv", "targetid", "z_desi"), "C": ("C_desi.csv", "targetid", "z"), "D": ("D_manga.csv", "specObjID", "z")}[which]
    T = pd.read_csv(V + S[0], dtype={S[1]: str}).set_index(S[1])
    tpl = TPL
    rows = []
    for k, r in files.iterrows():
        if k % ntask != task - 1:
            continue
        key = str(r.key); sid = key.split(":")[0]
        ref = T.loc[sid]
        z = float(ref[S[2]])
        e = ebv.get(sid, np.nan)
        if which == "A":
            e = 0.86 * float(ref.e_bv_sfd)
        elif which == "D":
            e = 0.86 * float(ref.extinction_r) / 2.751
        row = dict(survey=r.survey, release=r.release, kind="fibre", id=r.id, url=r.url, aperture_arcsec=r.aperture_arcsec, flux_calibrated=True)
        try:
            t = HS.fetch(row)
            t.attrs.update(ra=None, dec=None)
            for meth in METHODS:
                t0 = time.time()
                m = HS.measure([t], z=z, ebv_mw=e if np.isfinite(e) else None, method=meth, populations=meth != "local", n_draws=20, templates_file=tpl, seed=k)
                d = m.iloc[0].to_dict()
                d["flags"] = json.dumps(d.get("flags", []))
                d.update(key=key, sid=sid, method=meth, seconds=time.time() - t0)
                rows.append(d)
        except Exception as ex:
            rows.append(dict(key=key, sid=sid, method="error", error=f"{type(ex).__name__}: {ex}"[:300], tb=traceback.format_exc()[-600:]))
        print(k, key, f"{rows[-1].get('seconds', 0):.1f}s", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"{which}_{task + OFFSET:03d}.csv"), index=False)


def d2():
    """D2: 1,200 more MaNGA galaxies with an SDSS fibre (seed 20261222), fetched and measured with the built-in fit only"""
    A = pd.read_csv(V + "D_manga_all.csv"); A["specObjID"] = A.specObjID.astype("int64").astype(str)
    D = pd.read_csv(V + "D_manga.csv", dtype={"specObjID": str})
    pool = A[~A.plateifu.isin(D.plateifu)].reset_index(drop=True)
    rng = np.random.default_rng(20261222)
    T = pool.iloc[np.sort(rng.choice(len(pool), 1200, replace=False))].reset_index(drop=True)
    T.to_csv(V + "D2_manga.csv", index=False)
    mp = []
    for k in range(0, len(T), 60):
        ids = ",".join(T.specObjID.iloc[k:k + 60])
        mp.append(HS._sql(f"SELECT CAST(specObjID AS VARCHAR(20)) AS sid, sfr_tot_p50, sfr_fib_p50, bptclass, lgm_tot_p50 FROM galSpecExtra WHERE specObjID IN ({ids})", "sid"))
    old = pd.read_csv(V + "D_mpa.csv", dtype={"sid": str})
    pd.concat([old, pd.concat(mp, ignore_index=True)]).drop_duplicates("sid").to_csv(V + "D_mpa.csv", index=False)
    rows, t0, chunk = [], time.time(), 400
    for k, r in T.iterrows():
        boss = str(r.run2d).startswith("v")
        row = dict(survey="SDSS", release="DR17", kind="fibre", id=f"spec-{int(r.plate):04d}-{int(r.mjd)}-{int(r.fiberID):04d}", aperture_arcsec=1.5, flux_calibrated=True,
                   url=f"/sas/dr17/sdss/spectro/redux/{str(r.run2d).strip()}/spectra/lite/{int(r.plate):04d}/spec-{int(r.plate):04d}-{int(r.mjd)}-{int(r.fiberID):04d}.fits")
        try:
            t = HS.fetch(row)
            m = HS.measure([t], z=float(r.z), ebv_mw=0.86 * float(r.extinction_r) / 2.751, method="nnls", n_draws=20, seed=k).iloc[0].to_dict()
            m["flags"] = json.dumps(m.get("flags", []))
            m.update(key=r.specObjID, sid=r.specObjID, method="nnls")
            rows.append(m)
        except Exception as e:
            rows.append(dict(key=r.specObjID, sid=r.specObjID, method="error", error=f"{type(e).__name__}: {e}"[:300]))
        if k % 50 == 0:
            print(k, f"{time.time() - t0:.0f}s", rows[-1].get("method"), flush=True)
        if (k + 1) % chunk == 0 or k == len(T) - 1:
            pd.DataFrame(rows).to_csv(os.path.join(OUT, f"D_{400 + k // chunk:03d}.csv"), index=False)
            rows = []


def fsf():
    """rows of the FastSpecFit per-healpix files in $VAL_DIR/fsf for the C targets -> C_fsf.csv"""
    C = pd.read_csv(V + "C_desi.csv")
    keep = set(C.targetid.astype("int64"))
    out = []
    for f in sorted(glob.glob(V + "fsf/fastspec-*.fits.gz")):
        with fits.open(f, memmap=False) as h:
            print(f, [x.name for x in h])
            sp, me = h["FASTSPEC"].data, h["METADATA"].data
            m = np.isin(sp["TARGETID"], list(keep))
            cols = [c for c in sp.columns.names if c == "TARGETID" or any(c.startswith(p) for p in (
                "HALPHA_", "HBETA_", "NII_6584_", "OIII_5007_", "SII_6716_", "SII_6731_", "OII_3726_", "OII_3729_", "DN4000", "VDISP", "AV", "AGE", "ZZSUN", "LOGMSTAR", "SFR", "RCHI2", "APERCORR", "Z", "HDELTA_", "HGAMMA_"))]
            d = pd.DataFrame({c: np.asarray(sp[c][m]).astype(float) if c != "TARGETID" else np.asarray(sp[c][m]).astype("int64") for c in cols if np.ndim(sp[c]) == 1})
            mc = [c for c in ("TARGETID", "SURVEY", "PROGRAM", "HEALPIX", "Z", "ZWARN", "SPECTYPE", "EBV", "FIBERFLUX_R", "FLUX_R", "FLUX_G", "FIBERFLUX_G") if c in me.columns.names]
            md = pd.DataFrame({c: np.asarray(me[c][m]).astype(str) if me[c].dtype.kind in "SU" else np.asarray(me[c][m]).astype(np.asarray(me[c][m]).dtype.newbyteorder("="))  for c in mc})
            ph = h["SPECPHOT"].data
            pc = [c for c in ("TARGETID", "RCHI2", "VDISP", "VDISP_IVAR", "TAUV", "TAUV_IVAR", "AGE", "AGE_IVAR", "ZZSUN", "ZZSUN_IVAR", "LOGMSTAR", "LOGMSTAR_IVAR", "SFR", "SFR_IVAR",
                              "DN4000", "DN4000_OBS", "DN4000_IVAR", "DN4000_MODEL", "DN4000_MODEL_IVAR", "SNR_B", "SNR_R")
                  if c in ph.columns.names]
            mp = np.isin(ph["TARGETID"], list(keep))
            d = d.merge(pd.DataFrame({c: np.asarray(ph[c][mp]).astype("int64" if c == "TARGETID" else float) for c in pc}), on="TARGETID", suffixes=("", "_SP"))
            d = d.merge(md.rename(columns={"Z": "Z_META"}), on="TARGETID", suffixes=("", "_META"))
            out.append(d)
    t = pd.concat(out, ignore_index=True)
    t.to_csv(V + "C_fsf.csv", index=False)
    print(len(t), "rows of", len(keep), "targets;", t.shape[1], "columns")


def cube(task):
    """one MaNGA cube: reader, a fibre-sized aperture at the SDSS fibre position, site() 4 arcsec east of the centre"""
    D = pd.read_csv(V + "D_cubes.csv").iloc[task - 1]
    p = V + f"cubes/manga-{D.plateifu}-LOGCUBE.fits.gz"
    out = dict(plateifu=D.plateifu)
    try:
        t0 = time.time()
        cube = H.read_cube(p, "MaNGA")
        cube.update(survey="MaNGA", id=D.plateifu)
        hd = cube["header"]
        out.update(read_s=time.time() - t0, nwave=len(cube["wave_vac"]), unit=cube["unit"], bunit=str(hd.get("BUNIT")), fwhm_5000=float(np.interp(5000, cube["wave_vac"], cube["fwhm"])),
                   shape=str(cube["data"].shape), pixscale=float(np.sqrt(abs(np.linalg.det(cube["wcs"].pixel_scale_matrix))) * 3600),
                   hdus=",".join(h.name for h in cube["hdul"]))
        x, y = cube["wcs"].all_world2pix(D.objra, D.objdec, 0)
        out.update(x_obj=float(x), y_obj=float(y))
        ebv = 0.86 * float(D.extinction_r) / 2.751
        fib = H.extract_aperture(cube, float(D.ra), float(D.dec), 1.5)
        fib.attrs.update(survey="MaNGA", id=f"{D.plateifu}:fibre", kind="aperture", aperture_arcsec=1.5, flux_calibrated=True, represents="centre")
        out.update(coverage=fib.attrs["coverage"], completeness=float(np.median(fib["completeness"])), cov_factor=fib.attrs["cov_factor"])
        m = HS.measure([fib], z=float(D.z), ebv_mw=ebv, method="ppxf", templates_file=TPL, n_draws=10)
        r = m.iloc[0].to_dict(); r["flags"] = json.dumps(r["flags"])
        out.update({f"fib_{k}": v for k, v in r.items()})
        sn = (float(D.objra) + 4.0 / 3600 / np.cos(np.radians(D.objdec)), float(D.objdec))
        s = HS.site(cube, sn[0], sn[1], float(D.z), host=(float(D.objra), float(D.objdec)), radius_kpc=1.0, ebv_mw=ebv, method="ppxf", templates_file=TPL, n_draws=10)
        reg = s["registration"] or {}
        out.update(site_radius=s["radius_arcsec"], site_coverage=s["coverage"], reg_status=reg.get("status"), reg_shift=reg.get("shift_as"), reg_rho=reg.get("rho_peak"),
                   site_flags=json.dumps(s["flags"]))
        for k in ("site", "centre"):
            if s[k] is not None:
                d = s[k].to_dict(); d["flags"] = json.dumps(d["flags"])
                out.update({f"{k}_{q}": v for q, v in d.items()})
    except Exception as e:
        out.update(error=f"{type(e).__name__}: {e}"[:300], tb=traceback.format_exc()[-800:])
    out["seconds"] = time.time() - t0
    pd.DataFrame([out]).to_csv(os.path.join(OUT, f"cubes_{task:02d}.csv"), index=False)
    print(out.get("error", "ok"), out["seconds"])


def readers():
    """E: real LAMOST, 6dFGS, OzDES files; the DESI coadd FITS (healpix 17983 in $VAL_DIR/coadd) against SPARCL"""
    D = pd.read_csv(V + "D_manga_all.csv")
    found = {}
    # LAMOST: try bright low-z MaNGA galaxies until one has a LAMOST spectrum
    for r in D.sort_values("z").head(80).itertuples():
        try:
            t = HS._lamost(r.objra, r.objdec, 3.0)
        except Exception as e:
            print("lamost err", e); break
        if len(t):
            found["LAMOST"] = (t.iloc[0], r.z); print("LAMOST at", r.plateifu, t[["id", "note", "z", "snr"]].to_string()); break
    r6 = HS.search(197.4488, -23.3839, surveys=("DataCentral",))
    found["6dFGS"] = (r6[r6.note.str.contains("VR")].iloc[0], 0.009683)
    ro = HS.search(36.4985, -4.4955, radius=20, surveys=("DataCentral",))
    print(ro[["survey", "id", "z", "note"]])
    found["OzDES"] = (ro.iloc[0], np.nan)
    for k, (row, z) in found.items():
        try:
            t = HS.fetch(row)
            print(k, len(t), t.attrs.get("frame_in"), t.attrs.get("flux_unit"), t.attrs.get("noise"), "wave", round(t.wave_vac.min()), round(t.wave_vac.max()), "fwhm", round(np.nanmedian(t.fwhm), 2), "ivar>0", (t.ivar > 0).mean().round(3))
            if np.isfinite(z):
                m = HS.measure([t], z=z, ebv_mw=None, method="nnls", n_draws=0).iloc[0]
                print("   ", {c: (round(m[c], 3) if isinstance(m[c], float) else m[c]) for c in ("continuum_method", "dv_star_kms", "sigma_star", "f_Halpha", "f_Halpha_err", "log_n2ha", "ew_ha", "dn4000", "hda", "class", "flux_calibrated")})
                print("   ", [(f["what"], f["code"], f["level"]) for f in m["flags"] if f["level"] != "note"])
        except Exception as e:
            import traceback; traceback.print_exc()

    if os.path.exists(V + "coadd/coadd-main-bright-17983.fits"):
        tid, ra, dec = 39627760758426635, 11.34233142765487, -0.9871872735056064
        c = H.read_desi(V + "coadd/coadd-main-bright-17983.fits", tid)
        f = HS._sparcl_find(ra, dec, 1.5, releases=("DESI-DR1",))
        f = f[f.targetid.astype("int64") == tid].sort_values("specprimary", ascending=False)
        row = dict(survey="DESI", release="DR1", kind="fibre", id=f.sparcl_id.iloc[0], url=f.sparcl_id.iloc[0], aperture_arcsec=0.75, flux_calibrated=True)
        s = HS.fetch(row)
        print("coadd", len(c), "sparcl", len(s), "specprimary", f.specprimary.tolist())
        w = np.intersect1d(np.round(c.wave_vac, 2), np.round(s.wave_vac, 2))
        a = c.set_index(np.round(c.wave_vac, 2)).loc[w]; b = s.set_index(np.round(s.wave_vac, 2)).loc[w]
        ok = (a.ivar > 0) & (b.ivar > 0)
        print("common pixels", len(w), "both good", int(ok.sum()))
        print("flux ratio median", float(np.median(a.flux[ok] / b.flux[ok])), "max |diff|/err", float(np.max(np.abs(a.flux[ok] - b.flux[ok]) * np.sqrt(b.ivar[ok]))))
        print("ivar ratio median", float(np.median(a.ivar[ok] / b.ivar[ok])), "p5/p95", np.percentile(a.ivar[ok] / b.ivar[ok], [5, 95]).round(3).tolist())
        r = a.fwhm[ok] / b.fwhm[ok]
        print("FWHM coadd (resolution matrix) / SPARCL (2.3548 wave_sigma): median", float(np.median(r)), "p5/p95", np.percentile(r, [5, 95]).round(3).tolist())
        for lo, hi in ((3600, 4000), (5000, 5500), (6500, 7000), (8500, 9000)):
            m = ok & (a.index > lo) & (a.index < hi)
            print(f"  {lo}-{hi}: FWHM coadd {np.median(a.fwhm[m]):.3f} A, SPARCL {np.median(b.fwhm[m]):.3f} A, R {np.median(a.index[m] / a.fwhm[m]):.0f}")


# ------------------------------------------------------------------ report
FAC = dict(Halpha=2.473, Hbeta=1.882, NII6584=2.039, OIII5007=1.566, SII6716=1.621, SII6731=1.621)   # MPA DR7 error factors (Juneau+14)
MPA = dict(Halpha="h_alpha", Hbeta="h_beta", NII6584="nii_6584", OIII5007="oiii_5007", SII6716="sii_6717", SII6731="sii_6731")


def load(which):
    fs = sorted(glob.glob(os.path.join(OUT, f"{which}_[0-9]*.csv")))
    t = pd.concat([pd.read_csv(f, dtype={"sid": str, "key": str}) for f in fs], ignore_index=True) if fs else pd.DataFrame()
    print(which, len(fs), "files", len(t), "rows", "errors:", int((t.method == "error").sum()) if len(t) else 0)
    if len(t) and (t.method == "error").any():
        print(t.loc[t.method == "error", ["key", "error"]].head(8).to_string())
    return t


def by(t, meth):
    return t[t.method == meth].drop_duplicates("key").set_index("key")



def half(keys, seed=20261221):
    """seeded split by key: True = half A (settings chosen), False = half B (numbers quoted)"""
    return np.array([(int(str(k)[-6:]) * 2654435761 + seed) % 1000 < 500 for k in keys], dtype=bool)



def floor_for(d, e, target=0.6745):
    """extra error f (added in quadrature to each side) that makes the median |d| / sqrt(e^2 + 2 f^2) equal to target"""
    d, e = np.asarray(d, float), np.asarray(e, float)
    ok = np.isfinite(d) & np.isfinite(e)
    if ok.sum() < 10:
        return np.nan
    g = lambda f: np.median(np.abs(d[ok]) / np.sqrt(e[ok] ** 2 + 2 * f ** 2)) - target
    if g(0.0) <= 0:
        return 0.0
    lo, hi = 0.0, 10 * np.nanmax(np.abs(d[ok]))
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if g(mid) > 0 else (lo, mid)
    return hi



ROWS = []


def nmad(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) if x.size else np.nan


def stat(section, check, mine, ref, e1=None, e2=None, log=False, bins=None, note=""):
    """median offset, NMAD, outliers (> 3 NMAD from the median), coverage of the quoted errors (|d| < 1, 2 sigma), per bin."""
    mine, ref = np.asarray(mine, float), np.asarray(ref, float)
    e1 = np.full(mine.shape, np.nan) if e1 is None else np.asarray(e1, float)
    e2 = np.zeros(mine.shape) if e2 is None else np.asarray(e2, float)
    groups = {"all": np.ones(mine.shape, bool)}
    if bins is not None:
        for k, m in bins.items():
            groups[k] = np.asarray(m, bool)
    for g, sel in groups.items():
        ok = sel & np.isfinite(mine) & np.isfinite(ref) & ((mine > 0) & (ref > 0) if log else True)
        n = int(ok.sum())
        if n < 3:
            ROWS.append(dict(section=section, check=check, bin=g, n=n)); continue
        d = np.log10(mine[ok] / ref[ok]) if log else mine[ok] - ref[ok]
        med, sc = float(np.median(d)), float(nmad(d))
        r = dict(section=section, check=check, bin=g, n=n, median=med, nmad=sc, outliers=float(np.mean(np.abs(d - med) > 3 * max(sc, 1e-9))), note=note)
        if np.isfinite(e1[ok]).any():
            if log:
                s = np.hypot(e1[ok] / (mine[ok] * np.log(10)), e2[ok] / (ref[ok] * np.log(10)))
            else:
                s = np.hypot(e1[ok], e2[ok])
            p = d / s
            f = np.isfinite(p)
            r.update(cover68=float(np.mean(np.abs(p[f]) < 1)), cover95=float(np.mean(np.abs(p[f]) < 2)), pull_nmad=float(nmad(p[f])), n_err=int(f.sum()))
        ROWS.append(r)


def table():
    return pd.DataFrame(ROWS)


def report_A():
    t = load("A")
    R = pd.read_csv(V + "A_mpa.csv", dtype={"specObjID": str}).set_index("specObjID")
    for meth in ("ppxf", "nnls", "local"):
        m = by(t, meth)
        r = R.reindex(m.index)
        sn = {"S/N<10": r.snMedian.to_numpy() < 10, "S/N>=10": r.snMedian.to_numpy() >= 10}
        cls = {"MPA SF": r.bptclass.to_numpy() == 1, "MPA no lines / passive": np.isin(r.bptclass.to_numpy(), (-1, 0))}
        L = lambda k: m[f"f_{k}"].to_numpy(float)
        E = lambda k: m[f"f_{k}_err"].to_numpy(float)
        F = lambda k: r[MPA[k] + "_flux"].to_numpy(float)
        FE = lambda k: r[MPA[k] + "_flux_err"].to_numpy(float) * FAC[k]
        det = lambda *ks: np.all([(L(k) / E(k) > 5) & (F(k) / FE(k) > 5) for k in ks], axis=0)
        sec = f"A SDSS vs MPA-JHU DR8 [{meth}]"
        for a, b in (("Halpha", "Hbeta"), ("NII6584", "Halpha"), ("OIII5007", "Hbeta"), ("SII6716", "Halpha")):
            u = det(a, b)
            x = np.where(u, np.log10(L(a) / L(b)), np.nan); y = np.log10(F(a) / F(b))
            ex = np.hypot(E(a) / L(a), E(b) / L(b)) / np.log(10); ey = np.hypot(FE(a) / F(a), FE(b) / F(b)) / np.log(10)
            stat(sec, f"log {a}/{b} (both S/N>5)", x, y, ex, ey, bins=sn)
        for k in ("Halpha", "Hbeta"):
            u = det(k)
            stat(sec, f"{k} flux / MPA flux (S/N>5; DR17 vs DR8 scale in median)", np.where(u, L(k), np.nan), F(k), E(k), FE(k), log=True, bins=sn)
        if meth == "ppxf":
            stat(sec, "Dn4000 raw - MPA D4000_N", m.dn4000_raw, r.d4000_n, m.dn4000_raw_err, r.d4000_n_err, bins=sn)
            stat(sec, "HdA (+ Case-B infill) raw - MPA LICK_HD_A_SUB", m.hda_raw, r.lick_hd_a_sub, m.hda_raw_err, r.lick_hd_a_err, bins=sn)
            for q, c in (("hbeta_abs_raw", "lick_hb"),):
                stat(sec, "Lick Hb (emission removed) - MPA LICK_HB (raw), passive only", np.where(np.isin(r.bptclass, (-1, 0)), m[q], np.nan), r[c], m[q + "_err"], r[c + "_err"])
            mg = np.sqrt(r.lick_mgb * (0.72 * r.lick_fe5270 + 0.28 * r.lick_fe5335))
            stat(sec, "[MgFe]' raw - from MPA Lick", m.mgfe_raw, mg, m.mgfe_raw_err, None, bins=sn)
            stat(sec, "EW(Halpha) - (-MPA EQW), Ha S/N>5", np.where(det("Halpha"), m.ew_ha, np.nan), -r.h_alpha_eqw, m.ew_ha_err, r.h_alpha_eqw_err, bins=cls)
            stat(sec, "sigma_star - SDSS velDisp (sigma > 70 km/s)", np.where(r.velDisp > 70, m.sigma_star, np.nan), r.velDisp, m.sigma_star_err, r.velDispErr)
            stat(sec, "sigma_star - MPA V_DISP (sigma > 70 km/s)", np.where(r.v_disp > 70, m.sigma_star, np.nan), r.v_disp, m.sigma_star_err, r.v_disp_err)
            sf = (m["class"] == "star-forming").to_numpy() & (r.bptclass.to_numpy() == 1)
            u = det("Halpha")
            scale = float(np.median(np.log10(L("Halpha")[u] / F("Halpha")[u])))
            stat(sec, f"log fibre SFR (Balmer, KE12) - {scale:.3f} (median flux scale to MPA) - MPA SFR_FIB_P50, both SF", np.where(sf, m.log_sfr_ha_ap - scale, np.nan), r.sfr_fib_p50,
                 m.log_sfr_ha_ap_err, 0.5 * (r.sfr_fib_p84 - r.sfr_fib_p16))
            stat(sec, "12+log O/H PP04 O3N2 - MPA OH_P50 (T04 models; different scale)", m.oh_pp04_o3n2, r.oh_p50, m.oh_pp04_o3n2_err, 0.5 * (r.oh_p84 - r.oh_p16))
            mine = m["class"].map({"star-forming": 1, "composite": 3, "AGN": 4}).to_numpy(float)
            ref = r.bptclass.to_numpy(float); ref = np.where(np.isin(ref, (2,)), 1, np.where(np.isin(ref, (4, 5)), 4, ref))
            u = np.isfinite(mine) & np.isin(ref, (1, 3, 4))
            ROWS.append(dict(section=sec, check="class agrees with MPA BPTCLASS (SF incl. low S/N SF; AGN = Seyfert + LINER)", bin="all", n=int(u.sum()), median=float(np.mean(mine[u] == ref[u]))))
            pas = (m["class"] == "passive").to_numpy()
            ROWS.append(dict(section=sec, check="passive here -> MPA BPTCLASS -1 or 0 (no lines)", bin="all", n=int(pas.sum()), median=float(np.mean(np.isin(r.bptclass.to_numpy()[pas], (-1, 0))))))
    # continuum methods against each other on the same spectra
    a, b = by(t, "nnls"), by(t, "ppxf")
    for k in ("Halpha", "Hbeta"):
        stat("A same spectra: built-in nnls vs pPXF", f"{k} flux nnls / ppxf (S/N>5)", np.where(b[f"f_{k}"] / b[f"f_{k}_err"] > 5, a.reindex(b.index)[f"f_{k}"], np.nan), b[f"f_{k}"], log=True)
    stat("A same spectra: built-in nnls vs pPXF", "Balmer E(B-V) nnls - ppxf", a.reindex(b.index).ebv_balmer, b.ebv_balmer, a.reindex(b.index).ebv_balmer_err)
    for q in ("dn4000", "hda", "hbeta_abs", "mgfe", "sigma_star", "lage_lw", "zh_lw"):
        stat("A same spectra: built-in nnls vs pPXF", f"{q} nnls - ppxf", a.reindex(b.index)[q], b[q])



def report_B():
    t = load("B")
    P = pd.read_csv(V + "B_pairs.csv", dtype={"targetid": str}).set_index("targetid")
    FLOORS = {"ppxf": {}, "nnls": {}}
    for meth in ("ppxf", "nnls"):
        m = t[t.method == meth].drop_duplicates("key")
        s = m[m.key.str.endswith(":sdss")].set_index("sid"); d = m[m.key.str.endswith(":desi")].set_index("sid")
        ids = s.index.intersection(d.index)
        s, d, p = s.loc[ids], d.loc[ids], P.loc[ids]
        inst = {"SDSS 3\"": (p.instrument == "SDSS").to_numpy(), "BOSS 2\"": (p.instrument == "BOSS").to_numpy()}
        hA = half(ids)
        sec = f"B same galaxy: SDSS/BOSS fibre - DESI 1.5\" fibre [{meth}]"
        Q = ["dn4000", "hda", "hbeta_abs", "mgfe", "sigma_star", "lage_lw", "zh_lw", "dn4000_raw", "hda_raw"]
        for q in Q:
            a, b, ea, eb = s[q].to_numpy(float), d[q].to_numpy(float), s[q + "_err"].to_numpy(float), d[q + "_err"].to_numpy(float)
            stat(sec, f"{q} (raw errors)", a, b, ea, eb, bins=inst)
            f = floor_for(a[hA] - b[hA], np.hypot(ea[hA], eb[hA]))
            FLOORS[meth][q] = f
            stat(sec + " half B", f"{q} with floor {f:.3g} from half A", a[~hA], b[~hA], np.hypot(ea[~hA], f), np.hypot(eb[~hA], f))
        det = lambda x, k: (x[f"f_{k}"] / x[f"f_{k}_err"] > 5).to_numpy()
        for nm, (k1, k2) in {"log Halpha/Hbeta": ("Halpha", "Hbeta"), "log NII/Halpha": ("NII6584", "Halpha"), "log OIII/Hbeta": ("OIII5007", "Hbeta")}.items():
            u = det(s, k1) & det(s, k2) & det(d, k1) & det(d, k2)
            la, lb = np.log10(s[f"f_{k1}"] / s[f"f_{k2}"]).to_numpy(), np.log10(d[f"f_{k1}"] / d[f"f_{k2}"]).to_numpy()
            ea = (np.hypot(s[f"f_{k1}_err"] / s[f"f_{k1}"], s[f"f_{k2}_err"] / s[f"f_{k2}"]) / np.log(10)).to_numpy()
            eb = (np.hypot(d[f"f_{k1}_err"] / d[f"f_{k1}"], d[f"f_{k2}_err"] / d[f"f_{k2}"]) / np.log(10)).to_numpy()
            stat(sec, f"{nm} (all four S/N>5)", np.where(u, la, np.nan), lb, ea, eb, bins=inst)
            key = {"log Halpha/Hbeta": "ebv_balmer", "log NII/Halpha": "log_n2ha", "log OIII/Hbeta": "log_o3hb"}[nm]
            f = floor_for((la - lb)[hA & u], np.hypot(ea, eb)[hA & u]); FLOORS[meth][key] = f if key != "ebv_balmer" else f * 2.5 / float(H.k_lambda(4861.33) - H.k_lambda(6562.80))
            stat(sec + " half B", f"{nm} with floor {f:.3g} dex from half A", np.where(u, la, np.nan)[~hA], lb[~hA], np.hypot(ea, f)[~hA], np.hypot(eb, f)[~hA])
        for q in ("oh_pp04_o3n2", "oh_pp04_n2", "oh_d16"):
            a, b = s[q].to_numpy(float), d[q].to_numpy(float)
            stat(sec, q, a, b, s[q + "_err"], d[q + "_err"], bins=inst)
            f = floor_for((a - b)[hA], np.hypot(s[q + "_err"], d[q + "_err"]).to_numpy()[hA]); FLOORS[meth][q] = f
            stat(sec + " half B", f"{q} with floor {f:.3g} from half A", a[~hA], b[~hA], np.hypot(s[q + "_err"].to_numpy(), f)[~hA], np.hypot(d[q + "_err"].to_numpy(), f)[~hA])
        u = det(s, "Halpha") & det(d, "Halpha")
        stat(sec, "EW(Halpha) SDSS - DESI (Ha S/N>5)", np.where(u, s.ew_ha, np.nan), d.ew_ha, s.ew_ha_err, d.ew_ha_err, bins=inst)
        stat(sec, "Halpha flux SDSS / DESI (aperture and calibration)", np.where(u, s.f_Halpha, np.nan), d.f_Halpha, log=True, bins=inst)
        same = (s["class"].to_numpy() == d["class"].to_numpy())
        ROWS.append(dict(section=sec, check="same class in both spectra", bin="all", n=len(ids), median=float(same.mean())))
        dz = (d.dv_star_kms - s.dv_star_kms).to_numpy(float)
        stat(sec, "stellar velocity SDSS - DESI (km/s; both at the DESI z)", s.dv_star_kms, d.dv_star_kms)
    pd.DataFrame(FLOORS).to_csv(os.path.join(OUT, "floors_B_halfA.csv"))
    print("FLOORS (half A):", pd.DataFrame(FLOORS).round(4).to_dict())


def report_C():
    t = load("C")
    R = pd.read_csv(V + "C_fsf.csv", dtype={"TARGETID": str}).set_index("TARGETID")
    for meth in ("ppxf", "nnls"):
        m = by(t, meth); m.index = m.index.str.split(":").str[0]
        r = R.reindex(m.index)
        sec = f"C DESI DR1 vs FastSpecFit DR1 v3.0 [{meth}]"
        for k, fk in (("Halpha", "HALPHA"), ("Hbeta", "HBETA"), ("NII6584", "NII_6584"), ("OIII5007", "OIII_5007")):
            ff, fe = r[fk + "_FLUX"].to_numpy(float), 1 / np.sqrt(r[fk + "_FLUX_IVAR"].to_numpy(float))
            u = (m[f"f_{k}"] / m[f"f_{k}_err"] > 5).to_numpy() & (ff / fe > 5)
            stat(sec, f"{k} flux / FSF (both S/N>5)", np.where(u, m[f"f_{k}"], np.nan), ff, m[f"f_{k}_err"], fe, log=True)
        u = ((m.f_Halpha / m.f_Halpha_err > 5) & (m.f_Hbeta / m.f_Hbeta_err > 5)).to_numpy() & (r.HBETA_FLUX * np.sqrt(r.HBETA_FLUX_IVAR) > 5).to_numpy() & (r.HALPHA_FLUX * np.sqrt(r.HALPHA_FLUX_IVAR) > 5).to_numpy()
        stat(sec, "log Halpha/Hbeta - FSF", np.where(u, np.log10(m.f_Halpha / m.f_Hbeta), np.nan), np.log10(r.HALPHA_FLUX / r.HBETA_FLUX))
        stat(sec, "Dn4000 raw - FSF DN4000_OBS", m.dn4000_raw, r.DN4000_OBS, m.dn4000_raw_err, 1 / np.sqrt(r.DN4000_IVAR))
        stat(sec, "Dn4000 (sigma 0) - FSF DN4000_MODEL (model continuum, own sigma)", m.dn4000, r.DN4000_MODEL, m.dn4000_err, 1 / np.sqrt(r.DN4000_MODEL_IVAR))
        v = r.VDISP_IVAR.to_numpy(float) > 0
        stat(sec, "sigma_star - FSF VDISP (where FSF fitted it)", np.where(v, m.sigma_star, np.nan), r.VDISP, m.sigma_star_err, np.where(v, 1 / np.sqrt(r.VDISP_IVAR.to_numpy(float)), np.nan))
        ok = np.isfinite(m.lage_lw.to_numpy(float)) & (r.AGE.to_numpy(float) > 0)
        if ok.sum() > 5:
            ROWS.append(dict(section=sec, check="Spearman rho: lage_lw vs log FSF AGE (different SPS; rank only)", bin="all", n=int(ok.sum()),
                             median=float(pd.Series(m.lage_lw.to_numpy(float)[ok]).corr(pd.Series(np.log10(r.AGE.to_numpy(float)[ok] * 1e9)), method="spearman"))))


def d_table():
    """D (320, measured with every method) and D2 (1,200 more, built-in fit only; sample D2)"""
    R = pd.read_csv(V + "D_manga.csv", dtype={"specObjID": str})
    if os.path.exists(V + "D2_manga.csv"):
        R2 = pd.read_csv(V + "D2_manga.csv", dtype={"specObjID": str})
        R = pd.concat([R, R2[[c for c in R.columns if c in R2]]], ignore_index=True)
    return R.drop_duplicates("specObjID")


def report_D():
    t = load("D")
    R = d_table().set_index("specObjID")
    m = by(t, "nnls"); r = R.reindex(m.index)        # all 320 with the built-in fit; pPXF on the 24 cube galaxies only
    sec = "D SDSS 3\" fibre vs MaNGA Pipe3D central values [nnls]"
    u = (m["class"] != "passive").to_numpy()
    stat(sec, "log NII/Ha - Pipe3D log_NII_Ha_cen", np.where(u, m.log_n2ha, np.nan), r.log_NII_Ha_cen, None, r.e_log_NII_Ha_cen)
    stat(sec, "log OIII/Hb - Pipe3D log_OIII_Hb_cen", np.where(u, m.log_o3hb, np.nan), r.log_OIII_Hb_cen, None, r.e_log_OIII_Hb_cen)
    stat(sec, "Ha/Hb - Pipe3D Ha_Hb_cen (both Hb S/N>5)", np.where((m.f_Hbeta / m.f_Hbeta_err > 5).to_numpy(), m.f_Halpha / m.f_Hbeta, np.nan), r.Ha_Hb_cen, log=True)
    stat(sec, "EW(Ha) - (-Pipe3D EW_Ha_cen)", np.where(u, m.ew_ha, np.nan), -r.EW_Ha_cen)
    stat(sec, "sigma_star - Pipe3D vel_disp_ssp_cen (> 70 km/s)", np.where(r.vel_disp_ssp_cen > 70, m.sigma_star, np.nan), r.vel_disp_ssp_cen)
    stat(sec, "12+log O/H PP04 O3N2 centre - Pipe3D OH_O3N2_cen (Marino+13 scale)", m.oh_pp04_o3n2, r.OH_O3N2_cen)



def report_M():          # MaNGA cubes: a fibre-sized aperture at the SDSS fibre position against the SDSS fibre itself
    fs = sorted(glob.glob(os.path.join(OUT, "cubes_*.csv")))
    c = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True).drop_duplicates("plateifu", keep="last")
    print("cubes", len(c), "errors", int(c.get("error", pd.Series(dtype=str)).notna().sum()))
    R = pd.read_csv(V + "D_manga.csv", dtype={"specObjID": str})
    c = c.merge(R[["plateifu", "specObjID", "rfwhm"]], on="plateifu", how="left").set_index("specObjID")
    t = load("D")
    m = by(t, "ppxf").reindex(c.index)
    sec = "M MaNGA 1.5\" radius aperture at the SDSS fibre (cube) - SDSS 3\" fibre spectrum [ppxf]"
    for q in ("dn4000", "hda", "hbeta_abs", "mgfe", "sigma_star", "lage_lw", "zh_lw", "dn4000_raw", "oh_pp04_n2", "log_n2ha"):
        stat(sec, q, c["fib_" + q], m[q], c.get("fib_" + q + "_err"), m.get(q + "_err"))
    u = (c.fib_f_Halpha / c.fib_f_Halpha_err > 5).to_numpy() & (m.f_Halpha / m.f_Halpha_err > 5).to_numpy()
    stat(sec, "Halpha flux cube aperture / SDSS fibre (S/N>5; seeing and calibration)", np.where(u, c.fib_f_Halpha, np.nan), m.f_Halpha, log=True)
    u &= (c.fib_f_Hbeta / c.fib_f_Hbeta_err > 5).to_numpy() & (m.f_Hbeta / m.f_Hbeta_err > 5).to_numpy()
    stat(sec, "log Halpha/Hbeta cube - fibre", np.where(u, np.log10(c.fib_f_Halpha / c.fib_f_Hbeta), np.nan), np.log10(m.f_Halpha / m.f_Hbeta))
    ROWS.append(dict(section=sec, check="same class", bin="all", n=int(m["class"].notna().sum()), median=float(np.mean(c.fib_class.to_numpy() == m["class"].to_numpy()))))
    ok = c.reg_status.astype(str) == "ok"
    ROWS.append(dict(section="M site() on 24 real MaNGA cubes (made-up SN 4\" east)", check="registered to Legacy r (rest: cutout service refused, reported)",
                     bin="all", n=len(c), median=float(ok.mean()), nmad=float(np.nanmedian(c.reg_shift[ok])), note="nmad column = median shift (arcsec)"))
    ROWS.append(dict(section="M site() on 24 real MaNGA cubes (made-up SN 4\" east)", check="site measured (radius arcsec in median)", bin="all", n=len(c),
                     median=float(c.site_dn4000.notna().mean()), nmad=float(np.nanmedian(c.site_radius))))
    stat("M site() on 24 real MaNGA cubes (made-up SN 4\" east)", "Dn4000 site - centre (gradient: expected negative)", c.site_dn4000, c.centre_dn4000)


def report_T():
    """from the SDSS fibre to the whole galaxy, against MaNGA Pipe3D: constants on half A, numbers on half B"""
    t = load("D")
    R = d_table().set_index("specObjID")
    m = by(t, "nnls"); r = R.reindex(m.index)
    f = np.asarray(H.fibre_fraction_mag(r.fiberMag_r, r.cModelMag_r), float)
    om = lambda tot, fib: -2.5 * np.log10(np.clip(10 ** (-0.4 * tot) - 10 ** (-0.4 * fib), 1e-30, None))
    cout = (om(r.cModelMag_g, r.fiberMag_g) - om(r.cModelMag_r, r.fiberMag_r)).to_numpy(float)
    lew = np.log10(np.clip(m.ew_ha.to_numpy(float), 0.5, None))
    dl = np.array([H.COSMO.luminosity_mpc(z) * H.MPC_CM for z in r.z.to_numpy(float)])
    x = -np.log10(f)
    hA = half(m.index)
    truth = r.log_SFR_Ha.to_numpy(float) - 0.17 + 2 * np.log10(dl / r.DL.to_numpy(float))       # K98 Salpeter -> KE12 Kroupa; our distance
    e_t = r.e_log_SFR_Ha.to_numpy(float)
    y = truth - m.log_sfr_ha_ap.to_numpy(float)
    sf = (m["class"] == "star-forming").to_numpy() & np.isfinite(y) & np.isfinite(x) & (r.log_SFR_Ha.to_numpy(float) > -5) & (m.log_sfr_ha_ap_flag != "bad").to_numpy()
    full = sf & np.isfinite(cout) & np.isfinite(lew)
    cal = {}

    def scatter(res, sel):
        mids, sc = [], []
        for lo, hi in zip((0.0, 0.8, 1.0, 1.2), (0.8, 1.0, 1.2, 3.0)):
            u = sel & (x >= lo) & (x < hi)
            if u.sum() >= 10:
                mids.append(np.median(x[u])); sc.append(nmad(res[u]))
        s1, s0 = np.polyfit(mids, sc, 1) if len(mids) >= 2 else (0.0, nmad(res[sel]))
        s1 = max(s1, 0.0)
        return max(s0 if s1 > 0 else nmad(res[sel]), 0.05), s1
    a_ = full & hA                                         # full form
    M = np.c_[np.ones(len(y)), x, cout, lew]
    k = np.linalg.lstsq(M[a_], y[a_], rcond=None)[0]
    res = y - np.nan_to_num(M) @ k
    cal.update(a=k[0], b=k[1], c=k[2], d=k[3]); cal["s0"], cal["s1"] = scatter(res, a_)
    ax = sf & hA                                           # light fraction only
    kx = np.linalg.lstsq(np.c_[np.ones(ax.sum()), x[ax]], y[ax], rcond=None)[0]
    resx = y - (kx[0] + kx[1] * x)
    cal.update(a_x=kx[0], b_x=kx[1]); cal["s0_x"], cal["s1_x"] = scatter(resx, ax)
    edges = np.array([0.0, 0.04, 0.07, 0.1, 0.15, 0.2, 0.3, 1.01])
    bins_a = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        u = a_ & (f >= lo) & (f < hi)
        bins_a.append((lo, int(u.sum()), float(np.median(res[u])) if u.sum() else np.nan, float(nmad(res[u])) if u.sum() else np.nan))
    # f_min: the lower edge of the first bin, from low f up, with 10 or more galaxies and |median| < 0.15, NMAD < 0.4 (half A);
    # below it the relation is either wrong or untested
    cal["f_min"] = next((lo for lo, n_, mb, sb in bins_a if n_ >= 10 and abs(mb) < 0.15 and sb < 0.40), 1.0)
    print("half A, full form: a b c d =", np.round(k, 3), "s0 s1 =", np.round([cal["s0"], cal["s1"]], 3), "n", int(a_.sum()))
    print("half A, light fraction only: a_x b_x =", np.round(kx, 3), "s0_x s1_x =", np.round([cal["s0_x"], cal["s1_x"]], 3), "n", int(ax.sum()))
    print("half A bins (f_lo, n, median, NMAD):", [(b[0], b[1], round(b[2], 3), round(b[3], 3)) for b in bins_a], "-> f_min", cal["f_min"])
    pred = np.array([[np.nan, np.nan]] * len(y))
    predx = pred.copy()
    for i in range(len(y)):
        row = m.iloc[i]
        o = HS.fibre_to_total(row, f[i], colour_out=cout[i] if np.isfinite(cout[i]) else None, cal=cal)
        pred[i] = o["log_sfr_total"], o["log_sfr_total_err"]
        o = HS.fibre_to_total(row, f[i], colour_out=None, cal=cal)
        predx[i] = o["log_sfr_total"], o["log_sfr_total_err"]
    fb = {f"f {lo:.2f}-{hi:.2f}": (f >= lo) & (f < hi) for lo, hi in ((0.0, 0.07), (0.07, 0.1), (0.1, 0.15), (0.15, 0.2), (0.2, 1.01))}
    B = full & ~hA
    sec = "T whole-galaxy SFR from the SDSS fibre vs Pipe3D log_SFR_Ha - 0.17 (half B; constants from half A)"
    stat(sec, "naive: fibre SFR / light fraction (fibre SFR error only)", np.where(B, m.log_sfr_ha_ap.to_numpy(float) + x, np.nan), truth, m.log_sfr_ha_ap_err, e_t, bins=fb)
    stat(sec, "light fraction only (a_x + b_x x)", np.where(sf & ~hA, predx[:, 0], np.nan), truth, predx[:, 1], e_t, bins=fb)
    stat(sec, "full: + outer g-r + fibre EW(Ha)", np.where(B, pred[:, 0], np.nan), truth, pred[:, 1], e_t, bins=fb)
    stat(sec, f"full, f >= f_min {cal['f_min']:.2f}", np.where(B & (f >= cal["f_min"]), pred[:, 0], np.nan), truth, pred[:, 1], e_t)
    stat(sec, "full, half A (the fit sample)", np.where(a_, pred[:, 0], np.nan), truth, pred[:, 1], e_t)
    if os.path.exists(V + "D_mpa.csv"):                     # MPA-JHU total SFR (Kroupa; its own colour-based aperture correction): not independent
        Mp = pd.read_csv(V + "D_mpa.csv", dtype={"sid": str}).drop_duplicates("sid").set_index("sid").reindex(m.index)
        mpa = np.where(Mp.sfr_tot_p50.to_numpy(float) > -5, Mp.sfr_tot_p50.to_numpy(float), np.nan)
        s2 = "T the same, against MPA-JHU SFR_TOT_P50 (Brinchmann+04 / Salim+07 aperture correction)"
        stat(s2, "full fibre_to_total - MPA SFR_TOT (half B)", np.where(B, pred[:, 0], np.nan), mpa, pred[:, 1], bins=fb)
        stat(s2, "MPA SFR_TOT - (Pipe3D - 0.17), star-forming (both are 'truths')", np.where(sf, mpa, np.nan), truth)
    # gas metallicity at R_e
    q = np.minimum(1.5 / r.Re_arc.to_numpy(float), 1.0)
    bq = {"R_e < 3\"": r.Re_arc.to_numpy(float) < 3, "R_e 3-6\"": (r.Re_arc.to_numpy(float) >= 3) & (r.Re_arc.to_numpy(float) < 6), "R_e > 6\"": r.Re_arc.to_numpy(float) >= 6}
    for mine, ref, sfx in (("oh_pp04_o3n2", "OH_Pet04_O3N2_Re_fit", ""), ("oh_pp04_n2", "OH_Pet04_N2_lin_Re_fit", "_n2")):
        yy = r[ref].to_numpy(float) - m[mine].to_numpy(float)
        ok = np.isfinite(yy) & np.isfinite(q) & (m[mine + "_flag"] != "bad").to_numpy() & (r[ref].to_numpy(float) > 7)
        aa = ok & hA
        kk = np.linalg.lstsq(np.c_[np.ones(aa.sum()), 1 - q[aa]], yy[aa], rcond=None)[0]
        pr = m[mine].to_numpy(float) + kk[0] + kk[1] * (1 - q)
        e, et = m[mine + "_err"].to_numpy(float), r["e_" + ref].to_numpy(float)
        fl = floor_for((pr - r[ref].to_numpy(float))[aa], np.hypot(e, et)[aa]) * np.sqrt(2)
        cal.update({"oh_a" + sfx: kk[0], "oh_b" + sfx: kk[1], "oh_s" + sfx: fl})
        print(mine, "half A: a, b =", np.round(kk, 3), "extra error", round(fl, 3), "n", int(aa.sum()))
        s3 = f"T gas metallicity at R_e from the SDSS fibre vs Pipe3D {ref} (half B)"
        stat(s3, "naive: the central value", np.where(ok & ~hA, m[mine], np.nan), r[ref], e, et, bins=bq)
        stat(s3, f"calibrated: {kk[0]:+.3f} {kk[1]:+.3f} (1 - r_ap/R_e), error + {fl:.3f}", np.where(ok & ~hA, pr, np.nan), r[ref], np.hypot(e, fl), et, bins=bq)
    pd.Series(cal).to_csv(os.path.join(OUT, "total_constants_halfA.csv"))
    print("TOTAL constants (half A):", {k_: round(float(v_), 4) for k_, v_ in cal.items()})




def main():
    a = sys.argv[1:]
    os.makedirs(OUT, exist_ok=True)
    if a[0] == "sample":
        sample(a[1])
        if a[1] in "BC":
            ebv_table(a[1])
    elif a[0] == "download":
        download(a[1])
    elif a[0] == "measure":
        measure(a[1], int(a[2]), int(a[3]))
    elif a[0] == "d2":
        d2()
    elif a[0] == "fsf":
        fsf()
    elif a[0] == "cube":
        cube(int(a[1]))
    elif a[0] == "readers":
        readers()
    elif a[0] == "report":
        for s in a[1]:
            globals()[f"report_{s}"]()
        tab = table()
        pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 90); pd.set_option("display.max_rows", 500)
        cols = [c for c in ("section", "check", "bin", "n", "median", "nmad", "outliers", "cover68", "cover95", "pull_nmad") if c in tab]
        print(tab[cols].round(3).to_string())
        tab.to_csv(os.path.join(OUT, f"report_{a[1]}.csv"), index=False)


if __name__ == "__main__":
    main()
