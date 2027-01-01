"""sncandler on the command line."""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import textwrap

from . import __version__


def _archives(root):
    from pathlib import Path
    return sorted(q.parent for q in Path(root, "archive").glob("*/manifests"))


def _archive_root(action):
    """Project folder when --root is not given: here for pack and clear; for restore the nearest folder above that has an
    archive; for reading, failing that, the project this package lives in."""
    from pathlib import Path
    if action in ("pack", "clear"):
        return "."
    here = Path.cwd()
    near = next((str(d) for d in (here, *here.parents) if _archives(d)), None)
    if near or action == "restore":
        return near or "."
    own = next((str(d) for d in Path(__file__).resolve().parents if _archives(d)), None)
    if own:
        print(f"no archive here; reading the one of {own}", file=sys.stderr)
    return own or "."


def _archive(a):
    from pathlib import Path

    from . import closeout as C
    if len(a.what) > (2 if a.action == "show" else 1):
        raise SystemExit(f"archive {a.action}: too many arguments (quote names or patterns that contain spaces)")
    if a.action != "list" and (not a.what or not a.what[0].strip()):
        raise SystemExit(f"archive {a.action}: give a pattern or folder")
    if a.within and a.action != "grep":
        raise SystemExit("--within only applies to archive grep")
    a.root = a.root or ("." if a.archive else _archive_root(a.action))
    here = [Path(a.archive)] if a.archive else _archives(a.root)
    if a.action == "pack" and not here:
        raise SystemExit("name the archive folder with --archive")
    if not here:
        raise SystemExit("no archive in this folder or above it; name the project with --root")
    first = a.what[0] if a.what else ""
    if a.action in ("find", "grep"):
        hits = []
        for out in here:
            left = 50 - len(hits)
            if left <= 0:
                break
            hits.extend(C.find(first, out, limit=left) if a.action == "find" else C.grep(first, out, within=a.within, limit=left))
        for hit in hits:
            print("  ".join(hit))
        if not hits:
            raise SystemExit(f"{first}: nothing found")
        if len(hits) >= 50:
            print("only the first 50 are shown; use a longer name", file=sys.stderr)
        return
    if a.action == "list" and not first:
        print("\n".join(f for out in here for f in C.folders(out)))
        return
    first = C._relative(first)
    if a.action == "pack":
        r = C.pack(a.root, first, here[-1])
        print(f"{r['files']} files, {r['bytes'] / 1e6:.1f} MB packed into {r['packed'] / 1e6:.1f} MB and read back; the original is still there (sncandler archive clear {first})")
        return
    matches = [o for o in here if first in C.folders(o)]
    if not matches:
        raise SystemExit(f"{first}: not packed; try: sncandler archive find {first.rsplit('/', 1)[-1]}")
    if len(matches) > 1:
        raise SystemExit(f"{first}: present in multiple archives. Choose one with --archive")
    out = matches[0]
    if a.action == "list":
        print("\n".join(f"{r[1]:12d}  {r[0]}" for r in C.manifest(out, first)))
    elif a.action == "show":
        if len(a.what) < 2:
            raise SystemExit(f"name the file too: sncandler archive show {first} FILE (sncandler archive list {first} names them)")
        print(C.read(first, a.what[1], out).decode(errors="replace"))
    elif a.action == "restore":
        n, alone = C.restore(first, out, a.root)
        print(f"{n} files restored to {Path(a.root, first)}" + (f"; left alone because they differ: {alone[:5]}" if alone else ""))
    elif a.action == "clear":
        bad = C.clear(a.root, first, out)
        if bad:
            raise SystemExit("nothing deleted: " + _kept(bad))
        print("original deleted; get it back with: sncandler archive restore " + first)


def _kept(bad):
    """What closeout.clear returned, in words: names of files that changed, and in brackets what else stopped it (a damaged bundle ...)."""
    other = [x for x in bad if re.match(r"\((no bundle|keep: |read-only folder: |the bundle |damaged or missing )", x)]
    files = [x for x in bad if x not in other]
    more = [f"{len(files)} files changed or added or missing since packing, e.g. {files[:5]}. "
            "Use restore to recover any missing files before trying again"] if files else []
    return "; ".join(more + [x[1:-1] for x in other[:5]] + ([f"and {len(other) - 5} more of this kind"] if len(other) > 5 else []))


SALT_NAMES = ("salt2-extended-h17", "salt2-extended", "salt3-nir")          # sncosmo sources with a dash in their own name


def _salt(text):
    """'salt3' -> ('salt3', None), 'salt2-2.4' -> ('salt2', '2.4'), 'salt3-nir-1.0' -> ('salt3-nir', '1.0'); a path stays whole."""
    if "/" in text:
        return text, None
    m = next((n for n in SALT_NAMES if text == n or text.startswith(n + "-")), text.partition("-")[0])
    return m, (text[len(m) + 1:] or None)


def _rows(path):
    """dossier.table_rows; a cell that cannot be read ends the command with its row and column, before anything is asked."""
    from . import dossier as D
    try:
        return D.table_rows(path)
    except ValueError as e:
        raise SystemExit(f"{path}: {e}")


def _band_map(text):
    if text is None:
        return None
    mapping = {}
    for pair in text.split(","):
        key, _, value = (part.strip() for part in pair.partition("="))
        if not key or not value or "=" in value or key in mapping:
            raise SystemExit("--band-map needs distinct input names and one passband each, e.g. g=ztfg,r=ztfr")
        mapping[key] = value
    return mapping


def _numbers(**values):
    """Use the same bounds for command-line numbers and table cells."""
    from . import dossier as D
    for name, value in values.items():
        if value is not None:
            option = "--" + name.replace("_", "-")
            if not math.isfinite(value):
                raise SystemExit(f"{option} must be finite")
            D._cell(value, name, option)


def _angle(column):
    """argparse type for a coordinate: degrees, or 14:03:05.71 and -54:16:25.2, as in a table."""
    def read(text):
        from . import dossier as D
        try:
            v = D._cell(text, column, "--" + column)
        except ValueError as e:
            raise argparse.ArgumentTypeError(str(e)) from None
        if v is None:
            raise argparse.ArgumentTypeError("a number is needed")
        return v
    return read


def _position(words):
    """(ra, dec) in degrees when the words are two coordinates ('210.77 54.27', '14:03:05.71 +54:16:25.2', '210.77,54.27'), else None: a name."""
    w = [x for x in re.split(r"[,\s]+", " ".join(words).strip()) if x]
    if len(w) == 6 and all(re.fullmatch(r"[-+\u2212]?\d+(\.\d*)?", x) for x in w):          # 14 03 05.71 -54 16 25.2
        w = [":".join(w[:3]), ":".join(w[3:])]
    if len(w) != 2 or not all(re.fullmatch(r"[-+\u2212]?(\d+\.?\d*|\.\d+)([:hd\u00b0]\d+([:m']\d+(\.\d*)?[s\"]?)?)?(e[-+]?\d+)?", x, re.I) for x in w):
        return None
    from . import dossier as D
    return D._cell(w[0], "ra", "RA DEC"), D._cell(w[1], "dec", "RA DEC")


def _workers(a):
    if a.workers < 1:
        raise SystemExit("--workers must be positive")
    return a.workers


def _sn(a):
    from pathlib import Path

    from . import dossier as D
    if a.list and (a.name or a.table or a.ra is not None or a.dec is not None or a.json):
        raise SystemExit("--list takes its names and positions from one file, and writes JSON files in --out")
    if a.table and not a.name:
        raise SystemExit("--table needs a supernova name (for all rows use --list)")
    if a.lc is not None and not Path(a.lc).is_file():
        raise SystemExit(f"--lc: no such light-curve file: {a.lc}")
    _numbers(ra=a.ra, dec=a.dec, z=a.z, z_err=a.z_err)
    kw = dict(lc=a.lc, spectra=a.spectra, templates=a.templates, salt=_salt(a.salt), host=not a.no_host, refresh=a.refresh,
              band_map=_band_map(a.band_map), photo_z=a.photo_z)
    if a.southern_spectra:
        if a.no_host:
            raise SystemExit("--southern-spectra requires the host step")
        kw["southern_spectra"] = True
    if a.list:
        if not a.out:
            raise SystemExit("--list needs --out FOLDER (one JSON per supernova; rerun to resume)")
        if any(r.get("ra") is not None for r in _rows(a.list)):
            print(D.POSITION_NOTICE, file=sys.stderr)
        done, total = D.run_list(a.list, a.out, picture_too=a.png, theme=a.theme, workers=_workers(a), z=a.z, z_err=a.z_err, **kw)
        print(f"{done} new, {total} in {a.out}; table: {a.out}/summary.csv")
        return
    ra, dec, z = a.ra, a.dec, a.z
    if a.table:
        want = D.parse_name(a.name)["name"] if a.name else ""
        matches = [r for r in _rows(a.table) if a.name and (r["name"] == a.name or D.parse_name(r["name"])["name"] == want)]
        if not matches:
            raise SystemExit(f"{a.name}: not in {a.table}")
        if len(matches) > 1:
            raise SystemExit(f"{a.name}: multiple rows in {a.table}, use --list or specify a position")
        row = matches[0]
        if ra is None and dec is None:                    # what is typed goes before the table
            ra, dec = row.get("ra"), row.get("dec")
        if z is None:                                     # z and its error belong together: not the typed z with the table's error
            z, a.z_err = row.get("z"), a.z_err if a.z_err is not None else row.get("z_err")
    if (ra is None) != (dec is None):
        raise SystemExit("give both --ra and --dec")
    if not a.name and ra is None:
        raise SystemExit("give a name, or --ra and --dec")
    if ra is not None:
        print(D.POSITION_NOTICE, file=sys.stderr)
    d = D.build(a.name, ra, dec, z, a.z_err, **kw)
    if a.out:
        paths = d.save(a.out, theme=a.theme)
        print("written: " + ", ".join(str(x) for x in paths), file=sys.stderr)
    if a.json:
        print(json.dumps(d.as_dict(), indent=1, ensure_ascii=False, allow_nan=False))
    else:
        print(d.card(a.lang))


def _host(a):
    from . import dossier as D
    if a.list and (a.target or a.find or a.json):
        raise SystemExit("--list takes its targets from one file and writes JSON files in --out. Use 'hosts' for identification only")
    if a.find and (a.at_host or a.full or a.quick or a.out):
        raise SystemExit("--find only identifies a host at a supernova position. Use --json for machine-readable output")
    if a.euclid and not a.find:
        raise SystemExit("--euclid goes with --find (or with the command 'hosts')")
    if a.quick and a.full:
        raise SystemExit("choose either --quick or --full")
    _numbers(z=a.z, z_err=a.z_err)
    mode = "quick" if a.quick else "full" if a.full else "standard"
    kw = dict(templates=a.templates, refresh=a.refresh, parts=("name", "dust", "host", "hostspec"), host_mode=mode, at_host=a.at_host, photo_z=a.photo_z)
    if a.ls_layer:
        kw["ls_layer"] = a.ls_layer
    if a.southern_spectra:
        kw["southern_spectra"] = True
    if a.ls_id is not None or a.ps1_id is not None:
        if a.list:
            raise SystemExit("with --list give host_ls_id or host_ps1_id in the table")
        if not a.at_host:
            raise SystemExit("--ls-id and --ps1-id require --at-host")
        if a.ps1_id is not None:
            if a.ls_layer:
                raise SystemExit("--ls-layer selects Legacy Surveys, incompatible with --ps1-id")
            kw["host_ps1_id"] = a.ps1_id
        else:
            kw["host_ls_id"] = a.ls_id
    if a.list:
        if not a.out:
            raise SystemExit("--list needs --out FOLDER (one JSON per row; rerun to resume)")
        _rows(a.list)
        print(D.POSITION_NOTICE, file=sys.stderr)
        done, total = D.run_list(a.list, a.out, workers=_workers(a), z=a.z, z_err=a.z_err, **kw)
        print(f"{done} new, {total} in {a.out}; table: {a.out}/summary.csv")
        return
    name = ra = dec = None
    if not a.target:
        raise SystemExit("give a supernova name, or RA DEC in degrees")
    if (at := _position(a.target)) is not None:
        ra, dec = at
    else:
        name = " ".join(a.target)
    if a.at_host and ra is None:
        raise SystemExit("--at-host needs RA DEC (the galaxy's centre)")
    if ra is not None:
        _numbers(ra=ra, dec=dec)
        print(D.POSITION_NOTICE, file=sys.stderr)
    if a.find:
        from . import query
        nan = float("nan")
        if ra is None:
            q = D.build(name, z=a.z, z_err=a.z_err, parts=("name",), refresh=a.refresh)
            ra, dec = q.get("ra", None), q.get("dec", None)
            if ra is None:
                raise SystemExit(f"no position found for {name!r}: give RA DEC")
            if a.z is None and q.get("z", None) is not None:
                a.z, a.z_err = q.get("z"), q.err("z", None)
        r, bad, _ = query.find_host(ra, dec, a.z if a.z is not None else nan, a.z_err if a.z_err is not None else nan, refresh=a.refresh, euclid=a.euclid,
                                    **{k: kw[k] for k in ("ls_layer", "southern_spectra") if k in kw})
        if a.json:
            print(json.dumps(D._clean({**r.row(), "down": bad}), indent=1, ensure_ascii=False, allow_nan=False))
            return
        print(r)
        for k, v in bad.items():
            print(f"  not asked or failed: {k}: {v[:100]}")
        return
    d = D.build(name, ra, dec, a.z, a.z_err, **kw)
    if a.out:
        paths = d.save(a.out, theme=a.theme)
        print("written: " + ", ".join(str(x) for x in paths), file=sys.stderr)
    if a.json:
        print(json.dumps(d.as_dict(), indent=1, ensure_ascii=False, allow_nan=False))
    else:
        print(d.card(a.lang))


def main(argv=None):
    p = argparse.ArgumentParser(prog="sncandler", description="Type Ia supernova and host-galaxy analysis, held up to the light.")
    p.add_argument("--version", action="version", version=f"sncandler {__version__}")
    s = p.add_subparsers(dest="cmd", required=True)
    h = s.add_parser("host", help="the host of a supernova: which galaxy and how sure, mass, star formation, age, size, public spectra",
                     description="sncandler host 'SN 2011fe'  |  sncandler host RA DEC --z Z  (a supernova position)  |  sncandler host RA DEC --z Z --at-host  (the galaxy itself)")
    h.add_argument("target", nargs="*", help="a supernova name, or RA DEC in degrees or as 14:03:05.71 +54:16:25.2")
    h.add_argument("--z", type=float, help="heliocentric redshift")
    h.add_argument("--z-err", type=float)
    h.add_argument("--at-host", action="store_true", help="RA DEC are the galaxy's centre, not a supernova's: no host search")
    identity = h.add_mutually_exclusive_group()
    identity.add_argument("--ls-id", help="with --at-host, require this exact Legacy Surveys profile")
    identity.add_argument("--ps1-id", help="with --at-host, use the exact PS1 DR2 stack primary for Kron photometry")
    h.add_argument("--find", action="store_true", help="only find the host (fast: no photometry, fit or spectra)")
    h.add_argument("--quick", action="store_true", help="catalogue row only: colour mass and catalogue size, no spectra")
    h.add_argument("--full", action="store_true", help="also fit a Sersic profile on images and use pPXF where installed (slow)")
    h.add_argument("--mass", action="store_true", help=argparse.SUPPRESS)        # legacy flag (now the default)
    h.add_argument("--templates", help="pPXF stellar templates (npz) for --full; default $SNCANDLER_TEMPLATES, else E-MILES")
    h.add_argument("--list", help="many: a csv with name (ra, dec, z, z_err); needs --out; resumable")
    h.add_argument("--workers", type=int, default=1, help="with --list: processes at once; they share the pace towards each archive")
    h.add_argument("--photo-z", action="store_true", help="no redshift? use the photometric one of a firm host: z_phot, host_logm_pz (never copied to z or host_logm)")
    h.add_argument("--euclid", action="store_true", help="with --find: also ask Euclid DR1 (slow; about 1,900 square degrees)")
    h.add_argument("--out", help="folder for <name>.json, .csv and .png (with --list: summary.csv too)")
    h.add_argument("--theme", default="light", choices=["light", "dark"], help="background of the picture (default light)")
    h.add_argument("--lang", default="en", choices=["en", "zh"])
    h.add_argument("--json", action="store_true", help="print the JSON instead of the card")
    h.add_argument("--refresh", action="store_true", help="ask the archives again instead of using the cache")
    hb = s.add_parser("hosts", help="only identify hosts for a list: csv with name, ra, dec[, z, z_err]; resumable, parallel")
    hb.add_argument("table")
    hb.add_argument("--out", required=True)
    hb.add_argument("--workers", type=int, default=1)
    hb.add_argument("--euclid", action="store_true", help="also ask Euclid DR1 (about 1,900 square degrees; a minute more per transient)")
    hb.add_argument("--z-cmb-column", metavar="COLUMN", help="use this column for distances only, keeping z heliocentric")
    hb.add_argument("--refresh", action="store_true", help="repeat all rows and ask the archives again")
    for parser in (h, hb):
        parser.add_argument("--ls-layer", choices=("ls-dr9-south", "ls-dr9-north", "ls-dr10", "ls-dr11"),
                            help="use a single Legacy Surveys catalogue for host identification and Tractor photometry")
    d = s.add_parser("data", help="search the dataset registry")
    d.add_argument("text", nargs="*")
    d.add_argument("--show", metavar="KEY")
    d.add_argument("--publishable", action="store_true", help="filter by recorded release policy. Check access terms and private paths before sharing")
    d.add_argument("--ppxf", nargs="?", const="emiles", metavar="SET", help="where the stellar templates are (emiles, fsps, galaxev); with --get: download")
    d.add_argument("--sed", action="store_true", help="where the templates of the SED and colour masses are; with --get: fetch and build them")
    d.add_argument("--get", action="store_true")
    t = s.add_parser("traps", help="search the list of known mistakes")
    t.add_argument("text", nargs="*")
    g = s.add_parser("log", help="search an experiment log")
    g.add_argument("file", nargs="+")
    g.add_argument("--search", default="")
    g.add_argument("--show", metavar="TAG")
    z = s.add_parser("zcmb", help="heliocentric to CMB redshift")
    for a in ("z", "ra", "dec"):
        z.add_argument(a, type=float)
    c = s.add_parser("archive", help="pack finished folders; find, read or restore packed ones")
    c.add_argument("action", choices=["find", "grep", "list", "show", "restore", "pack", "clear"])
    c.add_argument("what", nargs="*", help="find/grep: text; list/restore/pack/clear: folder; show: folder file")
    c.add_argument("--archive", default="", help="archive folder (default: the one with manifests/ below ./archive)")
    c.add_argument("--root", help="project folder (default: the nearest one above that has an archive; pack and clear: here)")
    c.add_argument("--within", help="grep: only folders whose name matches")
    n = s.add_parser("sn", help="one supernova by name: what public archives know, what can be measured, what was not found")
    n.add_argument("name", nargs="?", help="SN 2011fe, 2011fe, AT2019abc, ZTF18abcdefg, ASASSN-14lp, LSST-AP-DO-<18 digits>, ...")
    n.add_argument("--ra", type=_angle("ra"), help="degrees, or 14:03:05.71; with --dec instead of, or beside, a name")
    n.add_argument("--dec", type=_angle("dec"), help="degrees, or -54:16:25.2")
    n.add_argument("--z", type=float, help="heliocentric redshift (used as given)")
    n.add_argument("--z-err", type=float)
    n.add_argument("--table", help="your table (csv with name, ra, dec, optional z, z_err): use this name's row for what is not typed")
    n.add_argument("--list", help="many supernovae: one name per line, or a csv with name (ra, dec, z, z_err); needs --out; resumable")
    n.add_argument("--out", help="folder for <name>.json, .csv and .png (with --list: summary.csv too)")
    n.add_argument("--workers", type=int, default=1, help="with --list: processes at once; they share the pace towards each archive")
    n.add_argument("--photo-z", action="store_true", help="no redshift? use the photometric one of a firm host: z_phot, salt_pz_*, host_logm_pz (never copied to z, salt_* or host_logm)")
    n.add_argument("--png", action="store_true", help="with --list: also draw a picture per supernova")
    n.add_argument("--theme", default="light", choices=["light", "dark"], help="background of the picture (default light)")
    n.add_argument("--lc", help="light-curve file instead of ZTF and Rubin alerts (SNANA, ZTF DR2, IPAC or ATLAS forced, csv of Rubin forced sources, or csv mjd,band,flux,flux_err,zp)")
    n.add_argument("--band-map", help="rename bands to sncosmo names, e.g. g=ztfg,r=ztfr")
    n.add_argument("--spectra", action="store_true", help="download public TNS and WISeREP spectra and measure Si II 6355")
    n.add_argument("--templates", help="pPXF stellar templates (npz) for the host spectrum; default $SNCANDLER_TEMPLATES")
    n.add_argument("--salt", default="salt3", help="SALT model[-version] for sncosmo, e.g. salt3 (default), salt3-nir, salt2-2.4 or salt2-T21, or a folder with a SALT3 surface: ./SALT3.DOVEKIE")
    n.add_argument("--lang", default="en", choices=["en", "zh"])
    n.add_argument("--json", action="store_true", help="print the JSON instead of the card")
    n.add_argument("--no-host", action="store_true", help="skip the host step")
    for parser in (h, hb, n):
        parser.add_argument("--southern-spectra", action="store_true", help="also check host redshifts in 6dFGS and 2dFGRS via VizieR")
    n.add_argument("--refresh", action="store_true", help="ask the archives again instead of using the cache")
    # argparse takes '-54:16:25.2' for an option. A space in front makes it a value.
    a = p.parse_args([" " + x if re.match(r"-\d+[:d\u00b0]", x) else x for x in (sys.argv[1:] if argv is None else argv)])
    try:
        return _dispatch(a)
    except (ValueError, OSError, re.error) as e:
        raise SystemExit(str(e)) from None


def _dispatch(a):
    if a.cmd == "host":
        return _host(a)
    elif a.cmd == "hosts":
        from . import query
        opts = {"euclid": True} if a.euclid else {}
        if a.ls_layer:
            opts["ls_layer"] = a.ls_layer
        if a.southern_spectra:
            opts["southern_spectra"] = True
        R = query.find_hosts(a.table, a.out, workers=_workers(a), refresh=a.refresh, z_cmb_column=a.z_cmb_column, **opts)
        if len(R):
            print(R.get("host_class", R.status).fillna(R.status).value_counts().to_string())
    elif a.cmd == "data":
        from . import sources
        if a.get and not (a.sed or a.ppxf):
            raise SystemExit("--get needs --sed or --ppxf")
        if sum(map(bool, [a.sed, a.ppxf, a.show, a.text])) > 1 or (a.publishable and (a.sed or a.ppxf)):
            raise SystemExit("choose one data action (search, --show, --sed or --ppxf). --publishable filters registry entries")
        if a.sed:
            from . import query, sedgrids
            for k in sedgrids.SETS:
                try:
                    print(f"{k:6s} {sedgrids.path(k) if a.get else sedgrids.find(k) or 'not here; get it with: sncandler data --sed --get'}")
                except (sedgrids.Missing, query.SourceDown) as e:
                    raise SystemExit(str(e))
        elif a.ppxf:
            from . import hostspectra
            try:
                print(hostspectra.templates(a.ppxf, download=a.get))
            except (FileNotFoundError, hostspectra.SourceDown) as e:
                raise SystemExit(f"{e}\nget them with: sncandler data --ppxf {a.ppxf} --get")
        elif a.show:
            try:
                print(sources.show(a.show, publishable=a.publishable))
            except KeyError as e:
                raise SystemExit(e.args[0]) from None
        else:
            for r in sources.find(" ".join(a.text), publishable=a.publishable).itertuples():
                print(f"{r.key:26s} {r.group:22s} {r.what[:110]}")
    elif a.cmd == "traps":
        import shutil

        from . import sources
        width = max(min(shutil.get_terminal_size((110, 24)).columns, 110), 40)          # longer lines are hard to read
        for r in sources.traps(" ".join(a.text)).itertuples():
            print(textwrap.fill(f"[{r.topic}] {r.trap}", width))
            print(textwrap.fill("do: " + r.do, width, initial_indent="    ", subsequent_indent="    "))
            print(textwrap.fill(f"({r.evidence})", width, initial_indent="    ", subsequent_indent="    ") + "\n")
    elif a.cmd == "log":
        from . import logbook
        if a.show:
            print(logbook.show(a.show, *a.file))
        else:
            for _, r in logbook.search(a.search, *a.file).iterrows():
                print(f"{r['date']:10s} {'WITHDRAWN ' if r['withdrawn'] else ''}{r['tag']}: {r['title'][:120]}")
    elif a.cmd == "archive":
        try:
            return _archive(a)
        except (OSError, KeyError, ValueError, ImportError) as e:       # a missing archive extra, a damaged bundle or an unknown name
            raise SystemExit(str(e.args[0]) if isinstance(e, KeyError) and e.args else str(e))
    elif a.cmd == "sn":
        return _sn(a)
    elif a.cmd == "zcmb":
        from . import frames
        if not (-0.01 < a.z < 20 and 0 <= a.ra <= 360 and -90 <= a.dec <= 90):
            raise SystemExit("order is: z ra dec (degrees)")
        print(f"{frames.zcmb(a.z, a.ra, a.dec):.7f}")


if __name__ == "__main__":
    main()
