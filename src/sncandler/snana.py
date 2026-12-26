"""Run SNANA light-curve fits and simulations on a cluster, and read what comes back.

Pieces
    namelists   read_namelist, edit_namelist: change &SNLCINP / &FITINP keys without leaving a second copy of a key,
                a continuation line or an unquoted path behind.  A YAML header (CONFIG: ... for submit_batch_jobs) is
                kept unless drop_yaml; snlc_fit.exe skips it.
    fits        prepare_fit -> plan; run_local or job_script (Slurm or SGE array); merge_fits joins the chunk FITRES
                tables and lists every supernova, chunk or log that went missing.
    tables      read_fitres (from lightcurves), read_m0dif, read_bbc_params, compare_fitres (row by row),
                compare_m0dif (per bin and a fixed far-minus-near contrast).
    simulation  read_sim_input, edit_sim_input, check_sim_input, sim_command; GENPDF population files
                (write_genpdf, read_genpdf, check_genpdf, asym_gauss_map, population_check); read_sim_truth,
                truth_residuals.

The chunked snlc_fit reproduced 1,820 of 1,820 public DES-Dovekie fits on SGE and Slurm.  Nothing in this module executes SNANA except run_local and the job
scripts it writes; no data file is executed or unpickled.

Checked (docs/VALIDATION.md, 2026-12-17)
    clusters    50 public Foundation SNe (DES-SN5YR release), one piece and 4 chunks, SGE (SNANA v12_02b-22-g11861f0)
                and Slurm (v12_02h-57-gacdb3123): chunks identical to one piece in every column on both
    published   against the DES-Dovekie release: v12_02b x1 median 0, NMAD 1.5e-5, max .011; c max 4e-4; mB max .0016;
                v12_02h (newer) x1 NMAD .006, max .069.  The SNANA version matters at that level.
    simulation  200 SYNTHETIC SNe from a GENPDF written here: SNANA's 5,999 draws follow it (KS p .79 x1, .34 c);
                fits against truth: x1 median -.002, c -.0007, mB +.001; pulls SD .53-.65 (errors too large: the
                template's SIM_FUDGE_MAG_ERROR and SALT3 model errors, with no scatter in this sim)

Conventions
    ids are CID strings exactly as SNANA prints them ('2004ef'); a sim's CIDs are integers as text.  A number is taken as its integer:
    2004.0, what pandas makes of a CID column with an empty cell, is '2004'.
    FITRES 'SN:' rows shorter than VARNAMES are dropped by lightcurves.read_fitres; merge_fits counts them.
    M0DIF: MUDIF, MUDIFERR, MUREF in mag; bins as written (zHDMIN/zHDMAX, or zMIN/zMAX in old files).  MUDIF is the
    distance minus MUREF at the bin's own mean redshift, so two runs compare in MUDIF only with one reference cosmology.
    BBC sign: MU = mB + alpha x1 - beta c - M0 + (host term) - biasCor_mu.  A change in biasCor_mu with all else fixed
    moves MU by MINUS that change.
"""
from __future__ import annotations

import gzip
import json
import os
import re
import shlex
import subprocess
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .lightcurves import _open, read_fitres  # re-exported: one FITRES reader for the package
from .samples import _text as _label         # an id as text: 2004.0, from a table with an empty cell, is '2004'

GRACEFUL = ("ENDING PROGRAM GRACEFULLY", "Program stopping gracefully", "DONE with snlc_sim")      # snlc_fit twice, snlc_sim
FATAL = ("FATAL ERROR ABORT", "ABORT program on Fatal Error")
CHUNK_LINE = "SNCANDLER_CHUNK"


def _text(x):
    """Text of a path (gz allowed) or the string itself if it holds a newline; a one-line string is a path and must exist."""
    if isinstance(x, Path) or ("\n" not in str(x) and len(str(x)) < 4096 and Path(str(x)).is_file()):
        p = str(x)
        with _open(p) as f:
            return f.read()
    if "\n" not in str(x):
        raise FileNotFoundError(f"no file {str(x)[:200]!r} (text is recognised by its newlines)")
    return str(x)


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ------------------------------------------------------------------ namelists (&SNLCINP, &FITINP)
_QUOTED = re.compile(r"'[^']*'|\"[^\"]*\"")
_NUMBER = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eEdD][-+]?\d+)?$")
_LOGICAL = {"T", "F", ".TRUE.", ".FALSE.", "TRUE", "FALSE"}


def _code(line):
    """The part of a namelist line before a '!' comment that is not inside quotes."""
    out, q = [], None
    for ch in line:
        if q:
            q = None if ch == q else q
        elif ch in "'\"":
            q = ch
        elif ch == "!":
            break
        out.append(ch)
    return "".join(out)


def quote(s):
    """'text' for a namelist; refuses text holding a single quote, and whitespace in a path (text with '/' or '$')."""
    s = str(s)
    if "'" in s:
        raise ValueError(f"{s!r}: holds a single quote")
    if re.search(r"\s", s) and re.search(r"[/$]", s):
        raise ValueError(f"{s!r}: whitespace in a path, SNANA splits there")
    return f"'{s}'"


def nml_value(v):
    """Python value -> namelist text.  str is written AS GIVEN (quote text yourself with quote()); bool -> T / F;
    numbers -> repr; list or tuple -> comma separated.  A bare str with letters, '/' or '$' outside quotes that is not
    a number or a logical is refused: SNANA would read it as a variable name or stop."""
    if isinstance(v, bool):
        return "T" if v else "F"
    if isinstance(v, (int, float, np.integer, np.floating)):
        return repr(float(v)) if isinstance(v, (float, np.floating)) else str(int(v))
    if isinstance(v, (list, tuple)):
        return ", ".join(nml_value(x) for x in v)
    s = str(v).strip()
    bare = [t for t in re.split(r"[,\s]+", _QUOTED.sub(" ", s)) if t]
    bad = [t for t in bare if not (_NUMBER.match(t) or t.upper() in _LOGICAL)]
    if bad:
        raise ValueError(f"namelist value {s!r}: {bad} is neither a number, a logical nor quoted text; use quote()")
    return s


def split_yaml(text):
    """(header, namelist): everything before the first '&' block line, and the rest."""
    m = re.search(r"^\s*&\w", text, re.M)
    return (text[:m.start()], text[m.start():]) if m else (text, "")


def read_namelist(text):
    """{BLOCK: {KEY: value text}} with KEY upper case, comments removed, continuation lines joined; the last
    assignment of a key wins (gfortran's rule)."""
    out, block, key = {}, None, None
    for ln in split_yaml(_text(text))[1].split("\n"):
        code = _code(ln).strip()
        m = re.match(r"^&(\w+)", code)
        if m and m.group(1).upper() != "END":
            block, key = m.group(1).upper(), None
            out.setdefault(block, {})
            continue
        if block is None:
            continue
        if re.match(r"^(&END\b|/\s*$)", code, re.I):
            block = key = None
            continue
        a = re.match(r"^([A-Za-z_]\w*(?:\(\s*\d+\s*\))?)\s*=(.*)$", code)
        if a:
            key = a.group(1).upper().replace(" ", "")
            out[block][key] = a.group(2).strip()
        elif code and key:
            out[block][key] = (out[block][key] + " " + code).strip()
    return out


def edit_namelist(text, overrides, drop_yaml=False, marker="[sncandler removed]"):
    """Apply {'SNLCINP': {KEY: value}, 'FITINP': {...}}.

    Every assignment of an overridden key in that block, with its continuation lines, is commented out (not deleted:
    the old value stays readable) and 'KEY = value' is inserted before the block's &END.  value None only removes.
    Keys match case-insensitively; values go through nml_value.  Refuses: a block that is not in the text (a key would
    otherwise be silently ignored), a line with two assignments of which one is overridden, and a block without &END.
    """
    head, body = split_yaml(_text(text))
    ov = {b.upper(): {k.upper().replace(" ", ""): v for k, v in d.items()} for b, d in (overrides or {}).items()}
    have = set(read_namelist(body + "\n"))
    if set(ov) - have:
        raise ValueError(f"blocks {sorted(set(ov) - have)} are not in the namelist")
    vals = {b: {k: (None if v is None else nml_value(v)) for k, v in d.items()} for b, d in ov.items()}
    out, block, removing, ended = [], None, False, set()
    for ln in body.split("\n"):
        code = _code(ln).strip()
        m = re.match(r"^&(\w+)", code)
        if m and m.group(1).upper() != "END":
            block, removing = m.group(1).upper(), False
            out.append(ln)
            continue
        if block and re.match(r"^(&END\b|/\s*$)", code, re.I):
            for k, v in ov.get(block, {}).items():
                if vals[block][k] is not None:
                    out.append(f"  {k} = {vals[block][k]}")
            ended.add(block)
            block, removing = None, False
            out.append(ln)
            continue
        if block and code:
            keys = [k.upper().replace(" ", "") for k in re.findall(r"([A-Za-z_]\w*(?:\s*\([^)]*\))?)\s*=", _QUOTED.sub("''", code))]
            if keys:
                # Replacing an array removes all its indexed assignments. Replacing A(1) leaves A(2) intact.
                hit = [k for k in keys if k in ov.get(block, {}) or k.split("(")[0] in ov.get(block, {})]
                if hit and len(keys) > 1:
                    raise ValueError(f"line {ln.strip()!r} assigns {keys}: split it by hand before overriding {hit}")
                removing = bool(hit)
            if removing:
                out.append(f"  ! {marker} " + ln.strip())
                continue
        out.append(ln)
    if set(ov) - ended:
        raise ValueError(f"blocks {sorted(set(ov) - ended)} have no &END")
    return ("" if drop_yaml else head) + "\n".join(out)


# ------------------------------------------------------------------ a fit in chunks
def split_ids(ids, n_chunks):
    """Deal ids into n_chunks lists in stride (ids[k::n]): chunks then mix redshifts and seasons alike."""
    ids = ["" if pd.isna(i) else _label(i) for i in ids]
    if len(set(ids)) != len(ids):
        d = pd.Series(ids)
        raise ValueError(f"duplicate ids would be fitted twice: {sorted(set(d[d.duplicated()]))[:10]}")
    if not ids:
        raise ValueError("no ids: an empty CID list is no selection")
    if any(not i or re.search(r"\s", i) for i in ids):
        raise ValueError("empty id or id with whitespace")
    n = max(1, min(int(n_chunks), len(ids)))
    return [ids[k::n] for k in range(n)]


def prepare_fit(template, workdir, ids, n_chunks=1, data_path=None, version=None, overrides=None, kind="fits",
                text_dir=None, name="FIT", drop_yaml=False):
    """Write one snlc_fit run as n_chunks independent jobs.  Returns the plan, also saved as workdir/plan.json.

    template    namelist text or path
    ids         CIDs (kind='fits': the chunk reads SNCID_LIST_FILE) or light-curve file names (kind='text': each
                chunk gets a private VERSION folder of links, <VERSION>.LIST and a copied .README, as SNANA wants)
    data_path, version   PRIVATE_DATA_PATH and VERSION_PHOTOMETRY of FITS data; None keeps the template's
    overrides   {'SNLCINP': {...}, 'FITINP': {...}} for every chunk, values as in nml_value
    Each chunk sets TEXTFILE_PREFIX = workdir/out/<name>_cNNN and removes ROOTFILE_OUT, HFILE_OUT and SNCCID_LIST
    (an explicit list in the template would intersect with the chunk's; so would SNCID_LIST_FILE in a text run).
    SNCCID_IGNORE stays: merge_fits reports those ids separately.  Paths must not hold whitespace (SNANA splits on it).
    Tables, logs, lists, private chunk folders and namelists of an earlier run of the same name move to workdir/old/<time>
    (plan['moved_aside']): they carry other settings and would be merged as the new result. Recreate the batch script
    after each prepare_fit. The run marker in the first line of each namelist prevents an old job using new inputs.
    """
    W = Path(workdir).absolute()
    if re.search(r"\s", str(W)):
        raise ValueError(f"{W}: SNANA paths must not hold whitespace")
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", name):
        raise ValueError("name must be a simple run name using letters, digits, _, . and -")
    if kind not in ("fits", "text"):
        raise ValueError("kind is 'fits' or 'text'")
    tmpl = _text(template)
    nl = read_namelist(tmpl)
    if "SNLCINP" not in nl:
        raise ValueError("template has no &SNLCINP block")
    chunks = split_ids(ids, n_chunks)
    if kind == "text":
        if text_dir is None:
            raise ValueError("kind='text' needs text_dir")
        for fn in (fn for ch in chunks for fn in ch):
            if Path(fn).name != fn or fn == "..":
                raise ValueError("give light-curve file names relative to text_dir, without subdirectories")
            if not (Path(text_dir) / fn).is_file():
                raise FileNotFoundError(Path(text_dir) / fn)
    run_id = str(time.time_ns())
    rows, nmls = [], []                                  # first all texts: what is refused here leaves an earlier run as it is
    for k, ch in enumerate(chunks):
        tag = f"{name}_c{k:03d}"
        ov = {b.upper(): dict(d) for b, d in (overrides or {}).items()}
        s = ov.setdefault("SNLCINP", {})
        s.update(TEXTFILE_PREFIX=quote(W / "out" / tag), ROOTFILE_OUT=None, HFILE_OUT=None, SNCCID_LIST=None)
        row = dict(chunk=k, tag=tag, n=len(ch), nml=str(W / "nml" / f"{tag}.nml"), prefix=str(W / "out" / tag), log=str(W / "logs" / f"{tag}.LOG"))
        if kind == "text":
            if {fn.upper() for fn in ch} & {f"{tag}.LIST".upper(), f"{tag}.README".upper()}:
                raise ValueError(f"a light-curve name conflicts with the generated {tag}.LIST or {tag}.README")
            s.update(PRIVATE_DATA_PATH=quote(W / "data"), VERSION_PHOTOMETRY=quote(tag), SNCID_LIST_FILE=None)
            row["ids_file"] = str(W / "data" / tag / f"{tag}.LIST")
        else:
            row["ids_file"] = str(W / "lists" / f"{tag}.cids")
            if data_path is not None:
                s["PRIVATE_DATA_PATH"] = quote(data_path)
            if version is not None:
                s["VERSION_PHOTOMETRY"] = quote(version)
            s["SNCID_LIST_FILE"] = quote(row["ids_file"])
        nmls.append(f"! sncandler.snana {name} chunk {k} ({len(ch)} objects) run={run_id}\n" + edit_namelist(tmpl, ov, drop_yaml=drop_yaml))
        rows.append(row)
    for sub in ("lists", "nml", "out", "logs", "data"):
        (W / sub).mkdir(parents=True, exist_ok=True)
    aside = _move_aside(W, name)
    for k, (ch, row, txt) in enumerate(zip(chunks, rows, nmls)):
        tag = row["tag"]
        if kind == "text":
            V = W / "data" / tag
            V.mkdir(parents=True)
            with open(V / f"{tag}.LIST", "w") as fl:
                for fn in ch:
                    os.symlink((Path(text_dir) / fn).absolute(), V / fn)
                    fl.write((fn[:-3] if fn.endswith(".gz") else fn) + "\n")     # SNANA finds the .gz itself
            readme = sorted(Path(text_dir).glob("*.README"))
            (V / f"{tag}.README").write_text(readme[0].read_text(errors="replace") if readme else
                                             f"DOCUMENTATION:\n  PURPOSE: chunk {k} of {text_dir}\nDOCUMENTATION_END:\n")
        else:
            Path(row["ids_file"]).write_text("\n".join(ch) + "\n")
        Path(row["nml"]).write_text(txt)
    with open(W / "chunks.txt", "w") as f:
        for r in rows:
            f.write(f"{r['tag']} {r['nml']} {r['log']}\n")
    plan = dict(name=name, kind=kind, workdir=str(W), n_ids=sum(len(c) for c in chunks), n_chunks=len(chunks),
                chunks=rows, overrides=overrides or {}, template=str(template) if "\n" not in str(template) else "<text>",
                created_utc=_now(), run_id=run_id, moved_aside=aside)
    (W / "plan.json").write_text(json.dumps(plan, indent=1, default=str) + "\n")
    return plan


def _move_aside(W, name):
    """Move the results of an earlier plan of this name to W/old/<time>.  Returns that folder, or None."""
    pat = re.escape(name) + r"_c\d{3,}"
    old = [p for sub in ("out", "logs", "nml", "lists") for p in sorted((W / sub).iterdir()) if re.match(pat + r"\.", p.name)]
    old += [p for p in (W / "data").iterdir() if re.fullmatch(pat, p.name)]
    if not old:
        return None
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    dst = next(d for d in (W / "old" / (stamp + x) for x in ["", *(f"_{i}" for i in range(1, 1000))]) if not d.exists())
    for p in old + [q for q in (W / "plan.json", W / "chunks.txt") if q.exists()]:
        to = dst / p.relative_to(W)
        to.parent.mkdir(parents=True, exist_ok=True)
        os.replace(p, to)
    return str(dst)


def _plan(plan):
    P = plan if isinstance(plan, dict) else json.loads((Path(plan) / "plan.json").read_text())
    if "run_id" in P:                                 # older saved plans predate the marker
        with open(P["chunks"][0]["nml"]) as f:
            if not f.readline().rstrip().endswith(" run=" + P["run_id"]):
                raise ValueError("stale plan: the namelists belong to another run")
    return P


def run_local(plan, exe="snlc_fit.exe", chunks=None, env=None, workers=1, timeout=None):
    """Run chunks here (a laptop test, or inside your own batch job).  One log per chunk, ending with a line
    'SNCANDLER_CHUNK tag rc=.. sec=..'.  Returns a table chunk, tag, rc, sec."""
    from concurrent.futures import ThreadPoolExecutor
    P = _plan(plan)

    def one(r):
        t0 = time.time()
        with open(r["log"], "w") as fl:
            try:
                rc = subprocess.run([exe, r["nml"]], cwd=Path(r["prefix"]).parent, stdout=fl, stderr=subprocess.STDOUT,
                                    env=None if env is None else {**os.environ, **env}, timeout=timeout).returncode
            except subprocess.TimeoutExpired:
                rc = -9
        sec = time.time() - t0
        with open(r["log"], "a") as fl:
            fl.write(f"\n{CHUNK_LINE} {r['tag']} rc={rc} sec={sec:.1f}\n")
        return dict(chunk=r["chunk"], tag=r["tag"], rc=rc, sec=round(sec, 1))
    selected = None if chunks is None else set(chunks)
    todo = [r for r in P["chunks"] if selected is None or r["chunk"] in selected]
    with ThreadPoolExecutor(max(1, int(workers))) as ex:
        return pd.DataFrame(list(ex.map(one, todo)))


def _header(scheduler, name, walltime, out, n=None, mem=None, account=None, partition=None, max_parallel=None, extra=()):
    if scheduler == "slurm":
        h = ["#!/bin/bash", f"#SBATCH --job-name={name}", f"#SBATCH --time={walltime}", f"#SBATCH --output={out}", "#SBATCH --ntasks=1", "#SBATCH --cpus-per-task=1"]
        h += [f"#SBATCH --array=1-{n}" + (f"%{max_parallel}" if max_parallel else "")] * bool(n)
        h += [f"#SBATCH --mem={mem}"] * bool(mem) + [f"#SBATCH --account={account}"] * bool(account) + [f"#SBATCH --partition={partition}"] * bool(partition)
        return h + [f"#SBATCH {e}" for e in extra], "${SLURM_ARRAY_TASK_ID}", "sbatch"
    if scheduler == "sge":
        h = ["#!/bin/bash -l", f"#$ -N {name}", f"#$ -l h_rt={walltime}", "#$ -j y", f"#$ -o {out}"]
        h += [f"#$ -t 1-{n}"] * bool(n) + [f"#$ -tc {max_parallel}"] * bool(max_parallel and n)
        h += [f"#$ -P {account}"] * bool(account) + [f"#$ -q {partition}"] * bool(partition)
        return h + [f"#$ {e}" for e in extra], "${SGE_TASK_ID}", "qsub"
    raise ValueError("scheduler is 'slurm' or 'sge'")


def _write_script(path, head, body, sub):
    p = Path(path)
    p.write_text("\n".join(head + [""] + [b for b in body if b]) + "\n")
    p.chmod(0o755)
    return str(p), f"{sub} {shlex.quote(str(p))}"


def job_script(plan, scheduler="slurm", setup="", exe="snlc_fit.exe", walltime="04:00:00", mem=None, account=None,
               partition=None, max_parallel=None, extra=(), path=None):
    """Write an array job that runs chunk i of the plan as task i (1-based for both schedulers).  Returns
    (script path, submit command).

    setup        shell lines run first: module loads, 'export SNDATA_ROOT=...', 'source your_snana_env.sh'
    mem          Slurm --mem.  SGE memory resources differ between sites (h_vmem, mem_free, mem_per_core): give
                 them in extra, e.g. extra=['-l mem_per_core=4G'].
    account      Slurm --account, SGE -P;  partition: Slurm --partition, SGE -q
    max_parallel at most this many tasks at once (Slurm %k, SGE -tc k)
    extra        more scheduler lines, without the '#SBATCH' / '#$' prefix
    The script needs only bash, sed and the executable: no Python on the node.
    """
    P = _plan(plan)
    W = Path(P["workdir"])
    out = f"{W}/logs/batch_%A_%a.out" if scheduler == "slurm" else f"{W}/logs/"
    h, idx, sub = _header(scheduler, P["name"], walltime, out, P["n_chunks"], mem, account, partition, max_parallel, extra)
    guard = ""
    if "run_id" in P:
        marker = shlex.quote(" run=" + P["run_id"])
        guard = f'read -r HEADER < "$NML" && [[ $HEADER == *{marker} ]] || {{ echo "stale plan"; exit 2; }}'
    body = [setup.strip(), "export OMP_NUM_THREADS=1", f'I={idx}', '[[ $I =~ ^[1-9][0-9]*$ ]] || exit 2',
            f'LINE=$(sed -n "${{I}}p" {shlex.quote(str(W / "chunks.txt"))})',
            'read -r TAG NML LOG <<< "$LINE"', '[ -n "$NML" ] || { echo "no chunk $I"; exit 2; }', guard,
            f"cd {shlex.quote(str(W / 'out'))} || exit 2", "T0=$(date +%s)",
            f'{shlex.quote(str(exe))} "$NML" > "$LOG" 2>&1', "RC=$?",
            f'echo "{CHUNK_LINE} $TAG rc=$RC sec=$(( $(date +%s) - T0 ))" >> "$LOG"', "exit $RC"]
    return _write_script(path or W / f"submit_{scheduler}.sh", h, body, sub)


def command_script(cmd, path, scheduler="slurm", setup="", cwd=None, log=None, name="snana", walltime="04:00:00", **kw):
    """One batch job running cmd (a list, e.g. sim_command(...)) in cwd, output to log, ending with the SNCANDLER_CHUNK
    line read_log understands.  kw: mem, account, partition, extra as in job_script.  Returns (path, submit command)."""
    path = Path(path).absolute()                         # the job changes folder before it writes the log
    log = str(Path(log or path.with_suffix(".LOG")).absolute())
    h, _, sub = _header(scheduler, name, walltime, log + ".batch", **kw)
    body = [setup.strip(), "export OMP_NUM_THREADS=1", f"cd {shlex.quote(str(Path(cwd or path.parent).absolute()))} || exit 2", "T0=$(date +%s)",
            " ".join(shlex.quote(str(c)) for c in cmd) + f" > {shlex.quote(log)} 2>&1", "RC=$?",
            f'echo "{CHUNK_LINE} {name} rc=$RC sec=$(( $(date +%s) - T0 ))" >> {shlex.quote(log)}', "exit $RC"]
    return _write_script(path, h, body, sub)


def read_log(path):
    """What a snlc_fit or snlc_sim log says: rc (from the SNCANDLER_CHUNK line), graceful end, fatal error, ids accepted by
    the CID list (CUTSTAT CID), supernovae after fitter cuts, SNANA version."""
    p = Path(path)
    if not p.exists():
        return dict(log_found=False, rc=None, graceful=False, fatal=False, n_cid=None, n_fitted=None)
    t = p.read_text(errors="replace")
    rc = re.findall(rf"{CHUNK_LINE}\s+\S+\s+rc=(-?\d+)", t[-400:])
    g = lambda rx: (lambda m: int(m[-1]) if m else None)(re.findall(rx, t))
    v = re.search(r"SNANA_VERSION[:=\s]+(\S+)", t)
    return dict(log_found=True, rc=int(rc[-1]) if rc else None, graceful=any(s in t for s in GRACEFUL), fatal=any(s in t for s in FATAL),
                n_cid=g(r"CUTSTAT:\s+CID\s+(\d+)"), n_fitted=g(r"Finished processing\s+(\d+)\s+SN after fitter cuts"),
                snana_version=v.group(1) if v else None)


def _fitres_lines(path):
    head, names, rows, short = [], None, [], 0
    with _open(path) as f:
        for raw in f:
            if names is None and raw.lstrip().startswith("#"):
                head.append(raw.lstrip())
            ln = raw.partition("#")[0].strip()             # same word count as lightcurves.read_fitres
            if ln.startswith("VARNAMES:"):
                if names is not None and ln.split() != names:
                    raise ValueError(f"{path}: two different VARNAMES lines")
                names = ln.split()
            elif ln.startswith("SN:"):
                rows.append(ln + "\n")
    if names is not None:
        count = len(rows)
        rows = [ln for ln in rows if len(ln.split()) >= len(names)]
        short = count - len(rows)
    return head, names, rows, short


def _snid(path):
    """SNID in the header of a text light curve (gz allowed): what SNANA prints as CID.  None if there is none."""
    p = next((q for q in (Path(path), Path(str(path) + ".gz")) if q.exists()), None)
    if p is None:
        return None
    with _open(p) as f:
        for ln in f:
            m = re.match(r"\s*SNID:\s*(\S+)", ln)
            if m or ln.startswith("OBS:"):
                return m.group(1) if m else None
    return None


def merge_fits(plan, out=None, expect=None):
    """Join the chunk FITRES tables and check that nothing was lost.  Returns (table, report).

    report: ok, problems (chunk failures, header or SNANA-version mismatch, short rows, duplicated ids, ids that were
    not asked for), missing (asked for, absent: SNANA cuts are a legitimate reason, read them), ignored (missing ids
    the namelist's SNCCID_IGNORE names), chunks (one row each: n asked, CUTSTAT CID, fitted, rows, rc, graceful),
    ids_checked (False when a text run has files whose SNID is not known: then missing holds only those that are, and
    fewer rows than files are a problem).
    A table older than its namelist belongs to an earlier plan and is left out.  Chunks with different VARNAMES are joined
    by column name, on the columns that all have.
    out: path of the merged text table (header comments of the first chunk, one VARNAMES, all SN rows).
    expect: ids you meant to fit, default all ids of the plan (text runs: the SNID in each light-curve file).
    """
    P = _plan(plan)
    rows, problems, parts, head0, ids, n_unknown = [], [], [], None, [], 0
    for r in P["chunks"]:
        lf = Path(r["ids_file"])
        asked = [s.strip() for s in lf.read_text().split() if s.strip()]
        cids = asked if P["kind"] == "fits" else [_snid(lf.parent / fn) for fn in asked]
        n_unknown += cids.count(None)
        ids += [i for i in cids if i is not None]
        lg = read_log(r["log"])
        f = next((Path(r["prefix"] + s) for s in (".FITRES.TEXT", ".FITRES.TEXT.gz", ".FITRES") if Path(r["prefix"] + s).exists()), None)
        row = dict(chunk=r["chunk"], tag=r["tag"], n_asked=len(asked), **{k: lg[k] for k in ("rc", "graceful", "fatal", "n_cid", "n_fitted")}, n_rows=None)
        if f is None:
            problems.append(f"{r['tag']}: no FITRES table")
        elif Path(r["nml"]).exists() and f.stat().st_mtime < Path(r["nml"]).stat().st_mtime:
            problems.append(f"{r['tag']}: the FITRES table is older than its namelist (an earlier plan?) and is left out")
        else:
            head, names, lines, short = _fitres_lines(f)
            row["n_rows"] = len(lines)
            ver = next((m[1] for h in head if (m := re.match(r"#\s*SNANA_VERSION[:=\s]+(\S+)", h))), lg.get("snana_version"))
            row["snana_version"] = ver
            if names is None:
                problems.append(f"{r['tag']}: no VARNAMES line; its {len(lines)} rows are left out")
            elif "CID" not in names or len(set(names)) != len(names):
                problems.append(f"{r['tag']}: missing CID or repeated VARNAMES; its {len(lines)} rows are left out")
            else:
                head0 = head if head0 is None else head0
                parts.append((r["tag"], names, lines))
            if short:
                problems.append(f"{r['tag']}: {short} SN rows shorter than VARNAMES")
            if lg["n_fitted"] is not None and lg["n_fitted"] != len(lines) + short:
                problems.append(f"{r['tag']}: log says {lg['n_fitted']} fitted, table has {len(lines) + short} rows")
        if not lg["log_found"]:
            problems.append(f"{r['tag']}: no log")
        elif lg["rc"] not in (0, None) or lg["fatal"] or not lg["graceful"]:
            problems.append(f"{r['tag']}: rc={lg['rc']} graceful={lg['graceful']} fatal={lg['fatal']}")
        rows.append(row)
    names0 = parts[0][1] if parts else None
    odd = [tag for tag, names, _ in parts if names != names0]
    if odd:                                              # by name, never by position
        keep = [n for n in names0 if all(n in names for _, names, _ in parts)]
        gone = sorted({n for _, names, _ in parts for n in names} - set(keep))
        problems.append(f"{', '.join(odd[:5])}: VARNAMES differ from the first chunk; joined by name" + (f", without {gone}" if gone else ""))
        parts = [(tag, keep, [_pick(ln, names, keep) for ln in lines]) for tag, names, lines in parts]
        names0 = keep
    all_rows = [ln for _, _, lines in parts for ln in lines]
    ch = pd.DataFrame(rows)
    vers = set(ch.get("snana_version", pd.Series(dtype=object)).dropna())
    if len(vers) > 1:
        problems.append(f"chunks ran different SNANA versions: {sorted(vers)}")
    cid_col = names0.index("CID") if names0 else None
    got = [ln.split()[cid_col] for ln in all_rows]
    s = pd.Series(got, dtype=object)
    dup = sorted(set(s[s.duplicated()]))
    checked = expect is not None or not n_unknown
    exp = [_label(i) for i in (ids if expect is None else expect)]
    n_exp = len(exp) + (0 if checked else n_unknown)
    missing = sorted(set(exp) - set(got))
    unexpected = sorted(set(got) - set(exp)) if checked else []
    if not checked and len(got) != n_exp:
        problems.append(f"text run: {n_exp} files gave {len(got)} rows, and {n_unknown} files hold no SNID, so not every lost supernova has a name; give expect")
    if dup:
        problems.append(f"{len(dup)} ids appear twice: {dup[:5]}")
    if unexpected:
        problems.append(f"{len(unexpected)} ids not asked for: {unexpected[:5]}")
    ign = set()
    for r in P["chunks"]:
        if Path(r["nml"]).exists():
            v = read_namelist(Path(r["nml"])).get("SNLCINP", {}).get("SNCCID_IGNORE", "")
            ign |= set(re.findall(r"[^\s,'\"]+", v))
    if out is not None:
        with open(out, "w") as fo:
            fo.writelines(head0 or [])
            fo.write(" ".join(names0 or []) + "\n")
            fo.writelines(all_rows)
    text = "".join([" ".join(names0 or ["VARNAMES:"]) + "\n"] + all_rows)
    table = _read_fitres_text(text) if names0 else pd.DataFrame()
    rep = dict(ok=not problems, problems=problems, n_expected=n_exp, n_rows=len(got), missing=[m for m in missing if m not in ign],
               ignored=[m for m in missing if m in ign], unexpected=unexpected, duplicated=dup, ids_checked=checked, chunks=ch, merged_at=_now())
    return table, rep


def _pick(line, names, keep):
    """A complete SN row cut to the columns in keep."""
    w = line.split()
    return " ".join(w[names.index(n)] for n in keep) + "\n"


def _fitres(x):
    """DataFrame (copied), FITRES text (holds a newline) or path."""
    if isinstance(x, pd.DataFrame):
        return x.copy()
    return _read_fitres_text(x) if "\n" in str(x) else read_fitres(x)


def _read_fitres_text(text):
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".FITRES", delete=False) as f:
        f.write(text)
    try:
        return read_fitres(f.name)
    finally:
        os.unlink(f.name)


# ------------------------------------------------------------------ BBC / SALT2mu output
def read_m0dif(path, min_nfit=3):
    """SALT2mu .M0DIF -> table (columns as written, plus zlo, zhi, ok) with attrs['header'] = {REF/FIT name: (value, error)}.
    A blinded run states its reference as a formula ('0.6850 + 0.0600*cos(23434.0)'): that text is then the value.

    ok = NFIT >= min_nfit, finite, 0 < MUDIFERR < 10 and |MUDIF| < 10 (empty bins carry placeholders).  Refuses two
    VARNAMES lines, a ROW of the wrong length, missing columns and overlapping or unordered bins.
    """
    names, rows, hdr = None, [], {}
    for ln in _text(path).split("\n"):
        if ln.startswith("VARNAMES:"):
            if names is not None:
                raise ValueError("two VARNAMES lines")
            names = ln.split()[1:]
        elif ln.startswith("ROW:"):
            f = ln.split()[1:]
            if names is None or len(f) != len(names):
                raise ValueError(f"malformed ROW line: {ln.strip()!r}")
            rows.append(f)
        elif ln.startswith("#"):
            m = re.match(r"#\s+(REF|FIT)\s+([^\s:]+)\s*:\s*(\S.*?)\s*$", ln)
            if m:
                v = re.fullmatch(r"([-+]?[0-9.]+(?:[eE][-+]?\d+)?)(?:\s*\+-\s*([-+]?[0-9.]+(?:[eE][-+]?\d+)?))?", m.group(3))
                hdr[f"{m.group(1)} {m.group(2)}"] = (float(v.group(1)), float(v.group(2)) if v.group(2) else None) if v else (m.group(3), None)
    if names is None:
        raise ValueError("no VARNAMES")
    t = pd.DataFrame(rows, columns=names).apply(pd.to_numeric, errors="coerce")
    lo = next((c for c in ("zHDMIN", "zMIN") if c in t), None)
    hi = next((c for c in ("zHDMAX", "zMAX") if c in t), None)
    need = [c for c in ("ROW", "MUDIF", "MUDIFERR", "NFIT") if c not in t] + ([] if lo and hi else ["zHDMIN/zHDMAX"])
    if need:
        raise ValueError(f"M0DIF without {need}")
    t["zlo"], t["zhi"] = t[lo], t[hi]
    if not (np.all(t.zhi > t.zlo) and np.all(t.zlo.to_numpy()[1:] >= t.zhi.to_numpy()[:-1] - 1e-7)):
        raise ValueError("bins overlap or are out of order")
    e, m = t.MUDIFERR, t.MUDIF
    t["ok"] = (t.NFIT >= min_nfit) & np.isfinite(e) & (e > 0) & (e < 10) & np.isfinite(m) & (m.abs() < 10)
    t.attrs["header"] = hdr
    return t


def _bins(t, sel):
    if sel is None:
        return np.zeros(len(t), bool)
    if isinstance(sel, slice):
        k = np.zeros(len(t), bool)
        k[sel] = True
        return k
    a, b = sel
    return ((t.zlo >= a - 1e-9) & (t.zhi <= b + 1e-9)).to_numpy()


def m0dif_contrast(ref, near, far):
    """Fixed weights q: inverse-variance means of the far bins minus the near bins, weights from ref (ref's errors only).
    near, far: slice of bin positions or (zmin, zmax), bins wholly inside.  Refuses a chosen bin that is not ok or is on
    both sides."""
    t = read_m0dif(ref) if not isinstance(ref, pd.DataFrame) else ref
    q = np.zeros(len(t))
    if (_bins(t, near) & _bins(t, far)).any():
        raise ValueError("a bin is in both near and far")
    for sign, sel in ((-1, near), (1, far)):
        k = _bins(t, sel)
        if not k.any() or not t.ok[k].all():
            raise ValueError("contrast has an empty side or a bin with inadequate support")
        v = t.MUDIFERR.to_numpy(float)[k] ** -2
        q[k] = sign * v / v.sum()
    return q


def _same_z(o, n):
    """Bins whose mean redshifts agree so well that MUREF of one cosmology moves by less than 0.5 mmag (d mu = 2.2 dz / z);
    None without a redshift column."""
    z = next((c for c in ("zHD", "z") if c in o and c in n), None)
    return None if z is None else (2.5 * np.abs(o[z] - n[z]) / o[z].abs() <= 5e-4).to_numpy()


def _other_reference(o, n, ok):
    """'' when both runs state one reference cosmology or show the same MUREF, 'not stated' when nothing tells, else what
    differs.  With a different reference MUREF differs at the same mean redshift."""
    a, b = [{k.replace("Omega_L", "Omega_DE"): v[0] for k, v in x.attrs.get("header", {}).items() if k.startswith("REF ")} for x in (o, n)]    # one parameter, two spellings
    both = sorted(a.keys() & b.keys())
    bad = [f"{k} {a[k]} / {b[k]}" for k in both if (a[k] != b[k] if str in (type(a[k]), type(b[k])) else abs(a[k] - b[k]) > 1e-6)]
    if bad:
        return ", ".join(bad)
    same = _same_z(o, n)
    if same is not None and "MUREF" in o and "MUREF" in n:
        d = np.abs(o.MUREF - n.MUREF).to_numpy(float)[ok & same]
        d = d[np.isfinite(d)]
        if len(d):
            return f"MUREF by up to {d.max():.4f} mag at the same redshift" if d.max() > 0.003 else ""
    return "" if both else "not stated"


def compare_m0dif(old, new, ref=None, near=None, far=None, min_nfit=3, atol_edges=5.2e-6):
    """new minus old per bin (mmag) and, with near and far, the fixed contrast delta_q_mmag = 1000 q.(new - old)
    with q from ref (default old).  Bins must agree to atol_edges.  The two MUDIFERR columns do NOT give the error
    of a difference of fits to shared supernovae: resample hosts and rerun for that.
    MUDIF is relative to the run's own reference cosmology.  If the two differ (header REF values, or MUREF at the same
    redshift), MUDIF + MUREF is compared where the bins' mean redshifts agree, and ValueError is raised where they do
    not (MUREF then differs for that reason too).  reference: 'same', 'not stated' or what was done."""
    def bins(x):
        if not isinstance(x, pd.DataFrame):
            return read_m0dif(x, min_nfit)
        # Bin edges and MUDIF arrays must be compared in the same order. A retained pandas index
        # after reordering would align only the former, hiding a mismatch in redshift.
        t = x.reset_index(drop=True)
        t["ok"] = t.ok & (t.NFIT >= min_nfit)
        return t

    o, n = bins(old), bins(new)
    r = o if ref is None else bins(ref)
    for x in (o, n):
        if not len(x) or len(x) != len(r) or not np.allclose(x[["zlo", "zhi"]], r[["zlo", "zhi"]], atol=atol_edges, rtol=0):
            raise ValueError("bin edges differ")
    ok = (o.ok & n.ok).to_numpy()
    other, (mo, mn) = _other_reference(o, n, ok), (o.MUDIF.to_numpy(float), n.MUDIF.to_numpy(float))
    if other and other != "not stated":
        same = _same_z(o, n)
        if same is None or not same[ok].all() or any("MUREF" not in x or not np.isfinite(x.MUREF[ok]).all() for x in (o, n)):
            raise ValueError(f"the runs have different reference cosmologies ({other}), and without MUREF at the same mean redshifts MUDIF cannot be compared: run both with one reference")
        mo, mn = mo + o.MUREF.to_numpy(float), mn + n.MUREF.to_numpy(float)
        other = f"different ({other}): MUDIF + MUREF compared"
    tab = pd.DataFrame(dict(zlo=r.zlo, zhi=r.zhi, nfit_old=o.NFIT, nfit_new=n.NFIT, ok=ok,
                            delta_mmag=np.where(ok, 1000 * (mn - mo), np.nan)))
    out = dict(table=tab, old_count=int(o.NFIT.sum()), new_count=int(n.NFIT.sum()), reference=other or "same")
    if near is not None or far is not None:
        q = m0dif_contrast(r, near, far)
        k = q != 0
        if not ok[k].all():
            raise ValueError("contrast contains a bin with inadequate support")
        out.update(contrast=q, delta_q_mmag=float(1000 * (q[k] @ mn[k]) - 1000 * (q[k] @ mo[k])))
    return out


def read_bbc_params(path):
    """Fitted parameters from a SALT2mu FITRES header ('#  alpha0 = 0.15 +- 0.01') or a FITPAR file
    ('# FITPAR:  alpha0 = ...').  {name: (value, error)}; M0 bins keep SALT2mu's names."""
    out = {}
    for ln in _text(path).split("\n"):
        m = re.match(r"^#\s*(?:FITPAR:)?\s*(\S+)\s*=\s*([-+0-9.eE]+)\s*\+-\s*([-+0-9.eE]+)", ln)
        if m:
            out[m.group(1)] = (float(m.group(2)), float(m.group(3)))
    return out


# ------------------------------------------------------------------ two FITRES tables, row by row
_KEY = (("x1", 4), ("c", 4), ("mB", 4), ("PKMJD", 2), ("x1ERR", 4), ("cERR", 4), ("mBERR", 4), ("zHEL", 5), ("MWEBV", 4))


def _nmad(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else float("nan")


def _stats(d, ndec=None):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if not len(d):
        return {"n": 0}
    o = {"n": int(len(d)), "median": float(np.median(d)), "nmad": _nmad(d), "mean": float(np.mean(d)), "max_abs": float(np.max(np.abs(d)))}
    if ndec is not None:
        o[f"n_identical_to_{ndec}dp"] = int(np.sum(np.abs(d) < 0.5 * 10 ** -ndec + 1e-12))
    return o


def _ids(column):
    """Preserve printed identifiers. Absent keys must never form a match by becoming the string 'nan'."""
    ids = column.astype(str).str.strip() if column.dtype.kind in "iu" else pd.Series([_label(v) for v in column], column.index, dtype=object)
    if column.isna().any() or (ids == "").any():
        raise ValueError(f"missing or empty {column.name} in the match keys")
    return ids


def compare_fitres(a, b, on="CID", all_columns=False, atol=0.0):
    """Same supernovae in two FITRES tables (a = ours, b = reference; DataFrames or paths).  Returns (summary, rows).

    summary: the keys (n_ours, n_ref, n_common, n_only_ours, n_only_ref; d_x1, d_c,
    d_mB, d_PKMJD and errors with median, NMAD, max |delta| and the number equal to the printed decimals; error ratios;
    outlier fractions among finite pairs; the same inside |x1| < 3, |c| < .3 of the reference), plus n_dup_ours / n_dup_ref (dropped
    after the first: match on ('CID', 'IDSURVEY') when ids repeat across surveys).
    all_columns: summary['columns'] has, for every shared column, the rows that differ by more than atol (text: !=)
    and the largest |delta|; 'identical_shared' (every shared row equal) and 'identical' (also the same columns and ids,
    no duplicate ids or short rows): the test that a chunked fit is identical to a one-piece fit.
    rows: one row per shared id with a, b and delta of each compared column.
    """
    A, B = _fitres(a), _fitres(b)
    on = [on] if isinstance(on, str) else list(on)
    for X in (A, B):
        X["_cid"] = list(zip(*(_ids(X[c]) for c in on)))
    da, db = int(A._cid.duplicated().sum()), int(B._cid.duplicated().sum())
    A, B = A.drop_duplicates("_cid"), B.drop_duplicates("_cid")
    m = A.merge(B, on="_cid", suffixes=("_o", "_r"))
    rec = {"n_ours": int(len(A)), "n_ref": int(len(B)), "n_common": int(len(m)),
           "n_short_ours": A.attrs.get("rows_too_short", 0), "n_short_ref": B.attrs.get("rows_too_short", 0),
           "n_only_ours": int(len(set(A._cid) - set(B._cid))), "n_only_ref": int(len(set(B._cid) - set(A._cid))), "n_dup_ours": da, "n_dup_ref": db}
    for q, nd in _KEY:
        if f"{q}_o" in m and f"{q}_r" in m:
            rec[f"d_{q}"] = _stats(m[f"{q}_o"] - m[f"{q}_r"], nd)
    for q in ("x1ERR", "cERR", "mBERR"):
        if f"{q}_o" in m and f"{q}_r" in m:
            x, y = (m[f"{q}_{side}"].to_numpy(float, na_value=np.nan) for side in ("o", "r"))
            good = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
            rec[f"n_ratio_{q}"] = int(good.sum())
            rec[f"ratio_{q}"] = float(np.median(x[good] / y[good])) if good.any() else np.nan
    if "d_x1" in rec and "c_o" in m and "mB_o" in m:
        rec["outlier_frac"] = {}
        for q, thresholds in (("x1", (.05, .1)), ("c", (.01, .02)), ("mB", (.01, .02))):
            d = (m[f"{q}_o"] - m[f"{q}_r"]).abs()
            d = d[np.isfinite(d)]
            for limit in thresholds:
                rec["outlier_frac"][f"d{q}>{limit}"] = float((d > limit).mean()) if len(d) else np.nan
        cut = (m.x1_r.abs() < 3) & (m.c_r.abs() < 0.3)
        rec["n_common_ref_x1lt3_clt0p3"] = int(cut.sum())
        for q in ("x1", "c", "mB"):
            rec[f"d_{q}_refcut"] = _stats((m[f"{q}_o"] - m[f"{q}_r"])[cut], 4)
    shared = [c for c in A.columns if c in B.columns and c not in ("_cid", "VARNAMES:")]
    cols = shared if all_columns else [q for q, _ in _KEY if q in shared]
    rows = {"id": m._cid.map("|".join).to_numpy()}
    crow = []
    for c in cols:
        x, y = m[f"{c}_o"], m[f"{c}_r"]
        num = pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y)
        if num:
            if pd.api.types.is_integer_dtype(x) and pd.api.types.is_integer_dtype(y):
                # Subtract as Python integers before converting the difference to float. Neighbouring
                # 64-bit HOST_OBJID values can have the very same float64 representation.
                d = (x.astype(object) - y.astype(object)).to_numpy(float, na_value=np.nan)
            else:
                d = x.to_numpy(float, na_value=np.nan) - y.to_numpy(float, na_value=np.nan)
            both_nan = (x.isna() & y.isna()).to_numpy()
            diff = ~both_nan & ~(np.abs(d) <= atol)
            rows[c + "_a"], rows[c + "_b"], rows[c + "_delta"] = x.array, y.array, d
            crow.append(dict(column=c, n_differ=int(diff.sum()), max_abs=float(np.nanmax(np.abs(d))) if np.isfinite(d).any() else np.nan))
        else:
            diff = x.astype(str).str.strip().to_numpy() != y.astype(str).str.strip().to_numpy()
            rows[c + "_a"], rows[c + "_b"] = x.to_numpy(), y.to_numpy()
            crow.append(dict(column=c, n_differ=int(diff.sum()), max_abs=np.nan))
    rows = pd.DataFrame(rows)
    if all_columns:
        rec["columns"] = pd.DataFrame(crow, columns=["column", "n_differ", "max_abs"])
        rec["columns_only_ours"] = sorted(set(A) - set(B))
        rec["columns_only_ref"] = sorted(set(B) - set(A))
        rec["identical_shared"] = bool(not rec["columns"].n_differ.any())
        rec["identical"] = bool(set(A) == set(B) and rec["identical_shared"] and not any(
            (rec["n_only_ours"], rec["n_only_ref"], rec["n_short_ours"], rec["n_short_ref"], da, db)))
    return rec, rows


# ------------------------------------------------------------------ simulation input ('KEY: value' files)
SIM_REQUIRED = ("GENVERSION", "GENMODEL", "SIMLIB_FILE", "KCOR_FILE", "GENRANGE_REDSHIFT", "GENRANGE_PEAKMJD", "GENFILTERS", "RANSEED")
SIM_INCLUDE = ("INPUT_INCLUDE_FILE", "INPUT_FILE_INCLUDE")                  # both spellings are SNANA's
SIM_ALTERNATIVE = {"KCOR_FILE": "CALIB_FILE"}                               # the newer name of the same file
SIM_REPEATABLE = SIM_INCLUDE + (
    "CUTWIN_SNRMAX", "CUTWIN_SNRMAX2", "GENOPT", "GENOPT_GLOBAL", "GENOPT(NON1A)", "SIMGEN_DUMP", "CUTWIN_EPOCHS_SNRMIN",
    "LCLIB_CUTWIN", "SIMLIB_IDLOCK", "HOSTLIB_SPECBASIS_FILE", "GENMAG_OFF_ZP", "GENMAG_OFF_MODEL",
    "DNDZ", "DNDZ_NON1A", "DNDZ_NONIA", "DNDZ_PEC1A", "DNDZ_PECIA", "NON1A", "NONIA", "NON1ASED", "NONIASED", "PEC1A", "PECIA",      # a rate per redshift range, one line per template
    "ZVARIATION_POLY", "GENMAG_SMEAR_FILTER", "GENMAG_SMEARPAR_OVERRIDE", "WARP_SPECTRUM", "TAKE_SPECTRUM",
    "SIMSED_PARAM", "SIMSED_GRIDONLY", "SIMSED_WGTMAP_FILE", "FUDGESHIFT_ZPT_FILTER", "FUDGESCALE_FLUXERR_FILTER")
_SIM_KEY = r"[A-Za-z_][\w\-]*(?:[\(\[][^\s:]*[\)\]])?"                         # TAKE_SPECTRUM(WIDE/10), SIMSED_REDCOR(stretch,color)


def _sim_lines(text):
    """(key, value, first line, last line) per key; only SIMGEN_DUMP, whose list of names may run on, spans several lines."""
    out, doc, names = [], False, 0
    for i, ln in enumerate(text.split("\n")):
        s = re.split(r"#|(?:^|\s)[!%@]", ln, maxsplit=1)[0].strip()          # SNANA drops the words from one that starts with # ! % or @
        if s.startswith("DOCUMENTATION:"):
            doc = True
        if doc:
            doc = not s.startswith("DOCUMENTATION_END:")
            continue
        m = re.match(rf"^({_SIM_KEY}):(\s.*|)$", s)
        if m:
            k, v = m.group(1), m.group(2).strip()
            w = v.split()
            names = int(w[0]) - len(w) + 1 if k.startswith("SIMGEN_DUMP") and w and w[0].isdigit() else 0
            out.append((k, v, i, i))
        elif s and names > 0:
            k, v, a, _ = out[-1]
            out[-1] = (k, f"{v} {s}", a, i)
            names -= len(s.split())
    return out


def read_sim_input(text):
    """[(key, value, line number)] of the 'KEY: value' lines (repeats kept; comments removed, which in SNANA start with a word in
    #, !, % or @).  snlc_sim reads words, so an indented key counts.  The value of SIMGEN_DUMP includes the names on the
    lines below it.  Lines inside DOCUMENTATION blocks are skipped."""
    return [(k, v, i) for k, v, i, _ in _sim_lines(_text(text))]


def _sim_value(v):
    if isinstance(v, (list, tuple)):
        return " ".join(_sim_value(x) for x in v)
    return ("1" if v else "0") if isinstance(v, bool) else str(v)


def edit_sim_input(text, overrides, add_missing=True, marker="[sncandler removed]"):
    """Set 'KEY: value' lines.  The old line stays as a comment under the new one; an absent key is appended (refused
    with add_missing=False); value None only comments it out.  A list or tuple value is the words of one line, except
    for a repeatable key (CUTWIN_SNRMAX, GENOPT, ...), where a LIST gives one line per item.  A key present several
    times is refused unless it is repeatable and given a list.  Keys are case-sensitive, as in snlc_sim."""
    lines = _text(text).split("\n")
    where, tail, last = {}, [], {}
    for k, _, i, j in _sim_lines("\n".join(lines)):
        where.setdefault(k, []).append(i)
        last[i] = j
    for k, v in overrides.items():
        if not re.fullmatch(_SIM_KEY, k):
            raise ValueError(f"key {k!r}")
        at = where.get(k, [])
        many = isinstance(v, list) and k in SIM_REPEATABLE
        if len(at) > 1 and not many and v is not None:
            raise ValueError(f"{k} appears {len(at)} times: give a list (repeatable keys only) or edit by hand")
        if not at and not add_missing and v is not None:
            raise ValueError(f"{k} is not in the input")
        new = [] if v is None else ([f"{k}: {_sim_value(x)}" for x in v] if many else [f"{k}: {_sim_value(v)}"])
        for i in at:
            for j in range(i, last[i] + 1):
                lines[j] = f"# {marker} " + lines[j]
        if new and at:
            lines[at[0]] = "\n".join(new) + "\n" + lines[at[0]]
        elif new:
            tail += new
    return "\n".join(lines).rstrip("\n") + ("\n" + "\n".join(tail) if tail else "") + "\n"


def check_sim_input(text, env=None, check_files=False, required=SIM_REQUIRED):
    """Problems with a sim-input file, as a list of sentences (empty = none found).

    Looks for: missing required keys (one of NGENTOT_LC, NGEN_LC, NGEN_SEASON too; CALIB_FILE counts as KCOR_FILE), keys
    given twice that are not repeatable, $VARIABLES that env (default os.environ) cannot resolve, whitespace inside a file
    value, GENPDF_FILE together with GENPEAK / GENSIGMA of the same SALT2 parameter (SNANA then uses one silently), and with
    check_files, file values that do not exist (run this on the cluster).  Included files (INPUT_INCLUDE_FILE) are read
    where they exist and checked with the rest, also for a key that is in two of the files; one that cannot be read is named,
    and a key missing here may be in it.
    """
    env = dict(os.environ if env is None else env)

    def expand(v):
        return re.sub(r"\$\{?(\w+)\}?", lambda m: env.get(m.group(1), m.group(0)), v)
    kv, p, unread = read_sim_input(text), [], False
    included, seen = [], set()
    todo = [(k, v) for k, v, _ in kv if k in SIM_INCLUDE and v]
    for k, v in todo:                                        # grows while it runs: an included file may include another
        f = Path(expand(v.split()[0]))
        if f in seen:
            continue
        seen.add(f)
        if f.is_file():
            more = read_sim_input(f)
            included += more
            todo += [(k, v) for k, v, _ in more if k in SIM_INCLUDE and v]
        else:
            unread = True
            p.append(f"{k}: {f} was not read, so the keys in it are not checked")
    kv = kv + included
    keys = [k for k, _, _ in kv]                             # one key in two of the files stops SNANA, as twice in one file does
    have, hedge = set(keys), " (perhaps in the included file that was not read)" if unread else ""
    p += [f"missing {k}" + (f" / {SIM_ALTERNATIVE[k]}" if k in SIM_ALTERNATIVE else "") + hedge
          for k in required if not {k, SIM_ALTERNATIVE.get(k, k)} & have]
    if not {"NGENTOT_LC", "NGEN_LC", "NGEN_SEASON"} & have:
        p.append("missing NGENTOT_LC / NGEN_LC / NGEN_SEASON" + hedge)
    for k in sorted(set(keys)):
        if keys.count(k) > 1 and k not in SIM_REPEATABLE:
            p.append(f"{k} given {keys.count(k)} times")
    d = {k: v for k, v, _ in kv}
    if "GENPDF_FILE" in d:
        for par in ("SALT2x1", "SALT2c", "SALT2ALPHA", "SALT2BETA", "RV", "AV", "EBV"):
            if f"GENPEAK_{par}" in d or f"GENSIGMA_{par}" in d:
                p.append(f"GENPDF_FILE and GENPEAK/GENSIGMA_{par} both given: check which one SNANA uses")
    for k, v, _ in kv:
        for var in re.findall(r"\$\{?(\w+)\}?", v):
            if var not in env:
                p.append(f"{k}: ${var} is not set")
        if k.endswith(("_FILE", "_LIB")) or k in ("GENMODEL", "PATH_SNDATA_SIM"):
            val = v.split()[0] if v.split() else ""
            if len(v.split()) > 1 and k.endswith("_FILE"):
                p.append(f"{k}: value has whitespace")
            if check_files and ("/" in val or "$" in val):
                path = expand(val)
                if not (Path(path).exists() or Path(path + ".gz").exists()):
                    p.append(f"{k}: {path} does not exist")
    if "GENVERSION" in d and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_+\-]*", d["GENVERSION"]):
        p.append(f"GENVERSION {d['GENVERSION']!r}: use letters, digits, _, + and -")
    return p


def sim_command(input_file, overrides=None, exe="snlc_sim.exe"):
    """snlc_sim.exe command line with KEY VALUE overrides (SNANA's own mechanism; the input file stays untouched).
    A list value becomes several words.  Values with whitespace are refused."""
    cmd = [exe, str(input_file)]
    for k, v in (overrides or {}).items():
        w = _sim_value(v).split() if isinstance(v, (list, tuple)) else [_sim_value(v)]
        if any(re.search(r"\s", x) for x in w) or not w or not w[0]:
            raise ValueError(f"{k}: empty value or value with whitespace")
        cmd += [k] + w
    return cmd


# ------------------------------------------------------------------ GENPDF population files
def asym_gauss_map(var, lo, hi, step, peak, sig_lo, sig_hi):
    """One-dimensional map of an asymmetric Gaussian, PROB = exp(-(x - peak)^2 / 2 sig^2) with sig_lo below the peak
    and sig_hi above; the grid lo, lo + step, ..., hi is rounded to 10 decimals so SNANA sees uniform bins.  ValueError
    if step does not divide hi - lo."""
    if not np.isfinite([lo, hi, step, peak, sig_lo, sig_hi]).all() or min(step, sig_lo, sig_hi) <= 0:
        raise ValueError("give finite parameters and strictly positive step and Gaussian widths")
    n = int(round((hi - lo) / step)) + 1
    if n < 2 or abs((n - 1) * step - (hi - lo)) > 1e-6 * step:
        raise ValueError(f"step {step} does not divide {lo} to {hi}")
    x = np.round(lo + step * np.arange(n), 10)
    s = np.where(x < peak, sig_lo, sig_hi)
    return pd.DataFrame({var: x, "PROB": np.exp(-0.5 * ((x - peak) / s) ** 2)})


def _fmt(v):
    return f"{float(v):.10g}"


def genpdf_text(maps, keys=None, doc=None):
    """GENPDF file text.  maps: DataFrames whose columns are (generated variable, conditioning variables ..., PROB);
    keys: {KEY: value} lines (e.g. GENPEAK_SALT2ALPHA: 0.15, MAG_OFFSET); doc: text for a DOCUMENTATION block.
    The first variable varies fastest, as in the DES-SN5YR files.  Refuses what check_genpdf refuses."""
    out = []
    if doc:
        out += ["DOCUMENTATION:"] + ["    " + ln for ln in str(doc).strip().split("\n")] + ["DOCUMENTATION_END:", ""]
    for k, v in (keys or {}).items():
        out.append(f"{k}: {_sim_value(v)}")
    for t in maps:
        cols = list(t.columns)
        if cols[-1] != "PROB" or len(cols) < 2:
            raise ValueError(f"map columns {cols}: the last must be PROB")
        t = t.sort_values(cols[-2::-1], kind="stable")
        out += ["", "VARNAMES: " + " ".join(cols)] + ["PDF: " + " ".join(_fmt(v) for v in r) for r in t.to_numpy(float)]
    txt = "\n".join(out).lstrip("\n") + "\n\n"
    bad = check_genpdf(txt)
    if bad:
        raise ValueError("; ".join(bad))
    return txt


def write_genpdf(path, maps, keys=None, doc=None):
    """genpdf_text written to path.  Returns the path."""
    Path(path).write_text(genpdf_text(maps, keys, doc))
    return str(path)


def read_genpdf(path):
    """{'maps': [DataFrame per VARNAMES block], 'keys': {KEY: value}} from a GENPDF file (gz allowed)."""
    maps, keys, cur, doc = [], {}, None, False
    for ln in _text(path).split("\n"):
        if ln.lstrip().startswith("#"):
            continue                            # a comment inside a map is not a blank separator
        s = ln.split("#", 1)[0].strip()
        if s.startswith("DOCUMENTATION:"):
            doc = True
        if doc:
            doc = not s.startswith("DOCUMENTATION_END:")
            continue
        if s.startswith("VARNAMES:"):
            cur = (s.split()[1:], [])
            maps.append(cur)
        elif s.startswith("PDF:") and cur is not None:
            cur[1].append([float(x) for x in s.split()[1:len(cur[0]) + 1]])
        elif not s:
            cur = None if cur is not None and cur[1] else cur      # as in check_genpdf: a blank line ends a map once it has rows
        elif ":" in s:
            k, v = s.split(":", 1)
            keys[k.strip()] = v.strip()
    return dict(maps=[pd.DataFrame(r, columns=c) for c, r in maps], keys=keys)


def check_genpdf(text):
    """Problems SNANA would stop on (or worse, not stop on) in a GENPDF file.

    Per map: PROB last; generated variable not SIM_*; rows with the right number of words (a trailing comment must
    start with '#'); lines under 200 characters (SNANA reads 200); a PDF row after a blank line with no VARNAMES of
    its own (the blank line ends the map); every axis on a uniform grid (SNANA aborts at 1e-6 relative); the full
    grid present; PROB finite, not negative, not all zero.
    """
    p, cur, nmap, doc = [], None, 0, False
    blocks = []
    for i, ln in enumerate(_text(text).split("\n"), 1):
        s = ln.strip()
        if s.startswith("DOCUMENTATION:"):
            doc = True
        if doc:
            doc = not s.startswith("DOCUMENTATION_END:")
            continue
        if len(ln) >= 200:
            p.append(f"line {i} is {len(ln)} characters; SNANA reads 200")
        if s.startswith("VARNAMES:"):
            nmap += 1
            names = s.split("#", 1)[0].split()[1:]
            if len(names) < 2 or len(set(names)) != len(names):
                p.append(f"map at line {i}: give distinct variable names and PROB")
                cur = None
                continue
            cur = dict(names=names, rows=[], line=i)
            blocks.append(cur)
            if cur["names"][-1] != "PROB":
                p.append(f"map at line {i}: last variable must be PROB")
            if cur["names"][0].startswith("SIM_"):
                p.append(f"map at line {i}: generated variable {cur['names'][0]} has a SIM_ prefix")
        elif s.startswith("PDF:"):
            w = s.split()[1:]
            if cur is None:
                p.append(f"line {i}: PDF row outside a map (after a blank line?)")
                continue
            n = len(cur["names"])
            if len(w) < n or (len(w) > n and not w[n].startswith("#")):
                p.append(f"line {i}: {len(w)} words for {n} variables")
                continue
            try:
                cur["rows"].append([float(x) for x in w[:n]])
            except ValueError:
                p.append(f"line {i}: not a number")
        elif not s and cur is not None and cur["rows"]:
            cur = None
        elif s and cur is not None and cur["rows"] and not s.startswith("#"):
            p.append(f"line {i}: {s.split()[0]} inside a map: SNANA skips it (and aborts after 10); end the map with a blank line")
    for b in blocks:
        a = np.array(b["rows"], float)
        nm = f"map {'/'.join(b['names'])} (line {b['line']})"
        if not len(a):
            p.append(f"{nm}: no rows")
            continue
        pr = a[:, -1]
        if not np.all(np.isfinite(pr)) or (pr < 0).any() or not (pr > 0).any():
            p.append(f"{nm}: PROB must be finite, >= 0 and somewhere > 0")
        size = 1
        for j in range(a.shape[1] - 1):
            u = np.unique(a[:, j])
            if not np.isfinite(u).all():
                p.append(f"{nm}: {b['names'][j]} grid must be finite")
                continue
            size *= len(u)
            if len(u) > 2:
                d = np.diff(u)
                if np.max(np.abs(d - d[0])) > 1e-6 * abs(d[0]):
                    p.append(f"{nm}: {b['names'][j]} is not on a uniform grid")
        if size != len(a) or len({tuple(r) for r in a[:, :-1]}) != len(a):
            p.append(f"{nm}: {len(a)} rows for a {size}-point grid (missing or repeated nodes)")
    if not nmap:
        p.append("no VARNAMES map")
    return p


def population_check(draws, pdf_map, placeholder=-9.0):
    """Do simulated values follow a one-dimensional GENPDF map (columns var, PROB)?  Kolmogorov-Smirnov against the
    map's CDF with PROB linear between nodes (so the CDF is quadratic in each bin; mean and SD are exact too, checked
    against numerical integration on maps of 3 to 13 nodes).  Values equal to placeholder are dropped and counted: SIMGEN_DUMPALL
    writes -9 for events rejected before the parameter was drawn.  Use DUMPALL (every generated event), not the
    written events, which carry the survey selection."""
    from scipy import stats
    if pdf_map.shape[1] != 2 or pdf_map.columns[-1] != "PROB":
        raise ValueError("population_check requires a one-dimensional map (variable, PROB)")
    v = np.asarray(draws, float)
    bad = np.isclose(v, placeholder) | ~np.isfinite(v)
    v = v[~bad]
    x, pr = pdf_map.iloc[:, 0].to_numpy(float), pdf_map.PROB.to_numpy(float)
    o = np.argsort(x, kind="stable")
    x, pr = x[o], pr[o]
    if (len(x) < 2 or not np.isfinite(x).all() or (np.diff(x) <= 0).any()
            or not np.isfinite(pr).all() or (pr < 0).any() or not (pr > 0).any()):
        raise ValueError("give distinct finite nodes and nonnegative, finite PROB with positive integral")
    h, a, b = np.diff(x), pr[:-1], pr[1:]
    c = np.r_[0, np.cumsum(0.5 * (a + b) * h)]

    def cdf(q):
        q = np.clip(q, x[0], x[-1])
        i = np.clip(np.searchsorted(x, q, side="right") - 1, 0, len(h) - 1)
        u = q - x[i]
        return (c[i] + a[i] * u + 0.5 * (b[i] - a[i]) / h[i] * u ** 2) / c[-1]
    pdf_mean = float(np.sum(h / 6 * (x[:-1] * (2 * a + b) + x[1:] * (a + 2 * b))) / c[-1])
    lo, hi = x[:-1] - pdf_mean, x[1:] - pdf_mean
    pdf_sd = float(np.sqrt(np.sum(h / 12 * (a * (3 * lo ** 2 + 2 * lo * hi + hi ** 2) + b * (lo ** 2 + 2 * lo * hi + 3 * hi ** 2))) / c[-1]))
    ks = stats.kstest(v, cdf)
    return dict(n=int(len(v)), n_placeholder=int(bad.sum()), mean=float(v.mean()), sd=float(v.std(ddof=1)), pdf_mean=pdf_mean, pdf_sd=pdf_sd,
                ks_D=float(ks.statistic), ks_p=float(ks.pvalue), outside_map=int(((v < x[0]) | (v > x[-1])).sum()))


# ------------------------------------------------------------------ simulation truth
def read_sim_truth(path, prefix="SIM_"):
    """Truth of a simulation: SIM_* columns with CID as text.

    path  a FITRES table (fitted sims carry SIM_x1, SIM_c, SIM_mB, SIM_ZCMB, ...), a SIMGEN_DUMP / DUMPALL text file
          (VARNAMES / SN rows; its names have no SIM_ prefix, they are kept as written), a *_HEAD.FITS(.gz) file, or
          the GENVERSION folder (all HEAD files in it).
    """
    from .query import fits_table
    p = Path(path)
    heads = sorted(p.glob("*_HEAD.FITS*")) if p.is_dir() else ([p] if "_HEAD.FITS" in p.name else [])
    if heads:
        t = pd.concat([fits_table(gzip.decompress(h.read_bytes()) if h.name.endswith(".gz") else h.read_bytes()) for h in heads], ignore_index=True)
        t["CID"] = _ids(t["SNID"])
        return t[["CID"] + [c for c in t.columns if c.startswith(prefix)]].reset_index(drop=True)
    t = _fitres(path)
    n_short, n_read = t.attrs.get("rows_too_short", 0), t.attrs.get("rows_read", len(t))
    if n_short:                                          # SNANA prints an unknown FIELD as nothing: every row is then one word short
        text = f"{n_short} of {n_read} rows hold fewer words than VARNAMES" + (" (FIELD is blank in simulations without fields: leave it out of SIMGEN_DUMP)" if "FIELD" in t else "")
        if n_short == n_read:
            raise ValueError(text + ": no truth could be read")
        warnings.warn(text + " and are left out")
    t["CID"] = _ids(t["CID"])
    sim = [c for c in t.columns if c.startswith(prefix)]
    return t[["CID"] + sim] if sim else t


_TRUTH_NAMES = (("SIM_x1", "SIM_SALT2x1"), ("SIM_c", "SIM_SALT2c"), ("SIM_mB", "SIM_SALT2mB"), ("SIM_ZCMB", "SIM_REDSHIFT_CMB"),      # FITRES, HEAD file
                ("SIM_PKMJD", "SIM_PEAKMJD"))
_NO_TRUTH = (-9., -99., -999., -9999.)               # SNANA's codes for a parameter that was not drawn for this event


def truth_residuals(fitres, truth=None, pairs=(("x1", "SIM_x1"), ("c", "SIM_c"), ("mB", "SIM_mB"), ("PKMJD", "SIM_PEAKMJD"), ("zHD", "SIM_ZCMB"))):
    """Fitted minus true for each pair present.  Returns (rows, summary) with median, NMAD and, where an ERR column
    exists, n_pull, mean, SD and NMAD of the pulls using finite residuals with finite, positive errors.  An explicit truth table (joined on
    CID) supplies only the truth values, in place of embedded SIM_ columns. Its names may be those of a FITRES (SIM_x1, SIM_PKMJD)
    or of HEAD files (SIM_SALT2x1, SIM_PEAKMJD). ValueError if a fitted CID has two truths.
    A truth of -9, -99, -999 or -9999 is SNANA's code for a parameter that was not drawn, as x1 of a core-collapse supernova: nan here.
    pull_nmad is the width without the few failed fits that can rule pull_sd (one among 3,300 can move it from 0.9 to 2.4).
    rows.attrs: n_no_truth (fits without a truth row, left out with a warning), pairs_skipped (fitted, no truth column) and
    n_placeholder ({fitted name: rows without a true value}).
    mB: SNANA's SIM_mB uses the same 10.635 - 2.5 log10(x0) convention as the fit only for SALT2/SALT3 sims.
    Host dust: SIM_c is the intrinsic colour and SIM_mB the brightness before dust.  In a simulation with SIM_AV > 0, as in the
    dust models behind the DES and Roman examples of SNANA, d_c and d_mB therefore hold the dust and not only the error of the
    fit.  A warning then says so, rows gets SIM_EBV = SIM_AV / SIM_RV to regress on, and rows.attrs['n_dusty'] counts them."""
    t = _fitres(fitres)
    t["CID"] = _ids(t["CID"])
    n_no = 0
    source = t
    if truth is not None:
        tr = (truth if isinstance(truth, pd.DataFrame) else read_sim_truth(truth)).copy()
        tr["CID"] = _ids(tr["CID"])
        tr = tr[tr.CID.isin(t.CID)]                      # events that were never fitted may repeat a number
        if tr.CID.duplicated().any():
            raise ValueError(f"{int(tr.CID.duplicated().sum())} CIDs are in the truth twice, e.g. {tr.CID[tr.CID.duplicated()].iloc[0]}: join one simulation at a time")
        n_no = int((~t.CID.isin(tr.CID)).sum())
        if n_no:
            warnings.warn(f"{n_no} of {len(t)} fits have no truth row and are left out")
        # A second FITRES can contain its own x1 and x1ERR. Keep all measured values in the first
        # table and align only the truth to its order, including repeated fits of one event.
        t = t[t.CID.isin(tr.CID)].reset_index(drop=True)
        source = tr.set_index("CID").reindex(t.CID)
    rows, summ = pd.DataFrame({"CID": t.CID}), {}
    pairs = [(f, next((n for names in _TRUTH_NAMES if s in names for n in (s, *names) if n in source), s)) for f, s in pairs]
    rows.attrs.update(n_no_truth=n_no, n_placeholder={}, pairs_skipped=[f for f, s in pairs if f in t and s not in source])
    if {"SIM_AV", "SIM_RV"} <= set(source):
        av, rv = (source[c].to_numpy(float, na_value=np.nan) for c in ("SIM_AV", "SIM_RV"))
        dusty = (av > 0) & (rv > 0)
        rows.attrs["n_dusty"] = int(dusty.sum())
        if dusty.any():
            rows["SIM_EBV"] = np.divide(av, rv, out=np.zeros(len(t)), where=dusty)
            if {"c", "mB"} & {f for f, s in pairs if f in t and s in source}:
                warnings.warn(f"{dusty.sum()} of {len(t)} events have simulated host dust (median E(B-V) {np.median(rows.SIM_EBV[dusty]):.3f}): "
                              "SIM_c and SIM_mB are without it, so d_c and d_mB are not the errors of the fit alone")
    for f, s in pairs:
        if f in t and s in source:
            true = source[s].to_numpy(float, na_value=np.nan)
            code = np.isin(true, _NO_TRUTH)
            if code.any():
                rows.attrs["n_placeholder"][f] = int(code.sum())
            d = t[f].to_numpy(float, na_value=np.nan) - np.where(code, np.nan, true)
            rows[f"d_{f}"] = d
            finite = np.isfinite(d)
            o = dict(n=int(finite.sum()), median=float(np.median(d[finite])) if finite.any() else np.nan, nmad=_nmad(d))
            if f + "ERR" in t:
                err = t[f + "ERR"].to_numpy(float, na_value=np.nan)
                good = finite & np.isfinite(err) & (err > 0)
                pull = d[good] / err[good]
                o.update(n_pull=len(pull), pull_mean=float(pull.mean()) if len(pull) else np.nan,
                         pull_sd=float(pull.std(ddof=1)) if len(pull) > 1 else np.nan, pull_nmad=_nmad(pull))
            summ[f] = o
    return rows, summ
