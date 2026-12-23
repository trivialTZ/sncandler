"""Close a research project: find out what a result really reads, pack the rest, and be able to get it back.

  1. trace(script)        run a script and list every project file it opens; writing into the project is refused
  2. inventory(root)      every file with size and time;  code_graph() says which folder's code names which folder
  3. pack(root, folder)   one .tar.zst per folder with a SHA-256 for each file, read back and checked
  4. clear(root, folder)  delete the original, only if every file still equals the packed one
  5. find / restore       look a file up by name, and put a folder back where it was
  6. keep_text(out)       one small file with all reports and code, so the bundles themselves can live on another disk;
                          list that disk in COPIES.txt and restore fetches what it needs and checks it

Nothing here decides what is worth keeping.  Lessons: the list of files that a figure opens is short, while following names through the code reaches almost everything, so decide
by tracing, not by grep.  A child process is not traced: call the script that does the work, not its runner.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import multiprocessing
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

SKIP_DIRS = {".git", "node_modules", "site-packages"}
CODE = {".py", ".sh", ".sbatch", ".slurm", ".yaml", ".yml", ".r", ".jl", ".ipynb"}
LITTER = re.compile(r"(^|/)(__pycache__|\.ruff_cache|\.pytest_cache|\.mypy_cache)(/|$)|\.pyc$|(^|/)\.DS_Store$")

_TRACER = r'''
import os, runpy, sys
root, log, script = sys.argv[1], open(sys.argv[2], "a"), sys.argv[3]
seen = set()
def note(p, write=False):
    try: q = os.path.realpath(os.fsdecode(p))
    except Exception: return
    if not q.startswith(root + os.sep) or "__pycache__" in q: return
    if write: raise PermissionError("traced run may not change the project: " + q)
    if q not in seen and os.path.isfile(q): seen.add(q); log.write(q[len(root) + 1:] + "\n"); log.flush()
def hook(event, a):
    if event == "open" and isinstance(a[0], (str, bytes, os.PathLike)):
        mode, flags = a[1], a[2] or 0
        note(a[0], any(c in mode for c in "wax+") if isinstance(mode, str) else bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT)))
    elif event in ("os.remove", "os.rename", "shutil.rmtree", "os.rmdir"): note(a[0], True)
sys.dont_write_bytecode = True
sys.addaudithook(hook)
try:                                                     # these two open files outside Python's own open()
    import pandas as pd
    for name in ("read_parquet", "read_hdf"):
        def wrap(f): return lambda p, *a, **k: (note(p) if isinstance(p, (str, os.PathLike)) else None, f(p, *a, **k))[1]
        setattr(pd, name, wrap(getattr(pd, name)))
except ImportError: pass
sys.argv = sys.argv[3:]
sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
runpy.run_path(script, run_name="__main__")
'''


def trace(script, root, args=(), python=sys.executable, timeout=None, cwd=None):
    """(files opened under root, exit code, output).  Files are relative paths.  Compiled readers other than pandas
    parquet/HDF, and child processes, are not seen.  A script that insists on writing into root stops with exit code 1:
    run a copy of it from another folder."""
    with tempfile.TemporaryDirectory() as d:
        t, log = Path(d, "tracer.py"), Path(d, "log")
        t.write_text(_TRACER)
        log.touch()
        r = subprocess.run([python, str(t), os.path.realpath(root), str(log), str(script), *map(str, args)], capture_output=True, text=True, timeout=timeout, cwd=cwd, env={**os.environ, "MPLBACKEND": "Agg"})
        return sorted(set(log.read_text().split("\n")) - {""}), r.returncode, r.stdout + r.stderr


def walk(folder):
    """Relative paths of all files and links below a folder, litter (caches) included."""
    for d, ds, fs in os.walk(folder):
        ds[:] = sorted(x for x in ds if x not in SKIP_DIRS)
        links = [x for x in ds if os.path.islink(os.path.join(d, x))]
        for f in sorted(fs) + links:
            yield os.path.relpath(os.path.join(d, f), folder)


def inventory(root):
    """DataFrame: path, size, mtime, link."""
    import pandas as pd
    rows = []
    for p in walk(root):
        s = os.lstat(os.path.join(root, p))
        rows.append((p, s.st_size, int(s.st_mtime), os.path.islink(os.path.join(root, p))))
    return pd.DataFrame(rows, columns=["path", "size", "mtime", "link"])


def code_graph(root, folder_of, paths=None, min_name=5):
    """{folder: {folder named in its code: number of scripts}}.  folder_of(path) gives a file's folder.  Only folder
    names that occur once in the root folder count.  An over-estimate: naming a folder is not reading it."""
    paths = [p for p in (paths if paths is not None else walk(root))]
    names = defaultdict(set)
    for n in {folder_of(p) for p in paths}:
        names[n.rsplit("/", 1)[-1]].add(n)
    one = {k: next(iter(v)) for k, v in names.items() if len(v) == 1 and len(k) >= min_name}
    edges = defaultdict(Counter)
    for p in paths:
        if os.path.splitext(p)[1].lower() in CODE:
            try:
                words = set(re.findall(r"[\w.+-]+", Path(root, p).read_text(errors="ignore")))
            except OSError:
                continue
            for w in words & one.keys():
                if one[w] != folder_of(p):
                    edges[folder_of(p)][one[w]] += 1
    return {k: dict(v) for k, v in edges.items()}


def _stream_digest(f):
    h = hashlib.sha256()
    while chunk := f.read(1 << 20):
        h.update(chunk)
    return h.hexdigest()


def _sha(path):
    with open(path, "rb") as f:
        return _stream_digest(f)


def bundle_path(out, folder):
    return Path(out, "bundles", str(folder).strip("/") + ".tar.zst")


def pack(root, folder, out, level=9, skip_litter=True, only=None, threads=-1):
    """Write out/bundles/<folder>.tar.zst and out/manifests/<folder>.tsv.gz (path, size, mtime, sha256 or link target).

    The bundle is read back from disk and every file's hash compared before this returns.  only: pack just these
    paths (relative to the folder).  Returns dict(files, bytes, packed).  An existing bundle is never overwritten."""
    import zstandard
    root, src, dst = Path(root), Path(root, folder), bundle_path(out, folder)
    man = Path(out, "manifests", str(folder).strip("/") + ".tsv.gz")
    if dst.exists():
        raise FileExistsError(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    man.parent.mkdir(parents=True, exist_ok=True)
    rows, tmp = [], dst.with_suffix(".part")
    with open(tmp, "wb") as raw, zstandard.ZstdCompressor(level=level, threads=threads).stream_writer(raw) as z, tarfile.open(fileobj=z, mode="w|", format=tarfile.PAX_FORMAT) as tar:
        for p in (sorted(only) if only is not None else walk(src)):
            if skip_litter and LITTER.search(p):
                continue
            q, s = src / p, os.lstat(src / p)
            rows.append((p, s.st_size, s.st_mtime_ns, "link:" + os.readlink(q) if q.is_symlink() else _sha(q)))
            tar.add(q, arcname=p, recursive=False)
            tar.inodes.clear()                           # store hard links as plain files
    with gzip.open(man, "wt", newline="") as f:
        csv.writer(f, delimiter="\t").writerows([("path", "size", "mtime_ns", "sha256"), *rows])
    bad = _differences(tmp, {r[0]: r for r in rows})
    if bad:
        raise OSError(f"{folder}: {len(bad)} files do not read back as packed, e.g. {bad[:3]} (kept as {tmp})")
    os.replace(tmp, dst)
    return dict(files=len(rows), bytes=sum(r[1] for r in rows), packed=dst.stat().st_size)


def _members(bundle):
    import zstandard
    with open(bundle, "rb") as raw, zstandard.ZstdDecompressor(max_window_size=2 ** 31).stream_reader(raw) as z, tarfile.open(fileobj=z, mode="r|") as tar:
        for m in tar:
            yield tar, m


def _differences(bundle, rows):
    left, bad = dict(rows), []
    for tar, m in _members(bundle):
        r = left.pop(m.name, None)
        if m.issym():
            got = "link:" + m.linkname
        else:
            f = tar.extractfile(m)
            got = _stream_digest(f) if f else "not a file"
        if r is None or got != r[3]:
            bad.append(m.name)
    return bad + list(left)


def manifest(out, folder):
    """Rows (path, size, mtime_ns, sha256) of a packed folder."""
    with gzip.open(Path(out, "manifests", str(folder).strip("/") + ".tsv.gz"), "rt", newline="") as f:
        r = csv.reader(f, delimiter="\t")
        next(r)
        return [(a, int(b), int(c), d) for a, b, c, d in r]


def clear(root, folder, out, keep=(), leave_others=False):
    """Delete the original files of a packed folder, after hashing each one again against the manifest.

    If any file was changed or added since packing, or a folder is read-only (someone protected it on purpose),
    nothing is deleted and the list of such files is returned.
    keep: paths relative to the folder that stay.  leave_others: files that were never packed are left in place
    instead of stopping the job (for a folder of which only part was packed).  Returns [] when done."""
    src, rows = Path(root, folder), {r[0]: r for r in manifest(out, folder)}
    if not bundle_path(out, folder).exists():
        return ["(no bundle)"]
    changed = []
    here = [p for p in walk(src) if not leave_others or p in rows]
    for p in here:
        q = src / p
        if LITTER.search(p):
            continue
        r = rows.get(p)
        if r is None or ("link:" + os.readlink(q) if q.is_symlink() else (_sha(q) if os.lstat(q).st_size == r[1] else "size")) != r[3]:
            changed.append(p)
    locked = sorted({os.path.dirname(p) or "." for p in here if not os.access((src / p).parent, os.W_OK)})
    if changed or locked:
        return changed + [f"(read-only folder: {d})" for d in locked]
    for p in here:
        if p not in keep:
            os.unlink(src / p)
    for d, _, _ in os.walk(src, topdown=False):
        if not os.listdir(d):
            os.rmdir(d)
    return []


def restore(folder, out, root, only=None, to=None):
    """Put a packed folder back (or only the paths matching the regular expression `only`).  A file that is already
    there and differs is left alone and reported.  A bundle that is not on this disk is fetched first and then stays in
    bundles/.  Returns (number written, [left alone])."""
    dst, n, alone = Path(to) if to else Path(root, folder), 0, []
    sha = {r[0]: r[3] for r in manifest(out, folder)}
    for tar, m in _members(fetch(folder, out)):
        if only and not re.search(only, m.name):
            continue
        q = dst / m.name
        if os.path.lexists(q):
            if ("link:" + os.readlink(q) if q.is_symlink() else _sha(q)) != sha[m.name]:
                alone.append(m.name)
            continue
        q.parent.mkdir(parents=True, exist_ok=True)
        tar.extract(m, dst, filter="fully_trusted" if m.issym() else "data")
        n += 1
    return n, alone


def folders(out):
    """Names of all packed folders, whether or not their bundles are on this disk."""
    base = Path(out, "manifests")
    return sorted(str(p.relative_to(base))[:-len(".tsv.gz")] for p in base.rglob("*.tsv.gz"))


def copies(out):
    """Places that hold a full copy of the archive, from out/COPIES.txt: one `host:/path` or `/path` per line."""
    f = Path(out, "COPIES.txt")
    return [w for w in (x.split("#")[0].strip() for x in f.read_text().splitlines()) if w] if f.exists() else []


def fetch(folder, out):
    """Path of a folder's bundle; if it is not on this disk, copy it from the first place in COPIES.txt that answers
    and compare it with out/SHA256SUMS.  Nothing is kept when the checksum differs."""
    dst = bundle_path(out, folder)
    if dst.exists():
        return dst
    rel = dst.relative_to(out).as_posix()
    sums = Path(out, "SHA256SUMS")
    want = next((x[:64] for x in sums.read_text().splitlines() if x[64:].lstrip(" *") == rel), None) if sums.exists() else None
    if want is None:
        raise KeyError(f"{folder}: no checksum in SHA256SUMS, so a copy could not be checked")
    tmp, why = Path(str(dst) + ".part"), []
    dst.parent.mkdir(parents=True, exist_ok=True)
    for place in copies(out):
        r = subprocess.run(["rsync", "-e", "ssh -o BatchMode=yes -o ConnectTimeout=15", f"{place.rstrip('/')}/{rel}", str(tmp)], capture_output=True, text=True)
        if r.returncode == 0 and _sha(tmp) == want:
            os.replace(tmp, dst)
            return dst
        why.append(f"{place}: " + ("checksum differs" if r.returncode == 0 else (r.stderr.strip().splitlines() or ["failed"])[-1]))
        tmp.unlink(missing_ok=True)
    raise FileNotFoundError(f"{folder}: the bundle is not on this disk and no copy could be fetched; " + ("; ".join(why) or "COPIES.txt names none"))


TEXT = r"\.(md|py|sh|tex|txt|sbatch|slurm|ya?ml|ipynb)$"


def _text_of(job):
    out, folder, names, max_bytes = job
    return folder, [(m.name, m.mtime, tar.extractfile(m).read()) for tar, m in _members(bundle_path(out, folder))
                    if m.isfile() and m.size <= max_bytes and re.search(names, m.name, re.I)]


def keep_text(out, names=TEXT, max_bytes=2_000_000, workers=6):
    """Write out/texts.tar.zst: the text and code of every packed folder in one small file, so that `grep` and `read`
    work after the bundles have been moved to another disk.  Needs all bundles here.  Returns (files, bytes written)."""
    import io
    import zstandard
    dst, n = Path(out, "texts.tar.zst"), 0
    tmp = Path(str(dst) + ".part")
    z = zstandard.ZstdCompressor(compression_params=zstandard.ZstdCompressionParameters.from_level(12, window_log=27, enable_ldm=True, threads=-1))
    # Never fork here: a child that frees a zstd compressor inherited without its threads hangs or crashes (glibc 2.43, 2.28).
    pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))
    with pool, open(tmp, "wb") as raw, z.stream_writer(raw) as w, tarfile.open(fileobj=w, mode="w|", format=tarfile.PAX_FORMAT) as tar:
        for folder, files in pool.map(_text_of, ((str(out), f, names, max_bytes) for f in folders(out))):
            for name, mtime, data in files:
                m = tarfile.TarInfo(f"{folder}//{name}")
                m.size, m.mtime = len(data), mtime
                tar.addfile(m, io.BytesIO(data))
                n += 1
    os.replace(tmp, dst)
    return n, dst.stat().st_size


def _texts(out):
    """(folder, path, bytes) of every file in texts.tar.zst."""
    f = Path(out, "texts.tar.zst")
    if f.exists():
        for tar, m in _members(f):
            yield (*m.name.split("//", 1), tar.extractfile(m).read())


def find(text, out, limit=50):
    """(folder, path) of packed files whose path contains the regular expression."""
    pat, hits = re.compile(text, re.I), []
    for f in folders(out):
        for r in manifest(out, f):
            if pat.search(f + "/" + r[0]):
                hits.append((f, r[0]))
                if len(hits) >= limit:
                    return hits
    return hits


def read(folder, path, out):
    """Bytes of one packed file, without restoring it.  Text and code come from texts.tar.zst when the bundle is not
    here; anything else is fetched."""
    if path not in {r[0] for r in manifest(out, folder)}:
        raise KeyError(f"{path} not in {folder}")
    if not bundle_path(out, folder).exists():
        for f, p, data in _texts(out):
            if (f, p) == (folder, path):
                return data
    for tar, m in _members(fetch(folder, out)):
        if m.name == path:
            return tar.extractfile(m).read()
    raise KeyError(f"{path} not in {folder}")


def grep(text, out, names=r"\.(md|py|txt|json|tsv|csv|sh)$", within=None, limit=50, max_bytes=2_000_000):
    """(folder, path, line) for packed text files that contain the regular expression, first line of each file.  With
    texts.tar.zst it searches that (reports and code, not json or tables); otherwise it reads every bundle here, which is
    slow: give `within` (regular expression on the folder name)."""
    pat, hits = re.compile(text, re.I), []

    def files():
        if Path(out, "texts.tar.zst").exists():
            yield from (x for x in _texts(out) if not within or re.search(within, x[0]))
            return
        for f in folders(out):
            if bundle_path(out, f).exists() and (not within or re.search(within, f)):
                for tar, m in _members(bundle_path(out, f)):
                    if m.isfile() and m.size <= max_bytes and re.search(names, m.name):
                        yield f, m.name, tar.extractfile(m).read()
    for f, name, data in files():
        for line in data.decode(errors="ignore").splitlines():
            if pat.search(line):
                hits.append((f, name, line.strip()[:200]))
                if len(hits) >= limit:
                    return hits
                break
    return hits
