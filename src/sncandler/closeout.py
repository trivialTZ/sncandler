"""Close a research project: find out what a result really reads, pack the rest, and be able to get it back.

  1. trace(script)        run a script and list every project file it opens; writing into the project is refused, and
                          files that a compiled writer or a child process changed all the same are named
  2. inventory(root)      every file with size and time;  code_graph() says which folder's code names which folder
  3. pack(root, folder)   one .tar.zst per folder with a SHA-256 for each file, read back and checked
  4. clear(root, folder)  delete the original, only if every file still equals the packed one and the bundle still holds it
  5. find / restore       look a file up by name, and put a folder back where it was; every file is checked on the way out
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
import stat
import subprocess
import sys
import tarfile
import tempfile
import warnings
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
def folder(fd):                                          # the path behind a dir_fd: Linux, then macOS (F_GETPATH = 50)
    try: return os.readlink("/proc/self/fd/%d" % fd)
    except OSError:
        import fcntl
        return os.fsdecode(fcntl.fcntl(fd, 50, bytes(1024)).split(b"\0")[0])
def note(p, write=False, entry=False, fd=-1):            # entry: the name itself is changed, not what a link points to
    try:
        p = os.fsdecode(p)
        if fd is not None and fd >= 0 and not os.path.isabs(p): p = os.path.join(folder(fd), p)
        d, b = os.path.split(p.rstrip("/"))
        q = os.path.join(os.path.realpath(d or "."), b) if entry else os.path.realpath(p)
    except Exception: return
    if not q.startswith(root + os.sep) or "__pycache__" in q: return
    if write: raise PermissionError("traced run may not change the project: " + q)
    if q not in seen and os.path.isfile(q): seen.add(q); log.write(q[len(root) + 1:] + "\n"); log.flush()
def hook(event, a):
    if event == "open" and isinstance(a[0], (str, bytes, os.PathLike)):
        mode, flags = a[1], a[2] or 0
        note(a[0], any(c in mode for c in "wax+") if isinstance(mode, str) else bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)))
    elif event in ("os.remove", "os.rmdir"): note(a[0], True, True, a[1])
    elif event in ("os.rename", "os.link"): note(a[0], True, True, a[2]); note(a[1], True, True, a[3])
    elif event == "os.symlink": note(a[1], True, True, a[2])
    elif event == "os.mkdir": note(a[0], True, True, a[2])
    elif event == "shutil.rmtree": note(a[0], True, True)
    elif event == "os.truncate": note(a[0], True)
    elif event == "sqlite3.connect": note(a[0])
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


def _stamps(root, strict=False):
    out = {}
    for p in walk(root, _raise if strict else None):
        try:
            s = os.lstat(os.path.join(root, p))
            out[p] = s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino
        except FileNotFoundError:                        # gone since the listing
            if strict:
                raise
    return out


def trace(script, root, args=(), python=sys.executable, timeout=None, cwd=None, check=True):
    """(files opened under root, exit code, output).  Files are relative paths.  Compiled readers other than pandas
    parquet/HDF and sqlite, and child processes, are not seen.  A script that insists on writing into root (open, rename,
    link, mkdir, remove, truncate) stops with exit code 1: run a copy of it from another folder.
    Compiled writers (h5py, netCDF4, pyarrow, fitsio) and child processes cannot be refused.  check: compare size and time
    of every file under root before and after, and name the changed ones in a warning and in the output (another
    program at work in root shows up there too); check=False saves the two walks in a very large project."""
    before = _stamps(root) if check else {}
    with tempfile.TemporaryDirectory() as d:
        t, log = Path(d, "tracer.py"), Path(d, "log")
        t.write_text(_TRACER)
        log.touch()
        r = subprocess.run([python, str(t), os.path.realpath(root), str(log), str(script), *map(str, args)], capture_output=True, text=True, timeout=timeout, cwd=cwd, env={**os.environ, "MPLBACKEND": "Agg"})
        text = r.stdout + r.stderr
        after = _stamps(root) if check else {}
        changed = sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p) and not LITTER.search(p))
        if changed:
            why = f"{len(changed)} files of the project changed during the run (a compiled writer, a child process or another program): {changed[:10]}"
            warnings.warn(why)
            text += "\n" + why
        return sorted(set(log.read_text().split("\n")) - {""}), r.returncode, text


def walk(folder, onerror=None):
    """Relative paths of all files and links below a folder, litter (caches) included, SKIP_DIRS not.  A folder that
    cannot be read is passed over unless onerror (as in os.walk) raises."""
    for d, ds, fs in os.walk(folder, onerror=onerror):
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


def _relative(name):
    """A folder or member name relative to its containing directory."""
    p = Path(name)
    if p.anchor or not p.parts or ".." in p.parts:
        raise ValueError(f"{name!s}: give a relative name below the folder, without '..'")
    return p.as_posix()


def _project_folder(root, folder):
    """A link to another folder in this project is allowed. Keep its original path so clear() leaves the link."""
    p = Path(root, _relative(folder))
    base, target = Path(root).resolve(), p.resolve()
    if target == base or not target.is_relative_to(base):
        raise ValueError(f"{folder}: name a folder below {root}")
    return p


def _blocked_parent(base, name):
    """An existing link or file in place of a member's parent directory must be left alone."""
    for part in Path(name).parts[:-1]:
        base = base / part
        if base.is_symlink() or (base.exists() and not base.is_dir()):
            return True
    return False


def bundle_path(out, folder):
    return Path(out, "bundles", _relative(folder) + ".tar.zst")


def _archive_paths(src, out, folder):
    """Neither the archive nor its contents can be part of the tree that will be cleared."""
    bundle = bundle_path(out, folder)
    man = Path(out, "manifests", _relative(folder) + ".tsv.gz")
    inside = Path(os.path.abspath(out)).is_relative_to(Path(os.path.abspath(src)))
    target = src.resolve()
    if inside or any(p.resolve().is_relative_to(target) for p in (Path(out), bundle, man)):
        raise ValueError(f"{out}: put the archive outside the folder being packed")
    return bundle, man


def _raise(e):
    raise e


def _left_out(src, skip_litter=True):
    """(what a pack does not hold: folders never packed (SKIP_DIRS) and the number of litter files; the empty folders)."""
    skipped, litter, empty = [], 0, []
    for d, ds, fs in os.walk(src, onerror=_raise):
        rel = lambda x: os.path.relpath(os.path.join(d, x), src)
        ignored = lambda x: skip_litter and LITTER.search(rel(x))
        skipped += [rel(x) for x in ds if x in SKIP_DIRS]
        if all(ignored(x) for x in ds + fs) and d != str(src) and not ignored("."):
            empty.append(rel("."))                       # caches are not packed: a folder of nothing else counts as empty
        ds[:] = [x for x in ds if x not in SKIP_DIRS]
        litter += sum(bool(ignored(f)) for f in fs)
    return dict(folders=sorted(skipped), litter=litter), sorted(empty)


def _sum_listed(out, folder):
    """The bundle's checksum in out/SHA256SUMS, or None."""
    sums, rel = Path(out, "SHA256SUMS"), bundle_path(out, folder).relative_to(out).as_posix()
    return next((x[:64] for x in sums.read_text(encoding="utf-8").splitlines() if x[64:].lstrip(" *") == rel), None) if sums.exists() else None


def _zstandard():
    try:
        import zstandard
    except ModuleNotFoundError as exc:
        if exc.name != "zstandard":
            raise
        raise ImportError("Compressed archives require zstandard. Install sncandler[archive]") from exc
    return zstandard


def _archive_text(name):
    """Preserve the bytes returned by readdir/readlink, even on a non-UTF-8 login node."""
    return os.fsencode(name).decode("utf-8", "surrogateescape") if os.name == "posix" else name


def _disk_text(name):
    if os.name != "posix":
        return name
    raw = name.encode("utf-8", "surrogateescape")
    value = os.fsdecode(raw)
    if os.fsencode(value) != raw:
        raise ValueError("file name does not round-trip through the filesystem encoding")
    return value


def _archive_member(member):
    member.name = _archive_text(member.name)
    member.linkname = _archive_text(member.linkname)
    return member


def pack(root, folder, out, level=9, skip_litter=True, only=None, threads=-1):
    """Write out/bundles/<folder>.tar.zst and out/manifests/<folder>.tsv.gz (path, size, mtime, sha256 or link target).

    The bundle is read back from disk and every file's hash compared before the manifest is written and this returns.
    Empty folders are kept in the bundle.  only: pack just these paths (relative to the folder).  Returns dict(files,
    bytes, packed, left_out: folders never packed such as .git, and the number of cache files; None with only).
    A folder that has a bundle, a manifest or a line in SHA256SUMS is refused, also when its bundle lives on another
    disk: a second manifest would hide the files of the first.  Pack what was added since into another archive folder."""
    src = _project_folder(root, folder)
    if not src.is_dir():
        raise FileNotFoundError(f"{src}: no such folder")
    dst, man = _archive_paths(src, out, folder)
    if only is not None:
        names = [only] if isinstance(only, (str, os.PathLike)) else only
        only = sorted({_relative(name) for name in names})
        if any(_blocked_parent(src, name) for name in only):
            raise ValueError("only: give files below the folder without going through a link")
    zstandard = _zstandard()
    if os.path.lexists(dst):
        raise FileExistsError(f"{dst}" + ("" if man.exists() else " (without a manifest: an interrupted pack; delete it and pack again)"))
    if os.path.lexists(man) or _sum_listed(out, folder):
        raise FileExistsError(f"{folder} was packed before and its bundle is not on this disk: restore() gives it back, new files go into another archive folder.  "
                              f"If no disk holds that bundle (a pack that was cut short), delete {man} and pack again")
    dst.parent.mkdir(parents=True, exist_ok=True)
    man.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    left_out, empty = _left_out(src, skip_litter) if only is None else (None, [])
    # Work in private staging folders. Publishing by link fails if a concurrent pack got there first.
    with tempfile.TemporaryDirectory(dir=dst.parent) as bd, tempfile.TemporaryDirectory(dir=man.parent) as md:
        tmp, mtmp = Path(bd, "bundle.part"), Path(md, "manifest.part")
        compressor = zstandard.ZstdCompressor(level=level, threads=threads, write_checksum=True)
        with open(tmp, "wb") as raw, compressor.stream_writer(raw) as z, tarfile.open(fileobj=z, mode="w|", format=tarfile.PAX_FORMAT, encoding="utf-8") as tar:
            for p in (only if only is not None else walk(src, _raise)):
                if skip_litter and LITTER.search(p):
                    continue
                q, s = src / p, os.lstat(src / p)
                if not (stat.S_ISREG(s.st_mode) or stat.S_ISLNK(s.st_mode)):        # opening a named pipe would wait for ever
                    raise ValueError(f"{q}: a pipe, socket or device cannot be packed. Delete it, or name the files to pack with only=")
                rows.append((p, s.st_size, s.st_mtime_ns, "link:" + os.readlink(q) if q.is_symlink() else _sha(q)))
                tar.add(q, arcname=p, recursive=False, filter=_archive_member)
                tar.inodes.clear()                       # store hard links as plain files
            for d in empty:                              # git, for one, does not open a bare repository without them
                tar.add(src / d, arcname=d, recursive=False, filter=_archive_member)
        bad, dirs = _differences(tmp, {r[0]: r for r in rows})
        bad += sorted(set(empty) ^ dirs)
        if bad:
            raise OSError(f"{folder}: {len(bad)} entries do not read back as packed, e.g. {bad[:3]}")
        with gzip.open(mtmp, "wt", newline="", encoding="utf-8", errors="surrogateescape") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(("path", "size", "mtime_ns", "sha256"))
            writer.writerows((_archive_text(a), b, c, _archive_text(d)) for a, b, c, d in rows)
        os.link(tmp, dst)
        os.link(mtmp, man)                               # written last: folders() lists only what was checked
    return dict(files=len(rows), bytes=sum(r[1] for r in rows), packed=dst.stat().st_size, left_out=left_out)


class _BundleReader:
    """Read tar blocks with an explicit zstd end-of-frame check. stream_reader can silently accept a cut-off checksum."""

    def __init__(self, raw):
        zstandard = _zstandard()
        self.raw = raw
        self.zstd = zstandard.ZstdDecompressor(max_window_size=2 ** 31)
        self.frame = self.zstd.decompressobj()
        self.pending = b""

    def read(self, size):
        while not self.pending:
            chunk = self.frame.unused_data or self.raw.read(1024)   # even a small block can expand to many MB
            if not chunk:
                if self.frame.eof:
                    return b""
                raise EOFError("incomplete zstd frame")
            if self.frame.eof:
                self.frame = self.zstd.decompressobj()
            self.pending = memoryview(self.frame.decompress(chunk))
        data, self.pending = self.pending[:size], self.pending[size:]
        return bytes(data)


def _members(bundle):
    with open(bundle, "rb") as raw:
        z = _BundleReader(raw)
        with tarfile.open(fileobj=z, mode="r|", encoding="utf-8") as tar:
            for m in tar:
                m.name = _disk_text(m.name)
                m.linkname = _disk_text(m.linkname)
                yield tar, m
        while z.read(1 << 20):                           # tar stops at the first empty block, before the zstd checksum
            pass


def _differences(bundle, rows):
    """(files that are not in the bundle as the manifest rows say, the empty folders it holds)."""
    left, bad, empty = dict(rows), [], set()
    for tar, m in _members(bundle):
        if m.isdir():                                    # not in the manifest
            empty.add(_relative(m.name))
            continue
        r = left.pop(m.name, None)
        if m.issym():
            got = "link:" + m.linkname
        else:
            f = tar.extractfile(m)
            got = _stream_digest(f) if f else "not a file"
        if r is None or got != r[3]:
            bad.append(m.name)
    return bad + list(left), empty


def manifest(out, folder):
    """Rows (path, size, mtime_ns, sha256) of a packed folder."""
    path = Path(out, "manifests", _relative(folder) + ".tsv.gz")
    try:
        with gzip.open(path, "rt", newline="", encoding="utf-8", errors="surrogateescape") as f:
            r = csv.reader(f, delimiter="\t")
            if not next(r, None):
                raise ValueError("missing header")
            return [(_disk_text(a), int(b), int(c), _disk_text(d)) for a, b, c, d in r]
    except (EOFError, gzip.BadGzipFile, csv.Error, ValueError) as e:
        raise OSError(f"{path}: invalid or incomplete manifest ({e})") from e


def _named(src, k):
    """Is k, letter for letter, an entry below src?  (A disk that ignores case also answers to readme.md for README.md.)"""
    name = Path(k)
    if name.anchor or not name.parts or ".." in name.parts or _blocked_parent(src, k):
        return False
    return all(d.is_dir() and x in os.listdir(d) for d, x in ((Path(src, *name.parts[:i]), x) for i, x in enumerate(name.parts)))


def clear(root, folder, out, keep=(), leave_others=False):
    """Delete the original files of a packed folder, after hashing each one again against the manifest and reading the
    whole bundle once more: packing may be days ago, and the bundle becomes the only copy.

    If any file was changed, lost or added since packing (also while this runs), a file is damaged or missing in the bundle, or
    a folder is read-only (someone protected it on purpose), nothing is deleted and the list of such files is returned.
    After an interrupted clear, use restore() to recover missing files before trying again.
    Unpacked caches (LITTER) are deleted. .git, node_modules and site-packages stay, and so does an
    empty folder that the bundle does not hold (bundles made by version 0.8 hold none).
    keep: files or folders that stay, named as below the folder ('sub/a.txt'); any other name stops the job.
    leave_others: files that were never packed are left in place instead of stopping the job (for a folder of which only
    part was packed).  Returns [] when done."""
    src = _project_folder(root, folder)
    bundle, _ = _archive_paths(src, out, folder)
    rows = {r[0]: r for r in manifest(out, folder)}
    if not bundle.exists():
        return ["(no bundle)"]
    keep = {os.path.normpath(k) for k in ([keep] if isinstance(keep, (str, os.PathLike)) else keep)}
    slips = [f"(keep: {k} is not the name of a file or folder below {folder})" for k in sorted(keep) if not _named(src, k)]
    if slips:
        return slips
    before = _stamps(src, strict=True)
    changed = sorted(rows.keys() - before.keys())
    here = [p for p in before if not leave_others or p in rows]
    for p in here:
        q = src / p
        if p not in rows and LITTER.search(p):
            continue
        r = rows.get(p)
        if r is None or ("link:" + os.readlink(q) if q.is_symlink() else (_sha(q) if os.lstat(q).st_size == r[1] else "size")) != r[3]:
            changed.append(p)
    locked = {os.path.dirname(p) or "." for p in here if not os.access((src / p).parent, os.W_OK)}
    if not keep and len(here) == len(before) and not src.is_symlink() and not os.access(src.parent, os.W_OK):
        locked.add("..")
    if changed or locked:
        return changed + [f"(read-only folder: {d})" for d in sorted(locked)]
    try:
        bad, empty = _differences(bundle, rows)
    except Exception as e:                               # noqa: BLE001  (cut off, emptied, not a bundle at all)
        return [f"(the bundle cannot be read: {type(e).__name__}: {e})"]
    if bad:
        return [f"(damaged or missing in the bundle: {p})" for p in bad]
    back = {".", *empty} | {str(q) for p in (*rows, *empty) for q in Path(p).parents}      # folders that a restore makes again
    parents = {Path(p).parent for p in back if p != "."}
    locked = [d for d in parents if (src / d).is_dir() and not os.access(src / d, os.W_OK)]
    if locked:
        return [f"(read-only folder: {d})" for d in sorted(locked)]
    now = _stamps(src, strict=True)                      # hashing and reading the bundle may take many minutes
    late = sorted(p for p in before.keys() | now.keys() if before.get(p) != now.get(p) and (p in rows or (not leave_others and not LITTER.search(p))))
    if late:
        return late
    for p in here:
        if not any(p == k or p.startswith(k + "/") for k in keep):
            os.unlink(src / p)
    for d, _, _ in os.walk(src, topdown=False):
        rel = os.path.relpath(d, src)
        if (rel in back or LITTER.search(rel)) and not os.path.islink(d) and not os.listdir(d) and not SKIP_DIRS & set(rel.split(os.sep)) and not any(rel == k or rel.startswith(k + "/") for k in keep):
            os.rmdir(d)                                  # an empty folder inside .git belongs to the repository
    return []


def restore(folder, out, root, only=None, to=None):
    """Put a packed folder back (or only the paths matching the regular expression `only`).  A file that is already
    there and differs is left alone and reported. The same holds for files below a conflicting directory or link.
    A bundle that is not on this disk is fetched first and then stays in
    bundles/.  Each file is hashed before it gets its name: if some are damaged or missing in the bundle, the sound ones
    are written and an OSError names the others.  Returns (number written, [left alone])."""
    zstandard = _zstandard()
    dst = Path(to) if to else _project_folder(root, folder)
    sha = {r[0]: r[3] for r in manifest(out, folder)}
    left = {p for p in sha if not only or re.search(only, p)}
    n, alone, bad, why, b = 0, [], [], "", fetch(folder, out)
    existed = os.path.lexists(dst)
    dst.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".restore_", dir=dst) as hold:
        try:
            for tar, m in _members(b):
                if only and not re.search(only, m.name):
                    continue
                name = _relative(m.name)
                q, part = dst / name, Path(hold, name)
                if _blocked_parent(dst, name):
                    alone.append(m.name)
                    left.discard(m.name)
                    continue
                if m.isdir():
                    if q.is_symlink() or (q.exists() and not q.is_dir()):
                        alone.append(m.name)
                    else:
                        q.mkdir(parents=True, exist_ok=True)
                    continue
                if m.name not in left or not (m.isfile() or m.issym()):
                    bad.append(m.name)
                    continue
                left.discard(m.name)
                if os.path.lexists(q):
                    existing = "link:" + os.readlink(q) if q.is_symlink() else _sha(q) if q.is_file() else None
                    if existing != sha[m.name]:
                        alone.append(m.name)
                    continue
                if m.issym():
                    got = "link:" + m.linkname
                else:
                    tar.extract(m, hold, filter="tar")      # "data" would make a read-only file writable
                    got = _sha(part)
                if got != sha[m.name]:
                    bad.append(m.name)
                    continue
                try:
                    q.parent.mkdir(parents=True, exist_ok=True)
                    # Publish only if the name is still free after verification. The staging area is on this disk.
                    if m.issym():
                        os.symlink(m.linkname, q)
                    else:
                        os.link(part, q)
                        part.unlink()
                    n += 1
                except FileExistsError:
                    alone.append(m.name)
        except (tarfile.TarError, zstandard.ZstdError, EOFError) as e:
            why = f" ({type(e).__name__}: {e})"
    bad += sorted(left)
    if not existed and (only or why or bad) and not os.listdir(dst):
        os.rmdir(dst)
    if bad:
        raise OSError(f"{folder}: {len(bad)} packed files are damaged or missing in {b}{why} and were not written, e.g. {bad[:5]}; {n} sound files were restored")
    if why:
        raise OSError(f"{folder}: cannot read the bundle {b}{why}")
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
    if dst.is_symlink():
        raise FileExistsError(f"{dst}: the bundle path is a broken link")
    rel, want = dst.relative_to(out).as_posix(), _sum_listed(out, folder)
    if want is None:
        raise KeyError(f"{folder}: no checksum in SHA256SUMS, so a copy could not be checked")
    why = []
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as stage:
        tmp = Path(stage, "bundle.part")
        for place in copies(out):
            r = subprocess.run(["rsync", "-e", "ssh -o BatchMode=yes -o ConnectTimeout=15", f"{place.rstrip('/')}/{rel}", str(tmp)], capture_output=True, text=True)
            if r.returncode == 0 and _sha(tmp) == want:
                os.link(tmp, dst)
                return dst
            why.append(f"{place}: " + ("checksum differs" if r.returncode == 0 else (r.stderr.strip().splitlines() or ["failed"])[-1]))
            tmp.unlink(missing_ok=True)
    raise FileNotFoundError(f"{folder}: the bundle is not on this disk and no copy could be fetched; " + ("; ".join(why) or "COPIES.txt names none"))


TEXT = r"\.(md|py|sh|tex|txt|sbatch|slurm|ya?ml|ipynb)$"


def _text_of(job):
    out, folder, names, max_bytes = job
    return folder, [(m.name, m.mtime, tar.extractfile(m).read()) for tar, m in _members(bundle_path(out, folder))
                    if m.isfile() and m.size <= max_bytes and re.search(names, m.name, re.I)]


def _listed(out, folder, names, max_bytes):
    """Paths in a folder's manifest that match names (regular expression, any case), links and larger files left out."""
    pat = re.compile(names, re.I)
    return {r[0] for r in manifest(out, folder) if r[1] <= max_bytes and pat.search(r[0]) and not r[3].startswith("link:")}


def keep_text(out, names=TEXT, max_bytes=2_000_000, workers=6, fresh=False):
    """Write out/texts.tar.zst: the text and code of every packed folder in one small file, so that `grep` and `read`
    work after the bundles have been moved to another disk.  Run it again after packing more: folders already in the file
    are carried over, so only the new bundles must be here; a folder with text whose bundle is elsewhere is named in a warning.
    fresh=True reads every bundle again (all must be here; use it after changing names or max_bytes).
    Returns (files, bytes written)."""
    import io
    zstandard = _zstandard()
    dst, n, have, every = Path(out, "texts.tar.zst"), 0, set(), folders(out)
    away = [f for f in every if not bundle_path(out, f).exists() and _listed(out, f, names, max_bytes)]
    if fresh and away:
        raise FileNotFoundError(f"fresh needs every bundle here; {len(away)} are not, e.g. {away[:3]}")
    z = zstandard.ZstdCompressor(compression_params=zstandard.ZstdCompressionParameters.from_level(12, window_log=27, enable_ldm=True, threads=-1, write_checksum=True))
    # Never fork here: a child that frees a zstd compressor inherited without its threads hangs or crashes (glibc 2.43, 2.28).
    pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))

    def add(tar, folder, name, mtime, data):
        m = tarfile.TarInfo(f"{folder}//{name}")
        m.size, m.mtime = len(data), mtime
        tar.addfile(m, io.BytesIO(data))
    with pool, tempfile.TemporaryDirectory(dir=dst.parent) as stage:
        tmp = Path(stage, "texts.part")
        with open(tmp, "wb") as raw, z.stream_writer(raw) as w, tarfile.open(fileobj=w, mode="w|", format=tarfile.PAX_FORMAT) as tar:
            if dst.exists() and not fresh:
                for old, m in _members(dst):
                    folder, name = m.name.split("//", 1)
                    have.add(folder)
                    add(tar, folder, name, m.mtime, old.extractfile(m).read())
                    n += 1
            new = [f for f in every if f not in have and bundle_path(out, f).exists()]
            for folder, files in pool.map(_text_of, ((str(out), f, names, max_bytes) for f in new)):
                for name, mtime, data in files:
                    add(tar, folder, name, mtime, data)
                    n += 1
        os.replace(tmp, dst)
    away = [f for f in away if f not in have]
    if away:
        warnings.warn(f"the text of {len(away)} folders is not in {dst.name}, because their bundles are not here: {away[:10]}")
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
    """Bytes of one packed file, without restoring it, compared with the hash in the manifest.  Text and code come from
    texts.tar.zst when the bundle is not here; anything else is fetched."""
    zstandard = _zstandard()
    want = next((r[3] for r in manifest(out, folder) if r[0] == path), None)
    if want is None:
        raise KeyError(f"{path} not in {folder}")
    if not bundle_path(out, folder).exists():
        for f, p, data in _texts(out):
            if (f, p) == (folder, path) and hashlib.sha256(data).hexdigest() == want:
                return data
    b, why = fetch(folder, out), "not in it"
    try:
        for tar, m in _members(b):
            if m.name == path:
                data = tar.extractfile(m).read()
                if hashlib.sha256(data).hexdigest() == want:
                    return data
                why = "it differs from what was packed"
                break
    except (tarfile.TarError, zstandard.ZstdError, EOFError) as e:
        why = f"{type(e).__name__}: {e}"
    raise OSError(f"{path} cannot be read from {b}: {why}")


def grep(text, out, names=None, within=None, limit=50, max_bytes=2_000_000):
    """(folder, path, line) for packed text files that contain the regular expression, first line of each file.

    texts.tar.zst is searched first; for folders that are not in it (packed later) the bundles on this disk are read,
    which is slow without that file: give `within` (regular expression on the folder name) or run keep_text.
    names: regular expression on the path.  Default: reports and code (TEXT) when texts.tar.zst exists, else also json
    and tables.  Folders with such files that are neither in texts.tar.zst nor on this disk are counted and named in a
    warning: then "nothing found" does not mean that nothing is there."""
    pat, hits, away, kept = re.compile(text, re.I), [], [], Path(out, "texts.tar.zst").exists()
    names = names or (TEXT if kept else r"\.(md|py|txt|json|tsv|csv|sh)$")

    def files():
        done = set()
        for f, name, data in _texts(out):
            done.add((f, name))
            if len(data) <= max_bytes and (not within or re.search(within, f)) and re.search(names, name, re.I):
                yield f, name, data
        for f in folders(out):
            if within and not re.search(within, f):
                continue
            left = {p for p in _listed(out, f, names, max_bytes) if (f, p) not in done}
            if left and not bundle_path(out, f).exists():
                away.append(f)
            elif left:
                yield from ((f, m.name, tar.extractfile(m).read()) for tar, m in _members(bundle_path(out, f)) if m.name in left and m.isfile())
    for f, name, data in files():
        for line in data.decode(errors="ignore").splitlines():
            if pat.search(line):
                hits.append((f, name, line.strip()[:200]))
                if len(hits) >= limit:
                    return hits
                break
    if away:
        warnings.warn(f"{len(away)} folders were not searched: their text is not in texts.tar.zst and their bundles are not on this disk: {away[:10]}")
    return hits
