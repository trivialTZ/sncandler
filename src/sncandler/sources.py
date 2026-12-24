"""What data exist, where they are, what they may be used for, and what goes wrong with them.

data/sources.tsv (public datasets) and data/traps.tsv (mistakes already made once) ship with the package.  Your own
copies, paths and datasets that are not public belong in a private table outside it: sources.tsv, and if you like
traps.tsv, in $SNCANDLER_PRIVATE (or legacy $SNIAKIT_PRIVATE) or ~/.config/sncandler.  Both are read together and a private row replaces the public row of
the same key; what it leaves empty (the policy, say) is taken from the public row.  Private paths are relative to $SNCANDLER_ROOT (default: the current folder) unless absolute; remote ones are not checked.
"""
from __future__ import annotations

import csv
import io
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"
COLUMNS = ["key", "group", "what", "origin", "local_path", "size", "remote_paths", "columns", "policy", "trap", "evidence"]


def private_dir():
    from . import _user_dir
    return _user_dir("PRIVATE", ".config")


def _read(path):
    """A tab-separated table (a field with double quotes is written as CSV does it).  ValueError when a field holds a tab
    and a line break: one quote left open in a table made by hand swallows the rows after it."""
    if not path.exists():
        return pd.DataFrame()
    try:
        t, why = pd.read_csv(io.StringIO(path.read_text(encoding="utf-8")), sep="\t", dtype=str, keep_default_na=False), "a field holds whole rows"
    except pd.errors.ParserError as e:
        t, why = None, str(e).strip()
    if t is None or any("\t" in x and "\n" in x for x in [*t.columns, *t.fillna("").to_numpy().ravel()]):
        raise ValueError(f"{path}: {why}; look for a field that opens with a double quote and does not close it")
    return t


def table(private=True):
    """All datasets.  private=False: only the rows that ship with the package."""
    t = _read(DATA / "sources.tsv").reindex(columns=COLUMNS, fill_value="").fillna("")
    if not private:
        return t
    mine, shipped = _read(private_dir() / "sources.tsv").reindex(columns=COLUMNS, fill_value="").fillna(""), t.set_index("key")
    for c in COLUMNS[1:]:
        mine[c] = mine[c].where(mine[c] != "", mine.key.map(shipped[c])).fillna("")
    return pd.concat([mine, t[~t.key.isin(mine.key)]], ignore_index=True)


def traps(text=""):
    return _match(pd.concat([_read(DATA / "traps.tsv"), _read(private_dir() / "traps.tsv")], ignore_index=True).fillna(""), text)


def _match(t, text):
    if not len(t):
        return t.reset_index(drop=True)
    k = pd.Series(True, index=t.index)
    blob = t.apply(lambda r: " ".join(r).lower(), axis=1)
    for w in text.lower().split():
        k &= blob.str.contains(w, regex=False)
    return t[k].reset_index(drop=True)


_OPEN = re.compile(r"\s*(public|cc[ -]|cc0|free to)", re.I)
_CLOSED = re.compile(r"internal|private|analysis only|never|unreleased|not public|non-public|not for|do not|collaborat|proprietary|embargo|rights holder|mixed|masked", re.I)


def find(text="", group=None, publishable=False):
    """Datasets whose row holds every word of text.  publishable keeps only rows whose policy begins with 'public', 'CC'
    or 'free to' and has no word against it (private, internal, unreleased, collaboration, proprietary, mixed, ...).  Rows
    whose policy says neither, or both, or nothing at all are left out, with a warning that names them."""
    t = table()
    if group:
        t = t[t.group == group]
    t = _match(t, text)
    if publishable:
        yes, no = [np.array([bool(f(p)) for p in t.policy], bool) for f in (_OPEN.match, _CLOSED.search)]
        unclear = list(t.key[yes == no])
        if unclear:
            warnings.warn(f"{len(unclear)} datasets left out because their policy does not say clearly that they are public: {unclear[:20]}")
        t = t[yes & ~no].reset_index(drop=True)
    return t


def show(key):
    t = table()
    r = t[t.key == key]
    if not len(r):
        raise KeyError(f"{key}: not in the registry; try find()")
    return "\n".join(f"{k:13s} {v}" for k, v in r.iloc[0].items() if v)


def check_local(root=None):
    """Which local paths still exist.  root: default $SNCANDLER_ROOT, else the current folder."""
    from . import _env
    root = Path(root or _env("ROOT") or Path.cwd())
    rows = []
    for r in table().itertuples():
        for p in r.local_path.replace(" ; ", ";").split(";"):
            p = p.split(" (")[0].strip()
            if p and " " not in p and "{" not in p and "*" not in p and "/" in p:
                q = Path(p) if p.startswith("/") else root / p
                rows.append((r.key, p, q.exists()))
    return pd.DataFrame(rows, columns=["key", "path", "exists"])


def add(key, public=False, **fields):
    """Append one dataset row to the private table, or with public=True to the one that ships with the package (no paths,
    no unreleased data there).  Needs at least group, what and policy."""
    if key in set(table(private=not public).key):
        raise ValueError(f"{key} is already registered")
    f = DATA / "sources.tsv" if public else private_dir() / "sources.tsv"
    cols = list(_read(f).columns) or COLUMNS
    need = [k for k in ("group", "what", "policy") if not fields.get(k)]
    if need or set(fields) - set(cols):
        raise ValueError(f"missing {need}, unknown {sorted(set(fields) - set(cols))}")
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        f.write_text("\t".join(cols) + "\n")
    with open(f, "a", newline="", encoding="utf-8") as h:
        if not f.read_bytes().endswith(b"\n"):            # a table made by hand: do not glue the row to the last one
            h.write("\n")
        csv.writer(h, delimiter="\t", lineterminator="\n").writerow([key] + [" ".join(str(fields.get(c, "")).split()) for c in cols[1:]])
