"""What data exist, where they are, what they may be used for, and what goes wrong with them.

data/sources.tsv (public datasets) and data/traps.tsv (mistakes already made once) ship with the package.  Your own
copies, paths and datasets that are not public belong in a private table outside it: sources.tsv, and if you like
traps.tsv, in $SNCANDLER_PRIVATE (or legacy $SNIAKIT_PRIVATE) or ~/.config/sncandler.  Both are read together and a private row replaces the public row of
the same key.  Private paths are relative to $SNCANDLER_ROOT (default: the current folder) unless absolute; remote ones are not checked.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "data"
COLUMNS = ["key", "group", "what", "origin", "local_path", "size", "remote_paths", "columns", "policy", "trap", "evidence"]


def private_dir():
    from . import _user_dir
    return _user_dir("PRIVATE", ".config")


def _read(path):
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False) if path.exists() else pd.DataFrame()


def table(private=True):
    """All datasets.  private=False: only the rows that ship with the package."""
    t = _read(DATA / "sources.tsv")
    if private:
        mine = _read(private_dir() / "sources.tsv")
        if len(mine):
            t = pd.concat([mine, t[~t.key.isin(mine.key)]], ignore_index=True)
    return t.reindex(columns=COLUMNS, fill_value="").fillna("")


def traps(text=""):
    return _match(pd.concat([_read(DATA / "traps.tsv"), _read(private_dir() / "traps.tsv")], ignore_index=True).fillna(""), text)


def _match(t, text):
    k = pd.Series(True, index=t.index)
    blob = t.apply(lambda r: " ".join(r).lower(), axis=1)
    for w in text.lower().split():
        k &= blob.str.contains(w, regex=False)
    return t[k].reset_index(drop=True)


def find(text="", group=None, publishable=False):
    """Datasets whose row holds every word of text.  publishable drops rows marked internal or analysis only."""
    t = table()
    if group:
        t = t[t.group == group]
    if publishable:
        t = t[~t.policy.str.lower().str.contains("internal|analysis only|never")]
    return _match(t, text)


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
    with open(f, "a") as h:
        h.write("\t".join([key] + [" ".join(str(fields.get(c, "")).split()) for c in cols[1:]]) + "\n")
