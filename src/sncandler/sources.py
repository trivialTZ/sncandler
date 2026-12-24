"""What data exist, where they are, what they may be used for, and what goes wrong with them.

data/sources.tsv (dataset records, including access restrictions) and data/traps.tsv (mistakes already made once) ship with the package.  Your own
copies, paths and datasets that are not public belong in a private table outside it: sources.tsv, and if you like
traps.tsv, in $SNCANDLER_PRIVATE (or legacy $SNIAKIT_PRIVATE) or ~/.config/sncandler.  Both are read together and a private row replaces the public row of
the same key; what it leaves empty (the policy, say) is taken from the public row.  Private paths are relative to $SNCANDLER_ROOT (default: the current folder) unless absolute; remote ones are not checked.
"""
from __future__ import annotations

import csv
import re
import warnings
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "data"
COLUMNS = ["key", "group", "what", "origin", "local_path", "size", "remote_paths", "columns", "policy", "trap", "evidence"]


def private_dir():
    from . import _user_dir
    return _user_dir("PRIVATE", ".config")


def _valid_key(key):
    return isinstance(key, str) and bool(key.strip()) and key == key.strip() and not re.search(r"[\t\r\n]", key)


def _read(path):
    """Read a TSV with CSV quoting. Check row widths before pandas can infer an index or rename duplicate columns."""
    if not path.exists():
        return pd.DataFrame()
    rows = []
    try:
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f, delimiter="\t", strict=True)
            for row in reader:
                if not row:
                    continue
                if any("\t" in x and ("\n" in x or "\r" in x) for x in row):
                    raise ValueError(f"{path}: a field contains entire rows near line {reader.line_num}. Check double quotes")
                if rows and len(row) != len(rows[0]):
                    raise ValueError(f"{path}: line {reader.line_num} has {len(row)} fields, expected {len(rows[0])}")
                rows.append(row)
    except csv.Error as exc:
        raise ValueError(f"{path}: malformed quotes near line {reader.line_num}") from exc
    if not rows:
        return pd.DataFrame()
    header = rows[0]
    if len(set(header)) != len(header) or not all(_valid_key(c) for c in header):
        raise ValueError(f"{path}: column names must be nonempty and unique")
    t = pd.DataFrame(rows[1:], columns=header, dtype=str)
    if path.name == "sources.tsv" and ("key" not in t or not t.key.is_unique or not all(map(_valid_key, t.key))):
        raise ValueError(f"{path}: expected a key column with nonempty, unique dataset keys")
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


_OPEN = re.compile(r"\s*(?:public\b|cc0\b|cc[ -]by\b|free to (?:download and )?use\b)", re.I)
_CLOSED = re.compile(r"internal|private|analysis only|never|unreleased|not public|non-public|not for|do not|collaborat|proprietary|"
                     r"embargo|rights holder|mixed|masked|restricted|prohibit|no (?:publication|publishing|release|redistribution)", re.I)
_CONDITIONAL = re.compile(r"\b(?:after|before|from|when|once|upon|if|until|pending|subject to|(?:in|on) \d{4})\b", re.I)


def _policy(text):
    """Return (passes the metadata filter, missing or contradictory classification)."""
    text = " ".join(text.split())
    yes, no = bool(_OPEN.match(text)), bool(_CLOSED.search(text))
    return yes and not no and not _CONDITIONAL.search(text), yes == no


def find(text="", group=None, publishable=False):
    """Datasets whose row holds every word of text. publishable filters for explicit public-use metadata and excludes
    conditional releases. Check each source's terms and release status manually before using the data in a publication."""
    t = table()
    if group:
        t = t[t.group == group]
    t = _match(t, text)
    if publishable:
        policies = [_policy(p) for p in t.policy]
        unclear = [key for key, (_, warn) in zip(t.key, policies) if warn]
        if unclear:
            warnings.warn(f"{len(unclear)} datasets left out because their policy does not say clearly that they are public: {unclear[:20]}")
        t = t.loc[[keep for keep, _ in policies]].reset_index(drop=True)
    return t


def show(key, *, publishable=False):
    """Show one dataset. The optional policy filter is the same metadata screen as in find()."""
    t = table()
    r = t[t.key == key]
    if not len(r):
        raise KeyError(f"{key}: not in the registry; try find()")
    if publishable and not _policy(r.policy.iloc[0])[0]:
        raise ValueError(f"{key}: does not pass the publishable filter")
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
    if not _valid_key(key):
        raise ValueError("expected a nonempty dataset key without surrounding whitespace, tabs or newlines")
    if key in set(table(private=not public).key):
        raise ValueError(f"{key} is already registered")
    f = DATA / "sources.tsv" if public else private_dir() / "sources.tsv"
    header = list(_read(f).columns)
    cols = header or COLUMNS
    fields = {k: " ".join(str(v).split()) if v is not None else "" for k, v in fields.items()}
    need = [k for k in ("group", "what", "policy") if not fields.get(k)]
    if need or set(fields) - set(cols):
        raise ValueError(f"missing {need}, unknown {sorted(set(fields) - set(cols))}")
    if public and (fields.get("local_path") or fields.get("remote_paths") or not _policy(fields["policy"])[0]):
        raise ValueError("public rows require a public policy and no private paths")
    f.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    row = dict(fields, key=key)
    with open(f, "a", newline="", encoding="utf-8") as h:
        writer = csv.writer(h, delimiter="\t", lineterminator="\n")
        if not header:
            writer.writerow(cols)
        elif not f.read_bytes().endswith(b"\n"):        # a table made by hand: do not glue the row to the last one
            h.write("\n")
        writer.writerow([row.get(c, "") for c in cols])
