"""Index and search a long experiment log: Markdown with one block per result, wrapped in
<!-- BEGIN_TAG --> ... <!-- END_TAG -->.  A log nobody can search gets its experiments repeated.
"""
from __future__ import annotations

import datetime
import re
from pathlib import Path

import pandas as pd

BEGIN = re.compile(r"^\s*<!--\s*BEGIN_([A-Za-z0-9_.\-]+)\s*-->")
WITHDRAWN = re.compile(r"\b(SUPERSEDED|RETRACTED|WITHDRAWN|OBSOLETE|REPLACED BY)\b|撤回|作废|取代")


def index(*paths):
    """One row per block: tag, date, withdrawn, title, file, first and last line, closed."""
    rows = []
    for p in map(Path, paths):
        lines = p.read_text(errors="replace").splitlines()
        i = 0
        while i < len(lines):
            m = BEGIN.match(lines[i])
            if not m:
                i += 1
                continue
            tag, j = m.group(1), i + 1
            while j < len(lines) and f"END_{tag}" not in lines[j] and not BEGIN.match(lines[j]):
                j += 1
            closed = j < len(lines) and f"END_{tag}" in lines[j]
            body = lines[i + 1:j]
            title = next((re.sub(r"^[#\-*\s]+", "", x).strip() for x in body if x.strip()), "")
            d = re.search(r"(20\d{2})-?(\d{2})-?(\d{2})", tag + " " + title)
            rows.append(dict(tag=tag, date="-".join(d.groups()) if d else "", withdrawn=bool(WITHDRAWN.search(" ".join(body[:4]))), title=title[:200],
                             file=str(p), first=i + 1, last=j + 1 if closed else j, closed=closed))
            i = j + 1 if closed else j
    return pd.DataFrame(rows, columns=["tag", "date", "withdrawn", "title", "file", "first", "last", "closed"])


def show(tag, *paths):
    t = index(*paths)
    t = t[t.tag == tag]
    return "\n\n".join("\n".join(Path(r.file).read_text(errors="replace").splitlines()[r["first"] - 1:r["last"]]) for _, r in t.iterrows())


def search(text, *paths):
    """Blocks whose full text holds every word of text, newest first.  Search before proposing an experiment."""
    words, t = text.lower().split(), index(*paths)
    cache = {p: Path(p).read_text(errors="replace").splitlines() for p in set(t.file)}
    k = [all(w in "\n".join(cache[r.file][r["first"] - 1:r["last"]]).lower() for w in words) for _, r in t.iterrows()]
    return t[k].sort_values("date", ascending=False).reset_index(drop=True) if len(t) else t


def append(path, tag, text):
    """Append one block.  The file is opened for appending only, so two writers cannot erase each other.  Refuses a used tag."""
    p = Path(path)
    if not re.fullmatch(r"[A-Za-z0-9_.\-]+", tag):
        raise ValueError("tag: letters, digits, _ . - only")
    if p.exists() and (index(p).tag == tag).any():
        raise ValueError(f"tag {tag} is already used")
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    with open(p, "a") as f:
        f.write(f"\n<!-- BEGIN_{tag} -->\n### {tag} ({now})\n\n{text.strip()}\n<!-- END_{tag} -->\n")
