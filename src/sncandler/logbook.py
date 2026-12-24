"""Index and search a long experiment log: Markdown with one block per result, wrapped in
<!-- BEGIN_TAG --> ... <!-- END_TAG -->.  A log nobody can search gets its experiments repeated.
"""
from __future__ import annotations

import datetime
import os
import re
from pathlib import Path

import pandas as pd

BEGIN = re.compile(r"^\s*<!--\s*BEGIN_([A-Za-z0-9_.\-]+)\s*-->")
MARK = re.compile(r"^\s*<!--\s*(BEGIN|END)_[A-Za-z0-9_.\-]+\s*-->", re.M)
WITHDRAWN = re.compile(r"\b(SUPERSEDED|RETRACTED|WITHDRAWN|OBSOLETE|REPLACED BY)\b|撤回|作废|取代")


def _lines(path):
    return Path(path).read_text(encoding="utf-8", errors="replace").splitlines()


def index(*paths):
    """One row per block: tag, date, withdrawn, title, file, first and last line, closed.  A block ends at the END line of
    its own tag (LANE_1 not at END_LANE_10, nor at a mention in the text), or unclosed where the next one begins."""
    rows = []
    for p in map(Path, paths):
        lines = _lines(p)
        i = 0
        while i < len(lines):
            m = BEGIN.match(lines[i])
            if not m:
                i += 1
                continue
            tag, j = m.group(1), i + 1
            end = re.compile(r"^\s*<!--\s*END_" + re.escape(tag) + r"\s*-->")
            while j < len(lines) and not end.match(lines[j]) and not BEGIN.match(lines[j]):
                j += 1
            closed = j < len(lines) and bool(end.match(lines[j]))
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
    return "\n\n".join("\n".join(_lines(r.file)[r["first"] - 1:r["last"]]) for _, r in t.iterrows())


def search(text, *paths):
    """Blocks whose full text holds every word of text, newest first.  Search before proposing an experiment."""
    words, t = text.lower().split(), index(*paths)
    cache = {p: _lines(p) for p in set(t.file)}
    k = []
    for _, r in t.iterrows():
        block = "\n".join(cache[r.file][r["first"] - 1:r["last"]]).lower()
        k.append(all(w in block for w in words))
    return t[k].sort_values(["date", "first"], ascending=False).reset_index(drop=True) if len(t) else t


def append(path, tag, text):
    """Append one block.  The file is opened for appending only, so two writers cannot erase each other.  Refuses a used tag,
    and text with a BEGIN or END line of its own (it would cut the block)."""
    p = Path(path)
    if not re.fullmatch(r"[A-Za-z0-9_.\-]+", tag):
        raise ValueError("tag: letters, digits, _ . - only")
    if any(MARK.match(line) for line in text.splitlines()):
        raise ValueError("the text holds a line that begins or ends a block: write it inside a sentence")
    with open(p, "a", encoding="utf-8") as f:
        if os.name == "posix":
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX)          # check and append under the same lock until close
        if (index(p).tag == tag).any():
            raise ValueError(f"tag {tag} is already used")
        now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
        f.write(f"\n<!-- BEGIN_{tag} -->\n### {tag} ({now})\n\n{text.strip()}\n<!-- END_{tag} -->\n")
