"""Spectroscopic type labels: one family per label, one answer per supernova from several sources, agreement tables.

    family("SN Ia-91bg-like")  -> '91bg'          family("Computed-Ia") -> None (machine-made: no label)
    merge(["SN Ia", "91bg"], sources=["TNS", "ZTF DR2"], names=["2019abc", "ZTF19aaaaaaa"], sn_names=["SN 2019abc"])
    compare(dr2_labels, tns_labels, names=("ZTF DR2", "TNS"))      # agreement table and the disagreements
    merge("SN Ia", prob={"ALeRCE": {"SNIa": 0.91, "SNII": 0.09}})  # P(Ia) of a broker beside the spectroscopic type

Families (FAMILIES):
  normal   plain 'SN Ia' (subtype not given) and explicit normals ('norm', 'Ia-norm', 04gs-like)
  91T      91T- and 99aa-like, and ZTF DR2's 'norm/99aa' (normal or 99aa: either way it stays in a clean sample)
  91bg     91bg- and 86G-like
  Iax      02cx-like
  03fg     super-Chandrasekhar: 03fg-like, 'Ia-SC', 09dc-like
  CSM      Ia-CSM, 02ic-like
  pec      other peculiar Ia: 'Ia-pec', 02es-, 00cx-, 18byg-, 19yvq-, 06gz-like, Ia Ca-rich, ZTF DR2 'snia-pec' without subtype
  non-Ia   every other class: II, Ib/c, Ien, SLSN, TDE, AGN, nova, galaxy, 'Other', Ca-rich Ib, ...
  unknown  a label that says no more than 'a supernova' or 'Ia?' ('SN', 'SN I', 'SN Ia?', 'SN Ia*'), or a text that this map cannot
           read ('Ia/Ic'): merge() lists the second kind under 'unread', so that a person can look
  None     no label: empty, 'unclassified', 'candidate', 'Computed-*' (model fits WISeREP and TNS make by machine) and
           galaxy-template best matches ('Gal-E'); they never count, for or against.
REMOVE = the families that leave a clean SN Ia sample (any such label removes the supernova; 91T
stays, flagged).  A label counts for a supernova only through a designation or a documented alias whose year agrees with
the supernova's (+-1 year), never through position alone: one galaxy hosts several transients, and a catalogue printed
an IAU-style name TNS gives to another object 0.1 deg away.  Photometric classifications are kept apart and never decide.
Checked: every TNS (55) and WISeREP (73) type and every ZTF DR2 subtype maps, and the classes of ALeRCE's ZTF and Rubin classifiers (2026-12-24).  Common spellings of papers and telegrams are read too:
'Type II', 'SN-II', 'SN Type Ib/c', 'CCSN', 'core-collapse', 'non-Ia', 'type Ia supernova'.
"""
from __future__ import annotations

import re
import time

import pandas as pd

FAMILIES = ("normal", "91T", "91bg", "Iax", "03fg", "CSM", "pec", "non-Ia", "unknown")
REMOVE = frozenset({"91bg", "Iax", "03fg", "CSM", "pec", "non-Ia"})
IA = frozenset({"normal", "91T", "91bg", "Iax", "03fg", "CSM", "pec"})
_NONIA = re.compile(r"^(sn ?)?(ii|ib|ic|ie|slsn|tde|cv|agn|nova|galaxy|varstar|qso|m dwarf|impostor|lbv|frb|ilrt|lrn|kilonova|fbot|afterglow|"
                    r"light-echo|light echo|wr|gap|blazar|wd\b|std-spec|other\b|i-faint|i-rapid|sn i-faint|sn i-rapid|"
                    r"cc\b|ccsn|sncc|sesn|core[- ]?collapse|non[- ]?(sn ?)?ia\b|not (an? )?(sn ?)?(type )?ia\b|pisn|pair[- ]instability|dwarf nova|seyfert|"
                    # classes that alert brokers and the simulated Rubin challenges use
                    r"kn\b|kn_|yso|lpv|microlens|ulens|asteroid|satellite|bogus|vs\b|rscvn|rs cvn|rr ?l(yrae|ab|c)?\b|cep(heid)?\b|e[ab](/e[bw])?\b|dsct|d-sct|"
                    r"periodic|mdwarf|m-dwarf|ilot|cart\b|stochastic)")
_NONE = {"", "nan", "-", "--", "none", "(na)", "na", "n/a", "unclassified", "candidate", "na/unknown", "unknown", "unclear", "null"}
_UNC = {"sn", "sne", "supernova", "sn i", "i", "sn?", "sn*", "sn ia?", "ia?", "snia?", "sn i?", "ia-?", "sn ia-?", "sn ia*", "ia*"}      # Ia*: 'probable Ia' of some surveys
_PHOT = re.compile(r"\s*\(?\bphot(?:ometric)?\)?\s*$", re.I)


def _text(label):
    """Lower case, single spaces, no '(phot)', and one spelling for 'SN-Ia', 'Type Ia', 'SN Type Ia' and 'type Ia supernova'."""
    t = re.sub(r"\s+", " ", str(label).strip().lower())
    t = _PHOT.sub("", t)
    t = re.sub(r"^(supernova|sn)[-_ ]+", "sn ", t)
    t = re.sub(r"^(sn )?type[- ]?(?=i)", r"\1", t)
    return re.sub(r"(?<=\S)[-_ ]+(supernovae?|sne?)$", "", t)


def family(label, plain="normal"):
    """One label -> its family (see FAMILIES) or None.  Case and spacing do not matter.  plain: what a bare 'SN Ia'
    (no subtype stated) returns; compare() passes 'Ia' to keep those apart from explicit normals.
    A label with a photometric suffix ('SN Ia (phot)') gets its family here. merge() keeps those labels apart.
    A text that is not empty and cannot be read gives 'unknown', never None: None says that there is no label."""
    return _read(label, plain)[0]


def _read(label, plain="normal"):
    """(family, was the text understood?)"""
    f = _family(label, plain)
    return ("unknown", False) if f == "" else (f, True)


def _family(label, plain):
    if not isinstance(label, str) and pd.isna(label):
        return None
    t = _text(label)
    if t in _NONE or t.startswith("computed") or re.match(r"gal-", t):
        return None
    if t in _UNC:
        return "unknown"
    if "norm=n" in t:                        # Miller+20: one of 86G / 02cx / Ia-CSM / super-Chandrasekhar, not resolved
        return "pec"
    if "norm=y" in t:
        return "normal"
    if t.startswith("norm/99aa") or "/norm/99aa" in t:
        return "91T"
    if re.search(r"iax|02cx", t):
        return "Iax"
    if re.search(r"03fg|ia-sc|sc-ia|super[- ]?chandra|09dc", t) or t in ("sc", "ia sc"):
        return "03fg"
    if re.search(r"csm|02ic", t):
        return "CSM"
    if re.search(r"91bg|86g", t):
        return "91bg"
    if re.search(r"ca-rich|ca rich|carich", t):
        return "pec" if re.search(r"\bia\b|ia-", t) and not _NONIA.match(t) else "non-Ia"
    if _NONIA.match(t):
        return "non-Ia"
    if re.search(r"91t|99aa", t):
        return "91T"
    if re.search(r"pec|02es|00cx|18byg|19yvq|06gz", t):
        return "pec"
    if re.search(r"norm|04gs", t) and not re.search(r"\b(ab|sub[- ]?|non[- ]?|not (an? )?)norm", t):
        return "normal"
    if re.fullmatch(r"(sn ia|ia|snia|snia-cosmo|snia-cosmo/\w*|snia/(?!sn|sl|i|1)\w*|snia-salt\d)", t):
        return plain
    if "?" in t and re.search(r"\bia\b", t):
        return "unknown"
    return ""                                # not understood


# ------------------------------------------------------------------ years carried by a designation
def _century(yy, pivot):
    return int(("20" if int(yy) <= pivot else "19") + yy)


_YRX = [(re.compile(r"^(?:sn|at)?[-_]?((?:18|19|20)\d\d)[a-z]{1,5}$"), 4),
        (re.compile(r"^ztf(\d\d)[a-z]"), 2), (re.compile(r"^ps1-(\d\d)[a-z]"), 2), (re.compile(r"^ps(\d\d)[a-z]"), 2),
        (re.compile(r"^asassn-?(\d\d)[a-z]"), 2), (re.compile(r"^atlas(\d\d)[a-z]"), 2), (re.compile(r"^gaia(\d\d)[a-z]"), 2),
        (re.compile(r"^i?ptf(\d\d)[a-z]"), 2), (re.compile(r"^lsq(\d\d)[a-z]"), 2), (re.compile(r"^des(\d\d)[a-z]"), 2),
        (re.compile(r"^dlt(\d\d)[a-z]"), 2), (re.compile(r"^mls(\d\d)\d{4}"), 2), (re.compile(r"^css(\d\d)\d{4}"), 2),
        (re.compile(r"^snf((?:19|20)\d\d)\d{4}"), 4), (re.compile(r"^(?:snls-?)?(\d\d)d\d[a-z]"), 2), (re.compile(r"^(\d\d)[a-z]{1,4}$"), 2)]


def years_of(name, pivot=None):
    """Years a designation carries: 'SN 2019abc' -> {2019}, 'ZTF18aaqcozd' -> {2018}, 'PS1-13ab' -> {2013},
    'SNF20080514-002' -> {2008}; none for names without a year.  Two-digit years map to 20YY up to pivot (default: this
    year), else 19YY."""
    pivot = int(time.strftime("%y", time.gmtime())) if pivot is None else pivot
    t = str(name).split(":")[-1].split("|")[0].strip().lower().replace(" ", "").replace("_", "")
    for rx, nd in _YRX:
        m = rx.match(t)
        if m:
            return {int(m.group(1)) if nd == 4 else _century(m.group(1), pivot)}
    return set()


def year_test(record_years, sn_years, tol=1):
    """'ok' | 'mismatch' | 'no_record_year' | 'no_sn_year'."""
    if not record_years:
        return "no_record_year"
    if not sn_years:
        return "no_sn_year"
    return "ok" if any(abs(a - b) <= tol for a in record_years for b in sn_years) else "mismatch"


def _col(x, n):
    vals = [x] * n if pd.api.types.is_scalar(x) else list(x)
    if len(vals) != n:
        raise ValueError("sources, names, match, kinds and mjd must have one entry per label")
    return [None if pd.isna(v) else v for v in vals]


def _mjd_year(mjd):
    if mjd is None or pd.isna(mjd):
        return set()
    date = pd.to_datetime(float(mjd) - 40587, unit="D", errors="coerce")
    return set() if pd.isna(date) else {date.year}


def p_ia(prob):
    """P(type Ia) from what a classifier gives: a number, {class: probability}, or {classifier: {class: probability}} with the preferred one first.
    Returns dict(p_ia, p_ia_max, p_ia_all, p_ia_note).

    p_ia is the sum over the classes that stay in a clean sample (families normal and 91T; 91bg-like, Iax and the others of REMOVE count
    against it).  A classifier that knows only 'SN' has none (nan): its undivided share is in p_ia_max, the highest value that P(Ia) can have.
    Several classifiers are not averaged, for they read the same light curve: p_ia is the first one's that has a value, p_ia_all holds each.
    Nothing is rescaled when the classes listed do not add up to 1 (the note says so), and nobody has calibrated these numbers on your sample."""
    def number(v):
        v = float(v) if v is not None and not pd.isna(v) else float("nan")
        if v == v and not 0 <= v <= 1:
            raise ValueError(f"a probability must lie between 0 and 1, got {v:g}")
        return v

    def one(q):
        if not isinstance(q, dict):
            return number(q), number(q), ""
        fam = [(family(k), number(v)) for k, v in q.items()]
        fam = [(f, v) for f, v in fam if v == v]
        good, undivided, total = (float(sum(v for f, v in fam if test(f))) for test in (lambda f: f in IA - REMOVE, lambda f: f in (None, "unknown"), lambda f: True))
        note = [f"the classes listed add up to {total:.2f}"] if fam and abs(total - 1) > 0.02 else []
        if not any(f in IA for f, _ in fam):
            return float("nan"), undivided if fam else float("nan"), "; ".join(["no class of type Ia"] + note)
        return min(good, 1.0), min(good + undivided, 1.0), "; ".join(note)

    many = isinstance(prob, dict) and any(isinstance(v, dict) for v in prob.values())
    got = {k: one(v) for k, v in prob.items()} if many else {"classifier": one(prob)}
    value, top, _ = next((v for v in got.values() if v[0] == v[0]), next(iter(got.values())))
    return dict(p_ia=value, p_ia_max=top, p_ia_all={k: v[0] for k, v in got.items()},
                p_ia_note="; ".join(f"{k}: {v[2]}" if many else v[2] for k, v in got.items() if v[2]))


def merge(labels, sources=None, names=None, match=None, kinds=None, mjd=None, sn_names=(), sn_mjd=None, prefer=(), window_days=120.0, *, prob=None):
    """Labels of one supernova from several sources -> one answer with the reason.

    labels   the label strings; sources, names (the record's own designation that matched), match ('name', 'alias' or
             'position'), kinds ('spec' or 'phot') and mjd (the record's date) are lists of the same length or None.
    sn_names every designation of the supernova (IAU name, survey names); sn_mjd its date (peak or discovery).
    prefer   sources whose labels decide when they give one (e.g. a survey's own expert typing); the rest is kept beside.
    prob     class probabilities of light-curve classifiers (alert brokers), see p_ia().  They add the keys p_ia, p_ia_max, p_ia_all and p_ia_note and
             change nothing else: a probability never becomes a type, removes no supernova and is not raised to 1 by a spectrum.
    Rules: a 'position' record never gives a label; a name / alias record counts if its year agrees with the supernova's
    within 1 year; where either side has no year, the dates must agree within window_days; with neither, it counts
    (said so).  Photometric labels (kinds='phot' or a phot/photometric suffix) are listed apart.
    None-family labels (Computed-*, empty) give nothing.
    Returns dict(family, remove, flag_91T, conflict, subtype_given, reason, used, ignored, photometric, beside, unread).
    family is one of FAMILIES, 'conflict' (two families that cannot both hold) or None (no label); a plain 'SN Ia'
    agrees with any Ia subtype.  remove: any counted label in REMOVE removes the supernova.  unread: labels that are neither
    empty nor understood; they count as 'unknown' and the reason says 'label not recognised'.  Look at them before calling a sample clean.
    """
    labels = [labels] if isinstance(labels, str) else list(labels)
    sn_names = [sn_names] if isinstance(sn_names, str) else sn_names
    prefer = [prefer] if isinstance(prefer, str) else prefer
    n = len(labels)
    src, nm, mt, kd, dt = _col(sources, n), _col(names, n), _col(match, n), _col(kinds, n), _col(mjd, n)
    src = [s if s is not None else f"source {i + 1}" for i, s in enumerate(src)]
    sny = set().union(*(years_of(x) for x in sn_names)) if len(sn_names) else set()
    used, ignored, phot = [], [], []
    for i, lab in enumerate(labels):
        (f, read), p = _read(lab), family(lab, plain="Ia")
        rec = dict(source=src[i], label=lab, family=f, plain=p == "Ia", read=read)
        if f is None:
            ignored.append({**rec, "why": "no label (empty, Computed-* or template)"})
            continue
        if str(kd[i] or "spec").strip().lower().startswith("phot") or _PHOT.search(str(lab)):
            phot.append(rec)
            continue
        how = str(mt[i] or ("name" if nm[i] else "")).strip().lower()
        if how == "position":
            ignored.append({**rec, "why": "matched by position only"})
            continue
        # A record date cannot override a conflicting designation. If either year is missing,
        # compare the two dates directly before falling back to a calendar-year check.
        ry = years_of(nm[i]) if nm[i] else set()
        yt = year_test(ry, sny)
        if yt not in ("ok", "mismatch") and dt[i] is not None and pd.notna(sn_mjd):
            gap = abs(float(dt[i]) - float(sn_mjd))
            if gap > window_days:
                ignored.append({**rec, "why": f"{yt}; dates {gap:.0f} d apart"})
                continue
            rec["test"] = f"{yt}: kept (dates agree)"
        else:
            years, target = ry or _mjd_year(dt[i]), sny or _mjd_year(sn_mjd)
            yt = year_test(years, target)
            if yt == "mismatch":
                ignored.append({**rec, "why": f"record {nm[i]} years {sorted(years)} against the supernova's {sorted(target)}"})
                continue
            rec["test"] = "year agrees" if yt == "ok" else f"{yt}: kept"
        used.append(rec)
    beside = []
    for s in prefer:
        if any(r["source"] == s and r["family"] != "unknown" for r in used):
            beside = [r for r in used if r["source"] != s]
            used = [r for r in used if r["source"] == s]
            break
    fams = {r["family"] for r in used}
    info = fams - {"unknown"}
    sub = {r["family"] for r in used if r["family"] != "unknown" and not r["plain"]}
    if not info:
        fam = "unknown" if fams else None
    elif len(sub) > 1 or (sub and not sub <= IA and any(r["plain"] for r in used)):
        fam = "conflict"
    else:
        fam = next(iter(sub)) if sub else "normal"
    remove = bool(fams & REMOVE)
    why = [f"{r['source']} '{r['label']}' -> {r['family']}" + (" (no subtype)" if r["plain"] else "" if r["read"] else " (label not recognised)") + (f" [{r['test']}]" if r.get("test") else "") for r in used]
    why += [f"ignored {r['source']} '{r['label']}': {r['why']}" for r in ignored]
    why += [f"photometric {r['source']} '{r['label']}' kept apart" for r in phot]
    why += ["beside, as " + "; ".join(f"{r['source']} says {r['family']}" for r in beside)] if beside else []
    why = "; ".join(why)
    verdict = {None: "no label", "conflict": "conflict between " + " and ".join(sorted(info)), "unknown": "only uncertain labels" if any(r["read"] for r in used) else "label not recognised"}.get(fam, fam)
    return (p_ia(prob) if prob is not None else {}) | dict(family=fam, remove=remove, flag_91T="91T" in fams, conflict=fam == "conflict", subtype_given=bool(sub),
                reason=f"{verdict}{' -> removed' if remove else ''}: {why or 'nothing usable'}", used=used, ignored=ignored, photometric=phot, beside=beside,
                unread=[r["label"] for r in used + beside + phot + ignored if not r["read"]])


def compare(a, b, names=("a", "b")):
    """Agreement of two label sources on the same supernovae.  a, b: Series (or dicts) of label strings indexed by one
    shared unique supernova id (match the names first; see years_of for the year test).
    Each pair is 'same' (equal family; a plain 'SN Ia' equals a plain one), 'plain_vs_subtype' (one source gives only
    'SN Ia', the other an Ia subtype), 'no_label' (either side None or unknown) or 'differ'.
    Returns dict(n, table (families of a by families of b, plain 'SN Ia' shown as 'Ia (no subtype)'), by_family (per
    family of a: n, same, plain_vs_subtype, differ, no_label, agree = same / (same + differ), consistent = (same +
    plain_vs_subtype) / (same + plain_vs_subtype + differ): b does not contradict a), disagreements, rows)."""
    a, b = pd.Series(a, dtype=object), pd.Series(b, dtype=object)
    if not a.index.is_unique or not b.index.is_unique:
        raise ValueError("duplicate supernova IDs: merge labels for each object before comparing catalogues")
    for index in (a.index, b.index):
        for i in range(index.nlevels):
            keys = index.get_level_values(i)
            if keys.hasnans or (keys.astype(str).str.strip() == "").any():
                raise ValueError("missing supernova IDs cannot establish a match")
    ix = a.index.intersection(b.index)
    t = pd.DataFrame({"label_a": a[ix], "label_b": b[ix]})
    t["fam_a"] = [family(x, plain="Ia") for x in t.label_a]
    t["fam_b"] = [family(x, plain="Ia") for x in t.label_b]

    def cat(x, y):
        if pd.isna(x) or pd.isna(y) or "unknown" in (x, y):
            return "no_label"
        if x == y:
            return "same"
        if "Ia" in (x, y) and ({x, y} - {"Ia"}) <= IA:
            return "plain_vs_subtype"
        return "differ"
    t["category"] = [cat(x, y) for x, y in zip(t.fam_a, t.fam_b)]
    show = lambda s: s.fillna("none").replace({"Ia": "Ia (no subtype)"})       # noqa: E731
    tab = pd.crosstab(show(t.fam_a.astype(object)), show(t.fam_b.astype(object))).rename_axis(index=names[0], columns=names[1])
    by = t.assign(fam=show(t.fam_a.astype(object))).groupby("fam").category.value_counts().unstack(fill_value=0)
    for c in ("same", "plain_vs_subtype", "differ", "no_label"):
        if c not in by:
            by[c] = 0
    by = by[["same", "plain_vs_subtype", "differ", "no_label"]]
    by.insert(0, "n", by.sum(axis=1))
    by["agree"] = (by.same / (by.same + by["differ"])).where(by.same + by["differ"] > 0)
    k = by.same + by.plain_vs_subtype
    by["consistent"] = (k / (k + by["differ"])).where(k + by["differ"] > 0)
    by = by.rename_axis(index=f"family in {names[0]}")
    dis = t[t.category == "differ"].rename(columns={"label_a": names[0], "label_b": names[1]})
    return dict(n=len(t), table=tab, by_family=by, disagreements=dis, rows=t)
