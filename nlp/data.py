# -*- coding: utf-8 -*-
"""Loading the three data sources.

1. CLARITY / QEvasion: labeled presidential-interview exchanges (Hugging Face).
2. C-QUERI: congressional hearing transcripts (Zenodo). We build our own
   member-question -> witness-answer pairs from its speaker-tagged utterances.
3. My hand labels for a sample of hearing pairs (labeled.csv in the repo).

Pair construction is deterministic: the row index of the pairs table is the
`pair_id` used in labeled.csv, so this module must not change which pairs are
kept or their order. New filters are added as flag columns instead.
"""
import ast
import glob
import json
import os
import re

import pandas as pd

from . import (CLARITY_HF, CQUERI_DIR, CQUERI_ZENODO_RECORD, DISCARD, LABELS,
               LABELS_PATH, LABELS_URL, PAIRS_PATH)

# ---------------------------------------------------------------- CLARITY

def load_clarity():
    """Return (train, test) DataFrames with columns q, a, y (clarity label)."""
    from datasets import load_dataset
    ds = load_dataset(CLARITY_HF)

    def to_df(split):
        d = ds[split].to_pandas().rename(
            columns={"question": "q", "interview_answer": "a", "clarity_label": "y"})
        d["y"] = d["y"].astype(str).str.strip()
        return d[d["y"].isin(LABELS)][["q", "a", "y", "president", "title"]].reset_index(drop=True)

    return to_df("train"), to_df("test")


# ---------------------------------------------------------------- C-QUERI download

def download_cqueri(dest=CQUERI_DIR):
    """Download and unzip the C-QUERI release from Zenodo (about 500 MB)."""
    import io
    import zipfile
    import requests
    if os.path.isdir(os.path.join(dest, "Dataset")):
        print("C-QUERI already downloaded at", dest)
        return dest
    rec = requests.get(f"https://zenodo.org/api/records/{CQUERI_ZENODO_RECORD}", timeout=60).json()
    zips = [f for f in rec.get("files", []) if f["key"].endswith(".zip")]
    z = max(zips, key=lambda f: f.get("size", 0))
    print("downloading", z["key"], "from Zenodo...")
    r = requests.get(z["links"]["self"], timeout=600)
    r.raise_for_status()
    zipfile.ZipFile(io.BytesIO(r.content)).extractall(dest)
    return dest


def download_labels(dest=LABELS_PATH):
    """Download my hand labels from the project repository."""
    import requests
    r = requests.get(LABELS_URL, timeout=60)
    r.raise_for_status()
    with open(dest, "wb") as f:
        f.write(r.content)
    return dest


# ---------------------------------------------------------------- pair construction

COMMITTEE_PAT = re.compile(r"judiciary|homeland|oversight|government reform|governmental affairs|armed services|"
                           r"foreign affairs|foreign relations|international relations|intelligence", re.I)
# An executive-branch witness has an official title AND a federal agency, and no exclusion.
EXEC_TITLE = re.compile(r"secretary|attorney general|director|administrator|commissioner|chief|deputy|"
                        r"assistant|general|chairman|ambassador|counsel", re.I)
EXEC_AGENCY = re.compile(r"department|agency|administration|bureau|federal|office of|white house|executive office(?!r)|"
                         r"army|navy|air force|marine corps|joint chiefs|coast guard|secret service|customs|"
                         r"immigration|\bfbi\b|\bcia\b|\bfema\b|centers for disease|national institutes", re.I)
NOT_EXEC = re.compile(r"general accounting office|government accountability office|congressional budget|"
                      r"congressional research|inspector general|university|college|\binstitute\b|foundation|"
                      r"center for|council on|association|\binc\b|incorporated|worldwide|corporation|\bformer\b|retired", re.I)
# Added after labeling: state and local officials that slipped through the filter above.
STATE_LOCAL = re.compile(r"police|sheriff|\bcounty\b|city of|state of|state police|mayor|\bgovernor\b|"
                         r"fire department|\bstate\b.*\bdepartment\b|governor's office", re.I)
# Advocacy groups, NGOs, and other non-government witnesses with official-sounding titles
# (e.g. "Director, Washington Bureau, NAACP"; "Executive Director, Vets for Freedom").
ADVOCACY = re.compile(r"naacp|aclu|\bfor freedom\b|vets for|coalition|alliance|league|partnership for|"
                      r"\bnetwork\b|committee (?:for|to)|society|\bproject\b|\bfund\b|heritage|brookings|"
                      r"\bunion\b|chamber of commerce|\bllp\b|\bllc\b|\bcompany\b|\bco\.|hospital|medical center", re.I)
STATE_NAMES = re.compile(r"\b(alabama|alaska|arizona|arkansas|california|colorado|connecticut|delaware|florida|georgia|"
                         r"hawaii|idaho|illinois|indiana|iowa|kansas|kentucky|louisiana|maine|maryland|massachusetts|"
                         r"michigan|minnesota|mississippi|missouri|montana|nebraska|nevada|new hampshire|new jersey|"
                         r"new mexico|new york|north carolina|north dakota|ohio|oklahoma|oregon|pennsylvania|"
                         r"rhode island|south carolina|south dakota|tennessee|texas|utah|vermont|virginia|"
                         r"west virginia|wisconsin|wyoming)\b", re.I)
# A state name alone is not enough: federal officials often list a state ("U.S. Attorney, District of New Jersey").
FEDERAL_MARKER = re.compile(r"u\.\s?s\.|united states|federal|national|district of|department of (?:defense|justice|"
                            r"homeland|state|energy|the|veterans|health|labor|commerce|agriculture|education|"
                            r"transportation|treasury|interior)|army|navy|air force|marine|coast guard|fbi|dea|atf|fema", re.I)

SPEAKER_PREFIX = re.compile(r"^\s*(?:(?:Mr|Ms|Mrs|Dr|Hon)\.|Senator|Secretary|General|Admiral|Chairman|Chairwoman|"
                            r"Director|Ambassador|Governor|Judge)\s+[A-Z][A-Za-z'\-]+(?:\s+[A-Z][A-Za-z'\-]+)?\.\s+")
ADMINISTRATIONS = [("2001-01-20", "R"), ("2009-01-20", "D"), ("2017-01-20", "R"), ("2021-01-20", "D")]


def parse_speaker(s):
    """C-QUERI stores each speaker record as a string that looks like a dict."""
    if isinstance(s, dict):
        return s
    try:
        return ast.literal_eval(s)
    except Exception:
        return {}


def clean_text(t):
    """Collapse whitespace and remove the speaker's name at the start of a turn."""
    return SPEAKER_PREFIX.sub("", re.sub(r"\s+", " ", str(t))).strip()


def is_executive(witness):
    return bool(EXEC_TITLE.search(witness) and EXEC_AGENCY.search(witness) and not NOT_EXEC.search(witness))


def is_nonfederal(witness):
    """True for state/local officials and non-government witnesses that passed the executive filter."""
    w = str(witness)
    if STATE_LOCAL.search(w) or ADVOCACY.search(w):
        return True
    return bool(STATE_NAMES.search(w) and not FEDERAL_MARKER.search(w))


def admin_party(date):
    """Party of the president in office on `date`."""
    party = None
    for start, p in ADMINISTRATIONS:
        if date >= pd.Timestamp(start):
            party = p
    return party


def pairs_from_hearing(d, date):
    """Pair every member turn with the witness turn that immediately follows it."""
    comm = "; ".join(d.get("Committee") or [])
    utts = d["Utterances"]
    seq = [(utts[k]["Text"], parse_speaker(utts[k].get("Speaker")))
           for k in sorted(utts, key=lambda k: int(k.rsplit("_", 1)[1]))]
    rows = []
    for (qt, qs), (at, ws) in zip(seq, seq[1:]):
        if qs.get("Role") == "member" and ws.get("Role") == "witness":
            rows.append(dict(hearing=d["Hearing"], congress=d["Congress"], committee=comm, date=date,
                             member=qs.get("Name"), member_party=str(qs.get("Party", ""))[:1].upper(),
                             majority=qs.get("is_Majority"), witness=ws.get("Name", ""),
                             q=clean_text(qt), a=clean_text(at)))
    return rows


def build_pairs(cqueri_dir=CQUERI_DIR, out=PAIRS_PATH, verbose=True):
    """Build the hearing corpus. Returns (pairs DataFrame, funnel dict)."""
    rows, n_all, n_comm = [], 0, 0
    for fp in sorted(glob.glob(os.path.join(cqueri_dir, "Dataset", "*", "*", "*.json"))):
        n_all += 1
        d = json.load(open(fp))
        if not COMMITTEE_PAT.search("; ".join(d.get("Committee") or [])):
            continue
        n_comm += 1
        meta = open(os.path.join(os.path.dirname(fp), "mods.xml"), errors="ignore").read()
        m = re.search(r"<heldDate>(.*?)</heldDate>", meta) or re.search(r"<dateIssued[^>]*>(.*?)</dateIssued>", meta)
        date = pd.to_datetime(m.group(1) if m else None, errors="coerce")
        rows.extend(pairs_from_hearing(d, date))

    pairs = pd.DataFrame(rows)
    funnel = {"hearings in download": n_all, "hearings in target committees": n_comm,
              "member→witness pairs": len(pairs)}
    pairs = pairs[pairs.q.str.contains(r"\?")]
    funnel["question turn contains '?'"] = len(pairs)
    pairs = pairs[pairs.a.str.split().str.len().between(5, 600)]
    funnel["answer 5–600 words"] = len(pairs)
    pairs = pairs[pairs.witness.apply(is_executive)]
    funnel["executive-branch witness"] = len(pairs)
    pairs = pairs[pairs.member_party.isin(["D", "R"]) & pairs.date.notna()]
    funnel["D/R member, known date"] = len(pairs)

    pairs = pairs.reset_index(drop=True)   # row index == pair_id in labeled.csv
    pairs["admin_party"] = pairs.date.apply(admin_party)
    pairs["aligned"] = (pairs.member_party == pairs.admin_party).astype(int)
    # Flags added after labeling (kept as columns so pair_ids do not change):
    pairs["state_local"] = pairs.witness.str.contains(STATE_LOCAL, na=False)
    pairs["nonfederal"] = pairs.witness.apply(is_nonfederal)
    pairs["handoff"] = pairs.q.str.split().str.len() <= 6      # e.g. "Ms. Randa?"
    pairs["witness_id"] = pairs.witness.apply(witness_key)
    if out:
        pairs.to_parquet(out)
    if verbose:
        for k, v in funnel.items():
            print(f"{v:>9,}  {k}")
    return pairs, funnel


def witness_key(name):
    """Merge spelling variants of the same witness, e.g. 'Mueller, Robert S., III, Director...'
    and 'The Honorable Robert S. Mueller, III, Director...' -> 'robert mueller'."""
    s = str(name).split(":")[0]
    s = re.sub(r"\b(?:the honorable|honorable|hon|mr|ms|mrs|dr|gen|lt|adm|admiral|general|rear|vice|col|"
               r"ph\.?d|usa|usn|usaf|usmc|jr|sr|iii|ii)\b\.?", " ", s, flags=re.I)
    s = re.sub(r"\s+\.", " ", s)
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if not parts:
        return ""
    first = parts[0].split()
    # "Last, First ..." form: first chunk is a single word and the next chunk is the given name.
    if len(first) == 1 and len(parts) > 1 and len(parts[1].split()) <= 3:
        given, last = parts[1].split()[0], first[0]
    else:
        given, last = first[0], first[-1]
    return f"{given} {last}".lower().strip(" .")


def load_pairs(path=PAIRS_PATH):
    return pd.read_parquet(path)


# ---------------------------------------------------------------- hand labels

def load_labels(path=LABELS_PATH, pairs=None):
    """Return (labeled rows incl. DISCARD, usable rows) joined to pair metadata."""
    lab = pd.read_csv(path)
    lab["label"] = lab["label"].fillna("").astype(str).str.strip()
    lab["notes"] = lab["notes"].fillna("").astype(str) if "notes" in lab.columns else ""
    done = lab[lab.label.isin(LABELS + [DISCARD])].copy()
    if pairs is not None:
        cols = ["aligned", "member_party", "admin_party", "witness", "witness_id", "congress",
                "state_local", "nonfederal", "handoff"]
        done = done.drop(columns=[c for c in cols if c in done.columns]).merge(
            pairs[cols], left_on="pair_id", right_index=True, how="left")
    if "nonfederal" in done.columns:
        # My labeling notes also mark non-federal witnesses the regex missed.
        done["nonfederal"] = done["nonfederal"].fillna(False).astype(bool) | \
            done["notes"].str.contains("non-federal|nonfederal|non federal", case=False, na=False)
    usable = done[done.label.isin(LABELS)].reset_index(drop=True)
    return done.reset_index(drop=True), usable
