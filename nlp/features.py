# -*- coding: utf-8 -*-
"""Hand-built features: lexical overlap (a baseline) and question difficulty."""
import re

import numpy as np
import pandas as pd

TOKEN = re.compile(r"[a-z']+")
STOP = set("the a an and or of to in on for is are was were be been it that this with as at by from i you we they "
           "he she not do does did have has had will would can could should what why how when who which".split())


def tokens(text):
    """Lowercase content words (stop words removed)."""
    return [t for t in TOKEN.findall(str(text).lower()) if t not in STOP]


def overlap_features(q, a):
    """Three numbers describing how much the answer reuses the question's words."""
    tq, ta = set(tokens(q)), set(tokens(a))
    shared = len(tq & ta)
    return [shared / max(1, len(tq)),            # share of the question's words reused
            shared / max(1, len(tq | ta)),       # Jaccard similarity
            float(np.log1p(len(tokens(a))))]     # (log) answer length


def overlap_matrix(qs, answers):
    return np.array([overlap_features(q, a) for q, a in zip(qs, answers)])


YESNO = re.compile(r"(^|[.?!]\s+)(is|are|was|were|do|does|did|have|has|had|will|would|can|could|should|shall)\b", re.I)
PRESUP = re.compile(r"\bwhy (did|didn't|have|haven't|has|hasn't|do|don't|does|doesn't) (you|your|the)\b|"
                    r"\bfail(ed|ure)? to\b|\badmit\b|\bwhen did you (know|learn)\b|\bisn't it true\b", re.I)
DIFFICULTY_COLS = ["n_subq", "yesno", "q_len", "neg", "presup"]

_vader = None


def _negativity(text):
    global _vader
    if _vader is None:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        _vader = SentimentIntensityAnalyzer()
    return _vader.polarity_scores(str(text))["neg"]


def difficulty(q):
    """Five measures of how hard or hostile a question is."""
    q = str(q)
    return dict(n_subq=q.count("?"),                       # number of sub-questions
                yesno=int(bool(YESNO.search(q))),          # yes/no form
                q_len=len(q.split()),                      # length in words
                neg=_negativity(q),                        # negative tone (VADER)
                presup=int(bool(PRESUP.search(q))))        # loaded framing / presupposition


def difficulty_frame(questions):
    return pd.DataFrame([difficulty(q) for q in questions])
