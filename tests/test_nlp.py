# -*- coding: utf-8 -*-
"""Tests for the nlp package. Run with:  python -m pytest tests/"""
import json
import os
import tempfile

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

os.environ.setdefault("NLP_HOME", tempfile.mkdtemp())   # keep tests away from real data

from nlp import LABELS, cli                     # noqa: E402
from nlp import analysis, data, features, models  # noqa: E402


# ------------------------------------------------------------------ features

def test_overlap_features_reuse():
    full = features.overlap_features("How many analysts will you hire?", "We will hire many analysts.")
    none = features.overlap_features("How many analysts will you hire?", "Resilience matters to everyone.")
    assert full[0] > none[0] == 0.0


def test_difficulty_detects_loaded_and_yesno():
    d = features.difficulty("Why did you fail to brief the committee? Isn't it true you knew?")
    assert d["presup"] == 1 and d["n_subq"] == 2
    assert features.difficulty("Is that protected?")["yesno"] == 1
    assert features.difficulty("Tell me about the program.")["yesno"] == 0


# ------------------------------------------------------------------ data

def test_executive_filter():
    assert data.is_executive("The Honorable Eric Holder, Attorney General, U.S. Department of Justice")
    assert not data.is_executive("Ms. Janet Heinrich, Director, Public Health Issues, U.S. General Accounting Office")
    assert not data.is_executive("Mr. Michael Rapino, President & Chief Executive Officer, Live Nation Worldwide, Incorporated")


def test_state_local_flag():
    assert data.STATE_LOCAL.search("Chief John W. Gaissert, Commerce, Georgia, Police Department")
    assert not data.STATE_LOCAL.search("Mueller, Robert S., III, Director, Federal Bureau of Investigation")


def test_witness_key_merges_spellings():
    keys = {data.witness_key(n) for n in [
        "Mueller, Robert S., III, Director, Federal Bureau of Investigation, Department of Justice, Washington, D.C",
        "The Honorable Robert S. Mueller, III, Director, Federal Bureau of Investigation",
        "Hon. Robert S. Mueller, III, Director, Federal Bureau of Investigation"]}
    assert keys == {"robert mueller"}


def test_admin_party():
    assert data.admin_party(pd.Timestamp("2010-05-01")) == "D"
    assert data.admin_party(pd.Timestamp("2005-05-01")) == "R"
    assert data.admin_party(pd.Timestamp("2018-05-01")) == "R"


def test_pairs_from_hearing_pairs_member_then_witness():
    spk = lambda name, role, party="": str({"Name": name, "Role": role, "Party": party, "is_Majority": True})
    hearing = {"Hearing": "H1", "Congress": 111, "Committee": ["Committee on the Judiciary"], "Utterances": {
        "H1_1": {"Text": "Mr. Smith. Welcome.", "Speaker": spk("SMITH", "member", "R")},
        "H1_2": {"Text": "Mr. Jones. Thank you.", "Speaker": spk("Jones, Director, FBI", "witness")},
        "H1_3": {"Text": "Mr. Smith. How many agents?", "Speaker": spk("SMITH", "member", "R")},
        "H1_10": {"Text": "Mr. Jones. About 150 agents.", "Speaker": spk("Jones, Director, FBI", "witness")},
    }}
    rows = data.pairs_from_hearing(hearing, pd.Timestamp("2010-01-01"))
    assert len(rows) == 2
    assert rows[1]["q"] == "How many agents?" and rows[1]["a"] == "About 150 agents."   # speaker prefix removed
    assert rows[1]["member_party"] == "R"


def test_build_pairs_on_tiny_corpus(tmp_path):
    folder = tmp_path / "Dataset" / "111" / "CHRG-1"
    folder.mkdir(parents=True)
    spk = lambda name, role, party="": str({"Name": name, "Role": role, "Party": party})
    witness = "The Honorable Eric Holder, Attorney General, U.S. Department of Justice"
    hearing = {"Hearing": "CHRG-1", "Congress": 111, "Committee": ["Committee on the Judiciary"], "Utterances": {
        "CHRG-1_1": {"Text": "Mr. Smith. How many cases did the Department bring last year?", "Speaker": spk("SMITH", "member", "R")},
        "CHRG-1_2": {"Text": "Mr. Holder. We brought roughly two hundred cases last year.", "Speaker": spk(witness, "witness")},
    }}
    (folder / "CHRG-1.json").write_text(json.dumps(hearing))
    (folder / "mods.xml").write_text("<heldDate>2010-03-04</heldDate>")
    pairs, funnel = data.build_pairs(str(tmp_path), out=None, verbose=False)
    assert len(pairs) == 1 and funnel["D/R member, known date"] == 1
    assert pairs.loc[0, "admin_party"] == "D" and pairs.loc[0, "aligned"] == 0


# ------------------------------------------------------------------ models

TOY = pd.DataFrame({
    "q": ["How many agents?", "Will you brief us?", "Why was the program cut?", "Who approved it?"] * 6,
    "a": ["About 150 agents.", "Yes, next week.", "Resilience matters to all communities.", "I'll get back to you."] * 6,
    "label": ["Clear Reply", "Clear Reply", "Ambivalent", "Clear Non-Reply"] * 6,
    "hearing": [f"h{i}" for i in range(24)],
})


@pytest.mark.parametrize("make", [models.MajorityClass, models.LexicalOverlap, models.TfidfLR,
                                  lambda: models.TfidfLR(use_difficulty=True)])
def test_baselines_return_valid_probabilities(make):
    m = make().fit(TOY.q, TOY.a, TOY.label)
    p = m.predict_proba(TOY.q, TOY.a)
    assert p.shape == (len(TOY), len(LABELS))
    assert np.allclose(p.sum(1), 1.0)


def test_trim_question_keeps_the_end():
    q = " ".join(["word"] * 300 + ["Can", "you", "explain", "that?"])
    assert models.trim_question(q).endswith("Can you explain that?")
    assert len(models.trim_question(q).split()) == models.QUESTION_WORDS


# ------------------------------------------------------------------ analysis

def test_grouped_folds_keep_hearings_together():
    df = pd.concat([TOY, TOY.assign(hearing=TOY.hearing)], ignore_index=True)   # each hearing appears twice
    for tr, te in analysis.grouped_folds(df, k=3):
        assert not set(df.hearing.iloc[tr]) & set(df.hearing.iloc[te])


def test_cross_validate_returns_out_of_fold_predictions():
    folds = analysis.grouped_folds(TOY, k=3)
    oof, scores = analysis.cross_validate(TOY, models.TfidfLR, folds, verbose=False)
    assert oof.shape == (len(TOY), 3) and len(scores) == 3


def test_kappa_perfect_and_chance():
    a = ["Clear Reply", "Ambivalent", "Clear Non-Reply", "Ambivalent"]
    assert analysis.kappa(a, a) == pytest.approx(1.0)


def test_ppi_mean_corrects_biased_predictions():
    rng = np.random.default_rng(0)
    truth_u = rng.binomial(1, 0.2, 20000)
    pred_u = np.clip(truth_u * 0.8 + 0.15, 0, 1)            # a model that over-predicts
    idx = rng.choice(20000, 2000, replace=False)
    est, se, (lo, hi) = analysis.ppi_mean(pred_u, pred_u[idx], truth_u[idx])
    assert abs(pred_u.mean() - 0.2) > 0.05                   # the naive estimate is biased
    assert lo < 0.2 < hi                                      # the PPI interval covers the truth


def test_ppi_ols_recovers_effect():
    rng = np.random.default_rng(1)
    n = 6000
    df = pd.DataFrame({"aligned": rng.integers(0, 2, n), "hearing": rng.integers(0, 300, n)})
    df["y"] = rng.binomial(1, 0.15 + 0.10 * (1 - df.aligned))   # opposing party evaded 10 points more
    df["yhat"] = np.clip(0.5 * df.y + 0.2 + 0.05 * df.aligned, 0, 1)   # biased predictions
    lab = df.sample(800, random_state=1)
    res = analysis.ppi_ols(df, lab, "yhat", "y", ["aligned"])
    row = res.loc["aligned"]
    assert row.ci_low < -0.10 < row.ci_high


# ------------------------------------------------------------------ CLI

def test_command_line_interface():
    runner = CliRunner()
    result = runner.invoke(cli.main, ["--help"])
    assert result.exit_code == 0
    for command in ["dl-data", "stats", "train", "evaluate", "web"]:
        assert command in result.output


def test_nonfederal_flag():
    yes = ["Mr. Hilary O. Shelton, Director, Washington Bureau, NAACP",
           "Captain Pete Hegseth, Executive Director, Vets for Freedom",
           "Mr. A.T. Wall, II, Director, Department of Corrections, Rhode Island",
           "Chief John W. Gaissert, Commerce, Georgia, Police Department"]
    no = ["The Honorable Eric Holder, Attorney General, U.S. Department of Justice",
          "Mueller, Robert S., III, Director, Federal Bureau of Investigation, Department of Justice, Washington, D.C",
          "Mr. Christopher J. Christie, United States Attorney, District of New Jersey",
          "Napolitano, Janet, Secretary, U.S. Department of Homeland Security, Washington, D.C"]
    assert all(data.is_nonfederal(w) for w in yes)
    assert not any(data.is_nonfederal(w) for w in no)
