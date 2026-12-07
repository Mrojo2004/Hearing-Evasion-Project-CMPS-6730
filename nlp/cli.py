# -*- coding: utf-8 -*-
"""Command-line interface.

    nlp dl-data     download C-QUERI and my hand labels, then build the hearing corpus
    nlp stats       print corpus and label statistics
    nlp train       train the final classifier (CLARITY, then my hearing labels) and save it
    nlp evaluate    baselines: CLARITY test, transfer to hearings, 5-fold grouped cross-validation
    nlp web         launch the demo web app
"""
import os
import pickle
import sys

import click

from . import BASELINE_PATH, LABELS, LABELS_PATH, MODEL_DIR, PAIRS_PATH


@click.group()
def main(args=None):
    """Detecting evasion in congressional hearings."""
    return 0


@main.command("dl-data")
def dl_data():
    """Download C-QUERI and the hand labels, and build the hearing corpus."""
    from .data import build_pairs, download_cqueri, download_labels
    download_cqueri()
    download_labels()
    build_pairs()
    print("CLARITY is downloaded automatically from Hugging Face the first time it is used.")


@main.command("stats")
def stats():
    """Print corpus and label statistics."""
    from .data import load_labels, load_pairs
    pairs = load_pairs()
    print(f"{len(pairs):,} pairs | {pairs.hearing.nunique()} hearings | {pairs.witness_id.nunique()} witnesses")
    print(pairs.groupby(["admin_party", "aligned"]).size().unstack())
    print("flagged non-federal witnesses:", int(pairs.nonfederal.sum()), "| hand-off questions:", int(pairs.handoff.sum()))
    if os.path.exists(LABELS_PATH):
        done, usable = load_labels(pairs=pairs)
        print(f"\nlabeled: {len(done)} | discarded: {len(done) - len(usable)} | usable: {len(usable)}")
        print(usable.label.value_counts(normalize=True).reindex(LABELS).round(3))


@main.command("train")
@click.option("--epochs", default=3, show_default=True, help="epochs for each fine-tuning stage")
def train(epochs):
    """Train the final model: RoBERTa on CLARITY, then fine-tuned on all hearing labels (variant b)."""
    from .data import load_clarity, load_labels, load_pairs
    from .models import CrossEncoder, TfidfLR
    clarity_train, _ = load_clarity()
    _, usable = load_labels(pairs=load_pairs())
    usable = usable[~usable.nonfederal]

    click.echo("stage 1: RoBERTa on CLARITY interviews")
    stage1 = CrossEncoder(epochs=epochs).fit(clarity_train.q, clarity_train.a, clarity_train.y)
    stage1_dir = MODEL_DIR + "_clarity"
    stage1.save(stage1_dir)
    click.echo("stage 2: fine-tune on my hearing labels")
    final = CrossEncoder(init=stage1_dir, epochs=epochs).fit(usable.q, usable.a, usable.label)
    final.save(MODEL_DIR)

    click.echo("CPU fallback for the demo: TF-IDF + logistic regression")
    tfidf = TfidfLR().fit(list(clarity_train.q) + list(usable.q), list(clarity_train.a) + list(usable.a),
                          list(clarity_train.y) + list(usable.label))
    pickle.dump(tfidf, open(BASELINE_PATH, "wb"))
    click.echo(f"saved model to {MODEL_DIR}")


@main.command("evaluate")
@click.option("--folds", default=5, show_default=True)
def evaluate(folds):
    """Evaluate the baselines (fast, CPU only). The RoBERTa and LLM experiments are in notebooks/."""
    import pandas as pd
    from .analysis import cross_validate, grouped_folds, macro_f1, summarize_cv
    from .data import load_clarity, load_labels, load_pairs
    from .models import LexicalOverlap, MajorityClass, TfidfLR
    clarity_train, clarity_test = load_clarity()
    _, usable = load_labels(pairs=load_pairs())
    usable = usable[~usable.nonfederal].reset_index(drop=True)
    makers = {"Majority class": MajorityClass, "Lexical overlap": LexicalOverlap, "TF-IDF + LR": TfidfLR}

    rows = []
    for name, make in makers.items():
        m = make().fit(clarity_train.q, clarity_train.a, clarity_train.y)
        rows.append(dict(model=name, clarity_test=macro_f1(clarity_test.y, m.predict_proba(clarity_test.q, clarity_test.a)),
                         hearings_transfer=macro_f1(usable.label, m.predict_proba(usable.q, usable.a))))
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    print(f"\n{folds}-fold cross-validation on hearing labels (grouped by hearing):")
    fold_idx = grouped_folds(usable, k=folds)
    cv = []
    for name, make in [("TF-IDF + LR", TfidfLR), ("TF-IDF + LR + difficulty", lambda: TfidfLR(use_difficulty=True))]:
        oof, scores = cross_validate(usable, make, fold_idx, verbose=False)
        cv.append(summarize_cv(name, scores, oof, usable.label))
    print(pd.DataFrame(cv).round(3).to_string(index=False))


@main.command("web")
@click.option("-p", "--port", default=5000, show_default=True, help="port of web server")
def web(port):
    """Launch the demo web app."""
    from .app import app
    app.run(host="0.0.0.0", debug=False, port=port)


if __name__ == "__main__":
    sys.exit(main())
