# -*- coding: utf-8 -*-
"""Routes for the demo app.

Uses the fine-tuned RoBERTa model saved by `nlp train` if it exists; otherwise
falls back to the TF-IDF baseline, so the demo also runs on a laptop without a GPU.
"""
import json
import os
import pickle

from flask import render_template

from . import app
from .forms import ExchangeForm
from .. import BASELINE_PATH, LABELS, MODEL_DIR

DESCRIPTIONS = {
    "Clear Reply": "The requested information is given directly.",
    "Ambivalent": "The answer talks around the question: implicit, partial, too general, deflects, or dodges.",
    "Clear Non-Reply": "The witness openly withholds the answer: declines, defers, or says they don't know.",
}
EXAMPLES = json.load(open(os.path.join(os.path.dirname(__file__), "static", "examples.json")))
_model = {"obj": None, "name": None}


def get_model():
    """Load the model once, on first use."""
    if _model["obj"] is None:
        if os.path.isdir(MODEL_DIR):
            from ..models import CrossEncoder
            _model.update(obj=CrossEncoder.load(MODEL_DIR), name="RoBERTa (CLARITY + hearing labels)")
        elif os.path.exists(BASELINE_PATH):
            _model.update(obj=pickle.load(open(BASELINE_PATH, "rb")), name="TF-IDF + logistic regression")
        else:
            raise RuntimeError("No trained model found. Run `nlp train` first.")
    return _model["obj"], _model["name"]


@app.route("/", methods=["GET", "POST"])
@app.route("/index", methods=["GET", "POST"])
def index():
    form = ExchangeForm()
    result, error = None, None
    if form.validate_on_submit():
        try:
            model, name = get_model()
            probs = model.predict_proba([form.question.data.strip()], [form.answer.data.strip()])[0]
            order = probs.argsort()[::-1]
            result = dict(label=LABELS[order[0]], description=DESCRIPTIONS[LABELS[order[0]]], model=name,
                          probs=[(LABELS[i], float(probs[i])) for i in range(len(LABELS))])
        except RuntimeError as e:
            error = str(e)
    elif form.is_submitted():
        error = "Enter both a question and an answer."
    return render_template("index.html", form=form, result=result, error=error, examples=EXAMPLES)
