# -*- coding: utf-8 -*-
"""Detecting evasion in congressional oversight hearings (CMPS 6730 project).

Shared paths and settings. All downloaded data and trained models live in a
data folder: $NLP_HOME if set, otherwise ~/.nlp/.
"""
import os

__author__ = "Marcus Rojo"
__version__ = '0.1.0'

# The three-way clarity scheme from CLARITY (Thomas et al., 2024, 2026).
LABELS = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
L2I = {label: i for i, label in enumerate(LABELS)}
DISCARD = "DISCARD"
SEED = 42

nlp_path = os.environ.get("NLP_HOME", os.path.join(os.path.expanduser("~"), ".nlp"))
os.makedirs(nlp_path, exist_ok=True)

# Where each piece of data and each model is stored.
CQUERI_DIR = os.path.join(nlp_path, "cqueri")
PAIRS_PATH = os.path.join(nlp_path, "hearing_pairs.parquet")
LABELS_PATH = os.path.join(nlp_path, "labeled.csv")
MODEL_DIR = os.path.join(nlp_path, "model")              # final model used by the demo
BASELINE_PATH = os.path.join(nlp_path, "tfidf_baseline.pkl")

# Where the data comes from.
CLARITY_HF = "ailsntua/QEvasion"
CQUERI_ZENODO_RECORD = "15470512"
LABELS_URL = ("https://raw.githubusercontent.com/Mrojo2004/"
              "Hearing-Evasion-Project-CMPS-6730/main/labeled.csv")
