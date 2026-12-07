# -*- coding: utf-8 -*-
"""Demo web app: paste a hearing question and answer, get the predicted label."""
from flask import Flask

app = Flask(__name__)

from . import routes  # noqa: E402,F401  (registers the page routes)
