# -*- coding: utf-8 -*-
"""Input form for the demo (Flask-WTF, as in the course template)."""
from flask_wtf import FlaskForm
from wtforms import SubmitField, TextAreaField
from wtforms.validators import DataRequired


class ExchangeForm(FlaskForm):
    class Meta:  # no logins or stored data, so CSRF protection is not needed
        csrf = False

    question = TextAreaField("Member's question", id="question", validators=[DataRequired()],
                             render_kw={"rows": 5, "placeholder": "e.g. How many analysts will you have?"})
    answer = TextAreaField("Witness's answer", id="answer", validators=[DataRequired()],
                           render_kw={"rows": 7, "placeholder": "e.g. Roughly 150 is the number we are looking at."})
    submit = SubmitField("Label this answer")
