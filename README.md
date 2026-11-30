# Hearing-Evasion-Project-CMPS-6730
Do They Answer the Question? Evasion Detection in Congressional Hearings

CMPS 6730 (Natural Language Processing), Tulane University · Marcus Rojo

Slides: https://mrojo2004.github.io/Hearing-Evasion-Project-CMPS-6730/
Milestone report: report/report.pdf

Question

When executive-branch officials testify before Congress, do they actually answer the question, and do they evade more when the questioner belongs to the party opposite the president?

Approach
Labels: Clear Reply / Ambivalent / Clear Non-Reply, following the CLARITY benchmark (Thomas et al., 2024, 2026).
Training data: CLARITY, about 3,700 labeled presidential-interview exchanges.
Hearing data: C-QUERI transcripts (2003–2022), filtered to 13,678 member-question → executive-official-answer pairs. 176 hand-labeled (154 usable).
Models: majority class, lexical overlap, TF-IDF + logistic regression, RoBERTa cross-encoder.
Results so far (macro-F1)
Model (trained on interviews)	Interviews	Hearings
Majority class	0.27	0.20
Lexical overlap	0.47	0.29
TF-IDF + LR	0.42	0.39
RoBERTa	0.55	0.58

RoBERTa transfers to hearings while the shallow baselines collapse. Hearing answers are clearer than interview answers (46% Clear Reply vs. 26%), and the interview-trained model has not adjusted to this.

Next steps

Finish 300 labels with a second annotator, fine-tune on hearing labels with 5-fold cross-validation grouped by hearing, and estimate the party-alignment effect with prediction-powered inference.

Files
project_milestone.ipynb: data loading, filtering, baselines, RoBERTa training, and evaluation (run on Colab with a GPU)
labeled.csv: my hand labels for the hearing sample
report/report.pdf: milestone report
docs/index.html: presentation slides (Markdown inside, shown with GitHub Pages)
