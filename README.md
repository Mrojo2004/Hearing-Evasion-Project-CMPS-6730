# Do They Answer the Question? Detecting Evasion in Congressional Hearings

**Author:** Marcus Rojo (`mrojo1@tulane.edu`)  
**Course:** CMPS 6730 | Natural Language Processing   
**Final report:** [report/report.pdf](report/report.pdf) | **Slides:** https://mrojo2004.github.io/Hearing-Evasion-Project-CMPS-6730/

## Overview & Goals
In congressional oversight hearings, executive-branch officials often *sound* responsive without actually answering the question. This project labels each question's answer with the three-way CLARITY scheme (**Clear Reply**, **Ambivalent**, **Clear Non-Reply**; Thomas et al., 2024) and asks two questions: (1) Does an evasion classifier trained on presidential interviews transfer to congressional oversight hearings? (2) Do officials evade more when the questioner belongs to the party opposite of the president they serve, once question difficulty is controlled for?

## Methods
* **Corpus ($N = 13{,}678$):** question-answer pairs (a member of Congress's question and the testifying official's response) built from 3,372 C-QUERI hearing transcripts (2003–2022), filtered to only oversight committees and executive-branch witnesses. The training data comes from CLARITY/QEvasion (~3,750 presidential-interview exchanges).
* **Hand labels:** 300 hearing exchanges labeled disregarding party affiliation; a second annotator labeled 50 (Cohen's κ = 0.43 on the three labels, excluding discards).
* **Models:** majority, lexical-overlap, and TF-IDF baselines; a RoBERTa cross-encoder trained (a) on hearing labels only and (b) on CLARITY, then fine-tuned on hearings; and a Qwen2.5-3B LLM baseline (zero- and few-shot). Evaluated with 5-fold cross-validation grouped by hearing (macro-F1).
* **Party analysis:** model predictions on 12,063 federal-witness exchanges, corrected with the hand labels using prediction-powered inference (Angelopoulos et al., 2023), controlling for questioner party, five question-difficulty features, and Congress.

## Key Conclusions
* **Transfer:** every model performs worse on hearings than on interviews. Word-matching drops the most (0.47 → 0.27 macro-F1), and RoBERTa's drop is far smaller (0.57 → 0.47). Officials under oath answer directly far more often than presidents in interviews (56% vs. 26% Clear Replies).
* **Best approach:** training RoBERTa on interviews first and then on a few hundred hearing labels works far better than hearing labels alone (0.55–0.60 vs. 0.39), but only matches an LLM that is shown six examples (0.55). The model reacts to surface phrases ("get back to you," "Well, yes, sir") more than to responses and phrases that actually answer the question.
* **Party question:** after correcting for the model's errors and controlling for question difficulty, opposing-party questioners get slightly more evasion, but it is not detectable (+1.7 points Clear Non-Reply, 95% CI −3.2 to +6.7). Without the correction, the model would have overstated evasion (17% vs. 11% Non-Replies).

## Demo
![Demo](report/figures/demo.png)

## Results

| Model (5-fold CV on hearing labels, grouped by hearing) | Macro-F1 (mean ± SD) |
|---|---|
| Majority class | 0.235 ± 0.034 |
| TF-IDF + logistic regression | 0.381 ± 0.086 |
| RoBERTa (a): hearing labels only | 0.385 ± 0.075 |
| RoBERTa, CLARITY only (no hearing training) | 0.468 ± 0.043 |
| Qwen2.5-3B, few-shot (6 examples) | 0.553 ± 0.060 |
| **RoBERTa (b): CLARITY → hearing labels** | **0.603 ± 0.094** (0.554 in a rerun) |

![Cross-validated macro-F1](report/figures/cv_results.png)

## How to run

```bash
pip install -r requirements.txt && pip install -e .   # installs the `nlp` command
nlp dl-data      # downloads C-QUERI hearings and my labels, builds the 13,678 pairs
nlp stats        # corpus and label statistics
nlp evaluate     # baselines with 5-fold grouped cross-validation (CPU)
nlp train        # trains the final RoBERTa model (GPU recommended)
nlp web          # starts the demo at http://127.0.0.1:5000
pytest tests     # unit tests
```
All experiments in the report, including the LLM baseline and party analysis, run in [`notebooks/final_experiments.ipynb`](notebooks/final_experiments.ipynb) on a Colab T4 GPU.

## Repository layout

| Path | Contents |
|---|---|
| `nlp/` | the code: data loading and pair building, features, models, evaluation and party analysis, `nlp` command, demo app |
| `notebooks/` | final experiments (all report results) and the milestone notebook |
| `report/` | LaTeX source, figures, and PDF of the final report |
| `docs/` | presentation slides (GitHub Pages) |
| `tests/` | unit tests |
| `labeled.csv` | my 300 hand labels |
| `annotator2.csv` | the second annotator's 50 labels |

*AI use: An AI assistant helped debug code and suggested note tags for 98 labeled exchanges that I reviewed. All labels and interpretations are my own.*
