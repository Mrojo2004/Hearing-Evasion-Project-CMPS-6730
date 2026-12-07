# Do They Answer the Question? Detecting Evasion in Congressional Hearings.

**Author:** Marcus Rojo (`mrojo1@tulane.edu`)  
**Course:** CMPS 6730 | Natural Language Processing 

## Overview & Goals
In congressional oversight hearings, executive-branch officials often *sound* responsive without actually answering the question. This project labels each question's answer with the three-way CLARITY scheme (**Clear Reply**, **Ambivalent**, **Clear Non-Reply**; Thomas et al., 2024) and asks two questions: (1) Does an evasion classifier trained on presidential interviews transfer to congressional oversight hearings? (2) Do officials evade more when the questioner belongs to the party opposite of the president they serve, once question difficulty is controlled for?

## Methods
* **Corpus ($N = 13{,}678$):** question-answer pairs (a member of congress's question and the testifying official's response) built from 3,372 C-QUERI hearing transcripts (2003–2022), filtered to only oversight committees and executive-branch witnesses. The training data comes from CLARITY/QEvasion (~3,750 presidential-interview exchanges).
* **Hand labels:** 300 hearing exchanges labeled disregarding party affiliation; a second annotator labeled 50 (Cohen's κ = 0.43 on the three labels, excluding discards).
* **Models:** majority, lexical-overlap, and TF-IDF baselines; a RoBERTa cross-encoder trained (a) on hearing labels only and (b) on CLARITY, then fine-tuned on hearings; and a Qwen2.5-3B LLM baseline (zero- and few-shot). Evaluated with 5-fold cross-validation grouped by hearing (macro-F1).
* **Party analysis:** model predictions on all 13,678 exchanges, corrected with the hand labels using prediction-powered inference (Angelopoulos et al., 2023), controlling for questioner party, five question-difficulty features, and Congress.

## Key Conclusions


Slides: https://mrojo2004.github.io/Hearing-Evasion-Project-CMPS-6730/
Milestone report: report/report.pdf

