# -*- coding: utf-8 -*-
"""Classifiers: three baselines, the RoBERTa cross-encoder, and an LLM prompting baseline.

Every model takes question/answer pairs and returns class probabilities over
LABELS = [Clear Reply, Ambivalent, Clear Non-Reply].
"""
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from . import L2I, LABELS, SEED
from .features import DIFFICULTY_COLS, difficulty_frame, overlap_matrix

QUESTION_WORDS = 200   # long hearing questions: keep the last 200 words, where the actual ask is


def trim_question(q, n=QUESTION_WORDS):
    words = str(q).split()
    return " ".join(words[-n:])


def to_index(labels):
    return np.array([L2I[y] for y in labels])


# ============================================================ baselines

class MajorityClass:
    """Always predicts the most frequent training label."""

    def fit(self, q, a, y):
        counts = np.bincount(to_index(y), minlength=len(LABELS))
        self.probs_ = counts / counts.sum()
        return self

    def predict_proba(self, q, a):
        out = np.zeros((len(q), len(LABELS)))
        out[:, self.probs_.argmax()] = 1.0
        return out


class LexicalOverlap:
    """Logistic regression on three overlap features: does answering mean reusing the question's words?"""

    def fit(self, q, a, y):
        self.clf_ = LogisticRegression(max_iter=1000, class_weight="balanced").fit(overlap_matrix(q, a), to_index(y))
        return self

    def predict_proba(self, q, a):
        return _full_proba(self.clf_, self.clf_.predict_proba(overlap_matrix(q, a)))


class TfidfLR:
    """TF-IDF word/bigram features for question and answer, with optional question-difficulty features."""

    def __init__(self, use_difficulty=False, C=2.0):
        self.use_difficulty, self.C = use_difficulty, C

    def _features(self, q, a, fit=False):
        q = [trim_question(x) for x in q]
        if fit:
            self.vq_ = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(q)
            self.va_ = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=50000).fit(a)
        blocks = [self.vq_.transform(q), self.va_.transform(a)]
        if self.use_difficulty:
            d = difficulty_frame(q)[DIFFICULTY_COLS].values.astype(float)
            if fit:
                self.scaler_ = StandardScaler().fit(d)
            blocks.append(csr_matrix(self.scaler_.transform(d)))
        return hstack(blocks).tocsr()

    def fit(self, q, a, y):
        X = self._features(list(q), list(a), fit=True)
        self.clf_ = LogisticRegression(max_iter=3000, C=self.C, class_weight="balanced").fit(X, to_index(y))
        return self

    def predict_proba(self, q, a):
        return _full_proba(self.clf_, self.clf_.predict_proba(self._features(list(q), list(a))))


def _full_proba(clf, p):
    """Expand probabilities to all three classes, even if a class was missing in training."""
    out = np.zeros((p.shape[0], len(LABELS)))
    out[:, clf.classes_] = p
    return out


# ============================================================ RoBERTa cross-encoder

class CrossEncoder:
    """Fine-tunes a pretrained transformer (default roberta-base) on "question </s></s> answer" pairs.

    A plain PyTorch training loop with class-weighted cross-entropy, linear warmup/decay,
    and (optionally) keeping the epoch that scores best on a dev set.
    """

    def __init__(self, init="roberta-base", epochs=3, lr=2e-5, batch_size=16, max_length=512,
                 class_weights=True, warmup=0.1, seed=SEED, device=None):
        self.init, self.epochs, self.lr, self.batch_size = init, epochs, lr, batch_size
        self.max_length, self.class_weights, self.warmup, self.seed = max_length, class_weights, warmup, seed
        self.device = device

    def _setup(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        torch.manual_seed(self.seed)
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok_ = AutoTokenizer.from_pretrained(self.init)
        self.model_ = AutoModelForSequenceClassification.from_pretrained(
            self.init, num_labels=len(LABELS), ignore_mismatched_sizes=True).to(self.device)

    def _batches(self, q, a, y=None, shuffle=False):
        idx = np.arange(len(q))
        if shuffle:
            np.random.default_rng(self.seed).shuffle(idx)
        for s in range(0, len(idx), self.batch_size):
            b = idx[s:s + self.batch_size]
            enc = self.tok_([trim_question(q[i]) for i in b], [str(a[i]) for i in b], truncation="only_second",
                            max_length=self.max_length, padding=True, return_tensors="pt")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            yield enc, (None if y is None else y[b])

    def fit(self, q, a, y, dev=None):
        """dev: optional (q, a, y) used to keep the best epoch by macro-F1."""
        import torch
        from sklearn.metrics import f1_score
        from transformers import get_linear_schedule_with_warmup
        self._setup()
        q, a, yi = list(q), list(a), to_index(y)
        weight = None
        if self.class_weights:
            counts = np.bincount(yi, minlength=len(LABELS)).astype(float)
            weight = torch.tensor(len(yi) / (len(LABELS) * np.maximum(counts, 1)), dtype=torch.float, device=self.device)
        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=0.01)
        steps = self.epochs * int(np.ceil(len(q) / self.batch_size))
        sched = get_linear_schedule_with_warmup(opt, int(self.warmup * steps), steps)
        use_amp = self.device == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        best, best_state, self.history_ = -1, None, []
        for epoch in range(self.epochs):
            self.model_.train()
            for enc, yb in self._batches(q, a, yi, shuffle=True):
                with torch.autocast(device_type="cuda", enabled=use_amp):
                    logits = self.model_(**enc).logits
                loss = torch.nn.functional.cross_entropy(logits.float(), torch.tensor(yb, device=self.device),
                                                         weight=weight)
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
            if dev is not None:
                f1 = f1_score(to_index(dev[2]), self.predict_proba(*dev[:2]).argmax(1), average="macro",
                              labels=[0, 1, 2])
                self.history_.append(f1)
                if f1 > best:
                    best = f1
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model_.state_dict().items()}
        if best_state is not None:
            self.model_.load_state_dict(best_state)
        return self

    def predict_proba(self, q, a):
        import torch
        self.model_.eval()
        out = []
        with torch.no_grad():
            for enc, _ in self._batches(list(q), list(a)):
                out.append(torch.softmax(self.model_(**enc).logits.float(), -1).cpu().numpy())
        return np.vstack(out) if out else np.zeros((0, len(LABELS)))

    def save(self, path):
        self.model_.save_pretrained(path)
        self.tok_.save_pretrained(path)

    @classmethod
    def load(cls, path, **kw):
        m = cls(init=path, **kw)
        m._setup()
        return m


# ============================================================ LLM prompting baseline

INSTRUCTIONS = """You label answers given in political question-and-answer exchanges.
Label whether the answer gives the information the question asked for:
- Clear Reply: the requested information is stated directly (a yes/no question gets a yes or no, even with caveats).
- Ambivalent: the answer engages but does not clearly answer: it is implicit, too general, only partial, deflects to another point, or dodges.
- Clear Non-Reply: the speaker openly withholds the answer: declines, defers ("I'll get back to you"), says they don't know, or asks for clarification.
Respond with exactly one label: Clear Reply, Ambivalent, or Clear Non-Reply."""


class LLMPrompt:
    """Zero- or few-shot labeling with an open instruction-tuned LLM.

    Instead of free generation, each of the three labels is scored by its log-probability
    as the assistant's reply, and the most likely label wins (so every output is valid).
    """

    def __init__(self, model_name="Qwen/Qwen2.5-3B-Instruct", shots=None, max_answer_words=350, device=None):
        self.model_name, self.shots, self.max_answer_words, self.device = model_name, shots or [], max_answer_words, device

    def load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok_ = AutoTokenizer.from_pretrained(self.model_name)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model_ = AutoModelForCausalLM.from_pretrained(self.model_name, torch_dtype=dtype).to(self.device).eval()
        return self

    def _exchange(self, q, a):
        a = " ".join(str(a).split()[: self.max_answer_words])
        return f"Question: {trim_question(q)}\nAnswer: {a}\nLabel:"

    def _messages(self, q, a):
        msgs = [{"role": "system", "content": INSTRUCTIONS}]
        for sq, sa, sy in self.shots:
            msgs += [{"role": "user", "content": self._exchange(sq, sa)}, {"role": "assistant", "content": sy}]
        msgs.append({"role": "user", "content": self._exchange(q, a)})
        return msgs

    def predict_proba(self, q, a):
        import torch
        out = []
        label_ids = [self.tok_(lab, add_special_tokens=False).input_ids for lab in LABELS]
        for qi, ai in zip(q, a):
            prompt = self.tok_.apply_chat_template(self._messages(qi, ai), tokenize=False, add_generation_prompt=True)
            p_ids = self.tok_(prompt, add_special_tokens=False, return_tensors="pt").input_ids[0]
            scores = []
            with torch.no_grad():
                for ids in label_ids:
                    full = torch.cat([p_ids, torch.tensor(ids)]).unsqueeze(0).to(self.device)
                    logp = torch.log_softmax(self.model_(full).logits[0, :-1].float(), -1)
                    targets = full[0, 1:]
                    tok_lp = logp[torch.arange(len(targets)), targets][-len(ids):]
                    scores.append(tok_lp.sum().item())
            s = np.array(scores)
            out.append(np.exp(s - s.max()) / np.exp(s - s.max()).sum())
        return np.array(out)
