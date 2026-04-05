# # Copyright 2025 Janek Bevendorff, Webis
# #
# # Licensed under the Apache License, Version 2.0 (the "License");
# # you may not use this file except in compliance with the License.
# # You may obtain a copy of the License at
# #
# #     http://www.apache.org/licenses/LICENSE-2.0
# #
# # Unless required by applicable law or agreed to in writing, software
# # distributed under the License is distributed on an "AS IS" BASIS,
# # WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# # See the License for the specific language governing permissions and
# # limitations under the License.

# from pathlib import Path
# import pickle
# import typing as t

# import numpy as np
# import pandas as pd
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.svm import LinearSVC

# from pan25_genai_baselines.detector_base import DetectorBase

# __all__ = ['TfidfDetector']


# class TfidfDetector(DetectorBase):
#     """
#     Baseline LLM detector using TF-IDF features and an SVM.
#     """

#     _BASEDIR = Path(__file__).parent

#     def _normalize_scores(self, scores):
#         return scores

#     def _get_score_impl(self, text: t.Iterable[str]) -> np.ndarray:
#         clf, vec = pickle.load((self._BASEDIR / 'tfidf_model.pkl').open('rb'))
#         return clf._predict_proba_lr(vec.transform(text))[:, 1]

#     @classmethod
#     def train(cls, jsonl_path):
#         df = pd.read_json(jsonl_path, lines=True)

#         print('Fitting vectorizer...')
#         vec = TfidfVectorizer(ngram_range=(1, 4), max_features=1000)
#         vec.fit(df['text'])

#         print('Training SVM...')
#         clf = LinearSVC()
#         clf.fit(vec.transform(df['text']), df['label'])

#         pickle.dump((clf, vec), (cls._BASEDIR / 'tfidf_model.pkl').open('wb'))




from pathlib import Path
import pickle
import re
import string
import typing as t
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from model.detector_base import DetectorBase

__all__ = ['TfidfDetector']


class TfidfDetector(DetectorBase):
    """
    Enhanced TF-IDF detector:
    1) Multi-view feature encoder
    2) Stability-aware feature selection
    3) Calibrated selective predictor
    """

    _BASEDIR = Path(__file__).parent
    _MODEL_FILE = _BASEDIR / 'tfidf_model.pkl'

    def _normalize_scores(self, scores):
        return scores

    @staticmethod
    def _simple_tokenize(text: str):
        return re.findall(r"\b\w+\b", text.lower())

    @classmethod
    def _extract_style_features_one(cls, text: str) -> dict:
        chars = len(text)
        words = cls._simple_tokenize(text)
        num_words = len(words)

        # 简单句子切分
        sents = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
        num_sents = max(len(sents), 1)

        punct_count = sum(1 for ch in text if ch in string.punctuation)
        digit_count = sum(1 for ch in text if ch.isdigit())
        upper_count = sum(1 for ch in text if ch.isupper())
        comma_count = text.count(',')
        semicolon_count = text.count(';')
        colon_count = text.count(':')
        quote_count = text.count('"') + text.count("'")
        exclamation_count = text.count('!')
        question_count = text.count('?')
        newline_count = text.count('\n')

        avg_word_len = np.mean([len(w) for w in words]) if words else 0.0
        sent_lens_words = [len(cls._simple_tokenize(s)) for s in sents] if sents else [0]
        sent_lens_chars = [len(s) for s in sents] if sents else [0]

        vocab = Counter(words)
        unique_words = len(vocab)
        hapax = sum(1 for _, c in vocab.items() if c == 1)

        return {
            'num_chars': chars,
            'num_words': num_words,
            'num_sentences': num_sents,
            'avg_word_len': avg_word_len,
            'avg_sentence_len_words': float(np.mean(sent_lens_words)),
            'avg_sentence_len_chars': float(np.mean(sent_lens_chars)),
            'std_sentence_len_words': float(np.std(sent_lens_words)),
            'std_sentence_len_chars': float(np.std(sent_lens_chars)),
            'type_token_ratio': unique_words / max(num_words, 1),
            'hapax_ratio': hapax / max(num_words, 1),
            'punct_ratio': punct_count / max(chars, 1),
            'digit_ratio': digit_count / max(chars, 1),
            'uppercase_ratio': upper_count / max(chars, 1),
            'comma_ratio': comma_count / max(chars, 1),
            'semicolon_ratio': semicolon_count / max(chars, 1),
            'colon_ratio': colon_count / max(chars, 1),
            'quote_ratio': quote_count / max(chars, 1),
            'exclamation_ratio': exclamation_count / max(chars, 1),
            'question_ratio': question_count / max(chars, 1),
            'newline_ratio': newline_count / max(chars, 1),
        }

    @classmethod
    def _extract_style_features(cls, texts: t.Iterable[str]):
        return [cls._extract_style_features_one(x) for x in texts]

    @classmethod
    def _build_feature_matrix(cls, texts, word_vec, char_vec, style_vec, style_scaler):
        X_word = word_vec.transform(texts)
        X_char = char_vec.transform(texts)

        style_dicts = cls._extract_style_features(texts)
        X_style = style_vec.transform(style_dicts)
        X_style = style_scaler.transform(X_style)
        X_style = csr_matrix(X_style)

        X = hstack([X_word, X_char, X_style], format='csr')
        return X

    @classmethod
    def _stability_select(cls, X, y, genres=None, topk_fold=3000, topk_genre=2000, final_k=10000):
        """
        基于 LR 系数绝对值频次做轻量稳定性筛选
        """
        counts = defaultdict(int)

        # 1) 跨 fold 稳定性
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for tr_idx, _ in skf.split(X, y):
            clf = LogisticRegression(
                C=2.0,
                solver='liblinear',
                max_iter=1000,
                class_weight='balanced'
            )
            clf.fit(X[tr_idx], y[tr_idx])
            coef = np.abs(clf.coef_[0])
            top_idx = np.argsort(coef)[-topk_fold:]
            for idx in top_idx:
                counts[int(idx)] += 1

        # 2) 跨 genre 稳定性
        if genres is not None:
            genres = np.array(genres)
            for g in sorted(set(genres)):
                idx = np.where(genres == g)[0]
                if len(idx) < 10 or len(np.unique(y[idx])) < 2:
                    continue
                clf = LogisticRegression(
                    C=2.0,
                    solver='liblinear',
                    max_iter=1000,
                    class_weight='balanced'
                )
                clf.fit(X[idx], y[idx])
                coef = np.abs(clf.coef_[0])
                top_idx = np.argsort(coef)[-topk_genre:]
                for j in top_idx:
                    counts[int(j)] += 1

        # 若 counts 为空，兜底
        if not counts:
            return np.arange(min(final_k, X.shape[1]))

        ranked = sorted(counts.items(), key=lambda x: (-x[1], x[0]))
        selected = np.array([idx for idx, _ in ranked[:final_k]], dtype=np.int64)
        return np.sort(selected)

    def _get_score_impl(self, text: t.Iterable[str]) -> np.ndarray:
        bundle = pickle.load(self._MODEL_FILE.open('rb'))

        word_vec = bundle['word_vec']
        char_vec = bundle['char_vec']
        style_vec = bundle['style_vec']
        style_scaler = bundle['style_scaler']
        selected_idx = bundle['selected_idx']
        clf = bundle['clf']

        X = self._build_feature_matrix(text, word_vec, char_vec, style_vec, style_scaler)
        X = X[:, selected_idx]

        return clf.predict_proba(X)[:, 1]

    @classmethod
    def train(cls, jsonl_path):
        df = pd.read_json(jsonl_path, lines=True)

        texts = df['text'].astype(str).tolist()
        y = df['label'].astype(int).to_numpy()
        genres = df['genre'].tolist() if 'genre' in df.columns else None

        print('Fitting word TF-IDF...')
        word_vec = TfidfVectorizer(
            analyzer='word',
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
            lowercase=True,
            strip_accents='unicode'
        )
        X_word = word_vec.fit_transform(texts)

        print('Fitting char TF-IDF...')
        char_vec = TfidfVectorizer(
            analyzer='char_wb',
            ngram_range=(3, 5),
            min_df=2,
            sublinear_tf=True,
            lowercase=True
        )
        X_char = char_vec.fit_transform(texts)

        print('Extracting stylometric features...')
        style_dicts = cls._extract_style_features(texts)
        style_vec = DictVectorizer(sparse=False)
        X_style = style_vec.fit_transform(style_dicts)

        style_scaler = StandardScaler()
        X_style = style_scaler.fit_transform(X_style)
        X_style = csr_matrix(X_style)

        print('Concatenating multi-view features...')
        X = hstack([X_word, X_char, X_style], format='csr')

        print('Running stability-aware feature selection...')
        selected_idx = cls._stability_select(
            X, y, genres=genres,
            topk_fold=3000,
            topk_genre=2000,
            final_k=min(10000, X.shape[1])
        )
        X_sel = X[:, selected_idx]

        print('Training calibrated classifier...')
        base_clf = LinearSVC(C=1.0, class_weight='balanced')
        clf = CalibratedClassifierCV(base_clf, method='sigmoid', cv=5)
        clf.fit(X_sel, y)

        bundle = {
            'word_vec': word_vec,
            'char_vec': char_vec,
            'style_vec': style_vec,
            'style_scaler': style_scaler,
            'selected_idx': selected_idx,
            'clf': clf,
        }

        pickle.dump(bundle, cls._MODEL_FILE.open('wb'))
        print(f'Model saved to: {cls._MODEL_FILE}')