import json
import os
import re

import numpy as np
import pandas as pd
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm

OLD_PATHS = [
    "/Users/annashreyber/Downloads/humanities_old.json",
    "/Users/annashreyber/Downloads/ph_maths_it_2025.json",
]
NEW_PATHS = [
    "/Users/annashreyber/Downloads/humanities_new.json",
    "/Users/annashreyber/Downloads/ph_maths_it.json",
]
OUT_DIR = "/Users/annashreyber/Downloads"
RESULTS_ALL = os.path.join(OUT_DIR, "tf_idf_results_all.csv")
RESULTS_OLD = os.path.join(OUT_DIR, "tf_idf_results_old.csv")
NOVEL_TERMS = os.path.join(OUT_DIR, "tf_idf_terms_new_vs_old.csv")

NGRAM_RANGE = (1, 3)
TOP_N = 20

nlp = spacy.load("en_core_web_sm", disable=["tagger", "parser", "attribute_ruler", "lemmatizer"])
nlp.max_length = 10_000_000
DIGITS_RE = re.compile(r"(?<![\w-])\d+(?:[.,:/\-]\d+)*(?![\w-])")

BOILERPLATE_WORDS = [
    "preprint", "peer reviewed", "peer-reviewed", "doi", "org", "https", "http", "www", "com",
    "ssrn", "arxiv", "electronic copy available at", "all rights reserved", "copyright",
]
BOILER_RE = re.compile(
    r"https?://\S+|www\.\S+|\S*doi\.org/\S+|\b10\.\d{4,9}/\S+|\bdoi:\s*\S+|\b(?:"
    + "|".join(re.escape(w) for w in BOILERPLATE_WORDS)
    + r")\b",
    re.IGNORECASE,
)


def item_to_text(item):
    if isinstance(item, str):
        return item, item[:100]
    if "title_tokens" in item or "abstract_tokens" in item or "text_tokens" in item:
        tokens = item.get("title_tokens", []) + item.get("abstract_tokens", []) + item.get("text_tokens", [])
        return " ".join(tokens), " ".join(item.get("title_tokens", []))[:100]
    text = " ".join(str(item.get(k, "")) for k in ("title", "abstract", "text"))
    return text, str(item.get("title", ""))[:100]


def clean_texts(texts):
    texts = [BOILER_RE.sub(" ", t) for t in texts]
    out = []
    for doc in tqdm(nlp.pipe(texts, batch_size=8), total=len(texts), desc="NER"):
        words = [t.text for t in doc if not t.ent_type_]
        text = DIGITS_RE.sub(" ", " ".join(words))
        out.append(re.sub(r"(?<=[^\W_])-(?=[^\W_])", "_", text))
    return out


def load_all(paths):
    docs = []

    def add(item, category, source):
        text, title = item_to_text(item)
        text = re.sub(r"\[FORMULA\]", " ", text)
        docs.append({"source": source, "category": category or "", "title": title, "text": text})

    def walk(obj, category, source):
        if isinstance(obj, dict):
            for key, value in obj.items():
                walk(value, key, source)
        elif isinstance(obj, list):
            for item in obj:
                cat = item.get("category", category) if isinstance(item, dict) else category
                add(item, cat, source)

    for p in paths:
        with open(p, encoding="utf-8") as f:
            walk(json.load(f), None, os.path.splitext(os.path.basename(p))[0])
    return docs


def tfidf_rows(docs):
    for d, cleaned in zip(docs, clean_texts([d["text"] for d in docs])):
        d["text"] = cleaned

    vectorizer = TfidfVectorizer(
        ngram_range=NGRAM_RANGE,
        min_df=2,
        max_df=0.5,
        stop_words="english",
    )
    X = vectorizer.fit_transform([d["text"] for d in docs])
    names = vectorizer.get_feature_names_out()

    rows = []
    for i, d in enumerate(docs):
        scores = X[i].toarray().ravel()
        for rank, j in enumerate(np.argsort(scores)[::-1][:TOP_N], 1):
            if scores[j] > 0:
                rows.append({
                    "source": d["source"],
                    "category": d["category"],
                    "doc_id": i,
                    "title": d["title"],
                    "term": names[j].replace("_", "-"),
                    "tfidf": round(scores[j], 5),
                    "rank": rank,
                })
    return pd.DataFrame(rows)


old_docs = load_all(OLD_PATHS)
df_old = tfidf_rows(old_docs)
df_old.to_csv(RESULTS_OLD, index=False, encoding="utf-8-sig")

df_all = pd.read_csv(RESULTS_ALL)

new_sources = {os.path.splitext(os.path.basename(p))[0] for p in NEW_PATHS}
df_new = df_all[df_all["source"].isin(new_sources)]

old_terms = set(zip(df_old["category"], df_old["term"]))

novel = df_new[[("category", c, "term", t) not in old_terms for c, t in zip(df_new["category"], df_new["term"])]].copy()

threshold = novel.groupby("category")["tfidf"].transform(lambda s: s.quantile(0.7))
novel = novel[novel["tfidf"] >= threshold]

novel = (
    novel.groupby(["category", "term"])
    .agg(docs_new=("doc_id", "nunique"), max_tfidf=("tfidf", "max"))
    .reset_index()
    .sort_values(["category", "docs_new", "max_tfidf"], ascending=[True, False, False])
)
novel["max_tfidf"] = novel["max_tfidf"].round(5)
novel.to_csv(NOVEL_TERMS, index=False, encoding="utf-8-sig")
