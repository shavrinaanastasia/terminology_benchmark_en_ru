import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

OUT_DIR = Path(__file__).resolve().parent
physics_path = OUT_DIR / "ph_maths_it_2025.json"
if not physics_path.exists():
    physics_path = OUT_DIR / "contrast_ph_maths_it_2025.json"
OLD_PATHS = [OUT_DIR / "humanities_old.json", physics_path]
NEW_SOURCES = {"humanities_new", "ph_maths_it"}
RESULTS_ALL = OUT_DIR / "tf_idf_results_all.csv"
RESULTS_OLD = OUT_DIR / "tf_idf_results_old.csv"
NOVEL_TERMS = OUT_DIR / "tf_idf_terms_new_vs_old.csv"

NGRAM_RANGE = (1, 3)
TOP_N = 20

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
    import spacy
    from tqdm import tqdm

    nlp = spacy.load("en_core_web_sm", disable=["tagger", "parser", "attribute_ruler", "lemmatizer"])
    nlp.max_length = 10_000_000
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
        # Keep each original field separate so phrases cannot span field boundaries.
        if isinstance(item, str):
            fields = [item]
        else:
            fields = []
            for key in ("title", "abstract", "text"):
                if item.get(key):
                    fields.append(item[key])
                if item.get(key + "_tokens"):
                    fields.append(" ".join(item[key + "_tokens"]))
        docs.append({"source": source, "category": category or "", "title": title,
                     "text": text, "fields": fields})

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
            walk(json.load(f), None, Path(p).stem)
    return docs


def tfidf_rows(docs):
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer

    cleaned = clean_texts([d["text"] for d in docs])
    vectorizer = TfidfVectorizer(
        ngram_range=NGRAM_RANGE,
        min_df=2,
        max_df=0.5,
        stop_words="english",
    )
    X = vectorizer.fit_transform(cleaned)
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


def words(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return tuple(re.findall(r"[^\W_]+", normalized))


def absent_terms(terms, old_docs):
    """Match whole words across all categories, before NER and TF-IDF filtering."""
    remaining = {words(term) for term in terms}
    remaining.discard(())
    lengths = {len(term) for term in remaining}
    for doc in old_docs:
        for field in doc["fields"]:
            tokens = words(field)
            for size in lengths:
                for start in range(len(tokens) - size + 1):
                    remaining.discard(tokens[start:start + size])
        if not remaining:
            break
    return remaining


def compare_terms(df_all, old_docs):
    df_new = df_all[df_all["source"].isin(NEW_SOURCES)].dropna(subset=["term"])
    candidates = df_new["term"].unique()
    absent = absent_terms(candidates, old_docs)
    keep = {term for term in candidates if words(term) in absent}
    novel = df_new[df_new["term"].isin(keep)].copy()

    threshold = novel.groupby("category")["tfidf"].transform("quantile", q=0.7)
    novel = novel[novel["tfidf"] >= threshold]
    novel = (
        novel.groupby(["category", "term"])
        .agg(docs_new=("doc_id", "nunique"), max_tfidf=("tfidf", "max"))
        .reset_index()
        .sort_values(["category", "docs_new", "max_tfidf"], ascending=[True, False, False])
    )
    novel["max_tfidf"] = novel["max_tfidf"].round(5)
    return novel


def main():
    old_docs = load_all(OLD_PATHS)
    df_all = pd.read_csv(RESULTS_ALL, keep_default_na=False)
    novel = compare_terms(df_all, old_docs)
    novel.to_csv(NOVEL_TERMS, index=False, encoding="utf-8-sig")

    # The per-document ranking is a separate report and never defines novelty.
    df_old = tfidf_rows(old_docs)
    df_old.to_csv(RESULTS_OLD, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
