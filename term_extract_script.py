import configparser, json, re
from collections import Counter
from functools import lru_cache

import numpy as np
import pandas as pd
import spacy
import torch
from keybert import KeyBERT
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from tqdm.auto import tqdm

config = configparser.ConfigParser()
config.read("config.ini", encoding="utf-8")
cfg = config["KEYWORDS"]
CHUNK, OVERLAP = cfg.getint("chunk_size"), cfg.getint("overlap")
TOP_N = cfg.getint("top_n")          # терминов на категорию
MIN_NEW = cfg.getint("min_new_docs", 3)
MAX_OLD = cfg.getint("max_old_docs", 2)
assert OVERLAP < CHUNK

WORD = re.compile(r"[A-Za-z]{2,}(?:_[A-Za-z]+)*")
HYPHEN = re.compile(r"(?<=[A-Za-z])-(?=[A-Za-z])")
NOISE = re.compile(r"https?://\S+|www\.\S+|\b10\.\d{4,9}/\S+|\[FORMULA\]")

@lru_cache(maxsize=1_000_000)
def singular(w):
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w

def tokens(text):
    return [singular(w) for w in re.findall(r"[^\W\d_]+", text.lower())]

def ngrams(text, max_len):
    t = tokens(text)
    for n in range(1, max_len + 1):
        for i in range(len(t) - n + 1):
            yield " ".join(t[i:i + n])

def iter_articles(obj, category=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from iter_articles(v, k)
    elif isinstance(obj, list):
        for a in obj:
            if isinstance(a, str):
                yield category, [a]
                continue
            fields = [str(a[k]) for k in ("title", "abstract", "text") if a.get(k)]
            fields += [" ".join(a[k]) for k in ("title_tokens", "abstract_tokens", "text_tokens") if a.get(k)]
            yield a.get("category", category), fields

def load(path):
    with open(path, encoding="utf-8") as f:
        return list(iter_articles(json.load(f)))

# 1. Кандидаты: (прил./сущ.) + сущ., до 3 слов, без именованных сущностей
def candidates(doc):
    found, run = [], []
    for t in [*doc, None]:
        if t is not None and not t.ent_type_ and t.tag_.startswith(("NN", "JJ")) and WORD.fullmatch(t.text):
            run.append(t)
            continue
        for i in range(len(run)):
            for j in range(i + 1, min(i + 3, len(run)) + 1):
                if run[j - 1].tag_.startswith("NN"):
                    found.append(" ".join(x.text.lower() for x in run[i:j]).replace("_", "-"))
        run = []
    return found

nlp = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])
nlp.max_length = 10_000_000

new = load(cfg["input_file"])
texts = [HYPHEN.sub("_", NOISE.sub(" ", " . ".join(f))) for _, f in new]

surface, doc_keys = {}, []
for doc in tqdm(nlp.pipe(texts, batch_size=8), total=len(texts), desc="Кандидаты"):
    keys = []
    for term in candidates(doc):
        k = " ".join(tokens(term))
        surface.setdefault(k, term)
        keys.append(k)
    doc_keys.append(keys)

# 2. TF-IDF по новому корпусу
vec = TfidfVectorizer(analyzer=lambda x: x, min_df=MIN_NEW, max_df=0.5)
X = vec.fit_transform(doc_keys)
names = vec.get_feature_names_out()
wanted = set(names)
max_len = max(len(k.split()) for k in wanted)

# 3. Новизна: в скольких контрастных документах есть термин
old_df = Counter()
for _, fields in tqdm(load(cfg["contrast_file"]), desc="Контраст"):
    found = set()
    for field in fields:
        found.update(wanted.intersection(ngrams(NOISE.sub(" ", field), max_len)))
    old_df.update(found)
novel_keys = {k for k in wanted if old_df[k] <= MAX_OLD}

# 4. KeyBERT только по новым терминам
device = "cuda" if torch.cuda.is_available() else "cpu"
print("KeyBERT:", device)
kw_model = KeyBERT(SentenceTransformer(cfg["model_name"], device=device))

rows = []
for i, (category, fields) in enumerate(tqdm(new, desc="KeyBERT")):
    row = X[i]
    tfidf = {names[j]: v for j, v in zip(row.indices, row.data) if names[j] in novel_keys}
    if not tfidf:
        continue
    words = NOISE.sub(" ", " . ".join(fields)).split()
    chunks = [" ".join(words[s:s + CHUNK]) for s in range(0, len(words), CHUNK - OVERLAP)]
    analyzer = lambda text: [surface[k] for k in ngrams(text, max_len) if k in tfidf]
    result = kw_model.extract_keywords(
        chunks, vectorizer=CountVectorizer(analyzer=analyzer), top_n=50)
    if result and isinstance(result[0], tuple):  # один чанк даёт плоский список
        result = [result]
    semantic = {}
    for term, score in (pair for chunk in result for pair in chunk):
        k = " ".join(tokens(term))
        semantic[k] = max(score, semantic.get(k, -1))
    rows += [(category, i, k, tfidf[k], s) for k, s in semantic.items()]

# 5. Итоговый рейтинг: термин должен быть хорош по обеим метрикам
df = pd.DataFrame(rows, columns=["category", "doc_id", "key", "tfidf", "keybert"])
res = df.groupby(["category", "key"], as_index=False).agg(
    docs_new=("doc_id", "nunique"), tfidf=("tfidf", "max"), keybert=("keybert", "median"))
a = res.groupby("category")["tfidf"].rank(pct=True)
b = res.groupby("category")["keybert"].rank(pct=True)
res["score"] = 2 * a * b / (a + b)
res["term"] = res["key"].map(surface)
res["docs_old"] = res["key"].map(lambda k: old_df[k])

res = res.sort_values(["category", "score"], ascending=[True, False]).groupby("category").head(TOP_N)
res.drop(columns="key").to_csv(cfg["output_file"], index=False, encoding="utf-8-sig")
res.head(30)