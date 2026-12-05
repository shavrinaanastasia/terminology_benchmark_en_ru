"""Compare term extraction on recent papers against a same-domain older corpus."""

import argparse
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import nltk
from nltk.stem import SnowballStemmer
from nltk.tokenize import TreebankWordTokenizer
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS


MODEL = "sentence-transformers/all-mpnet-base-v2"
DEFAULT_TOP = 30
MAX_TERM_WORDS = 4
WORD = re.compile(r"[^\W_]+(?:[-/][^\W_]+)*")
BOUNDARIES = re.compile(
    r"\[FORMULA\]|https?://\S+|\[\s*\d+(?:\s*[,–-]\s*\d+)*\s*\]"
    r"|\([^()\n]{0,250}\bet\s+al\.?[^()\n]{0,250}\)|\bet\s+al\.?(?=\W|$)",
    re.IGNORECASE,
)
DASHES = str.maketrans("‐‑‒–—−", "------")
TOKENIZER = TreebankWordTokenizer()
STEMMER = SnowballStemmer("english")


@dataclass(frozen=True)
class Article:
    id: str
    category: str
    text: str
    source_url: str = ""


def load_corpus(path):
    """Load {category: [text | article]} or a flat list of article records."""
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if isinstance(data, dict):
        groups = data.items()
    elif isinstance(data, list):
        groups = [("uncategorized", data)]
    else:
        raise ValueError(f"{path}: expected a category mapping or list")

    articles = []
    seen = set()
    for group, records in groups:
        if not isinstance(records, list):
            raise ValueError(f"{path}: expected a list of articles in {group!r}")
        for index, record in enumerate(records, 1):
            if isinstance(record, str):
                record = {"text": record}
            if not isinstance(record, dict):
                raise ValueError(f"{path}: invalid article {index} in {group!r}")
            category = record.get("category") or group
            text = record.get("text") or record.get("full_text")
            if not text:
                text = "\n".join(record[key] for key in ("title", "abstract") if record.get(key))
            if not isinstance(text, str) or not text.strip():
                continue
            text = text.strip()
            identity = category, " ".join(text.split())
            if identity in seen:
                continue
            seen.add(identity)
            article_id = record.get("id") or record.get("arxiv_id") or f"{category}:{index}"
            url = record.get("source_url") or record.get("url") or ""
            articles.append(Article(str(article_id), category, text, url))
    return articles


def sentences(text):
    for line in text.splitlines():
        # Keep a boundary where a formula/citation was removed.
        for fragment in BOUNDARIES.split(line):
            fragment = fragment.strip()
            if fragment:
                yield from nltk.sent_tokenize(fragment)


def atomic_word(token):
    return WORD.fullmatch(token.translate(DASHES)) and any(char.isalpha() for char in token)


def surface(tokens):
    return unicodedata.normalize("NFKC", " ".join(tokens)).translate(DASHES).casefold()


@lru_cache(maxsize=32_768)
def normalized(term):
    """Use a shared lookup key, folding inflection of the final bare word."""
    words = surface(term.split()).split()
    if words and words[-1].isascii() and words[-1].isalpha() and len(words[-1]) >= 4:
        words[-1] = STEMMER.stem(words[-1])
    return " ".join(words)


def noun_phrases(tokens, tags):
    for start in range(len(tokens)):
        for stop in range(start, min(start + MAX_TERM_WORDS, len(tokens))):
            token, tag = tokens[stop], tags[stop]
            if not atomic_word(token) or token.casefold() in ENGLISH_STOP_WORDS or not tag:
                break
            if tag == "noun":
                yield surface(tokens[start : stop + 1])


def candidate_sentences(text, nlp):
    results = []
    for doc in nlp.pipe(sentences(text), batch_size=64):
        words, tags = [], []
        for start, end in TOKENIZER.span_tokenize(doc.text):
            words.append(doc.text[start:end])
            # Use the final subtoken for a hyphenated word (e.g. T-cell).
            span = doc.char_span(start, end, alignment_mode="expand")
            token = span[-1] if span else None
            tag = ""
            if token is not None:
                if token.pos_ in ("NOUN", "PROPN"):
                    tag = "noun"
                elif token.pos_ == "ADJ" or (
                    token.tag_ in ("VBG", "VBN") and token.dep_ in ("amod", "compound")
                ):
                    tag = "modifier"
            tags.append(tag)
        results.append((doc.text, list(noun_phrases(words, tags))))
    return results


def legacy_analyzer(text):
    # Reproduce the original POS branch in KeyBERT.ipynb at 426f7cb.
    words = [word.lower() for word in nltk.word_tokenize(text) if word.isalpha() and len(word) >= 3]
    tagged = nltk.pos_tag(words)
    candidates = []
    for index, (word, tag) in enumerate(tagged):
        if tag.startswith("NN"):
            candidates.append(word)
        if tag.startswith("JJ") and index + 1 < len(tagged):
            following_word, following_tag = tagged[index + 1]
            if following_tag.startswith("NN"):
                candidates.append(f"{word} {following_word}")
    return candidates


def legacy_chunks(text, size, overlap):
    words = text.split()
    return [" ".join(words[i : i + size]) for i in range(0, len(words), size - overlap)]


def sentence_chunks(annotated, size, overlap):
    pieces = []
    for sentence, terms in annotated:
        words = sentence.split()
        if len(words) <= size:
            pieces.append((sentence, set(terms), len(words)))
        else:
            term_set = set(terms)
            for piece in legacy_chunks(sentence, size, overlap):
                features = term_set.intersection(contiguous_terms(piece))
                pieces.append((piece, features, len(piece.split())))
    result = {}
    start = end = 0
    while start < len(pieces):
        used = sum(piece[2] for piece in pieces[start:end])
        while end < len(pieces) and (end == start or used + pieces[end][2] <= size):
            used += pieces[end][2]
            end += 1
        text = " ".join(piece[0] for piece in pieces[start:end])
        result[text] = sorted(set().union(*(piece[1] for piece in pieces[start:end])))
        if end == len(pieces):
            break
        tail = end
        used = 0
        retained = min(overlap, size - pieces[end][2])
        while tail > start + 1 and used + pieces[tail - 1][2] <= retained:
            tail -= 1
            used += pieces[tail][2]
        start = tail
    return result


def contiguous_terms(text):
    """Yield contiguous surface forms; punctuation breaks a potential phrase."""
    tokens = TOKENIZER.tokenize(text)
    for start in range(len(tokens)):
        for stop in range(start, min(start + MAX_TERM_WORDS, len(tokens))):
            if not atomic_word(tokens[stop]):
                break
            yield surface(tokens[start : stop + 1])


def document_matches(text, vocabulary):
    """Find candidates in the text, independently of POS filtering and ranking."""
    matches = {}
    prefixes = {term.split()[0] for term in vocabulary}
    for sentence in sentences(text):
        tokens = TOKENIZER.tokenize(sentence)
        for start, token in enumerate(tokens):
            if not atomic_word(token):
                continue
            word = surface([token])
            # A normalized unigram can have a different prefix than the surface.
            if word not in prefixes and normalized(word) not in prefixes:
                continue
            for stop in range(start, min(start + MAX_TERM_WORDS, len(tokens))):
                if not atomic_word(tokens[stop]):
                    break
                term = normalized(surface(tokens[start : stop + 1]))
                if term in vocabulary:
                    matches.setdefault(term, sentence)
    return matches


def keybert_scores(model, chunks, vectorizer, candidates, diversity):
    if not chunks or not any(vectorizer.analyzer(chunk) for chunk in chunks):
        return {}
    results = model.extract_keywords(
        chunks, vectorizer=vectorizer, top_n=candidates, use_mmr=True, diversity=diversity
    )
    if len(chunks) == 1:
        results = [results]
    result = {}
    for row in results:
        for term, score in row:
            result[term] = max(score, result.get(term, -1.0))
    return result


def best_forms(scores):
    forms = {}
    for term, score in sorted(scores.items(), key=lambda item: (-item[1], item[0])):
        forms.setdefault(normalized(term), (term, score))
    return forms


def tfidf_scores(terms, fresh_df, fresh_size):
    canonical_counts = Counter()
    for term, count in terms.items():
        canonical_counts[normalized(term)] += count
    return {
        term: canonical_counts[key] * (1 + math.log((fresh_size + 1) / (fresh_df[key] + 1)))
        for key, (term, _) in best_forms(terms).items()
    }


def rank(scores, contexts, fresh_df, old_df, fresh_size, old_size, top, contrastive):
    results = []
    for key, (term, score) in best_forms(scores).items():
        recent, historical = fresh_df[key], old_df[key]
        fresh_rate = (recent + 0.5) / (fresh_size + 1)
        old_rate = (historical + 0.5) / (old_size + 1)
        lift = math.log2(fresh_rate / old_rate)
        weight = 2 ** (max(-2.0, min(2.0, lift)) / 2) if contrastive else 1.0
        results.append({
            "term": term, "key": key, "context": contexts.get(key),
            "score": score * weight, "base_score": score, "log2_lift": lift,
            "fresh_docs": recent, "reference_docs": historical,
            "absent_from_reference": historical == 0,
        })
    return sorted(results, key=lambda row: (-row["score"], row["term"]))[:top]


def compare(fresh, reference, model_name=MODEL, categories=None, limit=None, top=DEFAULT_TOP,
            chunk_size=250, overlap=40, candidate_limit=40, diversity=0.4):
    """Return matched-domain corpus counts and per-article rankings."""
    from keybert import KeyBERT
    from sentence_transformers import SentenceTransformer
    import spacy

    if not 0 <= overlap < chunk_size or not 1 <= top <= candidate_limit:
        raise ValueError("Require 0 <= overlap < chunk size and 1 <= top <= candidate limit")
    if not 0 <= diversity <= 1 or (limit is not None and limit < 1):
        raise ValueError("Require 0 <= diversity <= 1 and a positive limit")
    fresh_groups, reference_groups = defaultdict(list), defaultdict(list)
    for article in fresh:
        fresh_groups[article.category].append(article)
    for article in reference:
        reference_groups[article.category].append(article)
    matched = fresh_groups.keys() & reference_groups.keys()
    selected = set(categories) if categories else matched
    if not selected or not selected <= matched:
        raise ValueError(f"Every requested category needs both corpora. Matched categories: {sorted(matched)}")
    embedding = SentenceTransformer(model_name)
    keybert = KeyBERT(embedding)
    nlp = spacy.load("en_core_web_sm", exclude=["ner", "lemmatizer"])
    legacy_vectorizer = CountVectorizer(analyzer=legacy_analyzer)
    comparisons = {}
    for category in sorted(selected):
        new, old = fresh_groups[category], reference_groups[category]
        new_texts = {" ".join(article.text.split()) for article in new}
        old = [article for article in old if " ".join(article.text.split()) not in new_texts]
        if not old:
            raise ValueError(f"{category}: reference has no independent articles")
        scored = []
        vocabulary = set()
        for article in new[:limit]:
            annotated = candidate_sentences(article.text, nlp)
            chunks = sentence_chunks(annotated, chunk_size, overlap)
            term_counts = Counter(term for _, terms in annotated for term in terms)
            original = keybert_scores(
                keybert, legacy_chunks(article.text, chunk_size, overlap),
                legacy_vectorizer, 10, diversity,
            )
            improved = keybert_scores(
                keybert, list(chunks), CountVectorizer(analyzer=chunks.__getitem__),
                candidate_limit, diversity,
            )
            vocabulary.update(normalized(term) for term in set(original) | set(term_counts))
            scored.append((article, term_counts, original, improved))

        fresh_contexts = [document_matches(article.text, vocabulary) for article in new]
        fresh_df = Counter(term for matches in fresh_contexts for term in matches)
        old_df = Counter(term for article in old for term in document_matches(article.text, vocabulary))
        outputs = []
        for (article, terms, original, improved), contexts in zip(scored, fresh_contexts):
            tfidf = tfidf_scores(terms, fresh_df, len(new))
            methods = {}
            for label, scores, contrastive in (
                ("keybert_legacy", original, False),
                ("keybert_contrastive", improved, True),
                ("tfidf_contrastive", tfidf, True),
            ):
                methods[label] = rank(
                    scores, contexts, fresh_df, old_df, len(new), len(old), top, contrastive
                )
            semantic_top = rank(
                improved, contexts, fresh_df, old_df, len(new), len(old), top, False
            )
            outputs.append({
                "id": article.id,
                "source_url": article.source_url,
                "methods": methods,
                "keybert_top_before_contrast": [row["term"] for row in semantic_top],
            })
        comparisons[category] = {
            "fresh_articles": len(new), "reference_articles": len(old),
            "reference_sources": [{"id": a.id, "url": a.source_url} for a in old],
            "articles": outputs,
        }
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--category", action="append")
    parser.add_argument("--limit", type=int, help="Articles to score per category; all still count for DF")
    parser.add_argument("--top", type=int, default=DEFAULT_TOP,
                        help="Candidates to return per article and method (default: %(default)s)")
    args = parser.parse_args()
    comparisons = compare(
        load_corpus(args.fresh), load_corpus(args.reference), model_name=args.model,
        categories=args.category, limit=args.limit, top=args.top,
    )
    payload = {"model": args.model, "fresh": args.fresh.name,
               "reference": args.reference.name, "top_n": args.top, "categories": comparisons}
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {sum(len(group['articles']) for group in comparisons.values())} articles to {args.output}")


if __name__ == "__main__":
    main()
