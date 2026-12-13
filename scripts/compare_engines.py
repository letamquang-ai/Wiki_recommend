"""Compare the three repository engines using identical offline article texts."""
import argparse
import gc
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

# Resources are installed in advance. Avoid package-level network calls on import.
with patch("nltk.download"):
    from wikirecommender import WikipediaRecommender
    from wikirecommender.processing import porter
    from wikirecommender import recommender_cat as engine

CORPUS = Path(__file__).resolve().parents[1] / "wikirecommender/text_full.csv"
CASES = [
    ("Video games", "Super Mario Galaxy", "Super_Mario_Galaxy"),
    ("Vietnamese history", "Phan Đình Phùng", 'Phan_%C4%90%C3%ACnh_Ph%C3%B9ng'),
    ("Astronomy", "Eris (dwarf planet)", "Eris_(dwarf_planet)"),
    ("Sport", "Peru national football team", "Peru_national_football_team"),
    ("Classical music", "Mozart in Italy", "Mozart_in_Italy"),
]
METHODS = {"tfidf": "TF-IDF", "tfpdf": "TF-PDF", "bm25": "BM25"}
PREFIX = "https://en.wikipedia.org/wiki/"


def prepare():
    # Redirect the hard-coded text_full.csv read to the tracked corpus.
    raw = pd.read_csv(CORPUS)
    if not raw.wikipedia_url.is_unique or raw.raw_text.isna().any():
        raise ValueError("Expected one text per unique article URL")
    with patch.object(engine.pd, "read_csv", return_value=raw), patch.object(
        porter, "stem", lru_cache(maxsize=150_000)(porter.stem)
    ):
        return WikipediaRecommender()._preprocess_corpus(verbose=False)


def compare(corpus):
    texts = corpus.set_index("wikipedia_url").raw_text
    rows = []
    for method, label in METHODS.items():
        print(f"Building {label} on {len(texts)} articles", flush=True)
        model = WikipediaRecommender(method=method)
        with patch.object(model, "_preprocess_corpus", return_value=corpus):
            model.load_articles(verbose=False)
        for topic, _, title in CASES:
            url = PREFIX + title
            # Feed the exact stored text through the normal single-query pipeline.
            with patch.object(engine, "wikipedia_scrapper_single_page",
                              return_value=(texts.at[url], url)):
                top = model.recommend(url, include_provided_urls=False).head(5)
            scores = top.Similarity
            if not (top.URL.nunique() == 5 and url not in top.URL.values
                    and top.URL.isin(texts.index).all() and np.isfinite(scores).all()
                    and scores.is_monotonic_decreasing and scores.iloc[0] > 0):
                raise ValueError(f"Invalid ranking for {title} / {label}")
            for rank, result, score in top.itertuples():
                rows.append((topic, title, label, rank, result, score))
        del model
        gc.collect()
    return pd.DataFrame(rows, columns=["topic", "query", "engine", "rank", "url", "score"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("comparison"))
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    results = compare(prepare())
    results.to_csv(out / "rankings.csv", index=False)
    print(f"Saved {len(results)} rows to {out}")
