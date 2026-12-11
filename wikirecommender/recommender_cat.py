from typing import List, Literal, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm.auto import tqdm

from wikirecommender.processing import stemmer
from wikirecommender.scraping_cat import (
    get_category_members,
    wikipedia_scrapper,
    wikipedia_scrapper_single_page,
)

RepresentationMethod = Literal["tfidf", "tfpdf", "bm25"]


class WikipediaRecommender:
    dataset: pd.DataFrame
    vectorizer: Union[TfidfVectorizer, CountVectorizer]
    method: RepresentationMethod

    def __init__(
        self,
        method: RepresentationMethod = "tfidf",
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
    ):
        if method not in ("tfidf", "tfpdf", "bm25"):
            raise ValueError("method must be one of 'tfidf', 'tfpdf', or 'bm25'.")
        self.method = method
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b
        self.dataset = None
        self.vectorizer = None
        self._term_weights: np.ndarray = None
        self._doc_lengths: np.ndarray = None
        self._avgdl: float = 0.0
        self._tf_matrix: np.ndarray = None

    def _preprocess_corpus(
            self, verbose: bool = True
    ) -> pd.DataFrame:
        """Load initial raw articles from a CSV file and apply stemming."""
        raw_csv_path = "wikirecommender/text_full.csv"
        df = pd.read_csv(raw_csv_path).head(100)

        # Support CSVs saved with wikipedia_url as index
        if "wikipedia_url" not in df.columns and df.index.name == "wikipedia_url":
            df = df.reset_index()

        required_cols = {"wikipedia_url", "raw_text"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(
                f"CSV '{raw_csv_path}' is missing required columns: {sorted(missing)}"
            )

        df = df.dropna(subset=["raw_text"]).copy()
        df["raw_text"] = (
            df["raw_text"]
            .astype(str)
            .str.replace(r"[\r\n\u2028\u2029]+", " ", regex=True)
            .str.strip()
        )

        if verbose:
            print(f"Loaded {len(df)} raw articles from {raw_csv_path}")
            df["stemmed_words"] = [
                stemmer(text) for text in tqdm(df["raw_text"], desc="Processing articles")
            ]
        else:
            df["stemmed_words"] = df["raw_text"].apply(stemmer)

        df["processed_text"] = df["stemmed_words"].apply(lambda words: " ".join(words))
        return df.reset_index(drop=True)

    def load_articles(self, raw_csv_path: str, verbose: bool = True) -> None:
        """Load raw text from a CSV and build TF-IDF, TF-PDF, or BM25 representation."""
        df = self._preprocess_corpus(raw_csv_path=raw_csv_path, verbose=verbose)

        if verbose:
            print(f"Creating {self.method.upper()} representation...")

        if self.method == "tfidf":
            self.vectorizer = TfidfVectorizer()
            matrix = self.vectorizer.fit_transform(df["processed_text"]).toarray()
            self._term_weights = self.vectorizer.idf_.copy()
        elif self.method == "tfpdf":
            self.vectorizer = CountVectorizer()
            counts = (
                self.vectorizer.fit_transform(df["processed_text"])
                .toarray()
                .astype(float)
            )
            matrix, self._term_weights = self._compute_tfpdf_matrix(counts)
        elif self.method == "bm25":
            self.vectorizer = CountVectorizer()
            counts = (
                self.vectorizer.fit_transform(df["processed_text"])
                .toarray()
                .astype(float)
            )
            self._tf_matrix = counts
            self._doc_lengths = counts.sum(axis=1)
            self._avgdl = (
                float(np.mean(self._doc_lengths)) if len(self._doc_lengths) > 0 else 0.0
            )

            n_docs = counts.shape[0]
            df_counts = np.count_nonzero(counts > 0, axis=0)
            self._term_weights = np.log(
                (n_docs - df_counts + 0.5) / (df_counts + 0.5) + 1.0
            )
            matrix = counts
        else:
            raise ValueError(f"Unsupported method: {self.method}")

        feature_names = self.vectorizer.get_feature_names_out()
        feat_df = pd.DataFrame(matrix, columns=feature_names)
        self.dataset = pd.concat(
            [df[["wikipedia_url", "raw_text", "processed_text"]], feat_df],
            axis=1,
        )

    def _compute_tfpdf_matrix(
        self, tf_counts: np.ndarray, term_weights: np.ndarray = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute L2-normalized TF rows scaled by exp(df / N) (TF-PDF)."""
        row_norms = np.linalg.norm(tf_counts, axis=1, keepdims=True)
        row_norms = np.where(row_norms == 0, 1.0, row_norms)
        norm_tf = tf_counts / row_norms

        if term_weights is None:
            n_docs = max(tf_counts.shape[0], 1)
            df_counts = np.count_nonzero(tf_counts > 0, axis=0)
            term_weights = np.exp(df_counts / n_docs)

        return norm_tf * term_weights, term_weights

    def _compute_bm25_scores(self, query_counts: np.ndarray) -> np.ndarray:
        """Compute Okapi BM25 scores for a query count vector (1 x V) against all docs."""
        if self._tf_matrix is None or self._term_weights is None:
            raise Exception("BM25 index is not initialized.")

        # query_counts: shape (1, V) -> nonzero query term indices
        q_indices = np.flatnonzero(query_counts[0] > 0)
        if len(q_indices) == 0:
            return np.zeros(self._tf_matrix.shape[0], dtype=float)

        tf_sub = self._tf_matrix[:, q_indices]  # (N, Q)
        idf_sub = self._term_weights[q_indices]  # (Q,)

        avgdl = self._avgdl if self._avgdl > 0 else 1.0
        length_norm = (
            1.0 - self.bm25_b + self.bm25_b * (self._doc_lengths[:, None] / avgdl)
        )
        denom = tf_sub + self.bm25_k1 * length_norm
        numer = tf_sub * (self.bm25_k1 + 1.0)

        scores = np.sum(idf_sub[None, :] * (numer / denom), axis=1)
        return scores

    def load_articles(self, verbose: bool = True) -> None:
        """Fetch and process articles to create a dataset with TF-IDF, TF-PDF, or BM25."""
        df = self._preprocess_corpus(verbose=verbose)

        if verbose:
            print(f"Creating {self.method.upper()} representation...")

        if self.method == "tfidf":
            self.vectorizer = TfidfVectorizer()
            matrix = self.vectorizer.fit_transform(df["processed_text"]).toarray()
            self._term_weights = self.vectorizer.idf_.copy()
        elif self.method == "tfpdf":
            self.vectorizer = CountVectorizer()
            counts = self.vectorizer.fit_transform(df["processed_text"]).toarray().astype(float)
            matrix, self._term_weights = self._compute_tfpdf_matrix(counts)
        elif self.method == "bm25":
            self.vectorizer = CountVectorizer()
            counts = self.vectorizer.fit_transform(df["processed_text"]).toarray().astype(float)
            self._tf_matrix = counts
            self._doc_lengths = counts.sum(axis=1)
            self._avgdl = float(np.mean(self._doc_lengths)) if len(self._doc_lengths) > 0 else 0.0

            n_docs = counts.shape[0]
            df_counts = np.count_nonzero(counts > 0, axis=0)
            # Robertson-Sparck Jones smoothed IDF
            self._term_weights = np.log((n_docs - df_counts + 0.5) / (df_counts + 0.5) + 1.0)
            matrix = counts
        else:
            raise ValueError(f"Unsupported method: {self.method}")

        feature_names = self.vectorizer.get_feature_names_out()
        feat_df = pd.DataFrame(matrix, columns=feature_names)
        self.dataset = pd.concat(
            [df[["wikipedia_url", "raw_text", "processed_text"]], feat_df],
            axis=1,
        )

    def _get_similarities(self, url: str) -> Tuple[np.ndarray, str]:
        """Compare a new article to the dataset using cosine similarity or BM25."""
        if self.dataset is None or self.vectorizer is None:
            raise Exception("The dataset is not loaded. Please call load_articles() first.")

        new_text, resolved_link = wikipedia_scrapper_single_page(url)
        stemmed_words = stemmer(new_text)
        new_article_text = " ".join(stemmed_words)

        feature_cols = self.vectorizer.get_feature_names_out()

        if self.method == "tfidf":
            new_vec = self.vectorizer.transform([new_article_text]).toarray()
            existing_matrix = self.dataset[feature_cols].values
            scores = cosine_similarity(new_vec, existing_matrix).flatten()
        elif self.method == "tfpdf":
            new_counts = self.vectorizer.transform([new_article_text]).toarray().astype(float)
            new_vec, _ = self._compute_tfpdf_matrix(new_counts, term_weights=self._term_weights)
            existing_matrix = self.dataset[feature_cols].values
            scores = cosine_similarity(new_vec, existing_matrix).flatten()
        elif self.method == "bm25":
            new_counts = self.vectorizer.transform([new_article_text]).toarray().astype(float)
            scores = self._compute_bm25_scores(new_counts)
        else:
            raise ValueError(f"Unsupported method: {self.method}")

        return scores, resolved_link

    def recommend(
        self, url: Union[str, List[str]], include_provided_urls: bool = False
    ) -> pd.DataFrame:
        """Rank dataset articles by similarity/relevance to one or more URLs."""
        if isinstance(url, str):
            similarities, resolved_link = self._get_similarities(url)
            resolved_links = [resolved_link]
        elif isinstance(url, list):
            if len(url) == 0:
                raise ValueError("URL list cannot be empty.")
            similarities_list, resolved_links = zip(*[self._get_similarities(u) for u in url])
            similarities = np.array(similarities_list).mean(axis=0)
        else:
            raise ValueError("URL must be a string or a list of strings.")

        result_df = pd.DataFrame(
            {
                "URL": self.dataset["wikipedia_url"].values,
                "Similarity": similarities,
            }
        ).sort_values(by="Similarity", ascending=False)

        if not include_provided_urls:
            result_df = result_df[~result_df["URL"].isin(resolved_links)]

        result_df.index = pd.RangeIndex(start=1, stop=len(result_df) + 1, step=1)
        return result_df

    def save_to_file(self, filename: str, text_only: bool = False) -> None:
        """Save the current instance to a CSV file."""
        if self.dataset is None or self.vectorizer is None:
            raise Exception("The dataset is not loaded. Please call load_articles() first.")

        if not filename.lower().endswith(".csv"):
            filename += ".csv"

        if text_only:
            cols = [c for c in ["wikipedia_url", "raw_text"] if c in self.dataset.columns]
            df = self.dataset[cols].copy()
            df.set_index("wikipedia_url", inplace=True)
            df.to_csv(filename)
            return

        vocabulary = self.vectorizer.vocabulary_
        weights_row = pd.DataFrame(
            [
                (term, float(self._term_weights[index]))
                for term, index in sorted(vocabulary.items(), key=lambda x: x[1])
            ],
            columns=["term", "weight"],
        ).set_index("term").transpose()

        drop_cols = [c for c in ["raw_text", "processed_text"] if c in self.dataset.columns]
        export_dataset = self.dataset.drop(columns=drop_cols).copy()
        data_cols = [c for c in export_dataset.columns if c != "wikipedia_url"]
        weights_aligned = weights_row.reindex(columns=data_cols)

        # Store method & BM25 metadata in special columns on the weight row
        weights_aligned["__method__"] = self.method
        weights_aligned["__avgdl__"] = self._avgdl
        export_dataset["__method__"] = self.method
        export_dataset["__avgdl__"] = self._avgdl

        export_dataset = export_dataset.set_index("wikipedia_url")
        df = pd.concat([weights_aligned, export_dataset], axis=0)
        df.to_csv(filename)

    @staticmethod
    def load_from_file(filename: str) -> "WikipediaRecommender":
        """Load an instance from a CSV file."""
        if not filename.lower().endswith(".csv"):
            filename += ".csv"

        df = pd.read_csv(filename, index_col="wikipedia_url")

        meta_cols = [c for c in ["__method__", "__avgdl__"] if c in df.columns]
        non_vocab_cols = [c for c in ["raw_text", "processed_text"] if c in df.columns] + meta_cols
        vocab_cols = [c for c in df.columns if c not in non_vocab_cols]

        method: RepresentationMethod = (
            str(df["__method__"].iloc[0]) if "__method__" in df.columns else "tfidf"
        )
        avgdl = float(df["__avgdl__"].iloc[0]) if "__avgdl__" in df.columns else 0.0

        term_weights = df[vocab_cols].iloc[0].astype(float).values
        dataset = df.iloc[1:].drop(columns=meta_cols, errors="ignore").copy()

        for col in vocab_cols:
            dataset[col] = pd.to_numeric(dataset[col], errors="coerce").fillna(0.0)

        recommender = WikipediaRecommender(method=method)
        vocab_map = {term: idx for idx, term in enumerate(vocab_cols)}

        if method == "tfidf":
            vec = TfidfVectorizer(vocabulary=vocab_map)
            vec.idf_ = term_weights
            recommender.vectorizer = vec
        else:
            recommender.vectorizer = CountVectorizer(vocabulary=vocab_map)

        recommender._term_weights = term_weights
        recommender.dataset = dataset.reset_index()

        if method == "bm25":
            counts = recommender.dataset[vocab_cols].values.astype(float)
            recommender._tf_matrix = counts
            recommender._doc_lengths = counts.sum(axis=1)
            recommender._avgdl = avgdl if avgdl > 0 else float(np.mean(recommender._doc_lengths))

        return recommender