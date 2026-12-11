import numpy as np
import pandas as pd
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm.auto import tqdm
from typing import List, Union, Tuple

from wikirecommender.scraping_cat import wikipedia_scrapper, wikipedia_scrapper_single_page, get_category_members
from wikirecommender.processing import stemmer


class WikipediaRecommender:
    dataset: pd.DataFrame
    vectorizer: TfidfVectorizer

    def __init__(self):
        self.dataset = None
        self.vectorizer = None

    def load_articles(self, verbose: bool = True) -> None:
        """Fetch and process articles to create a dataset with TF-IDF representation."""
        article_list = get_category_members()
        print(len(article_list))
        df = wikipedia_scrapper(article_list, len(article_list), verbose=verbose)

        df['raw_text'] = df['raw_text'].str.replace(r'[\r\n\u2028\u2029]+', ' ', regex=True).str.strip()

        if verbose:
            tqdm.pandas(desc="Processing articles")
            df['stemmed_words'] = df['raw_text'].progress_apply(stemmer)
        else:
            df['stemmed_words'] = df['raw_text'].apply(stemmer)
        df['processed_text'] = df['stemmed_words'].apply(lambda words: " ".join(words))

        if verbose:
            print("Creating TF-IDF matrix...")
        self.vectorizer = TfidfVectorizer()
        tfidf_matrix = self.vectorizer.fit_transform(df['processed_text'])
        tfidf_df = pd.DataFrame(tfidf_matrix.toarray(), columns=self.vectorizer.get_feature_names_out())
        self.dataset = pd.concat(
            [df[['wikipedia_url', 'raw_text', 'processed_text']], tfidf_df],
            axis=1
        )

    def _get_similarities(self, url: str) -> Tuple[np.ndarray, str]:
        """Compare a new article to the dataset using cosine similarity."""
        if self.dataset is None or self.vectorizer is None:
            raise Exception("The dataset is not loaded. Please call load_articles() first.")

        # Scrape and process the given URL
        new_text, resolved_link = wikipedia_scrapper_single_page(url)

        # Stem and process the new article text
        stemmed_words = stemmer(new_text)
        new_article_text = " ".join(stemmed_words)

        # Transform the new article into TF-IDF using the existing vectorizer
        new_article_tfidf = self.vectorizer.transform([new_article_text]).toarray()

        # Ensure TF-IDF matrix includes only numerical columns
        tfidf_columns = self.vectorizer.get_feature_names_out()
        existing_tfidf_matrix = self.dataset[tfidf_columns].values

        # Compute cosine similarity between the new article and the dataset
        similarities = cosine_similarity(new_article_tfidf, existing_tfidf_matrix).flatten()

        return similarities, resolved_link

    def recommend(self, url: Union[str, List[str]], include_provided_urls: bool = False) -> pd.DataFrame:
        """Compare a new article to the dataset using cosine similarity."""
        similarities = resolved_links = None

        if isinstance(url, str):
            similarities, resolved_link = self._get_similarities(url)
            resolved_links = [resolved_link]
        elif isinstance(url, list):
            if len(url) == 0:
                raise ValueError("URL list cannot be empty.")
            similarities_list, resolved_links = zip(*[self._get_similarities(u) for u in url])
            similarities_list = np.array(similarities_list)
            similarities = similarities_list.mean(axis=0)
        else:
            raise ValueError("URL must be a string or a list of strings.")

        # Build the result DataFrame
        result_df = pd.DataFrame({
            'URL': self.dataset['wikipedia_url'].values,
            'Similarity': similarities
        }).sort_values(by='Similarity', ascending=False)

        if not include_provided_urls:
            result_df = result_df[~result_df['URL'].isin(resolved_links)]

        result_df.index = pd.RangeIndex(start=1, stop=len(result_df) + 1, step=1)

        return result_df

    def save_to_file(self, filename: str, text_only: bool = False) -> None:
        """Save the current instance to a CSV file."""
        if self.dataset is None or self.vectorizer is None:
            raise Exception("The dataset is not loaded. Please call load_articles() first.")

        # Ensure the filename has the correct extension
        if not filename.lower().endswith('.csv'):
            filename += '.csv'

        vocabulary = self.vectorizer.vocabulary_
        idf_values = self.vectorizer.idf_

        if text_only:
            cols = [c for c in ['wikipedia_url', 'raw_text'] if c in self.dataset.columns]
            df = self.dataset[cols].copy()
            df.set_index('wikipedia_url', inplace=True)
        else:
            idf_row = pd.DataFrame(
                [
                    (term, idf_values[index])
                    for term, index in sorted(vocabulary.items(), key=lambda x: x[1])
                ],
                columns=['term', 'idf']
            ).set_index('term').transpose()

            # Keep only wikipedia_url and TF-IDF columns without mutating self.dataset
            drop_cols = [c for c in ['raw_text', 'processed_text'] if c in self.dataset.columns]
            export_dataset = self.dataset.drop(columns=drop_cols).copy()

            # Align idf_row columns with export_dataset (excluding wikipedia_url)
            data_cols = [c for c in export_dataset.columns if c != 'wikipedia_url']
            idf_aligned = idf_row.reindex(columns=data_cols)

            export_dataset = export_dataset.set_index('wikipedia_url')
            df = pd.concat([idf_aligned, export_dataset], axis=0)

        df.to_csv(filename)

    @staticmethod
    def load_from_file(filename: str) -> 'WikipediaRecommender':
        """Load an instance from a CSV file."""
        # Ensure the filename has the correct extension
        if not filename.lower().endswith('.csv'):
            filename += '.csv'

        df = pd.read_csv(filename, index_col='wikipedia_url')

        non_vocab_cols = [c for c in ['raw_text', 'processed_text'] if c in df.columns]
        vocab_cols = [c for c in df.columns if c not in non_vocab_cols]

        idf_values = df[vocab_cols].iloc[0].astype(float).values
        dataset = df.iloc[1:].copy()

        for col in vocab_cols:
            dataset[col] = pd.to_numeric(dataset[col], errors='coerce').fillna(0.0)

        recommender = WikipediaRecommender()
        recommender.vectorizer = TfidfVectorizer(vocabulary={term: idx for idx, term in enumerate(vocab_cols)})
        recommender.vectorizer.idf_ = idf_values
        recommender.dataset = dataset.reset_index()

        return recommender