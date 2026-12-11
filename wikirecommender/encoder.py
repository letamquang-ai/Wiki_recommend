import numpy as np
import pandas as pd
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm.auto import tqdm
from typing import List, Union, Tuple

from wikirecommender.scraping_cat import wikipedia_scrapper, wikipedia_scrapper_single_page, get_category_members
from wikirecommender.processing import stemmer

def preprocess(file_path: str):
    df = pd.read_csv(file_path).head()
    df['stemmed_words'] = df['raw_text'].apply(stemmer)
    df['processed_text'] = df['stemmed_words'].apply(lambda words: " ".join(words))
    return df[['wikipedia_url', 'processed_text']]

def tfidf_encode(dataset: pd.DataFrame):
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(dataset['processed_text'])
    tfidf_df = pd.DataFrame(tfidf_matrix.toarray(), columns=vectorizer.get_feature_names_out())
    output = pd.concat([dataset[['wikipedia_url']], tfidf_df], axis=1)
    return output

def tfpdf_encode(dataset: pd.DataFrame):
    pass

def bm25_encode(dataset: pd.DataFrame):
    pass
