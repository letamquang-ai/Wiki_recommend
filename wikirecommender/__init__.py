"""
Wikipedia Recommender System
"""

from wikirecommender.recommender_cat import WikipediaRecommender
from wikirecommender.utils import download_nltk_resources
from wikirecommender.encoder import preprocess, tfidf_encode

download_nltk_resources()

