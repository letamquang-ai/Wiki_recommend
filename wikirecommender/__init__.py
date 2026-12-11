"""
Wikipedia Recommender System
"""

from wikirecommender.recommender_cat import WikipediaRecommender
from wikirecommender.utils import download_nltk_resources

download_nltk_resources()


rcm = WikipediaRecommender()
rcm.load_articles()
rcm.save_to_file('tfidf_full.csv')
rcm.save_to_file('text_full.csv', text_only=True)