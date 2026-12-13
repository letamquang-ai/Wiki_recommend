from wikirecommender import WikipediaRecommender


urls = [
    "https://en.wikipedia.org/wiki/Machine_learning",
    "https://en.wikipedia.org/wiki/Artificial_intelligence"
]
# rcm = WikipediaRecommender()
# rcm.load_articles()
# rcm.save_to_file('tfidf_full.csv')
# rcm.save_to_file('text_full.csv', text_only=True)

rcm = WikipediaRecommender(method='bm25')
rcm.load_articles()
recommendations = rcm.recommend(urls, include_provided_urls=True)
print(recommendations.head(5))
