# Interactive recommendation demo

Wiki Next lets a reader explore Wikipedia one article at a time. The reader can select an example, enter a title, or paste an English Wikipedia URL. The page displays the article text alongside a link to the original source. Selecting **Next article** opens a recommendation and adds it to the reading history. **Start over** clears that history and restores the default temperature of 0.20.

## Ranking and exploration

The demo uses the team's precomputed TF-IDF vectors. For each candidate, it averages the cosine similarities between that candidate and the last five distinct articles in the reading history, using all available articles when there are fewer than five. It excludes every article in the current history, which retains up to 50 distinct entries. The displayed score is this mean similarity.

At temperature zero, the reader receives the highest-scoring eligible article. At a positive temperature *T*, the system takes the top *10 + round(90T)* eligible articles, capped by the number available. It rescales their scores to the unit interval and samples from a softmax distribution with temperature *0.05 + 0.95T*. Equal scores receive equal probabilities. For example, at *T* = 0.20 the pool contains up to 28 articles, while at *T* = 1 it contains up to 100. Increasing the temperature makes lower-ranked articles more likely without guaranteeing a change of topic.

## Implementation and scope

A FastAPI service indexes the article text by file offset and stores the normalized vectors in a sparse matrix. This lets the reader open articles from the collection without live Wikipedia requests. An article outside the collection requires network access and is transformed using the existing vocabulary and IDF weights. The browser displays a text view, so tables and other page elements may lose their original layout. The interactive reader uses TF-IDF only. The separate comparison evaluates TF-IDF, TF-PDF and BM25.

[Run the demo](../../demo.md)
