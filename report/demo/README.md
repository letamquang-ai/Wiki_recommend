# Interactive recommendation demo

Wiki Next lets a reader explore Wikipedia one article at a time. The reader can select an example, enter a title, or paste an English Wikipedia URL. The page displays the article text alongside a link to the original source. Selecting **Next article** opens a recommendation and adds it to the reading history. **Start over** clears that history and restores the default temperature of 0.20.

## Ranking and exploration

The demo uses the team's precomputed TF-IDF vectors. For each candidate, it averages the cosine similarities between that candidate and the last five distinct articles in the reading history, using all available articles when there are fewer than five. It excludes every article in the current history, which retains up to 50 distinct entries. The displayed score is this mean similarity.

At temperature zero, the reader receives the highest-scoring eligible article. At a positive temperature *T*, the system takes the top *10 + round(90T)* eligible articles, capped by the number available. It rescales their scores to the unit interval and samples from a softmax distribution with temperature *0.05 + 0.95T*. Equal scores receive equal probabilities. For example, at *T* = 0.20 the pool contains up to 28 articles, while at *T* = 1 it contains up to 100. Increasing the temperature makes lower-ranked articles more likely without guaranteeing a change of topic.

## Implementation and scope

A FastAPI service indexes the article text by file offset and stores the normalized vectors in a sparse matrix. This lets the reader open articles from the collection without live Wikipedia requests. An article outside the collection requires network access and is transformed using the existing vocabulary and IDF weights. The browser displays a text view, so tables and other page elements may lose their original layout. The interactive reader uses TF-IDF only. The separate comparison evaluates TF-IDF, TF-PDF and BM25.

[Run the demo](../../demo.md)

## Demonstration on the full collection

The service matched all **7,042 article URLs** in the text snapshot with the corresponding rows of the team's TF-IDF model (26,710 terms). Starting from *Eris (dwarf planet)* at temperature zero returned *Pluto* with a cosine similarity of **0.9063**. We then compared two choices from the same two-article history.

| History | Temperature | Next article | Mean cosine similarity |
| --- | ---: | --- | ---: |
| Eris, Pluto | 0.00 | Sedna (dwarf planet) | 0.8597 |
| Eris, Pluto | 1.00 | Lynx (constellation) | 0.2554 |

The first choice kept the reader on dwarf planets. The exploratory draw moved to a constellation while staying within astronomy. Repeating the exploratory step can produce a different result. This example illustrates the sampling behavior and does not measure overall recommendation quality.

A separate run starting from Eris at temperature zero returned ten successive recommendations without repeating any article. In the browser, **Start over** cleared the history, restored the welcome screen and reset the slider to 0.20.

### Figures

| Starting screen | Reading Eris |
| --- | --- |
| ![Six suggested starting articles in the full collection](01-start.png) | ![Opening the Eris article and setting temperature to zero](02-article.png) |
| **Focused recommendation** | **Exploratory recommendation** |
| ![Pluto selected at temperature zero](03-next.png) | ![Lynx selected at temperature one from the Eris and Pluto history](04-explore.png) |
