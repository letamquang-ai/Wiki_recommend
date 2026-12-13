# Five-query recommendation comparison

Run from the repository root in a Python 3.11 environment.

```sh
python -m pip install -r requirements.txt
python -m pip install Pillow
python -m nltk.downloader stopwords words punkt_tab
python -m pytest -q test/test_compare_engines.py
python -m scripts.compare_engines
python -m scripts.render_comparison
```

The last two commands create `comparison/rankings.csv` (75 rows), 15 PNG tables and
`comparison/overlap.csv`. The renderer needs Arial or DejaVu Sans. Pass
`--output PATH` to the first command and the same path as a positional argument
to the renderer to change the output directory. Re-rendering uses the saved
scores and does not refit the models.

## Protocol

Each query is a single article in the tracked 1,000-article snapshot
(`wikirecommender/text_data.csv`). Cases in order are Super Mario Galaxy,
Phan Đình Phùng, Eris (dwarf planet), Peru national football team and Mozart in Italy.
Every engine fits the full snapshot. The query participates in corpus statistics
but its URL is excluded before taking the first five recommendations.

The runner redirects the loader's hard-coded `text_full.csv` read to the tracked
snapshot, caches repeated Porter stemming and shares the processed corpus.
It supplies the stored query text in place of the live scraper so every engine
receives identical input. It calls the repository's own `load_articles` and
`recommend` methods. No live Wikipedia requests are needed after setup.

TF-IDF and TF-PDF use cosine similarity. BM25 uses the repository defaults
(k1 = 1.5, b = 0.75). Compare ranks and shared URLs across engines. Raw BM25
scores have a different scale. Each overlap column counts shared top-five URLs
from 0 to 5 regardless of rank. Agreement alone cannot establish relevance or
accuracy. These five examples illustrate behavior on known articles.

## Observations from the 1,000-article snapshot at afef29b

| Query | TF-IDF & TF-PDF | TF-IDF & BM25 | TF-PDF & BM25 | All three |
| --- | ---: | ---: | ---: | ---: |
| Super Mario Galaxy | 2 | 1 | 0 | 0 |
| Phan Đình Phùng | 2 | 0 | 0 | 0 |
| Eris (dwarf planet) | 4 | 3 | 3 | 3 |
| Peru national football team | 1 | 0 | 0 | 0 |
| Mozart in Italy | 1 | 3 | 2 | 1 |

All three engines returned Kuiper belt, Ganymede and Titan for Eris. For
Phan Đình Phùng, TF-IDF placed Ngô Đình Cẩn third, but none of the first
choices focused on Vietnamese history. For Peru, both cosine methods ranked
the 2014 FIFA World Cup final first. BM25 included Beyoncé and Lady Gaga
in positions four and five. These cases illustrate topic drift even when
the first recommendation is plausible.
