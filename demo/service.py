"""Local Wikipedia reader and recommendation service."""
from collections import OrderedDict
from pathlib import Path
from urllib.parse import quote, unquote, urlparse
import os
import threading

import numpy as np
import csv
from array import array
from sklearn.preprocessing import normalize
import requests
from bs4 import BeautifulSoup
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]


class DemoError(Exception):
    def __init__(self, code, message, status=400):
        self.code, self.message, self.status = code, message, status


def canonical(value):
    parsed = urlparse(value)
    if (parsed.scheme != "https" or parsed.netloc != "en.wikipedia.org"
            or not parsed.path.startswith("/wiki/")):
        raise DemoError("invalid_input", "Use an English Wikipedia article URL.")
    title = unquote(parsed.path[6:]).replace("_", " ").strip()
    if not title or title.split(":")[0].lower() in {"special", "file", "category", "wikipedia", "template", "help", "talk", "user", "portal", "module"} or len(title) > 300:
        raise DemoError("invalid_input", "Choose a regular Wikipedia article.")
    return "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"), safe="()'-")


def probabilities(scores, temperature):
    if not np.isfinite(temperature) or not 0 <= temperature <= 1:
        raise DemoError("invalid_input", "Temperature must be between 0 and 1.", 422)
    span = np.ptp(scores)
    z = (scores - scores.min()) / span if span else np.zeros(len(scores))
    weights = np.exp((z - z.max()) / (0.05 + 0.95 * temperature))
    return weights / weights.sum()


class TextIndex(dict):
    """Index CSV byte offsets so the reader only loads the requested article."""

    def __init__(self, path):
        self.path = path
        csv.field_size_limit(16_000_000)
        with path.open("rb") as source:
            lines = (line.decode("utf-8-sig") for line in source)
            reader = csv.reader(lines)
            header = next(reader)
            self.column = header.index("raw_text")
            key = header.index("wikipedia_url")
            start = source.tell()
            for row in reader:
                end = source.tell()
                url = canonical(row[key])
                if url in self or not row[self.column].strip():
                    raise ValueError(f"Duplicate or empty article: {url}")
                self[url] = (start, end - start)
                start = end

    def __getitem__(self, url):
        offset, size = super().__getitem__(url)
        with self.path.open("rb") as source:
            source.seek(offset)
            text = source.read(size).decode("utf-8")
        return next(csv.reader([text]))[self.column]


def read_model(path):
    # A dense copy of the full matrix would take over 1.4 GiB.
    data, indices, offsets = array("f"), array("i"), [0]
    urls = []
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        terms = next(reader)[1:]
        idf = np.asarray(next(reader)[1:], dtype=float)
        if len(idf) != len(terms) or not np.isfinite(idf).all():
            raise ValueError("Invalid IDF row")
        for row in reader:
            url = canonical(row[0])
            values = np.asarray(row[1:], dtype=np.float32)
            if len(values) != len(terms) or not np.isfinite(values).all():
                raise ValueError(f"Invalid model row for {url}")
            nz = np.flatnonzero(values)
            data.frombytes(values[nz].tobytes())
            indices.frombytes(nz.astype(np.int32).tobytes())
            offsets.append(len(data))
            urls.append(url)
    matrix = csr_matrix((np.asarray(data), np.asarray(indices), offsets),
                        shape=(len(urls), len(terms)))
    return urls, normalize(matrix, copy=False), terms, idf


class Service:
    def __init__(self):
        self.error = None
        self.cache = OrderedDict()
        self.lock = threading.Lock()
        base = ROOT / "wikirecommender"
        full = any((base / f"{name}_full.csv").exists() for name in ("tfidf", "text"))
        suffix = "full" if full else "data"
        model_path = Path(os.getenv("WIKI_MODEL_PATH", base / f"tfidf_{suffix}.csv"))
        text_path = Path(os.getenv("WIKI_TEXT_PATH", base / f"text_{suffix}.csv"))
        self.text = TextIndex(text_path)
        self.urls, self.matrix, terms, idf = read_model(model_path)
        self.index = {u: i for i, u in enumerate(self.urls)}
        self.vectorizer = TfidfVectorizer(vocabulary=terms)
        self.vectorizer.idf_ = idf
        if not self.urls or len(self.index) != len(self.urls) or set(self.urls) != set(self.text):
            raise ValueError("Text and model URL sets must match and be unique")

    def article(self, value):
        value = value.strip()
        url = canonical(value if "://" in value else
                        "https://en.wikipedia.org/wiki/" + quote(value.replace(" ", "_"), safe="()'-"))
        if url in self.text:
            return self.result(url, self.text[url], "dataset")
        with self.lock:
            cached = self.cache.get(url)
        if cached:
            return cached
        try:
            # Inspect each redirect before making the following request.
            for _ in range(5):
                response = requests.get(url, timeout=(5, 15), allow_redirects=False,
                                        stream=True, headers={"User-Agent": "WikiNext/1.0 (educational demo)"})
                if response.is_redirect:
                    from urllib.parse import urljoin
                    url = canonical(urljoin(url, response.headers["Location"]))
                    response.close()
                    continue
                if response.status_code == 404:
                    raise DemoError("article_not_found", "That article could not be found.", 404)
                response.raise_for_status()
                chunks, total = [], 0
                for chunk in response.iter_content(65536):
                    total += len(chunk)
                    if total > 8_000_000:
                        raise DemoError("fetch_failed", "The article is too large for this demo.", 502)
                    chunks.append(chunk)
                response.close()
                break
            else:
                raise DemoError("fetch_failed", "Too many redirects.", 502)
            soup = BeautifulSoup(b"".join(chunks), "html.parser")
            if soup.select_one("#disambigbox"):
                raise DemoError("invalid_input", "Choose a specific article instead of a disambiguation page.")
            body = soup.find(id="mw-content-text")
            if body is None:
                raise DemoError("fetch_failed", "Wikipedia did not return readable article content.", 502)
            link = soup.find("link", rel="canonical")
            if link:
                url = canonical(link["href"])
            text = body.get_text("\n", strip=True)
            result = self.result(url, text, "wikipedia")
            with self.lock:
                self.cache[url] = result
                while len(self.cache) > 128:
                    self.cache.popitem(last=False)
            return result
        except requests.RequestException as exc:
            raise DemoError("fetch_failed", "Wikipedia is unavailable. Try an article from the dataset.", 502) from exc

    @staticmethod
    def result(url, text, source):
        return {"url": url, "title": unquote(url.split("/wiki/")[1]).replace("_", " "),
                "text": text, "source": source}

    def next(self, history, temperature, method):
        if method != "tfidf":
            raise DemoError("invalid_input", "Select an available recommendation method.")
        history = list(dict.fromkeys(canonical(u) for u in history))
        if not history:
            raise DemoError("invalid_input", "Open an article before choosing Next.")
        vectors = []
        for url in history[-5:]:
            if url in self.index:
                vectors.append(self.matrix[self.index[url]])
            else:
                from wikirecommender.processing import stemmer
                article = self.article(url)
                vectors.append(self.vectorizer.transform([" ".join(stemmer(article["text"]))]))
        scores = np.mean([(self.matrix @ v.T).toarray().ravel() for v in vectors], axis=0)
        candidates = [i for i, u in enumerate(self.urls) if u not in history]
        if not candidates:
            raise DemoError("no_candidates", "All candidate articles have been read.")
        candidates.sort(key=lambda i: (-scores[i], self.urls[i]))
        if scores[candidates[0]] <= 0:
            raise DemoError("no_signal", "No useful content match. Open another article.")
        if temperature == 0:
            selected = candidates[0]
        else:
            pool = candidates[:min(len(candidates), 10 + round(90 * temperature))]
            selected = int(np.random.default_rng().choice(pool, p=probabilities(scores[pool], temperature)))
        url = self.urls[selected]
        return {"article": self.result(url, self.text[url], "dataset"),
                "recommendation": {"score": float(scores[selected]), "method": method,
                                   "temperature": temperature, "candidate_count": len(candidates)}}
