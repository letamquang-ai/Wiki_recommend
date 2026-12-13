import numpy as np
import pytest
from scipy.sparse import csr_matrix
from fastapi.testclient import TestClient
from demo.service import Service, canonical, probabilities, DemoError
from demo.app import app


def test_title_normalization_and_host_validation():
    assert canonical("https://en.wikipedia.org/wiki/Second%20Crusade#History").endswith("/Second_Crusade")
    assert canonical("https://en.wikipedia.org/wiki/Star_Trek:_Voyager").endswith("Star_Trek%3A_Voyager")
    with pytest.raises(DemoError):
        canonical("https://en.wikipedia.org.evil.com/wiki/Test")


def test_temperature_distribution():
    scores = np.array([1., .5, 0.])
    cold = probabilities(scores, .01)
    hot = probabilities(scores, 1)
    assert cold[0] > hot[0]
    assert hot.sum() == pytest.approx(1)
    assert np.allclose(probabilities(np.ones(3), 1), [1/3]*3)
    for value in [-1, 2, float("nan")]:
        with pytest.raises(DemoError):
            probabilities(scores, value)


def test_history_average_and_exclusion():
    s = Service.__new__(Service)
    s.urls = ["https://en.wikipedia.org/wiki/" + x for x in ["A","B","C","D"]]
    s.index = {u:i for i,u in enumerate(s.urls)}
    s.matrix = csr_matrix([[1.,0],[0,1],[.8,.6],[1,0]])
    s.text = {u:"Article" for u in s.urls}
    result = s.next(s.urls[:2], 0, "tfidf")
    assert result["article"]["url"] == s.urls[2]
    assert result["recommendation"]["score"] == pytest.approx(.7)
    with pytest.raises(DemoError, match="All candidate"):
        s.next(s.urls, 0, "tfidf")


def test_real_dataset_api(monkeypatch):
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["ready"] and health["article_count"] >= 1000
        first = client.get("/api/examples").json()[0]["url"]
        def offline(*args, **kwargs):
            raise AssertionError("Dataset browsing should work without network")
        monkeypatch.setattr("demo.service.requests.get", offline)
        assert client.post("/api/article", json={"input":first}).status_code == 200
        history = [first]
        for _ in range(10):
            response = client.post("/api/next",json={"history":history, "temperature":0})
            assert response.status_code == 200
            url = response.json()["article"]["url"]
            assert url not in history
            history.append(url)
        assert client.post("/api/next",json={"history":history,"temperature":2}).status_code == 422

def test_full_format_and_text_offsets(tmp_path, monkeypatch):
    import csv

    urls = ["https://en.wikipedia.org/wiki/" + name for name in ("A", "B", "C")]
    text = tmp_path / "text_full.csv"
    model = tmp_path / "tfidf_full.csv"
    with text.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["wikipedia_url", "raw_text"])
        writer.writerows(zip(urls, ['A, "first"\nline two', "Café", "Third"]))
    with model.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerows([["", "one", "two"], ["idf", 1, 1],
                          [urls[2], 0, 1], [urls[0], 1, 0], [urls[1], 3, 4]])
    monkeypatch.setenv("WIKI_MODEL_PATH", str(model))
    monkeypatch.setenv("WIKI_TEXT_PATH", str(text))
    service = Service()
    assert service.article("A")["text"] == 'A, "first"\nline two'
    result = service.next([urls[0]], 0, "tfidf")
    assert result["article"]["text"] == "Café"
    assert result["recommendation"]["score"] == pytest.approx(.6)
    with text.open("a", encoding="utf-8") as handle:
        handle.write("https://en.wikipedia.org/wiki/D,Extra\n")
    with pytest.raises(ValueError, match="URL sets"):
        Service()
