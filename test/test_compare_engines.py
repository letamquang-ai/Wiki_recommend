"""Offline integration test for the same recommendation path as the full run."""
from unittest.mock import patch

import pandas as pd

from scripts import compare_engines as comparison


def test_three_engine_rankings(monkeypatch):
    monkeypatch.setattr(comparison, "CASES", [("Astronomy", "Moon")])
    words = ["moon star", "moon star", "star", "moon", "star light",
             "moon night", "green tree"]
    data = pd.DataFrame({
        "wikipedia_url": [comparison.PREFIX + name for name in
                          ("Moon", "Twin", "Star", "Orbit", "Light", "Night", "Tree")],
        "raw_text": words,
    })
    with patch("requests.sessions.Session.request", side_effect=AssertionError), patch.object(
        comparison.pd, "read_csv", return_value=data
    ):
        corpus = comparison.prepare()
        result = comparison.compare(corpus)

    assert len(result) == 15
    assert set(result.engine) == {"TF-IDF", "TF-PDF", "BM25"}
    for _, rows in result.groupby("engine"):
        assert rows["rank"].tolist() == [1, 2, 3, 4, 5]
        assert rows.url.iloc[0] == comparison.PREFIX + "Twin"
        assert comparison.PREFIX + "Moon" not in rows.url.values
        assert rows.score.is_monotonic_decreasing
