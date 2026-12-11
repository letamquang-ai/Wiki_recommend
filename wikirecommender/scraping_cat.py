import random
import re
from time import sleep
from typing import Tuple
from urllib.parse import quote, urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup
from tqdm.auto import tqdm

WIKI_BASE_URL = "https://en.wikipedia.org"
API_URL = f"{WIKI_BASE_URL}/w/api.php"
HEADERS = {"User-Agent": "wiki-recommender/1.0 (noeruchangd@gmail.com)"}


def _title_to_url(title_or_href: str) -> str:
    """Convert a Wikipedia article title or /wiki/... path into a full URL."""
    if title_or_href.startswith("http"):
        return title_or_href
    if title_or_href.startswith("/wiki/"):
        return urljoin(WIKI_BASE_URL, title_or_href)
    slug = quote(title_or_href.replace(" ", "_"), safe="/():,-'")
    return f"{WIKI_BASE_URL}/wiki/{slug}"


def wikipedia_scrapper_single_page(url: str) -> Tuple[str, str]:
    """Scrape a single Wikipedia URL and return (text, canonical_url)."""
    with requests.Session() as session:
        session.headers.update(HEADERS)
        response = session.get(url, timeout=30)
        response.raise_for_status()

    parsed = BeautifulSoup(response.text, "html.parser")
    canonical_tag = parsed.find("link", rel="canonical")
    resolved_link = canonical_tag["href"] if canonical_tag and canonical_tag.get("href") else url

    body_content = parsed.find("div", id="mw-content-text")
    if body_content is None:
        raise ValueError(f"Could not find <div id='mw-content-text'> in the page: {url}")

    return body_content.get_text(" ", strip=True), resolved_link


def get_category_members(category: str = "Category:Featured_articles") -> list[str]:
    """Fetch all main-namespace article titles in a Wikipedia category."""
    article_titles = []
    continue_param = ""

    with requests.Session() as session:
        session.headers.update(HEADERS)
        while True:
            params = {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": category,
                "cmlimit": 500,
                "format": "json",
            }
            if continue_param:
                params["cmcontinue"] = continue_param

            resp = session.get(API_URL, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()

            members = data.get("query", {}).get("categorymembers", [])
            article_titles.extend(page["title"] for page in members if page.get("ns") == 0)

            if "continue" not in data:
                break
            continue_param = data["continue"]["cmcontinue"]

    return article_titles


def wikipedia_scrapper(
    article_list: list,
    page_count: int = 20,
    *,
    verbose: bool = True,
    min_sleep_time: float = 0.25,
    max_sleep_time: float = 0.5,
) -> pd.DataFrame:
    """Scrape Wikipedia articles and return a DataFrame."""
    target_count = max(0, page_count)
    result = []
    queue = [_title_to_url(item) for item in reversed(article_list)]
    visited = set()

    with requests.Session() as session, tqdm(
        total=target_count, desc="Scraping articles", disable=(not verbose)
    ) as pbar:
        session.headers.update(HEADERS)

        while len(result) < target_count and queue:
            current_link = queue.pop()
            if current_link in visited:
                continue

            response = session.get(current_link, timeout=30)
            if response.status_code == 404:
                if verbose:
                    tqdm.write(f"Skipping 404: {current_link}")
                visited.add(current_link)
                continue
            response.raise_for_status()

            parsed = BeautifulSoup(response.text, "html.parser")
            canonical_tag = parsed.find("link", rel="canonical")
            resolved_link = (
                canonical_tag["href"] if canonical_tag and canonical_tag.get("href") else current_link
            )

            visited.add(current_link)
            if resolved_link in visited and resolved_link != current_link:
                continue
            visited.add(resolved_link)

            body_content = parsed.find("div", id="mw-content-text")
            if body_content is None:
                continue

            links = body_content.find_all("a", href=re.compile(r"^/wiki/"))
            for link in reversed(links):
                href = link.get("href", "")
                if ":" not in href and not href.startswith("/wiki/Main_Page"):
                    next_url = _title_to_url(href)
                    if next_url not in visited:
                        queue.append(next_url)

            if "List_of" not in resolved_link:
                result.append({
                    "wikipedia_url": resolved_link,
                    "raw_text": body_content.get_text(" ", strip=True),
                })
                pbar.update(1)

            if len(result) < target_count and queue:
                sleep((max_sleep_time - min_sleep_time) * random.random() + min_sleep_time)

    return pd.DataFrame(result)