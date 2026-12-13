"""Render one slide-ready PNG per query and method from rankings.csv."""
import argparse
from itertools import combinations
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

COLORS = {"TF-IDF": "#08675d", "TF-PDF": "#394aa1", "BM25": "#a4431c"}
INK = "#162c40"
MUTED = "#506478"


def font(size, bold):
    for name in (("arialbd.ttf", "DejaVuSans-Bold.ttf") if bold
                 else ("arial.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    raise RuntimeError("Install Arial or DejaVu Sans to render the tables")


def render(group, case, count, target):
    row = group.iloc[0]
    color = COLORS[row.engine]
    image = Image.new("RGB", (1600, 900), "white")
    draw = ImageDraw.Draw(image)

    def label(x, y, value, size, fill=INK, bold=False, right=False, width=1100):
        face = font(size, bold)
        while draw.textlength(value, font=face) > width:
            size -= 1
            face = font(size, bold)
        draw.text((x, y), value, font=face, fill=fill, anchor="rm" if right else "lm")

    draw.rectangle((0, 0, 1600, 12), fill=color)
    label(76, 73, f"QUERY  {case:02}   /   {row.topic.upper()}", 27, color, True)
    label(74, 155, row.query, 64, bold=True)
    draw.rounded_rectangle((1240, 78, 1524, 178), radius=18, fill=color)
    draw.text((1382, 128), row.engine, font=font(48, True), anchor="mm", fill="white")
    draw.rectangle((76, 228, 1524, 304), fill=INK)
    label(104, 266, "RANK", 24, "white", True)
    label(248, 266, "RECOMMENDED ARTICLE", 24, "white", True)
    metric = "BM25 SCORE" if row.engine == "BM25" else "COSINE SIMILARITY"
    label(1486, 266, metric, 24, "white", True, True)
    for item in group.itertuples():
        y = 304 + (item.rank - 1) * 96
        if item.rank % 2:
            draw.rectangle((76, y, 1524, y + 96), fill="#f0f5f8")
        label(116, y + 48, f"{item.rank:02}", 34, color, True)
        title = item.url.split("/wiki/", 1)[1].replace("_", " ")
        label(248, y + 48, title, 37, bold=item.rank == 1, width=965)
        label(1486, y + 48, f"{item.score:.4f}", 36, color, True, True)
    label(76, 843, f"Wikipedia   /   {count:,} articles   /   Query excluded", 26, MUTED)
    label(1524, 843, "Compare ranks across methods", 26, MUTED, right=True)
    image.save(target)


def generate(folder, count):
    data = pd.read_csv(folder / "rankings.csv", float_precision="round_trip")
    if data.shape[0] != 75 or data["query"].nunique() != 5:
        raise ValueError("Expected five queries and 75 recommendations")
    comparisons = []
    for case, (title, rows) in enumerate(data.groupby("query", sort=False), 1):
        sets = {}
        for index, method in enumerate(COLORS, 1):
            group = rows[rows.engine == method]
            if group["rank"].tolist() != [1, 2, 3, 4, 5]:
                raise ValueError(f"Incomplete ranking for {title} / {method}")
            sets[method] = set(group.url)
            render(group, case, count, folder / f"{case:02}-{index}-{method}.png")
        overlap = [len(sets[a] & sets[b]) for a, b in combinations(COLORS, 2)]
        comparisons.append([title, *overlap, len(set.intersection(*sets.values()))])
    columns = ["query", "TF-IDF & TF-PDF", "TF-IDF & BM25", "TF-PDF & BM25", "all three"]
    pd.DataFrame(comparisons, columns=columns).to_csv(folder / "overlap.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("comparison"))
    args = parser.parse_args()
    path = Path(__file__).resolve().parents[1] / "wikirecommender/text_data.csv"
    generate(args.folder, len(pd.read_csv(path, usecols=["wikipedia_url"])))
