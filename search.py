"""Search project descriptions. No network or filesystem discovery."""
import argparse
from collections import Counter
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import sys
import unicodedata


def read_catalog(path):
    records = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(records, list) or not records:
        raise ValueError("expected a non-empty JSON array")
    ids = set()
    for i, row in enumerate(records, 1):
        if not isinstance(row, dict) or set(row) != {"id", "title", "description"}:
            raise ValueError(f"row {i} needs id, title and description only")
        if any(not isinstance(s, str) or not s.strip() for s in row.values()):
            raise ValueError(f"row {i} has an empty or invalid field")
        if row["id"] in ids:
            raise ValueError(f"duplicate ID on row {i}")
        ids.add(row["id"])
    return records


def terms(text):
    """Chinese character unigrams and bigrams, plus whole Latin words."""
    out = Counter()
    text = unicodedata.normalize("NFKC", text).casefold()
    for word in re.findall(r"[\u3400-\u9fff]+|[a-z0-9]+", text):
        if word[0].isascii():
            out[word] += 1
        else:
            out.update(word)
            out.update(word[i:i+2] for i in range(len(word) - 1))
    return out


def unit_vector(text):
    counts = terms(text)
    length = math.sqrt(sum(count * count for count in counts.values()))
    return {token: count / length for token, count in counts.items()}


class Finder:
    def __init__(self, records, model_dir=None):
        self.records = records
        texts = [r["title"] + "。" + r["description"] for r in records]
        self.model = None
        if model_dir is None:
            self.vectors = [unit_vector(text) for text in texts]
        else:
            from semantic import Model, np
            self.model = Model(model_dir)
            self.vectors = np.stack([self.model.embed(s) for s in texts])

    @lru_cache(maxsize=80)
    def _scores(self, query):
        if self.model is not None:
            return tuple(float(x) for x in self.vectors @ self.model.embed(query))
        q = unit_vector(query)
        return tuple(sum(value * v.get(term, 0) for term, value in q.items())
                     for v in self.vectors)

    def rank(self, query, limit=3):
        query = query.strip()
        if not query or limit < 1:
            raise ValueError("enter a non-empty query and positive result limit")
        scores = self._scores(query)
        order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
        return [dict(self.records[i], score=round(scores[i], 5))
                for i in order if self.model is not None or scores[i] > 0][:limit]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queries", nargs="+", help="one or more quoted queries")
    parser.add_argument("--catalog", type=Path, default=Path(__file__).with_name("examples.json"))
    parser.add_argument("--model", type=Path, help="local bge-small-zh-v1.5 directory")
    parser.add_argument("-k", type=int, default=3)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        finder = Finder(read_catalog(args.catalog), args.model)
        mode = "bge" if args.model else "lexical"
        matches = [dict(query=q, results=finder.rank(q, args.k)) for q in args.queries]
    except ImportError:
        parser.error("install the optional dependencies from requirements.txt")
    except (OSError, ValueError, KeyError, IndexError, RuntimeError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(dict(mode=mode, matches=matches), ensure_ascii=False, indent=2))
    else:
        for item in matches:
            print(f"[{mode}] {item['query']}")
            for row in item["results"]:
                print(f"  {row['score']:.4f}  {row['id']:<12} {row['title']}")
            if not item["results"]:
                print("  No matching terms.")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
