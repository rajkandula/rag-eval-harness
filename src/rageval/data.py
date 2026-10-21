"""Download and load the BEIR SciFact benchmark: 5,183 abstracts, 300 labeled test queries."""

from __future__ import annotations

import csv
import io
import json
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

SCIFACT_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"


@dataclass
class Dataset:
    doc_ids: list[str]
    titles: list[str]
    docs: list[str]  # title + abstract, aligned with doc_ids
    queries: dict[str, str]  # query id -> text, test split only
    qrels: dict[str, dict[str, int]]  # query id -> {doc id: relevance}


def download(data_dir: Path = DATA_DIR) -> Path:
    target = data_dir / "scifact"
    if (target / "corpus.jsonl").exists():
        return target
    data_dir.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(SCIFACT_URL, timeout=60) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        zf.extractall(data_dir)
    return target


def load(data_dir: Path = DATA_DIR) -> Dataset:
    root = download(data_dir)

    doc_ids, titles, docs = [], [], []
    with open(root / "corpus.jsonl") as f:
        for line in f:
            row = json.loads(line)
            doc_ids.append(row["_id"])
            titles.append(row["title"])
            docs.append(f"{row['title']} {row['text']}".strip())

    qrels: dict[str, dict[str, int]] = {}
    with open(root / "qrels" / "test.tsv") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qrels.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])

    queries = {}
    with open(root / "queries.jsonl") as f:
        for line in f:
            row = json.loads(line)
            if row["_id"] in qrels:
                queries[row["_id"]] = row["text"]

    return Dataset(doc_ids, titles, docs, queries, qrels)
