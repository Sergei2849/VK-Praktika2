import json
import os
from pathlib import Path

import psycopg
from psycopg.rows import dict_row

from embeddings import Encoder
from search import MODES, search


def main():
    cases = json.loads(Path("questions.json").read_text())
    if not cases:
        raise SystemExit("Разметка пуста")
    encoder = Encoder()
    with psycopg.connect(os.environ["DATABASE_URL"], row_factory=dict_row) as db:
        indexed = {(row["path"], row["location"]) for row in db.execute(
            "SELECT DISTINCT path, location FROM chunks"
        )}
        expected = {tuple(source) for case in cases for source in case["sources"]}
        missing = expected - indexed
        if missing:
            names = ", ".join(f"{path} | {location}" for path, location in sorted(missing))
            raise SystemExit(f"В индексе отсутствуют эталонные адреса: {names}. Проверь data/ и запусти ingest.py.")
        print(f"Запросов с эталоном: {len(cases)}. Совпадение по паре файл/страница или раздел.")
        for mode in MODES:
            ranks = []
            for case in cases:
                expected = {tuple(source) for source in case["sources"]}
                rows = search(db, encoder, case["question"], mode)
                rank = next((
                    number for number, row in enumerate(rows, 1)
                    if (row["path"], row["location"]) in expected
                ), 0)
                ranks.append(rank)
                if not rank:
                    actual = ", ".join(dict.fromkeys(row["location"] for row in rows)) or "пусто"
                    print(f'  {mode} MISS {case["question"]} | выдача: {actual}')
            hit = sum(rank > 0 for rank in ranks) / len(cases)
            mrr = sum(1 / rank for rank in ranks if rank) / len(cases)
            print(f"{mode:6} Hit@5={hit:.3f} MRR@5={mrr:.3f} ranks={ranks}")


if __name__ == "__main__":
    main()
