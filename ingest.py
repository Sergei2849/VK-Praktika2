import hashlib
import io
import os
import re
from pathlib import Path

import psycopg
from docx import Document
from pypdf import PdfReader

from embeddings import Encoder, MODEL, REVISION, vector_literal


WINDOW = 800
OVERLAP = 120
PIPELINE = f"{MODEL}@{REVISION}:v2:{WINDOW}:{OVERLAP}"


def sections(path, content):
    if path.suffix.lower() == ".pdf":
        pages = PdfReader(io.BytesIO(content)).pages
        for number, page in enumerate(pages, 1):
            if path.name == "chekhov.pdf" and number <= 2:
                continue
            text = page.extract_text() or ""
            text = re.sub(r"(?m)^\s*\d+\s*$", "", text)
            text = re.sub(r"(?<=[А-Яа-яЁё])[ \t]*[-\u00ad][ \t]*\n[ \t]*(?=[а-яё])", "", text)
            if not text.strip():
                print(f"WARN {path.name}, PDF {number}: нет текста (OCR отсутствует)")
            yield f"PDF {number}", text
        return

    heading = "Введение"
    paragraphs = []
    for paragraph in Document(io.BytesIO(content)).paragraphs:
        if paragraph.style.name.startswith("Heading"):
            if paragraphs:
                yield heading, "\n".join(paragraphs)
            heading = paragraph.text
            paragraphs = []
        elif paragraph.text.strip():
            paragraphs.append(paragraph.text)
    if paragraphs:
        yield heading, "\n".join(paragraphs)


def chunks(text):
    text = " ".join(text.split())
    start = 0
    while start < len(text):
        end = min(start + WINDOW, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + WINDOW // 2, end + 1)
            if boundary >= 0:
                end = boundary
        yield text[start:end].strip()
        if end == len(text):
            break
        next_word = text.find(" ", end - OVERLAP, end)
        start = next_word + 1 if next_word >= 0 else end


def main():
    encoder = Encoder()
    paths = sorted(
        path for path in Path("data").iterdir()
        if path.is_file() and path.suffix.lower() in {".pdf", ".docx"}
    )
    if not paths:
        raise SystemExit("В data/ нет PDF и DOCX")
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as db:
        db.execute("SELECT pg_advisory_lock(21203)")
        for path in paths:
            content = path.read_bytes()
            digest = hashlib.sha256(PIPELINE.encode() + b"\0" + content).hexdigest()
            existing = db.execute(
                "SELECT fingerprint FROM documents WHERE path = %s", (path.name,)
            ).fetchone()
            if existing == (digest,):
                print(f"SKIP {path.name}: уже проиндексирован")
                continue
            rows = [(location, part) for location, text in sections(path, content) for part in chunks(text)]
            if not rows:
                raise ValueError(f"{path.name}: нет текста для загрузки")
            vectors = encoder.encode([body for _, body in rows], "passage")
            with db.transaction():
                db.execute("""
                    INSERT INTO documents (path, fingerprint) VALUES (%s, %s)
                    ON CONFLICT (path) DO UPDATE SET fingerprint = EXCLUDED.fingerprint
                """, (path.name, digest))
                db.execute("DELETE FROM chunks WHERE path = %s", (path.name,))
                with db.cursor() as cursor:
                    cursor.executemany("""
                        INSERT INTO chunks (path, ordinal, location, body, embedding)
                        VALUES (%s, %s, %s, %s, %s::vector)
                    """, [
                        (path.name, number, location, body, vector_literal(vector))
                        for number, ((location, body), vector) in enumerate(zip(rows, vectors, strict=True), 1)
                    ])
            print(f"INDEX {path.name}: {len(rows)} фрагментов")
        missing = sorted({path for path, in db.execute("SELECT path FROM documents")} - {p.name for p in paths})
        if missing:
            print("WARN файлы исчезли из папки и пока остаются в индексе:", ", ".join(missing))
        print(f"TOTAL: {db.execute('SELECT count(*) FROM chunks').fetchone()[0]} фрагментов в БД")


if __name__ == "__main__":
    main()
