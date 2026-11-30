CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
    path text PRIMARY KEY,
    fingerprint text NOT NULL
);

CREATE TABLE chunks (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    path text NOT NULL REFERENCES documents(path) ON DELETE CASCADE,
    ordinal integer NOT NULL,
    location text NOT NULL,
    body text NOT NULL,
    embedding vector(384) NOT NULL,
    fts tsvector GENERATED ALWAYS AS (to_tsvector('russian', body)) STORED,
    UNIQUE (path, ordinal)
);

CREATE INDEX chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX chunks_fts_gin ON chunks USING gin (fts);
