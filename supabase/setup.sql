-- DIY RAG storage: pgvector table + a login that can only touch this schema.
-- It can share a Supabase project with other apps: everything lives in schema "diyrag".
--
-- Run once as the postgres admin user (Supabase -> Connect -> Session pooler):
--   psql "$SUPABASE_ADMIN_URL" -v rw_password="$DIYRAG_RW_PASSWORD" -f supabase/setup.sql
-- Safe to run again.

CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA extensions;
CREATE SCHEMA IF NOT EXISTS diyrag;

-- "vector" without a fixed size, so any embedding model works. Searches are always filtered
-- to one session (a few hundred chunks at most), so an exact scan is fast without an ANN index.
CREATE TABLE IF NOT EXISTS diyrag.chunks (
    id          uuid PRIMARY KEY,
    session_id  text        NOT NULL,
    document_id uuid        NOT NULL,
    filename    text        NOT NULL,
    chunk_index integer     NOT NULL,
    content     text        NOT NULL,
    embedding   extensions.vector NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS chunks_session_idx ON diyrag.chunks (session_id);
CREATE INDEX IF NOT EXISTS chunks_created_at_idx ON diyrag.chunks (created_at);

-- Not exposed through Supabase's REST API: only the backend reads it.
ALTER TABLE diyrag.chunks ENABLE ROW LEVEL SECURITY;

-- Backend login: read/write rows in diyrag.chunks, nothing else.
SELECT format('CREATE ROLE diyrag_rw LOGIN PASSWORD %L', :'rw_password')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'diyrag_rw')
\gexec

ALTER ROLE diyrag_rw WITH LOGIN PASSWORD :'rw_password';
GRANT USAGE ON SCHEMA diyrag, extensions TO diyrag_rw;
GRANT SELECT, INSERT, DELETE ON diyrag.chunks TO diyrag_rw;
-- RLS is on, so the role needs a policy (it is not the table owner).
DROP POLICY IF EXISTS diyrag_rw_all ON diyrag.chunks;
CREATE POLICY diyrag_rw_all ON diyrag.chunks FOR ALL TO diyrag_rw USING (true) WITH CHECK (true);

ALTER ROLE diyrag_rw SET statement_timeout = '30s';
ALTER ROLE diyrag_rw SET search_path = diyrag, extensions, public;
