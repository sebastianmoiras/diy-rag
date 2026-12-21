-- tabel chunk diy rag (pgvector) + role yang cuma bisa akses schema diyrag
-- jalanin sekali: psql "$SUPABASE_ADMIN_URL" -v rw_password="$DIYRAG_RW_PASSWORD" -f supabase/setup.sql

CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA extensions;
CREATE SCHEMA IF NOT EXISTS diyrag;

-- vector tanpa ukuran biar model apa aja bisa, chunk per session dikit jadi ga perlu index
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

-- ga dibuka ke REST API supabase
ALTER TABLE diyrag.chunks ENABLE ROW LEVEL SECURITY;

-- role backend: baca/tulis diyrag.chunks doang
SELECT format('CREATE ROLE diyrag_rw LOGIN PASSWORD %L', :'rw_password')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'diyrag_rw')
\gexec

ALTER ROLE diyrag_rw WITH LOGIN PASSWORD :'rw_password';
GRANT USAGE ON SCHEMA diyrag, extensions TO diyrag_rw;
GRANT SELECT, INSERT, DELETE ON diyrag.chunks TO diyrag_rw;
-- rls nyala, jadi butuh policy
DROP POLICY IF EXISTS diyrag_rw_all ON diyrag.chunks;
CREATE POLICY diyrag_rw_all ON diyrag.chunks FOR ALL TO diyrag_rw USING (true) WITH CHECK (true);

ALTER ROLE diyrag_rw SET statement_timeout = '30s';
ALTER ROLE diyrag_rw SET search_path = diyrag, extensions, public;
