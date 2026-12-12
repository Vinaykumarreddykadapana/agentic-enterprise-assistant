-- Tables for the separate enterprise_memory database.
-- Applied by: python -m memory.setup

CREATE TABLE IF NOT EXISTS app_users (
    user_id TEXT PRIMARY KEY,
    password_hash TEXT NOT NULL,
    is_reviewer BOOLEAN NOT NULL DEFAULT FALSE,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS conversation_threads (
    thread_id UUID PRIMARY KEY,
    user_id TEXT NOT NULL,
    title TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_threads_user
ON conversation_threads (user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS conversation_messages (
    message_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    thread_id UUID NOT NULL
        REFERENCES conversation_threads ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_messages_thread
ON conversation_messages (thread_id, message_id);

-- One question asked in a thread.

CREATE TABLE IF NOT EXISTS workflow_runs (
    run_id UUID PRIMARY KEY,
    thread_id UUID NOT NULL
        REFERENCES conversation_threads ON DELETE CASCADE,
    user_id TEXT NOT NULL,
    question TEXT NOT NULL,
    idempotency_key TEXT,
    status TEXT NOT NULL DEFAULT 'queued' CHECK (status IN (
        'queued', 'running', 'awaiting_approval',
        'completed', 'rejected', 'unsupported', 'failed'
    )),
    result JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (user_id, idempotency_key)
);

-- A thread can have only one unfinished run.

CREATE UNIQUE INDEX IF NOT EXISTS idx_one_open_run
ON workflow_runs (thread_id)
WHERE status IN ('queued', 'running', 'awaiting_approval');

CREATE TABLE IF NOT EXISTS approvals (
    request_id UUID PRIMARY KEY,
    run_id UUID NOT NULL UNIQUE
        REFERENCES workflow_runs ON DELETE CASCADE,
    digest CHAR(64) NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'approved', 'rejected')),
    decided_by TEXT,
    reason TEXT,
    files JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    decided_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS user_memories (
    memory_id UUID PRIMARY KEY,
    user_id TEXT NOT NULL,
    content TEXT NOT NULL,
    embedding VECTOR(384) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (user_id, content)
);

-- Identifiers and outcomes only: no questions, reports or
-- passwords. The application role can add and read rows but
-- cannot change or delete them.

CREATE TABLE IF NOT EXISTS audit_logs (
    audit_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    occurred_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    outcome TEXT NOT NULL,
    thread_id UUID,
    run_id UUID,
    request_id UUID,
    detail TEXT
);
