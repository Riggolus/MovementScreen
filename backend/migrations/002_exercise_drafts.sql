-- Exercises waiting for the coach's decision. Only approved ones are copied to exercises.
CREATE TABLE exercise_drafts (
    id         TEXT        PRIMARY KEY,
    position   INTEGER     NOT NULL,
    based_on   TEXT,                   -- the exercise its camera rules were copied from
    status     TEXT        NOT NULL DEFAULT 'draft' CHECK (status IN ('draft', 'approved', 'rejected')),
    edited     BOOLEAN     NOT NULL DEFAULT false, -- by the coach, so a new file no longer replaces it
    note       TEXT        NOT NULL DEFAULT '',
    content    JSONB       NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 'file' ones follow static/exercises/library. 'admin' ones were approved in the app.
ALTER TABLE exercises ADD COLUMN source TEXT NOT NULL DEFAULT 'file' CHECK (source IN ('file', 'admin'));
