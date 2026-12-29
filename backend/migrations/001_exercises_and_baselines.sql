-- The exercise library. content is the same file the app has always used.
CREATE TABLE exercises (
    id         TEXT        NOT NULL,
    version    INTEGER     NOT NULL CHECK (version > 0),
    position   INTEGER,                -- order in the list; null when no longer offered
    content    JSONB       NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (id, version)
);

-- A coach's recorded reps. A version is never changed, only published or retired.
CREATE TABLE baselines (
    exercise     TEXT        NOT NULL,
    version      INTEGER     NOT NULL CHECK (version > 0),
    status       TEXT        NOT NULL DEFAULT 'draft' CHECK (status IN ('draft', 'published', 'retired')),
    record       JSONB       NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    published_at TIMESTAMPTZ,
    PRIMARY KEY (exercise, version)
);
CREATE UNIQUE INDEX one_published_baseline ON baselines (exercise) WHERE status = 'published';
