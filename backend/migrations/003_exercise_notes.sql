-- What the coach wants changed about a draft, and what was done about it.
CREATE TABLE exercise_notes (
    id          BIGINT      GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    exercise    TEXT        NOT NULL REFERENCES exercise_drafts (id),
    body        TEXT        NOT NULL,
    answer      TEXT,                  -- null while it's waiting
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    answered_at TIMESTAMPTZ
);
CREATE INDEX exercise_notes_of ON exercise_notes (exercise);
