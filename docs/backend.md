# Backend

`server.py` serves the app's files and the API in `backend/`. The database is plain Postgres (Neon for now), so moving to another host means copying the data and changing `DATABASE_URL`.

## Setting up
1. Create a Postgres 16 or newer database, and put its address in `DATABASE_URL`.
2. Make up a passphrase of at least 20 characters, and put it in `ADMIN_PASSPHRASE`.
3. Start the server. It creates the tables and loads the exercise files by itself, every time it starts.

Neither setting belongs in the code. Changing the passphrase signs the admin out everywhere.

## How it works
- **Exercises** still come from `static/exercises/library/`. Change a file, raise its version, and the next start loads it. Older versions are kept.
- **Drafts** are exercises waiting for the admin, in `backend/drafts/`. They are never sent to users. Approving one copies it into the library, and taking it back hides it again. An edit or decision made in the app is kept when the files change. A draft removed from the files is deleted at the next start, unless it was edited, decided on or has a note.
- **Approved drafts** can be opened from the exercise list, but "My plan" doesn't choose them yet, as its rules were made for the exercises in the files.
- **Baselines** are added as drafts, and never changed. Publishing one retires the one before. Publishing an older version goes back to it.
- **Users** get published baselines without the coach's skeleton replay. Phones keep the last copy for offline use.
- **Without the database** the app uses its saved copy, then its own files and limits.
- **Changing the tables:** add the next numbered file to `backend/migrations/`. Never edit one that has been released.

## Adding a batch of drafts
1. Copy `scripts/drafts/batch-01.mjs` to `batch-02.mjs` and write the exercises. `like` copies the camera rules of an exercise in the library. `figure.mjs` draws the demos. Use `parent` instead for a variation of the same movement (see `exercise-structure.md`).
2. Run `node scripts/drafts/build.mjs batch-02`. It refuses anything the app can't use.
3. After the next start, they are under **Check new exercises** on the admin's home screen.

## The coach's notes
Every new exercise has **Your notes**, where the admin writes what should change. A draft with a note waiting moves out of "To check". Notes are never sent to users.

1. `python -m backend.notes` lists the ones waiting. It uses `DATABASE_URL`.
2. Change the exercise in `scripts/drafts`, build the batch, and deploy. **One marked "edited in the app" doesn't follow the files**, so change it in the app instead.
3. `python -m backend.notes answer 12 "What was changed"` puts the answer under the note, and the draft goes back to "To check".

## Tests
`TEST_DATABASE_URL=<an empty, throwaway database> python -m pytest tests/test_api.py`

The tests delete the tables in that database. Without the setting, the ones that need a database are skipped.
