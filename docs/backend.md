# Backend

`server.py` serves the app's files and the API in `backend/`. The database is plain Postgres (Neon for now), so moving to another host means copying the data and changing `DATABASE_URL`.

## Setting up
1. Create a Postgres 16 or newer database, and put its address in `DATABASE_URL`.
2. Make up a passphrase of at least 20 characters, and put it in `ADMIN_PASSPHRASE`.
3. Start the server. It creates the tables and loads the exercise files by itself, every time it starts.

Neither setting belongs in the code. Changing the passphrase signs the admin out everywhere.

## How it works
- **Exercises** still come from `static/exercises/library/`. Change a file, raise its version, and the next start loads it. Older versions are kept.
- **Baselines** are added as drafts, and never changed. Publishing one retires the one before. Publishing an older version goes back to it.
- **Users** get published baselines without the coach's skeleton replay. Phones keep the last copy for offline use.
- **Without the database** the app uses its saved copy, then its own files and limits.
- **Changing the tables:** add the next numbered file to `backend/migrations/`. Never edit one that has been released.

## Tests
`TEST_DATABASE_URL=<an empty, throwaway database> python -m pytest tests/test_api.py`

The tests delete the tables in that database. Without the setting, the ones that need a database are skipped.
