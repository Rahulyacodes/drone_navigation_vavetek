# Development progress

## Step 1 complete — 16 December 2026

- Created an isolated Python 3.14.10 environment and verified Fish activation.
- Added the navigation package, offline tests, setup instructions and ignore rules.
- Recorded the three direct dependencies in `requirements.txt`. All imports
  worked in the shared environment and `pip check` found no conflicts.
- All four tests passed with `python -m pytest -q`. The three sample routes
  match Case A's endpoints and their reported lengths agree within 0.01 m.
  The official schema accepts the example and rejects a copy with a failed
  altitude check.

The development shell could not resolve PyPI. Installation from the user's
terminal succeeded in the shared virtual environment. Tests run offline.

## Next

Load and validate scene files.
