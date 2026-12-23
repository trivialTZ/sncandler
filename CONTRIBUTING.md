# Working on sncandler

Reports of wrong numbers are the most useful contribution. Give the object or the input, what you got and what you expected.

## A change

1. Add a test with it. For a bug fix, check that the test fails on the old code.
2. Run both checks (about 1.5 minutes):
   ```bash
   pip install -e ".[plots,archive,bounds,dev]"
   pytest -q -n 4 --dist loadfile
   ruff check src/
   ```
   Tests never use the network. Those that need templates are skipped until you run `sncandler data --sed --get`.
3. Add a line to `CHANGELOG.md` under *Unreleased*. A new module also needs a row in `docs/modules.md`.

## What belongs here

- Local paths, credentials and unreleased data never go in. They belong in `~/.config/sncandler`.
- A new pitfall is one row in `src/sncandler/data/traps.tsv`, under an existing topic, with its evidence.
- Data from others go in only with a licence that allows it, and with a row in `THIRD_PARTY.md`. Otherwise fetch them from their source, as `sedgrids.py` does. "Free to download" is not a licence to pass on.
- New dependencies are optional extras, imported inside the function that needs them.
- Never start worker processes with `fork` in a program that has threads. Use `multiprocessing.get_context("spawn")`.

## Pages and pictures

- The README is one page: what the tool does, in pictures. Everything longer goes to `docs/`.
- Every picture of data comes from a script in `examples/`, from public data or data marked SYNTHETIC. Never retouch one. Run the script again when the tool changes: `python examples/NAME.py`.
- Draw with `sncandler._style`, once for light pages and once for dark ones. Keep a still picture below 300 KB and all of `assets/` below 12 MB.
- `tests/test_release.py` checks links, pictures, counts and versions.

## Versions

The version rises when results can change, because saved host batches are reused only within one version. An analysis that must stay reproducible should install a tag: `pip install "git+https://github.com/trivialTZ/sncandler.git@vX.Y.Z"`.

## CI

Python 3.10 runs with the oldest supported numpy and pandas; the newest Python runs with the newest ones. The weekly run catches breakage from new releases before an analysis does. If a job reaches the time limit, treat it as a bug in the code and look for the hanging test in the log.
