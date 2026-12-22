# Repository instructions

- Run commands from the repository root. Start the frontend with `python scripts/serve.py --demo`. It serves the source in `scripts/viewer/` with the synthetic fixture in `demo_data/viewer/`.
- Keep the bundled fixture synthetic. Keep credentials, downloaded datasets, trained weights, annotation exports, and generated research layers in local ignored paths. Check the staged file list before committing.
- Follow [the reproduction guide](docs/reproduction.md) when working on training or evaluation. Preserve the geographic holdout and keep Baltic reference areas in training only. Keep changes to model settings, label definitions, or evaluation metrics explicit.
- Preserve the separation between valid observations, cloud masking, and water clarity. Keep synthetic change tests and production predictions distinct from field observations.
- For frontend changes, exercise month switching, meadow selection and the health panel. Check browser errors and the server’s `/api/health` and `/api/stats` endpoints. For Python changes, run `python -m compileall -q scripts label_app`. For JavaScript changes, run `node --check` on changed standalone scripts.
- Update the relevant setup guide when adding a dependency, changing a CLI, or changing the shape or location of generated data.
