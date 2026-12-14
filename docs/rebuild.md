# Rebuild everything

Tested with Python 3.13 on Windows 11. `python -m pip install -r requirements.txt`, then
`python -m pytest tests/test_features.py tests/test_feature_split.py tests/test_mert.py` runs
on synthetic data.

The full rebuild needs about 45 GB of fMRI data, the GTZAN audio, and 2 to 3 hours of computing
per listener. Data and results go in `data/`, which is not in this repository.

1. Download the fMRI data: `aws s3 sync --no-sign-request s3://openneuro.org/ds003720 data/ds003720`
2. Put the [GTZAN](https://huggingface.co/datasets/marsyas/gtzan) audio at
   `data/gtzan/genres/<genre>/<genre>.<track>.wav`
3. Measure the features: `python -m src.features --sub 001` (once, for all listeners)
4. For each listener, 001 to 005:
   ```
   python -m src.preprocess --sub 001 --stage all --workers 3
   python -m src.encoding --sub 001 --stage 2
   python -m src.validate --sub 001
   ```
5. Compare regions: `python -m src.feature_split`, then `python -m src.feature_refit`
6. Compare with MERT. Its features need PyTorch, in a separate environment, and download 378 MB
   of weights (CC-BY-NC-4.0). The last command takes about 2 hours in the main environment.
   ```
   python -m venv .venv-mert
   .venv-mert/Scripts/python -m pip install -r requirements-mert.txt
   .venv-mert/Scripts/python -m src.mert_features
   python -m src.mert_benchmark
   ```
7. Draw the figures: `python -m src.paper_figures`, then `python -m src.paper_brains`
8. Build the website for each listener: `python -m src.export_web --sub 001`, then
   `python -m src.build_site` (writes `dist/site/`) or `python -m src.serve_web` (runs it locally)

The emotion-rating test also needs the DEAM and PMEmo datasets; see the notes at the top of
`src/deam.py`, `src/pmemo.py` and `src/perception/run.py`.

Commit ids quoted in `emotion-test-plan.md` changed when this repository's history was cleaned up;
dates and contents did not:

| Quoted | Now |
|---|---|
| `9bd4311` | `e884989` |
| `a1e8342` | `f62f6a9` |
| `0c2ae77` | `6c2e215` |
| `758b24e` | `4a960cc` |
