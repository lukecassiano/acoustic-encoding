# CAMP: Cortical Acoustic–Musical Predictor

CAMP predicts how a listener's brain responds to music, from the audio alone.

**[Open CAMP in your browser](https://lukecassiano.github.io/acoustic-encoding/)** and play a
built-in example, search for a song, or use your own audio file. Your audio is not uploaded.

![One clip through the model: audio, features, regression weights, and predicted against measured fMRI](figures/paper/fig1_pipeline.png)

## How it works

1. Measure 68 features of the sound every 1.5 seconds: 60 acoustic (spectrum, timbre, brightness, pitch class, loudness) and 8 structural (rhythm, key, roughness, harmonic change).
2. Fit regression weights from those features to fMRI recordings of 5 people hearing 480 music clips.
3. Predict the response to 60 clips the model never saw, and compare with the measured one.

## What it found

- The model predicts responses in auditory cortex, in all five listeners.
- Musical structure does **not** explain a larger share outside primary auditory cortex, as first expected. The share is lower there in all five.
- Two numbers describing brightness reach 41% of the acoustic model's accuracy in Heschl's gyrus (primary) and 77% in the superior temporal gyrus.
- MERT, a music model that learned its own features, predicts about twice as well (11.7% of variance against 5.5%). CAMP's features have names, but they miss much of what can be predicted.

![Change from Heschl's gyrus to the superior temporal gyrus, per listener](figures/paper/fig3_shift.png)

Five listeners is few, accuracy is modest, and the feature comparisons are exploratory.

## The code

| Folder or file | What it does |
|---|---|
| `src/features.py` | audio to the 68 features |
| `src/encoding.py` | fits the model and scores it on held-out clips |
| `src/validate.py` | significance tests |
| `src/feature_split.py`, `src/feature_refit.py` | which features matter, and where |
| `src/mert_benchmark.py` | CAMP against MERT |
| `web/` | the website |
| `tests/` | tests |
| `docs/` | [how to rebuild everything](docs/rebuild.md), and the plans fixed before the [MERT](docs/mert-test-plan.md) and [emotion](docs/emotion-test-plan.md) tests |

## Credits

Data: [OpenNeuro ds003720](https://openneuro.org/datasets/ds003720) (Nakai, Koide-Majima and Nishimoto, 2022).
Audio: GTZAN (Tzanetakis and Cook, 2002). Regression: [himalaya](https://github.com/gallantlab/himalaya)
(Dupré la Tour et al., 2022). Comparison model: MERT (Li et al., 2024). The code was written with AI assistance.
