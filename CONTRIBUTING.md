# Contributing to `stat-learning-numpy`

## Coding & Verification Standards

1. **Pure NumPy Only**: `model.py` must depend only on `numpy` and the Python standard library (no `scipy`, `scikit-learn`, `torch`, or `pandas`).
2. **Deterministic Randomness**: Use a local `np.random.RandomState(seed)` instance instead of mutating global `np.random` state.
3. **Strict Zero-Warning Tests**: Every PR must pass:

```bash
python -W error::RuntimeWarning -m unittest discover -s tests -v
python scripts/build_site.py --out _site
```

## Adding a New Chapter

Create `chXX-model-name/` containing `model.py`, `demo.py`, `model.md`, and `fig/*.png`. The online atlas builder (`scripts/build_site.py`) and `run_demos.py` discover new chapters automatically.
