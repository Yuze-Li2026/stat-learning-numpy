## Summary
Describe the algorithm improvement, fix, or new chapter.

## Verification Checklist
- [ ] Pure NumPy + stdlib only in `model.py`
- [ ] `python -W error::RuntimeWarning -m unittest discover -s tests -v` passes
- [ ] `python scripts/build_site.py --out _site` builds cleanly
- [ ] No `__pycache__` or `.pyc` files committed
