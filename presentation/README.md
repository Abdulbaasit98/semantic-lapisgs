# Re-presentation slides (SALS, December 2026)

- `Defense_SALS_Abduganiev_v4.pptx` / `.pdf`: 25 slides in the SMN Lab template, with explanatory figures (older versions v2 and v3 had wrong "1.7–5× earlier" values and were removed; they stay in the git history).
- `build_deck.py`: builds the deck with python-pptx from the template in `assets/`, the formula images in `eq/` and the figures in `../figures/`.
- `formula_images.py`: renders the formula images (`eq/*.png`) with matplotlib.

```bash
python presentation/formula_images.py
python presentation/build_deck.py
```
- `explain_figures.py`: explanatory figures in `explain/` (vote, real object share per layer, send order, real truck delivery and quality curves, automatic choice of w).
