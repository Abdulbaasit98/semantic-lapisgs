# Re-presentation slides (SALS, December 2026)

- `Defense_SALS_Abduganiev_v2.pptx` / `.pdf`: 25 slides in the SMN Lab template.
- `build_deck.py`: builds the deck with python-pptx from the template in `assets/`, the formula images in `eq/` and the figures in `../figures/`.
- `formula_images.py`: renders the formula images (`eq/*.png`) with matplotlib.

```bash
python presentation/formula_images.py
python presentation/build_deck.py
```
