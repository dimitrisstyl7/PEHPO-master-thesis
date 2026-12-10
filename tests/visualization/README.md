# Visualization Tests

[⬅ Back to main README](../../README.md#readme-files)

This directory contains standard-library `unittest` coverage for figures generated
from synthetic `HistoryRecorder` data. Tests do not run the genetic algorithm or
fitness evaluations.

Run this category from the repository root with:

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests/visualization
```

## Test modules

### `test_plots.py`

Tests `visualization.plots` output and edge cases:

| Test                                                          | Purpose                                                                           |
|---------------------------------------------------------------|-----------------------------------------------------------------------------------|
| `test_save_all_writes_png_and_pdf_for_every_figure`           | Verifies all three figures are written as non-empty PNG and PDF files.            |
| `test_single_generation_history_renders_without_stall_marker` | Verifies Fig A has two panels, runtime/worker legend, and no false stall marker.  |
| `test_hyperparameter_evolution_shows_eta_c_after_genes`       | Verifies Fig B plots `eta_c` in the first panel after the gene panels.            |
| `test_scatter_deduplicates_repeated_elites_by_id`             | Verifies Fig C deduplicates repeated elite IDs and uses a log axis for `lr`.      |
| `test_scatter_displays_best_individual_from_all_generations`  | Verifies Fig C shows the best individual's fitness and hyperparameters.           |
| `test_scatter_summary_uses_spare_panel`                       | Verifies the summary uses the spare panel when five genes are plotted.            |
| `test_log_scales_are_configured_by_caller`                    | Verifies gene scales default to linear and do not depend on model-specific names. |

The shared fixture uses an integer `units` gene and a positive floating-point `lr`
gene, covering both ordinary and logarithmic parameter axes.
