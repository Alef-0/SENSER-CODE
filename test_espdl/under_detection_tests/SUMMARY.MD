# `under_detection_tests` Summary

Visual diagnostics for the 20 worst SCUT-HEAD under-detection cases, showing labeled ground-truth heads alongside all 5 zoom/grid test modes (`BOARD max4`, `GUIDED UNLIM`, `GRID 3x3`, `GRID 4x4`, `GRID 2x2+4x4`) with dashed cyan zoom ROI boundaries (`Z1..Zk`).

## Files

- `render_under_detection.py`: Generates 2x3 6-panel comparison JPEGs (`render_panel`, `draw_dashed_rect`, `run_mode`).
- `images/`: Rendered 6-panel `*_all_tests.jpg` comparison JPEGs for the top-20 worst under-detection images.
