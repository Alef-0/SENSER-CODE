# `pipeline` Summary

Processes one full frame: overview pass, zoom passes and merging. `C` uses up to 4 zoom passes; `F` uses up to 10, or as many as needed with unlimited zooms.

## Files

- `pipeline.h`: `run_frame` (`FrameRequest` in, `FrameResult` out) calls `detect_window` for the overview and each zoom window. With overlap on and `CAMERA_CONTINUOUS=1`, it normally starts the next capture during the last inference. If zoom is enabled but the scene does not need it, capture starts after the overview pass.
- `pipeline.h` also has `run_jpeg`, used by `F`. It runs the same steps (`detect_jpeg`) on a given JPEG, without using the camera.
- `tiling.h` has two zoom planners, chosen by `FrameRequest::proportional_zoom`. Both use `find_zoom_heads` (picks the heads to zoom in on and splits them at a wide empty aisle), `cluster_roi` and `split_roi`.
  - `compute_guided_roi_windows` (`C`): the original planner, which the thresholds and benchmarks were measured with. `cover_cluster` covers each group using `choose_grid`.
  - `plan_proportional_windows` (`F`): the number and shape of the tiles depend on the region's size (`choose_proportional_grid`). Keep it in sync with `plan_zoom_windows` in `webcam_viewer.py`. In 20,000 random scenes, 9 had a different layout, each exactly on a size or rounding limit. The rest matched, with rounding differences of up to 2 px.
- `tiling.h` also contains `unletterbox_boxes`, `filter_seam_fragments` and `merge_boxes_nms_ios`. Plain C++20 with no ESP dependencies, so it also compiles on a PC. `run_scut_espdl.py` copies the `C` planner in Python; keep the two in sync.
