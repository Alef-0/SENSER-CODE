# `model` Summary

Model loading, input preparation and output decoding.

Supports models with a square `1×N×N×3` INT8 input and channel-last INT8 or INT16 outputs, with one scale per tensor. All exported models in `runs/` use this format. Unsupported inputs and unsupported types or scales on box/class outputs are rejected with a specific error, and so are grids that are not square or do not divide the input size evenly, and scales missing their box or class output. Channel-first outputs are ignored, so loading fails if no box/class output is found.

## Files

- `model.h`: `load_partition_model`, box/class/optional-keypoint output matching (`match_heads`, `HeadPair`, `model_has_keypoints`), memory info (`ModelInfo`), `run_model`, and `model_error` (`nullptr` only after every load check passes).
- `preprocess.h`: `init_input` checks the input and builds the pixel lookup tables (8-bit for `R`, 5-bit and 6-bit for RGB565). `model_imgsz` and `model_input` describe the input. For `R`, a tile is received straight into the model input (`input_bytes`, `input_size`), and `quantize_input` converts it there. `letterbox_rgb565_to_input` (`C`) resizes one window, using `sample_axis` to choose source pixels, and writes gray only to the padding.
- `postprocess.h`: `decode_heads` (box decoding with `decode_side`, optional 5-keypoint face decoding when `head.kpt` is present, then per-tile NMS).
