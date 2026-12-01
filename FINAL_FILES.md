# Final Files

Clean copy of the ESP32-S3 head counter, made on 2026-11-30 from uncommitted work on the `firmware-modules` branch. It has no git history. The folders match the original project, so the paths used by the code still work.

The other Markdown files are unchanged copies from the full project. They explain the training, tests and results, so they also mention scripts, datasets and other files that are not included here.

## Start Here

Flash the firmware and the final model, then open the live viewer. Run this from this folder:

```bash
python3 firmware/usb_viewer.py --flash-firmware --flash-model runs/detect/yolo11n_p3p4_head_320_rebal_e80/weights/best_split40.espdl
```

- The viewer needs `numpy`, `opencv-python`, `pyserial`, PlatformIO, and `esptool` from PlatformIO. It reads the thresholds from `thresholds.json`, next to the model.
- The simulator (`python3 -m esp32s3_sim`) also needs `PyYAML`. It needs `torch` and `ultralytics` for `.pt` models, and `onnxruntime` for `.onnx` models.
- The original project's `.venv` has `pyserial`. It is not included, so either install `pyserial` or create a new environment.

## What Is Included

| Path | Contents |
| :--- | :--- |
| `firmware/` | Firmware source and build settings, `usb_viewer.py`, and the Arduino library rebuild scripts |
| `esp32s3_sim/` | PC simulator. `train/common.py` also uses it |
| `train/common.py` | Shared helpers. It is not a training script, but **`usb_viewer.py` needs it to start** |
| `runs/detect/yolo11n_p3p4_head_320_rebal_e80/weights/` | Final model files (below) |
| `scut_head_samples/` | 10 best and 10 worst test images with labels and expected results. See its `SUMMARY.MD` |
| All other folders | Markdown files only |

| Model file | Use |
| :--- | :--- |
| **`best_split40.espdl`** | **The model on the board. Flash this one** |
| `best.espdl` | The same model before its large layers were split: same results, but slower |
| `best.pt` | Trained model. Needed for any future export, so keep it |
| `best_rawhead.onnx` | The file used to make the INT8 models |
| `thresholds.json` | Confidence 0.34, zoom trigger 0.10, NMS IoU 0.55 |

## What Was Left Out

- Training and test scripts, including `firmware/bench_board.py`. It benchmarks older models and needs the generated datasets. To run the sample images on the board, open them in `firmware/webcam_viewer.py`, which sends them with the `F` command.
- Full datasets, older models and their reports, pretrained models, result data, the speed-test patches, the presentation PDF, git history, `.gitignore`, `.venv` and build files.

Keep the original project until you are sure you need nothing else from it. If you use git in the new folder, do not copy the old `.gitignore` unchanged: its `runs/detect/*/` rule would ignore the final model.

## Arduino Library Rebuild

Since 2026-11-30, the firmware has used the rebuilt Arduino libraries, now copied to `firmware/arduino-libs-64k/esp32s3-libs`, and `core/cache_config.h` is gone. The original work folder is still needed for rebuilds, so keep `arduino-libs-64k/` where it is. See `firmware/arduino_libs/SUMMARY.MD`.

The script looks for `arduino-libs-64k/` next to the project folder. If the new project is somewhere else, give the existing folder so that nothing is downloaded again. For example, to check the finished libraries:

```bash
firmware/arduino_libs/rebuild_arduino_libs.sh --work-dir /media/alef/Everything/SEGCOM/arduino-libs-64k check
```

Keep `arduino-libs-64k/` at its current path, even after the build. The installed build tools can depend on that path.
