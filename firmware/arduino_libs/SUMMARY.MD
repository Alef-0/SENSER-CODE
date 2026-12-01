# `arduino_libs` Summary

Tools to rebuild the ESP32-S3 Arduino libraries with a 64 KB data cache and 64-byte lines. This is the supported replacement for the old `core/cache_config.h`, which changed the cache while the firmware was running.

**Status (2026-11-30): in use and tested on the board.** `platformio.ini` uses the copy in `firmware/arduino-libs-64k/esp32s3-libs` through a relative path. That copy is not in git. A successful build replaces it, and `install` copies an existing finished package there without rebuilding. The scripts need the stock 3.3.12 package in `~/.platformio`. Without the copy, the firmware build stops, unless PlatformIO has a saved link to another copy.

- **Other projects keep the stock libraries.** PlatformIO adds one link file, `framework-arduinoespressif32-esp32s3-libs.pio-link`, to its packages folder. The package version ends in `-dcache64`, which ranks below the stock version and does not match `~3.3.12`. Do not use `+dcache64`: PlatformIO treats it as a tie with the stock version.
- **Checked on the board:** 64-byte cache lines, no heap block in `0x3FCF0000`–`0x3FCF7FFF`, camera PSRAM DMA off, and a heap that passes its integrity check after a five-pass frame. ESP-IDF's startup code sets 64 KB (checked in the firmware).
- **Same results:** with only the libraries changed, all 18 fixed-tile replies were identical and the median tile time was 555.5 ms (555.4 ms before). Free SRAM is 544 bytes higher. Multi-hour stability, INT16 models and live accuracy are not tested.
- **To go back:** `arduino-libs-64k/rollback-firmware/` has the previous bootloader, partition table and firmware (offsets `0x0`, `0x8000` and `0x10000`). `FinalFiles.zip` in the original project has the matching source. It does not include `webcam_viewer.py` or the `F` command.

## Why all the libraries are rebuilt

Replacing only the stock package's `qio_opi/` files is not safe. With a 64 KB cache, `0x3FCF0000`–`0x3FCF7FFF` becomes cache memory, so the heap must not use it. That is decided in `libheap.a`, which is not in `qio_opi/`. ESP-IDF's startup code sets the cache size before the app starts.

## Usage

Run from the project root:

```bash
firmware/arduino_libs/rebuild_arduino_libs.sh
```

By default it works in `arduino-libs-64k/`, next to the project folder, because ESP-IDF cannot build in a path that contains spaces. It needs 25 GB free. The script does not change `~/.platformio`. After the checks pass, it copies the package to `arduino-libs-64k/esp32s3-libs` in the work folder, so a failed rebuild does not break the firmware build.

Expected download: about 0.5 GB of tools, 0.3 GB of components, the ESP-IDF, Arduino and TinyUSB sources (about 0.4 GB unpacked), up to 3.1 GB of ESP-IDF submodules (less without their history), and some Python packages. A rerun with `ccache` took 6 min 12 s; a first build takes longer.

## Source versions

- The ESP-IDF, lib-builder, Arduino, TinyUSB and component versions come from the stock package's `versions.txt`. Without pinning, newer versions would be chosen (for example ESP-DL 3.3.15 instead of 3.3.11).
- `versions.txt` has no commit for `esp32-camera`. The script uses `3fb41a99`, the last one on `master` before the stock package was built. This is very likely the right commit, but it is not confirmed.

## Files

- `rebuild_arduino_libs.sh`: `fetch` downloads exact commits and tools, `build` builds the libraries, bootloader and `qio_opi` variant, `check` checks the finished package, and `all` (default) fetches and builds. The result is only for `qio_opi` boards and has no ESP-SR model image.
- `compile_libs.sh`: Runs only the `build` step once everything has been downloaded. It saves `compile.log` in the work folder, reuses compiled files from `ccache`, and won't start if another `compile_libs.sh` is running.
- `check_libs.py`: `pin` sets component versions to match the stock package, `versions` checks them, `order` (`restore_order`) restores the stock order of `flags/includes` and `flags/ld_libs` if only the order changed (pinning components can do this), and `package` (`check_package`) fails if any library name, build flag or `qio_opi` setting differs from stock, except for the cache settings. It does not compare the library code.
