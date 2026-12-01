"""Pin component versions for the Arduino library rebuild and compare the result with the stock package."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import re
import shutil
import sys

import yaml

CAMERA = "espressif__esp32-camera"  # Comes from git, so the stock package records no version for it.
EXPECTED = {"CONFIG_ESP32S3_DATA_CACHE_SIZE": "0x10000", "CONFIG_ESP32S3_DATA_CACHE_LINE_SIZE": "64"}
CACHE_KEY = re.compile(r"CONFIG_ESP32S3_DATA_CACHE_(16KB|32KB|64KB|SIZE|LINE_(16B|32B|64B|SIZE))$")
BUILD_KEYS = {"CONFIG_ARDUINO_IDF_COMMIT", "CONFIG_ARDUINO_IDF_BRANCH"}  # Describe the git checkout, not settings.


def stock_versions(stock: Path) -> dict[str, str]:
    """Return {namespace__name: version} for the stock package's managed components."""
    pairs = (line.partition(":") for line in (stock / "versions.txt").read_text().splitlines())
    return {name.strip(): version.strip() for name, _, version in pairs if "__" in name}


def version_mismatches(builder: Path, stock: Path) -> dict[str, tuple[str, str | None]]:
    """Return {component: (selected, stock)} for each selected component that differs from stock."""
    wanted, result = stock_versions(stock), {}
    for manifest in sorted((builder / "managed_components").glob("*/idf_component.yml")):
        name = manifest.parent.name
        version = str(yaml.safe_load(manifest.read_text()).get("version", ""))
        if name != CAMERA and wanted.get(name) != version:
            result[name] = (version, wanted.get(name))
    return result


def pin(builder: Path, stock: Path, camera: str) -> None:
    """Pin the camera commit and any component whose version differs from stock."""
    path = builder / "main/idf_component.yml"
    manifest = yaml.safe_load(path.read_text())
    deps = manifest["dependencies"]
    deps["espressif/esp32-camera"]["version"] = camera
    for name, (version, wanted) in version_mismatches(builder, stock).items():
        if not wanted:
            continue  # Not in the stock package; the versions check reports it.
        key = name.replace("__", "/", 1)
        entry = deps.get(key, {})
        deps[key] = {**(entry if isinstance(entry, dict) else {}), "version": f"=={wanted}"}
        print(f"Pinned {key}: {version} -> {wanted}")
    path.write_text(yaml.safe_dump(manifest, sort_keys=False))


def check_versions(builder: Path, stock: Path) -> list[str]:
    """Return every component that is missing or does not match the stock package."""
    if not (builder / "managed_components").is_dir():
        return ["No managed_components folder: ESP-IDF did not select any components"]
    errors = [f"{n}: selected {v}, stock has {w}" for n, (v, w) in version_mismatches(builder, stock).items()]
    used = {p.name for p in (builder / "managed_components").iterdir() if p.is_dir()}
    unused = sorted(set(stock_versions(stock)) - used)
    if unused:
        print("Listed in versions.txt but not selected (the package check compares the built libraries):", ", ".join(unused))
    return errors


def read_settings(path: Path) -> dict[str, str]:
    """Return the CONFIG_ values from a sdkconfig.h file."""
    return dict(re.findall(r"^#define (CONFIG_\w+) ?(.*)$", path.read_text(), re.M))


def restore_order(package: Path, stock: Path) -> None:
    """Use the stock order for includes and ld_libs if their entries match exactly.

    Pinning components can change the order. Any other difference is left for check_package to report.
    """
    for name in ("includes", "ld_libs"):
        ours, theirs = (root / "flags" / name for root in (package, stock))
        new, old = ours.read_text().split(), theirs.read_text().split()
        if new != old and Counter(new) == Counter(old):
            shutil.copyfile(theirs, ours)
            print(f"Restored the stock order of flags/{name} ({len(old)} entries)")


def check_package(package: Path, stock: Path) -> list[str]:
    """Return every difference from the stock package other than the cache settings."""
    required = ["package.json", "flags/ld_libs", "ld/memory.ld", "bin/bootloader_qio_80m.elf",
                "qio_opi/sections.ld", "qio_opi/include/sdkconfig.h", "lib/libheap.a"]
    errors = [f"Missing file: {f}" for f in required if not (package / f).is_file()]
    if errors:
        return errors
    for folder in ("lib", "qio_opi"):
        ours, theirs = ({p.name for p in (root / folder).glob("*.a")} for root in (package, stock))
        errors += [f"{folder}: missing {n}" for n in sorted(theirs - ours)]
        errors += [f"{folder}: unexpected {n}" for n in sorted(ours - theirs)]
    for name in ("c_flags", "cpp_flags", "S_flags", "defines", "includes", "ld_flags", "ld_libs", "ld_scripts"):
        ours, theirs = ((root / "flags" / name).read_text().split() for root in (package, stock))
        if ours != theirs:
            errors.append(f"flags/{name} differs from stock")
    ours, theirs = (read_settings(root / "qio_opi/include/sdkconfig.h") for root in (package, stock))
    errors += [f"{k} is {ours.get(k)}, expected {v}" for k, v in EXPECTED.items() if ours.get(k) != v]
    for key in sorted((ours.keys() | theirs.keys()) - BUILD_KEYS):
        if ours.get(key) != theirs.get(key):
            print(f"Changed setting: {key}: {theirs.get(key)} -> {ours.get(key)}")
            if not CACHE_KEY.match(key):
                errors.append(f"Unexpected setting change: {key}")
    return errors


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name, text in (("pin", "Pin component versions."), ("versions", "Check the selected component versions."),
                       ("order", "Restore the stock order of includes and libraries."),
                       ("package", "Check the finished package.")):
        s = sub.add_parser(name, help=text)
        s.add_argument("--stock", type=Path, required=True, help="Installed PlatformIO libraries package.")
        if name in ("order", "package"):
            s.add_argument("--package", type=Path, required=True, help="Rebuilt libraries package.")
        else:
            s.add_argument("--builder", type=Path, required=True, help="lib-builder folder.")
        if name == "pin":
            s.add_argument("--camera", required=True, help="esp32-camera commit.")
    return p.parse_args()


def main() -> None:
    """Run the chosen command and exit with an error if a check fails."""
    args = parse_args()
    if args.command == "pin":
        pin(args.builder, args.stock, args.camera)
        return
    if args.command == "order":
        restore_order(args.package, args.stock)
        return
    errors = check_versions(args.builder, args.stock) if args.command == "versions" else check_package(args.package, args.stock)
    if errors:
        sys.exit("Check failed:\n  " + "\n  ".join(errors))
    print(f"{args.command} check passed")


if __name__ == "__main__":
    main()
