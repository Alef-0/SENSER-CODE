"""PlatformIO pre-script that injects build macros from the repository root .env file."""

from __future__ import annotations

import os
from pathlib import Path

Import("env")  # type: ignore[name-defined]  # noqa: F821

STRING_KEYS = (
    "WIFI_SSID",
    "WIFI_PASS",
    "PUBLISH_BASE_URL",
    "PUBLISHER_ID",
    "PUBLISHER_KEY",
    "WIFI_TEST_URL",
)
INT_KEYS = ("SENSOR_INTERVAL_MS", "CAMERA_INTERVAL_MS", "PUBLISH_INTERVAL_MS")


def _parse_dotenv(path: Path) -> dict[str, str]:
    """Parse KEY=VALUE pairs from a .env file without external dependencies."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            values[key] = val
    return values


def _defined_macro_names() -> set[str]:
    """Collect macro names already set in CPPDEFINES or PLATFORMIO_BUILD_FLAGS."""
    names: set[str] = set()
    for item in env.get("CPPDEFINES", []):  # type: ignore[name-defined]  # noqa: F821
        names.add(item[0] if isinstance(item, (list, tuple)) else str(item).split("=", 1)[0])
    for flag in str(os.environ.get("PLATFORMIO_BUILD_FLAGS", "")).split():
        if flag.startswith("-D"):
            names.add(flag[2:].split("=", 1)[0])
    return names


project_root = Path(env["PROJECT_DIR"]).resolve().parent  # type: ignore[name-defined]  # noqa: F821
dotenv_values = _parse_dotenv(project_root / ".env")
existing = _defined_macro_names()
defines: list[tuple[str, object]] = []

for key in STRING_KEYS:
    if key in existing:
        continue
    val = os.environ.get(key, dotenv_values.get(key))
    if val is not None:
        defines.append((key, env.StringifyMacro(val)))  # type: ignore[name-defined]  # noqa: F821

for key in INT_KEYS:
    if key in existing:
        continue
    raw_val = os.environ.get(key, dotenv_values.get(key))
    if raw_val:
        defines.append((key, int(raw_val)))

if defines:
    env.Append(CPPDEFINES=defines)  # type: ignore[name-defined]  # noqa: F821
