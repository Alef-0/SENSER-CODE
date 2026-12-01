"""Send the board many requests of one kind. Logs its output after each failure and looks up crash addresses."""

from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import time

import cv2

from webcam_viewer import PROJECT_ROOT, BoardTileClient, InferConfig, encode_jpeg, letterbox_bgr, shrink_to_fit

ADDR2LINE = Path.home() / ".platformio/packages/toolchain-xtensa-esp-elf/bin/xtensa-esp32s3-elf-addr2line"
DEFAULT_ELF = PROJECT_ROOT / "firmware/.pio/build/esp32-s3-usb/firmware.elf"
DEFAULT_IMAGE = PROJECT_ROOT / "scut_head_samples/best/PartB_01170.jpg"
MODES = {
    "upload": "USB only: sends random bytes; the board checks their CRC, then rejects them without running the model",
    "tile": "USB and one model run: sends one raw tile ('R')",
    "jpeg": "what the app does: sends one JPEG for all passes ('F')",
}


class LoggingClient(BoardTileClient):
    """Board client that keeps the last bytes received, to show what the board printed before and after a failure."""

    max_retries = 0  # Retrying would hide the failures this script looks for.

    def __init__(self, port: str, timeout: float) -> None:
        super().__init__(port, timeout)
        self.received = bytearray()
        read = self.ser.read

        def logged_read(size: int = 1) -> bytes:
            data = read(size)
            self.received += data
            del self.received[:-4000]
            return data

        self.ser.read = logged_read  # readline() calls this too.

    def drain(self, seconds: float) -> str:
        """Keep reading for a while, then return everything kept so far."""
        self.ser.timeout = 0.2
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.ser.read(512)
        return self.received.decode("utf-8", errors="replace")


def connect(port: str, attempts: int = 20) -> LoggingClient:
    """Connect once the board answers, for example after it restarts."""
    for _ in range(attempts):
        client = None
        try:
            client = LoggingClient(port, timeout=3)
            if client.info().get("ok"):
                client.timeout = client.ser.timeout = 25  # Longer than the board's own 15 s timeout.
                return client
        except (OSError, RuntimeError, TimeoutError, ValueError):
            pass
        if client:
            client.close()
        time.sleep(0.5)
    raise RuntimeError(f"The board on {port} does not answer")


def decode_addresses(text: str, elf: Path) -> str:
    """Look up the function and source line of each code address in the board's output."""
    addrs = list(dict.fromkeys(re.findall(r"0x4[0-9a-fA-F]{7}", text)))
    if not addrs or not elf.exists() or not ADDR2LINE.exists():
        return ""
    cmd = [str(ADDR2LINE), "-pfiaC", "-e", str(elf), *addrs]
    return subprocess.run(cmd, capture_output=True, text=True, check=False).stdout


def make_request(mode: str, image: Path):
    """Return a function that sends one request of the given kind and raises an error if it fails."""
    cfg = InferConfig(conf=0.34, iou=0.55, trigger_conf=0.10)
    if mode == "upload":
        junk = os.urandom(320 * 320 * 3)  # Same size as a raw tile.
        hdr = struct.pack("<cfffBBI", b"F", cfg.conf, cfg.iou, cfg.trigger_conf, 4, 2, len(junk))

        def upload(client: LoggingClient) -> None:
            try:
                client._send_and_wait(hdr, junk)
            except RuntimeError as exc:
                if "jpeg_decode_failed" not in str(exc):  # Expected: the CRC was correct, but this is not a JPEG.
                    raise

        return upload

    frame = cv2.imread(str(image))
    if frame is None:
        raise ValueError(f"Could not read image: {image}")
    if mode == "tile":
        return lambda client: client.run_tile(
            cv2.cvtColor(letterbox_bgr(frame, client_imgsz(client))[0], cv2.COLOR_BGR2RGB), cfg.conf, cfg.iou, 2
        )
    jpeg = encode_jpeg(shrink_to_fit(frame, 1280 * 1024), 2 * 1024 * 1024)
    return lambda client: client.run_jpeg(jpeg, cfg)


def client_imgsz(client: LoggingClient) -> int:
    """Return the model's input size, asking the board only once per connection."""
    if not hasattr(client, "imgsz"):
        client.imgsz = int(client.info()["imgsz"])
    return client.imgsz


def run(port: str, mode: str, minutes: float, image: Path, elf: Path, log_dir: Path, send=None) -> tuple[int, int]:
    """Send requests until the time is up. Returns how many worked and how many failed."""
    log_dir.mkdir(parents=True, exist_ok=True)
    stem = log_dir / f"{datetime.now():%Y%m%d_%H%M%S}_{mode}"
    saved_elf = stem.with_suffix(".elf")
    if elf.exists():
        shutil.copy(elf, saved_elf)  # Kept so the addresses can still be looked up after a rebuild.
    send = send or make_request(mode, image)
    good = failed = 0
    start = last_report = time.monotonic()
    client = connect(port)
    with stem.with_suffix(".log").open("w", encoding="utf-8") as log:

        def report(text: str) -> None:
            print(text, flush=True)
            log.write(text + "\n")
            log.flush()

        report(f"{mode}: {MODES[mode]}\nLog: {log.name}")
        try:
            while time.monotonic() - start < minutes * 60:
                client.received.clear()
                try:
                    send(client)
                    good += 1
                except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
                    failed += 1
                    minute = (time.monotonic() - start) / 60
                    report(f"\nFAILURE {failed} at {minute:.1f} min, after {good} good requests: {exc}")
                    try:
                        output = client.drain(3.0)
                    except OSError as read_exc:
                        output = f"{client.received.decode('utf-8', errors='replace')}\n(port closed: {read_exc})"
                    report(f"--- board output\n{output}\n--- addresses\n{decode_addresses(output, saved_elf)}---")
                    client.close()
                    time.sleep(2)
                    client = connect(port)
                if time.monotonic() - last_report >= 60:
                    last_report = time.monotonic()
                    print(f"{(last_report - start) / 60:.0f} min: {good} good, {failed} failed", flush=True)
        except KeyboardInterrupt:
            report("Stopped early")
        finally:
            client.close()
            report(f"Result: {good} good, {failed} failed in {(time.monotonic() - start) / 60:.1f} min")
    return good, failed


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    modes = "; ".join(f"{name} = {text}" for name, text in MODES.items())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=MODES, help=modes)
    p.add_argument("--minutes", type=float, default=30, help="How long to run (default: 30).")
    p.add_argument("--port", default="/dev/ttyACM0", help="ESP32-S3 native USB CDC device.")
    p.add_argument("--image", type=Path, default=DEFAULT_IMAGE, help="Image for the tile and jpeg modes.")
    p.add_argument("--elf", type=Path, default=DEFAULT_ELF, help="ELF of the firmware on the board, for crash addresses.")
    p.add_argument("--log-dir", type=Path, default=PROJECT_ROOT / "runs/stress", help="Where to save the log and ELF.")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.port, args.mode, args.minutes, args.image, args.elf, args.log_dir)
