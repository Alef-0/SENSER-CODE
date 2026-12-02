# `sensor` Summary

Environmental sensor drivers for the ESP32-S3-CAM firmware.

## Files

- `bme280.h`: `Bme280Reading`, `init_bme280`, `bme280_ok`, `bme280_addr`, and `read_bme280`. Initializes `Adafruit_BME280` on `Wire` (I2C0, `GPIO 41` SDA, `GPIO 42` SCL by default; overridable with `BME_SDA`/`BME_SCL`), probes `0x76`/`0x77` to clear the first-transfer NACK, runs forced mode with x1 oversampling, counts `ctrl_meas == 0x00` power-glitch chip resets, and re-applies settings before each measurement.
