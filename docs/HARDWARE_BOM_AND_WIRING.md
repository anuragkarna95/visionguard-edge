# VisionGuard Edge — Hardware BOM & Industrial Wiring Specification

## Recommended Edge Bill of Materials (Per Line)
| Component | Specification | Est. Cost |
| --- | --- | --- |
| Edge IPC | Intel Core Ultra NUC / Jetson Orin Nano (16 GB RAM, NVMe) | \$650 |
| Optical Camera | 2MP–5MP GigE / RTSP Global-Shutter Industrial Camera | \$220 |
| Illumination | 24V Constant-Current LED Ring / Bar Light | \$65 |
| PLC Interface | Ethernet Modbus TCP (`PLC_MODE=MODBUS_TCP`) or CH340 USB 1-ch Relay (`PLC_MODE=USB_SERIAL`) | \$15–\$120 |
| Acoustic Sensor | 16 kHz Contact MEMS / Piezo Microphone on Bearing Housing | \$45 |

## PLC Coil Wiring (`Coil 0x01`)
- **Default Mode:** `OPERATION_MODE=SHADOW`, `PLC_MODE=SIMULATED` (zero risk to live line during commissioning).
- **Production Mode:** Wire Relay NO/COM across 24V DC pneumatic solenoid rejector; set `PLC_PULSE_MS=50` and `PLC_COOLDOWN_MS>=500`.
