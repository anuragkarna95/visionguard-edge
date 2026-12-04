# VisionGuard Edge — Site Acceptance Test (SAT) Protocol Template

| Step | Acceptance Criterion | Target | Pass / Fail |
| --- | --- | --- | --- |
| SAT-01 | Fixed camera & LED ring light mounted; RTSP stream stable | >= 15 FPS | [ ] |
| SAT-02 | Shadow Mode 48-hour parallel run vs human QA | >= 95% agreement | [ ] |
| SAT-03 | PLC Coil `0x01` physical rejector pulse verification | < 10 ms trigger | [ ] |
| SAT-04 | Kill Switch physical/HMI test blocks all mutations | 100% blocked | [ ] |
| SAT-05 | Offline `verify_po_bundle.py` checksum verification | 100% match | [ ] |
