# vdxpy

**Python implementation of [VDXP](https://github.com/blackocean-tech/vdxp) (Visual Data eXchange Protocol) — sends files one way as an HDMI video signal.**

[![License](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](LICENSE)

vdxpy encodes files as visual cell patterns on screen, captures them via HDMI + USB capture device, and decodes them on the receiving side. No network connection or USB drive is needed. Compare SHA-256 values after each transfer to confirm the result.

![VDXP Overview](vdxp.png)

```
[Sender PC] → Screen displays cell pattern → HDMI output →
  → [USB Capture Device] → USB →
  [Receiver PC] → Decode → File restored → Compare SHA-256
```

---

## Quick Start (~100 KB/s)

### Requirements

- Python 3.10+
- USB HDMI capture device (tested: [USB-CVHDUVC2](https://www.sanwa.co.jp/product/syohin?code=USB-CVHDUVC2), ~¥15,000)
- Two PCs (or one PC with HDMI loopback)

### Install

```bash
pip install -r requirements.txt
```

### Send a file

Connect the sender's HDMI output to the capture device, and set the display mode to "Extend".

```bash
# On sender PC (repeats the pattern until you press ESC)
python src/sender.py secret.pdf --profile cvhduvc2 --screen 1 --loop

# On receiver PC (captures via USB device)
python src/receiver.py --profile cvhduvc2 --device 0 --output received.pdf
```

`--screen` is the display number (0 = primary) and `--device` is the capture device number. Change them to match your PC.

### Verify

The receiver does not check the whole file, so compare the hashes yourself. Do not use the file if they differ or if the receiver reports missing frames.

```bash
# Linux / Git Bash: run on each PC
sha256sum secret.pdf      # sender
sha256sum received.pdf    # receiver
```

```powershell
# Windows PowerShell: run on each PC
Get-FileHash -Algorithm SHA256 secret.pdf      # sender
Get-FileHash -Algorithm SHA256 received.pdf    # receiver
```

---

## How It Works

vdxpy encodes data as visual cell patterns displayed on screen:

1. **Sender** splits file into chunks, applies Reed-Solomon error correction, and renders each chunk as a grid of colored/grayscale cells on the HDMI output
2. **Capture device** digitizes the HDMI signal via USB
3. **Receiver** decodes cell values, corrects errors via RS, and reassembles the file

### Key Innovations

- **BGR Cube Vertex 8-Color Palette** — Maximizes chroma distance to survive MJPEG compression artifacts
- **Y-only Grayscale (Y16/Y32/Y64)** — Eliminates chroma subsampling interference entirely
- **Fingerprint Skip** — Identifies duplicate frames in ~0.1ms using 32-cell hash
- **3-Stage Decode Filter** — Fingerprint → Header-only → Full decode, minimizing CPU load
- **Profile System** — Profiles optimized for different capture devices and environments

---

## Limitations

- **Only the video data flows one way.** VDXP itself sends nothing from the receiver back to the sender. HDMI, however, also carries control signals such as DDC and CEC that allow communication in the other direction, and USB is bidirectional. VDXP does not block them, so this setup does not provide hardware-enforced one-way isolation.
- **Not a certified security product.** VDXP is not a certified data diode and is not a drop-in replacement for one. If you connect separated networks or systems, follow your organization's security policy.
- **No automatic end-to-end check.** The receiver does not compare file hashes. Compare SHA-256 values yourself after each transfer.

---

## Performance

| Configuration | Throughput | Hardware |
|--------------|-----------|----------|
| Free (MJPEG, 8-color, cs8) | ~100 KB/s | CVHDUVC2 or compatible USB2.0 MJPEG capture |
| With Accelerated Engine (YUY2, Y32, cs1) | ~15,000 KB/s | USB3.0 YUY2 device + Accel Engine |

These are reference values, not guaranteed. Both were measured with a single PC acting as sender and receiver, using a 1.45 MB file for the free version and a 50 MB file for the Accelerated Engine.

---

## Build Your Own Profile

Have different hardware? Use the diagnostic tools to optimize. Run them from the repository root:

```bash
# Windows PowerShell: $env:PYTHONPATH = "src"
export PYTHONPATH=src

# Measure color margins and ECC utilization on your device
python tools/diagnose.py --profile cvhduvc2 --device 0 --num-frames 30

# Capture a single frame for visual inspection
python tools/snap_frame.py --profile cvhduvc2 --device 0

# Probe actual color distribution from your capture device
python tools/probe_colors.py --profile cvhduvc2 --device 0
```

See the Tuning Guide (included with Accelerated Engine) for detailed optimization instructions.

---

## Comparison with Alternatives

| Solution | Throughput | Cost | Type |
|----------|-----------|------|------|
| **vdxpy + Accel** | **15.1 MB/s** | Contact us | Software + USB capture |
| **vdxpy (Free)** | **100 KB/s** | **Free + device** | OSS + USB capture |
| libcimbar | 106 KB/s | Free | Camera-based OSS |
| TGXf | ~4 KB/s | Free | QR-code stream |
| Fiber optic data diode | 1--100 Gbps | $5,000--$100,000+ | Dedicated hardware |

The vdxpy figures are the reference values above. Data diodes enforce one-way transfer in hardware and vdxpy does not, so the two are not equivalent. See [Limitations](#limitations).

---

## Use Cases

- **Factory and inspection equipment** — Export logs or measurement data from a PC that is not on a network
- **Lab equipment** — Copy measurement results without a USB drive
- **Evaluation** — Try one-way file transfer with general-purpose hardware

Use it only for data and systems you are authorized to handle.

---

## Accelerated Engine

The optional Accelerated Engine reached about 150x the throughput of the free version in our measurements (with USB3.0 YUY2 hardware) through:

- Custom Cython Reed-Solomon decoder (Berlekamp-Massey + Chien + Forney)
- OpenMP parallel block decoding (up to 90.5x faster than creedsolo in our decoding benchmark)
- Optimized cell sampling with zero-copy memory access

The Accelerated Engine is available for purchase bundled with a verified USB capture device (Japan only).
Contact us for details: **contact@blackocean.tech**

---

## Feedback

Bug reports and feature requests are welcome via [Issues](https://github.com/blackocean-tech/vdxpy/issues). Pull requests are not actively reviewed at this time.

---

## License

MIT License. See [LICENSE](LICENSE) for details.

