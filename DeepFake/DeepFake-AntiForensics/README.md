# DeepFake Anti-Forensics Tool

A web-based forensic tool that detects anti-forensic techniques used to conceal or manipulate deepfake media.

## What Is This?

This is a **hackathon demo** that demonstrates detection of anti-forensic techniques in images. It uses **rule-based analysis** (no ML training) to identify common manipulation indicators.

## Features

- **Upload Images** (JPG, PNG, BMP, WebP)
- **Compute SHA-256 Forensic Hash**
- **Extract EXIF Metadata**
- **Detect 4 Anti-Forensic Techniques:**
  - Metadata Stripping
  - Compression Artifacts
  - Resizing/Resampling
  - Noise Smoothing/Blurring
- **Weighted Correlation Scoring**
- **Generate PDF Forensic Report**

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

## How It Works

1. **Upload** an image file
2. **Hash** - SHA-256 computed for integrity
3. **Extract** - EXIF metadata analyzed
4. **Detect** - 4 anti-forensic techniques checked:
   - **Metadata Stripping**: Checks for missing EXIF data
   - **Compression Artifacts**: Analyzes JPEG blocking patterns
   - **Resizing**: FFT analysis for interpolation patterns
   - **Noise/Blur**: Laplacian variance for smoothing detection
5. **Correlate** - Weighted scoring combines all findings
6. **Report** - PDF generated with full findings

## Output

- **Authenticity Score**: 0-100%
- **Anti-Forensic Likelihood**: Low / Medium / High
- **PDF Report**: Downloadable forensic report

## Tech Stack

- **Streamlit** - Web UI
- **NumPy + OpenCV** - Image analysis
- **Pillow** - Image processing
- **ReportLab** - PDF generation

## Anti-Forensic Detection Logic

| Technique | Detection Method |
|-----------|------------------|
| Metadata Stripping | Missing EXIF, missing critical tags |
| Compression Artifacts | 8x8 blocking patterns, frequency analysis |
| Resizing | FFT ring patterns, interpolation signatures |
| Noise Smoothing | Low Laplacian variance, abnormal local variance |

## Disclaimer

This is a **hackathon demo MVP**. Results should be interpreted by qualified forensic experts. Not guaranteed to detect all anti-forensic techniques. Accuracy varies based on image characteristics.

## License

MIT License

## Author

Created for hackathon demo purposes.
