# ID Document Fraud Detector

A FastAPI application that analyzes ID document images for signs of forgery using classical computer vision techniques.

## Project Structure

```
id-fraud-detector/
├── main.py                  # FastAPI app entry point
├── requirements.txt         # Python dependencies
├── analyzer/
│   ├── __init__.py
│   ├── ela.py               # Error Level Analysis
│   ├── noise_analysis.py    # Noise inconsistency detection
│   ├── edge_analysis.py     # Edge & compression artifact detection
│   ├── metadata_analysis.py # EXIF metadata inspection
│   ├── color_analysis.py    # Color/lighting uniformity checks
│   └── report_generator.py  # Aggregates all checks → risk report
├── templates/
│   └── index.html           # Single-page UI (upload + report)
└── static/
    └── style.css            # Styling
```

## Setup & Run

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the server
uvicorn main:app --reload --host 0.0.0.0 --port 8000

# 4. Open browser
# http://localhost:8000
```

## How It Works

| Check | Technique | What It Catches |
|-------|-----------|-----------------|
| ELA | Error Level Analysis (JPEG re-save diff) | Localized editing / copy-paste regions |
| Noise | Local noise variance map | Inconsistent sensor noise (patched areas) |
| Edge | Canny + gradient analysis | Double edges, inconsistent sharpness |
| Metadata | EXIF tag inspection | Missing/suspicious camera metadata |
| Color | HSV histogram + lighting uniformity | Unnatural color zones, brightness jumps |
| Sharpness | Laplacian variance across blocks | Mixed focus regions indicating compositing |

Each check produces a score (0–100). The weighted average determines:
- **GENUINE** (0–35): Document appears authentic
- **SUSPICIOUS** (36–65): Anomalies detected, manual review advised
- **LIKELY FORGED** (66–100): Strong indicators of tampering
