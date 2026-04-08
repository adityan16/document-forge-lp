"""
ID Document Fraud Detector — FastAPI Application
"""

import io
import logging
import time
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, Request, HTTPException, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image

from analyzer import (
    ELAAnalyzer,
    NoiseAnalyzer,
    EdgeAnalyzer,
    MetadataAnalyzer,
    ColorAnalyzer,
    ReportGenerator,
    IndianIDValidator,
)

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger("fraud_detector")

BASE_DIR = Path(__file__).parent

app = FastAPI(
    title="ID Document Fraud Detector",
    description="Forensic analysis of ID document images using computer vision.",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")

# ---------------------------------------------------------------------------
# Allowed image types
# ---------------------------------------------------------------------------
ALLOWED_CONTENT_TYPES = {
    "image/jpeg", "image/jpg", "image/png",
    "image/bmp", "image/tiff", "image/webp",
}
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
MAX_FILE_SIZE_MB = 15

# ---------------------------------------------------------------------------
# Analyser singletons
# ---------------------------------------------------------------------------
ela_analyzer = ELAAnalyzer()
noise_analyzer = NoiseAnalyzer()
edge_analyzer = EdgeAnalyzer()
metadata_analyzer = MetadataAnalyzer()
color_analyzer = ColorAnalyzer()
report_generator = ReportGenerator()
id_validator = IndianIDValidator()


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/analyze")
async def analyze_document(
    file: UploadFile = File(...),
    id_type: str = Form(...),
):
    """
    Accept an ID document image + ID type, run forensic analysis, return structured report.
    id_type must be one of: aadhaar | pan | dl | voter
    """
    VALID_ID_TYPES = {"aadhaar", "pan", "dl", "voter"}
    if id_type not in VALID_ID_TYPES:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid id_type '{id_type}'. Must be one of: {', '.join(VALID_ID_TYPES)}",
        )
    t0 = time.perf_counter()

    # --- 1. Validate content type ---
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{file.content_type}'. "
                   f"Please upload a JPEG, PNG, BMP, TIFF, or WebP image.",
        )

    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"File extension '{ext}' is not allowed.",
        )

    # --- 2. Read & size-check ---
    contents = await file.read()
    size_mb = len(contents) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({size_mb:.1f} MB). Maximum allowed: {MAX_FILE_SIZE_MB} MB.",
        )

    # --- 3. Open image ---
    try:
        image = Image.open(io.BytesIO(contents))
        image.load()   # force decode to catch corrupt files early
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Could not decode image: {exc}",
        )

    width, height = image.size
    mode = image.mode
    fmt = image.format or "Unknown"

    logger.info(
        "Analysing '%s' — %dx%d %s %.2f MB",
        file.filename, width, height, mode, size_mb,
    )

    image_info = {
        "filename": file.filename,
        "format": fmt,
        "mode": mode,
        "width": width,
        "height": height,
        "size_mb": round(size_mb, 3),
        "content_type": file.content_type,
    }

    # --- 4. Run all checks ---
    logger.info("Running ELA …")
    ela_result = ela_analyzer.analyze(image)

    logger.info("Running noise analysis …")
    noise_result = noise_analyzer.analyze(image)

    logger.info("Running edge analysis …")
    edge_result = edge_analyzer.analyze(image)

    logger.info("Running metadata analysis …")
    metadata_result = metadata_analyzer.analyze(image)

    logger.info("Running color analysis …")
    color_result = color_analyzer.analyze(image, id_type=id_type)

    logger.info("Running ID structural validation (%s) …", id_type)
    id_validator_result = id_validator.analyze(image, id_type=id_type)

    # --- 5. Generate report ---
    report = report_generator.generate(
        ela_result=ela_result,
        noise_result=noise_result,
        edge_result=edge_result,
        color_result=color_result,
        metadata_result=metadata_result,
        image_info=image_info,
        id_validator_result=id_validator_result,
        id_type=id_type,
    )

    elapsed = round(time.perf_counter() - t0, 2)
    report_dict = report.to_dict()
    report_dict["analysis_time_seconds"] = elapsed

    logger.info(
        "Report complete — verdict=%s score=%d time=%.2fs",
        report.verdict, report.overall_score, elapsed,
    )

    return JSONResponse(content=report_dict)


@app.get("/health")
async def health():
    return {"status": "ok"}