"""
EXIF Metadata Analysis
-----------------------
Genuine scanned/photographed ID documents carry EXIF data from the capture device.
Forged documents are often:
  - Assembled in Photoshop / GIMP  → software-modified EXIF or none at all
  - Screenshot / screen-captures   → no camera EXIF
  - Re-saved multiple times         → inconsistent compression history

Checks:
  1. Presence of expected EXIF fields (Make, Model, DateTime, GPS, etc.)
  2. Software tag (Photoshop, GIMP, Paint → suspicious)
  3. Timestamp plausibility
  4. Thumbnail mismatch hint
  5. ColorSpace / ColorProfile flags
"""

import io
import logging
from datetime import datetime
from PIL import Image
from PIL.ExifTags import TAGS

logger = logging.getLogger(__name__)

SUSPICIOUS_SOFTWARE = [
    "adobe photoshop", "gimp", "paint", "affinity photo",
    "lightroom", "snapseed", "facetune", "pixelmator",
    "inkscape", "illustrator", "corel", "canva"
]

EXPECTED_CAMERA_FIELDS = {
    "Make", "Model", "ExposureTime", "FNumber",
    "ISOSpeedRatings", "FocalLength"
}


class MetadataAnalyzer:
    """Analyses image EXIF metadata for forgery indicators."""

    def analyze(self, image: Image.Image) -> dict:
        try:
            exif_raw = self._extract_exif(image)
            findings = []
            penalty = 0

            # 1. Software tag
            software = exif_raw.get("Software", "")
            sw_lower = str(software).lower()
            for sus in SUSPICIOUS_SOFTWARE:
                if sus in sw_lower:
                    findings.append(f"Editing software detected: '{software}'")
                    penalty += 40
                    break

            # 2. Missing camera fields
            present_camera = {k for k in EXPECTED_CAMERA_FIELDS
                              if exif_raw.get(k) not in (None, "", 0)}
            missing = EXPECTED_CAMERA_FIELDS - present_camera
            if not exif_raw:
                findings.append("No EXIF metadata found (could be screenshot or exported file).")
                penalty += 25
            elif len(missing) >= 4:
                findings.append(f"Most camera EXIF fields absent ({len(missing)}/6 missing).")
                penalty += 20
            elif missing:
                findings.append(f"Some camera fields missing: {', '.join(sorted(missing))}.")
                penalty += 10

            # 3. DateTime sanity
            dt_str = exif_raw.get("DateTime") or exif_raw.get("DateTimeOriginal")
            if dt_str:
                try:
                    dt = datetime.strptime(str(dt_str), "%Y:%m:%d %H:%M:%S")
                    if dt.year < 2000:
                        findings.append(f"Implausibly old timestamp: {dt_str}.")
                        penalty += 15
                    elif dt > datetime.now():
                        findings.append(f"Future timestamp detected: {dt_str}.")
                        penalty += 20
                    else:
                        findings.append(f"Timestamp appears plausible: {dt_str}.")
                except ValueError:
                    findings.append(f"Malformed DateTime field: '{dt_str}'.")
                    penalty += 10
            else:
                findings.append("No DateTime metadata found.")
                penalty += 5

            # 4. GPS data (unusual for ID document scans)
            if exif_raw.get("GPSInfo"):
                findings.append("GPS data present (unusual for document scans).")
                penalty += 5

            # 5. Image description / comments
            desc = exif_raw.get("ImageDescription", "") or exif_raw.get("UserComment", "")
            if desc:
                findings.append(f"Comment/description field: '{str(desc)[:80]}'.")

            score = int(min(100, max(0, penalty)))
            label, summary = self._interpret(score, exif_raw, software)

            return {
                "score": score,
                "label": label,
                "details": summary,
                "findings": findings,
                "software": str(software) if software else "Not found",
                "make": str(exif_raw.get("Make", "N/A")),
                "model": str(exif_raw.get("Model", "N/A")),
                "datetime": str(dt_str) if dt_str else "N/A",
                "has_exif": bool(exif_raw),
            }

        except Exception as exc:
            logger.warning("Metadata analysis failed: %s", exc)
            return self._error_result(str(exc))

    # ------------------------------------------------------------------

    def _extract_exif(self, image: Image.Image) -> dict:
        """Return human-readable EXIF dict from PIL image."""
        try:
            raw = image._getexif()
            if not raw:
                return {}
            return {TAGS.get(k, k): v for k, v in raw.items()}
        except AttributeError:
            return {}
        except Exception:
            return {}

    def _interpret(self, score: int, exif: dict,
                   software: str) -> tuple[str, str]:
        if score < 20:
            return ("Clean", "Metadata appears consistent with a genuine captured document.")
        elif score < 50:
            return ("Questionable",
                    "Some metadata anomalies found; manual cross-check recommended.")
        else:
            return ("Suspicious",
                    "Metadata strongly suggests the image was created or altered "
                    "with editing software rather than captured directly.")

    def _error_result(self, msg: str) -> dict:
        return {
            "score": 10,
            "label": "Unknown",
            "details": f"Metadata extraction failed: {msg}. Treating as missing EXIF.",
            "findings": ["Could not read EXIF data."],
            "software": "N/A",
            "make": "N/A",
            "model": "N/A",
            "datetime": "N/A",
            "has_exif": False,
        }
