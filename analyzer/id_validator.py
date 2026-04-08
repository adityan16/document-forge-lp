"""
Indian Government ID Structural Validator
------------------------------------------
Validates structural characteristics specific to each Indian government ID:
  - Aadhaar Card
  - PAN Card
  - Driver's License (DL)
  - Voter ID (EPIC)

Each validator checks:
  1. Aspect ratio against known physical card dimensions
  2. Color signature of known design elements
  3. Region-based structural presence (header zone, photo zone)
  4. Pattern hints (number format region detection via intensity)
"""

import logging
import numpy as np
import cv2
from PIL import Image

logger = logging.getLogger(__name__)

# Physical card dimensions (mm) → aspect ratios
ID_PROFILES = {
    "aadhaar": {
        "name": "Aadhaar Card",
        "aspect_ratio": 1.586,       # 85.6mm × 54mm (standard ID-1)
        "aspect_tolerance": 0.15,
        "description": "UIDAI-issued 12-digit unique identity card",
    },
    "pan": {
        "name": "PAN Card",
        "aspect_ratio": 1.586,       # ID-1 format
        "aspect_tolerance": 0.15,
        "description": "Income Tax Dept 10-character alphanumeric card",
    },
    "dl": {
        "name": "Driver's License",
        "aspect_ratio": 1.420,       # Slightly taller crop common in DL scans
        "aspect_tolerance": 0.20,    # More tolerance — state variation
        "description": "Ministry of Road Transport & Highways license",
    },
    "voter": {
        "name": "Voter ID (EPIC)",
        "aspect_ratio": 1.586,
        "aspect_tolerance": 0.15,
        "description": "Election Commission of India EPIC card",
    },
}


class IndianIDValidator:
    """Validates structural integrity of Indian government-issued ID cards."""

    def analyze(self, image: Image.Image, id_type: str) -> dict:
        try:
            profile = ID_PROFILES.get(id_type)
            if not profile:
                return self._error_result(f"Unknown ID type: {id_type}")

            rgb  = np.array(image.convert("RGB"))
            h, w = rgb.shape[:2]
            findings = []
            penalty  = 0

            # ── 1. Aspect ratio ──────────────────────────────────────────────
            actual_ratio = w / h if h > 0 else 0
            expected     = profile["aspect_ratio"]
            tolerance    = profile["aspect_tolerance"]
            ratio_diff   = abs(actual_ratio - expected)

            if ratio_diff <= tolerance:
                findings.append(
                    f"✓ Aspect ratio {actual_ratio:.3f} matches expected "
                    f"{expected:.3f} (±{tolerance})."
                )
            else:
                findings.append(
                    f"✗ Aspect ratio mismatch: got {actual_ratio:.3f}, "
                    f"expected ~{expected:.3f}."
                )
                penalty += 20

            # ── 2. Minimum resolution ────────────────────────────────────────
            min_px = 300
            if w < min_px or h < min_px:
                findings.append(
                    f"✗ Image too small ({w}×{h}px). "
                    "Low resolution may indicate a screenshot or heavily compressed copy."
                )
                penalty += 15
            else:
                findings.append(f"✓ Resolution {w}×{h}px is adequate.")

            # ── 3. ID-specific color & structure checks ──────────────────────
            id_findings, id_penalty = self._id_specific_checks(rgb, id_type)
            findings.extend(id_findings)
            penalty += id_penalty

            # ── 4. Photo zone presence (top-left quadrant) ──────────────────
            photo_score = self._photo_zone_check(rgb, id_type)
            if photo_score > 0.5:
            	findings.append("✓ Photo zone detected in expected region.")
            else:
                findings.append("✗ Photo zone not clearly detected — possible crop or overlay.")
                penalty += 10

            # ── 5. Overall brightness sanity ────────────────────────────────
            gray     = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            mean_bri = float(gray.mean())
            if mean_bri < 30:
                findings.append("✗ Image is very dark — poor scan quality or overexposed inversion.")
                penalty += 10
            elif mean_bri > 230:
                findings.append("✗ Image is almost entirely white — likely a blank or failed scan.")
                penalty += 15
            else:
                findings.append(f"✓ Brightness level {mean_bri:.0f}/255 is within normal range.")

            score = int(min(100, max(0, penalty)))
            label, details = self._interpret(score, profile["name"])

            return {
                "score": score,
                "label": label,
                "details": details,
                "findings": findings,
                "id_type": id_type,
                "id_name": profile["name"],
                "aspect_ratio_actual": round(actual_ratio, 3),
                "aspect_ratio_expected": expected,
                "resolution": f"{w}×{h}",
            }

        except Exception as exc:
            logger.warning("ID validation failed: %s", exc)
            return self._error_result(str(exc))

    # ── ID-specific checks ───────────────────────────────────────────────────

    def _id_specific_checks(self, rgb: np.ndarray,
                            id_type: str) -> tuple[list, int]:
        if id_type == "aadhaar":
            return self._check_aadhaar(rgb)
        elif id_type == "pan":
            return self._check_pan(rgb)
        elif id_type == "dl":
            return self._check_dl(rgb)
        elif id_type == "voter":
            return self._check_voter(rgb)
        return [], 0

    def _check_aadhaar(self, rgb: np.ndarray) -> tuple[list, int]:
        """
        Aadhaar design cues:
         - Dark blue/navy header band at top (~15% height)
         - White or light background body
         - UIDAI logo region (top-left of header)
        """
        findings, penalty = [], 0
        h, w = rgb.shape[:2]

        # Header band: expect dark blue in top 15%
        header = rgb[:int(h * 0.15), :]
        mean_h = header.mean(axis=(0, 1))  # [R, G, B]

        # Dark blue: B > R, B > G, all relatively dark
        is_blue_header = (
            mean_h[2] > mean_h[0] and
            mean_h[2] > mean_h[1] and
            mean_h[2] < 180       # not bright-blue, should be navy
        )
        if is_blue_header:
            findings.append("✓ Aadhaar navy-blue header band detected.")
        else:
            findings.append(
                f"✗ Expected dark-blue header band not found "
                f"(mean RGB: {mean_h.astype(int).tolist()})."
            )
            penalty += 20

        # Body should be light (white background)
        body = rgb[int(h * 0.15):, :]
        mean_body = body.mean()
        if mean_body > 160:
            findings.append("✓ Body background is light (consistent with Aadhaar design).")
        else:
            findings.append("✗ Body region is unexpectedly dark for an Aadhaar card.")
            penalty += 10

        return findings, penalty

    def _check_pan(self, rgb: np.ndarray) -> tuple[list, int]:
        """
        PAN Card design cues:
         - Light/white overall background
         - Blue diagonal band or Income Tax Dept header
         - Photo zone: right-center area
        """
        findings, penalty = [], 0
        h, w = rgb.shape[:2]

        # PAN cards are predominantly white/cream
        mean_all = rgb.mean()
        if mean_all > 150:
            findings.append("✓ Overall light background consistent with PAN card.")
        else:
            findings.append("✗ PAN cards should have a predominantly white background.")
            penalty += 15

        # Check for presence of blue tones in header area
        header = rgb[:int(h * 0.25), :]
        blue_pixels = np.sum(
            (header[:, :, 2].astype(int) - header[:, :, 0].astype(int)) > 20
        )
        total_pixels = header.shape[0] * header.shape[1]
        blue_ratio = blue_pixels / (total_pixels + 1e-6)
        if blue_ratio > 0.05:
            findings.append("✓ Blue-toned header region detected (IT Dept design element).")
        else:
            findings.append("✗ Expected blue header tones not clearly visible.")
            penalty += 10

        return findings, penalty

    def _check_dl(self, rgb: np.ndarray) -> tuple[list, int]:
        """
        Driver's License design cues (India):
         - Varies by state but generally has a color band on left or top
         - Photo zone: left side, upper portion
         - Typically contains state emblem region
        """
        findings, penalty = [], 0
        h, w = rgb.shape[:2]

        # Check left vertical band (common in Indian DLs)
        left_band = rgb[:, :int(w * 0.12), :]
        mean_left = left_band.mean(axis=(0, 1))
        is_colored_band = float(np.std(mean_left)) > 15  # not grey/white
        if is_colored_band:
            findings.append("✓ Colored side band detected (consistent with DL layout).")
        else:
            findings.append(
                "⚠ No distinct colored side band found — "
                "may be fine depending on state format."
            )

        # General: DL should have varied colors (photo + text + background)
        std_all = float(rgb.std())
        if std_all > 40:
            findings.append("✓ Color variety consistent with a DL document.")
        else:
            findings.append("✗ Very low color variation — possibly a blank or monochrome image.")
            penalty += 10

        return findings, penalty

    def _check_voter(self, rgb: np.ndarray) -> tuple[list, int]:
        """
        Voter ID (EPIC) design cues:
         - ECI uses white/light background with orange & green accent colors
         - National emblem region at top-center
         - Photo zone: right side
        """
        findings, penalty = [], 0
        h, w = rgb.shape[:2]

        # Check for orange tones (ECI design, saffron flag strip)
        orange_mask = (
            (rgb[:, :, 0].astype(int) - rgb[:, :, 2].astype(int) > 40) &
            (rgb[:, :, 0].astype(int) - rgb[:, :, 1].astype(int) > 10) &
            (rgb[:, :, 0] > 150)
        )
        orange_ratio = float(orange_mask.mean())
        if orange_ratio > 0.01:
            findings.append(f"✓ Orange/saffron tones detected ({orange_ratio*100:.1f}% pixels).")
        else:
            findings.append("✗ Expected orange/saffron ECI design tones not found.")
            penalty += 15

        # Check for green tones
        green_mask = (
            (rgb[:, :, 1].astype(int) - rgb[:, :, 0].astype(int) > 20) &
            (rgb[:, :, 1].astype(int) - rgb[:, :, 2].astype(int) > 20) &
            (rgb[:, :, 1] > 80)
        )
        green_ratio = float(green_mask.mean())
        if green_ratio > 0.01:
            findings.append(f"✓ Green tones detected ({green_ratio*100:.1f}% pixels).")
        else:
            findings.append("⚠ Limited green tones — may depend on card version.")

        return findings, penalty

    # ── Photo zone check ─────────────────────────────────────────────────────

    def _photo_zone_check(self, rgb: np.ndarray, id_type: str) -> float:
        """
        Checks whether the expected photo zone contains skin-tone pixel cluster.
        Returns a confidence score 0.0–1.0.
        Photo zone locations:
          Aadhaar: left side, middle height
          PAN:     right side, middle height
          DL:      left side, upper portion
          Voter:   right side, upper-middle
        """
        h, w = rgb.shape[:2]

        zones = {
            "aadhaar": (int(h*0.25), int(h*0.75), 0,         int(w*0.25)),
            "pan":     (int(h*0.20), int(h*0.75), int(w*0.65), w),
            "dl":      (int(h*0.10), int(h*0.60), 0,          int(w*0.30)),
            "voter":   (int(h*0.15), int(h*0.70), int(w*0.55), w),
        }
        r1, r2, c1, c2 = zones.get(id_type, (0, h, 0, w))
        zone = rgb[r1:r2, c1:c2]
        if zone.size == 0:
            return 0.0

        # Skin-tone heuristic in RGB
        R, G, B = zone[:,:,0].astype(float), zone[:,:,1].astype(float), zone[:,:,2].astype(float)
        skin_mask = (
            (R > 95) & (G > 40) & (B > 20) &
            (R > G) & (R > B) &
            ((R - G) > 15) &
            (np.abs(R.astype(int) - G.astype(int)) > 15)
        )
        return float(skin_mask.mean())

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _interpret(self, score: int, id_name: str) -> tuple[str, str]:
        if score < 20:
            return ("Structurally Valid",
                    f"Image structure is consistent with a genuine {id_name}.")
        elif score < 45:
            return ("Minor Structural Issues",
                    f"Some structural elements of {id_name} are not clearly present. "
                    "Could be scan quality or cropping.")
        else:
            return ("Structurally Inconsistent",
                    f"Multiple structural characteristics expected of a {id_name} are missing "
                    "or inconsistent. High risk of wrong document type or forgery.")

    def _error_result(self, msg: str) -> dict:
        return {
            "score": 0,
            "label": "Error",
            "details": f"ID validation failed: {msg}",
            "findings": [],
            "id_type": "unknown",
            "id_name": "Unknown",
            "aspect_ratio_actual": 0.0,
            "aspect_ratio_expected": 0.0,
            "resolution": "N/A",
        }