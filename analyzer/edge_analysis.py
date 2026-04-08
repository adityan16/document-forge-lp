"""
Edge & Compression Artifact Analysis
--------------------------------------
Tampered images often exhibit:
  - Double edges (content pasted over existing edges)
  - Inconsistent sharpness (blurry photo pasted into sharp document)
  - JPEG blocking artifacts that don't match the rest of the image
  - Unusually strong gradient discontinuities at suspicious locations

Approach:
  1. Canny edge detection → edge density per block
  2. Laplacian variance per block → local sharpness map
  3. DCT block artifact score (8×8 JPEG block boundary detection)
  4. Gradient magnitude statistics
"""

import logging
import numpy as np
import cv2
from PIL import Image

logger = logging.getLogger(__name__)


class EdgeAnalyzer:
    """Detects edge anomalies and compression artifact inconsistencies."""

    BLOCK_SIZE = 64
    CANNY_LOW = 50
    CANNY_HIGH = 150

    def analyze(self, image: Image.Image) -> dict:
        try:
            gray = np.array(image.convert("L"))

            # --- Edge density map ---
            edges = cv2.Canny(gray, self.CANNY_LOW, self.CANNY_HIGH)
            edge_density_stats = self._block_stats(edges.astype(np.float32))

            # --- Sharpness (Laplacian variance) map ---
            lap = cv2.Laplacian(gray, cv2.CV_64F)
            lap_abs = np.abs(lap).astype(np.float32)
            sharpness_stats = self._block_stats(lap_abs)

            # --- JPEG block artifact score ---
            artifact_score = self._jpeg_artifact_score(gray)

            # --- Gradient magnitude ---
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            grad_mag = np.sqrt(sobelx ** 2 + sobely ** 2).astype(np.float32)
            grad_stats = self._block_stats(grad_mag)

            # Composite score
            edge_var_score = self._normalize_variance(edge_density_stats["variance"])
            sharp_var_score = self._normalize_variance(sharpness_stats["variance"])
            grad_var_score = self._normalize_variance(grad_stats["variance"])

            score = int(min(100, (
                edge_var_score * 0.30
                + sharp_var_score * 0.30
                + artifact_score * 0.25
                + grad_var_score * 0.15
            )))

            label, details = self._interpret(score, edge_var_score,
                                             sharp_var_score, artifact_score)

            return {
                "score": score,
                "label": label,
                "details": details,
                "edge_density_variance": round(edge_density_stats["variance"], 4),
                "sharpness_variance": round(sharpness_stats["variance"], 4),
                "jpeg_artifact_score": round(artifact_score, 2),
                "gradient_variance": round(grad_stats["variance"], 4),
            }

        except Exception as exc:
            logger.warning("Edge analysis failed: %s", exc)
            return self._error_result(str(exc))

    # ------------------------------------------------------------------

    def _block_stats(self, arr: np.ndarray) -> dict:
        """Compute mean and variance of per-block means."""
        h, w = arr.shape
        bs = self.BLOCK_SIZE
        means = []
        for y in range(0, h - bs, bs):
            for x in range(0, w - bs, bs):
                means.append(float(arr[y:y + bs, x:x + bs].mean()))
        if not means:
            return {"mean": 0.0, "variance": 0.0}
        return {"mean": float(np.mean(means)), "variance": float(np.var(means))}

    def _jpeg_artifact_score(self, gray: np.ndarray) -> float:
        """
        Measure JPEG 8×8 block boundary strength.
        Genuine single-compression images: low, uniform boundary score.
        Double-compressed or spliced: strong / irregular block boundaries.
        """
        h, w = gray.shape
        gray_f = gray.astype(np.float32)
        h_diffs, v_diffs = [], []

        for y in range(8, h, 8):
            if y < h:
                row_diff = np.abs(gray_f[y, :] - gray_f[y - 1, :]).mean()
                h_diffs.append(row_diff)
        for x in range(8, w, 8):
            if x < w:
                col_diff = np.abs(gray_f[:, x] - gray_f[:, x - 1]).mean()
                v_diffs.append(col_diff)

        if not h_diffs or not v_diffs:
            return 0.0

        boundary_strength = (np.mean(h_diffs) + np.mean(v_diffs)) / 2.0
        boundary_variance = (np.var(h_diffs) + np.var(v_diffs)) / 2.0

        # High boundary strength AND variance → suspicious
        strength_score = min(60, boundary_strength * 4)
        var_score = min(40, boundary_variance * 10)
        return float(min(100, strength_score + var_score))

    def _normalize_variance(self, variance: float,
                            scale: float = 500.0) -> float:
        return min(100.0, (variance / scale) * 100.0)

    def _interpret(self, score: int, edge_var: float,
                   sharp_var: float, artifact: float) -> tuple[str, str]:
        if score < 30:
            return ("Normal",
                    "Edge patterns and sharpness are consistent across the document. "
                    "No significant JPEG artefacts detected.")
        elif score < 60:
            return ("Moderate Anomaly",
                    f"Some edge/sharpness inconsistencies detected "
                    f"(sharpness variance={sharp_var:.1f}, artifact score={artifact:.1f}). "
                    "May indicate re-compression or minor editing.")
        else:
            return ("High Anomaly",
                    f"Strong edge and sharpness discontinuities found "
                    f"(sharpness variance={sharp_var:.1f}, artifact score={artifact:.1f}). "
                    "Consistent with image splicing or region replacement.")

    def _error_result(self, msg: str) -> dict:
        return {
            "score": 0,
            "label": "Error",
            "details": f"Edge analysis could not be performed: {msg}",
            "edge_density_variance": 0.0,
            "sharpness_variance": 0.0,
            "jpeg_artifact_score": 0.0,
            "gradient_variance": 0.0,
        }
