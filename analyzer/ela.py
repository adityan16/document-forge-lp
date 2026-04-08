"""
Error Level Analysis (ELA)
---------------------------
Re-saves the image at a known JPEG quality and computes the pixel-level difference
between the original and the re-saved version.

Authentic images: uniform error distribution (noise floor is consistent).
Tampered regions: significantly higher or lower error levels than surroundings
because edited areas were saved at a different quality level.
"""

import io
import logging
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


class ELAAnalyzer:
    """Performs Error Level Analysis on an image."""

    RESAVE_QUALITY = 90       # JPEG quality for re-save
    AMPLIFY_FACTOR = 15       # Amplification for visualization
    HIGH_ELA_THRESHOLD = 25   # Mean ELA value considered suspicious
    VARIANCE_THRESHOLD = 30   # Block variance threshold

    def analyze(self, image: Image.Image) -> dict:
        """
        Run ELA and return a result dict.

        Returns
        -------
        dict with keys:
            score       : int 0-100 (higher = more suspicious)
            label       : str
            details     : str
            mean_ela    : float
            max_ela     : float
            high_ratio  : float  (fraction of pixels above threshold)
        """
        try:
            ela_image, ela_array = self._compute_ela(image)
            mean_ela = float(np.mean(ela_array))
            max_ela = float(np.max(ela_array))
            high_ratio = float(np.mean(ela_array > self.HIGH_ELA_THRESHOLD))

            # Block-level variance — genuine images have low block variance
            block_variance = self._block_variance(ela_array)

            score = self._compute_score(mean_ela, high_ratio, block_variance)
            label, details = self._interpret(score, mean_ela, high_ratio)

            return {
                "score": score,
                "label": label,
                "details": details,
                "mean_ela": round(mean_ela, 2),
                "max_ela": round(max_ela, 2),
                "high_ratio": round(high_ratio * 100, 2),
                "block_variance": round(block_variance, 2),
            }

        except Exception as exc:
            logger.warning("ELA failed: %s", exc)
            return self._error_result(str(exc))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_ela(self, image: Image.Image):
        """Re-save at RESAVE_QUALITY and return diff image + array."""
        # Work in RGB
        img_rgb = image.convert("RGB")

        buf = io.BytesIO()
        img_rgb.save(buf, format="JPEG", quality=self.RESAVE_QUALITY)
        buf.seek(0)
        resaved = Image.open(buf).convert("RGB")

        orig_arr = np.array(img_rgb, dtype=np.float32)
        resaved_arr = np.array(resaved, dtype=np.float32)

        diff = np.abs(orig_arr - resaved_arr)
        ela_array = diff.mean(axis=2)  # collapse channels → 2D

        # Amplified visualization image
        amplified = np.clip(diff * self.AMPLIFY_FACTOR, 0, 255).astype(np.uint8)
        ela_image = Image.fromarray(amplified)

        return ela_image, ela_array

    def _block_variance(self, ela_array: np.ndarray, block_size: int = 32) -> float:
        """
        Divide ELA map into blocks and compute the variance of block means.
        High variance → some blocks are far more erroneous than others → suspicious.
        """
        h, w = ela_array.shape
        means = []
        for y in range(0, h - block_size, block_size):
            for x in range(0, w - block_size, block_size):
                block = ela_array[y:y + block_size, x:x + block_size]
                means.append(block.mean())
        if not means:
            return 0.0
        return float(np.var(means))

    def _compute_score(self, mean_ela: float, high_ratio: float,
                       block_variance: float) -> int:
        """Convert ELA metrics to a 0-100 risk score."""
        # Mean ELA contribution  (0-40 pts)
        mean_score = min(40, (mean_ela / 40) * 40)

        # High-pixel ratio contribution (0-35 pts)
        ratio_score = min(35, high_ratio * 350)

        # Block variance contribution (0-25 pts)
        var_score = min(25, (block_variance / 200) * 25)

        total = mean_score + ratio_score + var_score
        return int(min(100, max(0, total)))

    def _interpret(self, score: int, mean_ela: float,
                   high_ratio: float) -> tuple[str, str]:
        if score < 30:
            return (
                "Normal",
                f"ELA values are consistent across the image "
                f"(mean={mean_ela:.1f}, elevated pixels={high_ratio*100:.1f}%). "
                "No evidence of localised editing."
            )
        elif score < 60:
            return (
                "Moderate Anomaly",
                f"Some ELA inconsistency detected "
                f"(mean={mean_ela:.1f}, elevated pixels={high_ratio*100:.1f}%). "
                "Could indicate minor post-processing or format conversion."
            )
        else:
            return (
                "High Anomaly",
                f"Significant ELA irregularities found "
                f"(mean={mean_ela:.1f}, elevated pixels={high_ratio*100:.1f}%). "
                "Strongly suggests localised editing or copy-paste operations."
            )

    def _error_result(self, msg: str) -> dict:
        return {
            "score": 0,
            "label": "Error",
            "details": f"ELA could not be performed: {msg}",
            "mean_ela": 0.0,
            "max_ela": 0.0,
            "high_ratio": 0.0,
            "block_variance": 0.0,
        }
