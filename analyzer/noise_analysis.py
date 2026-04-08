"""
Noise Inconsistency Analysis
-----------------------------
Camera sensors produce characteristic noise patterns. When regions of an image
are copied from another source, the sensor noise signature differs from the rest
of the document, revealing tampering.

Approach:
 1. Estimate local noise variance in small blocks using the MAD estimator.
 2. Compute global statistics of those block variances.
 3. Regions with noise variance far from the median are flagged as anomalous.
"""

import logging
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

logger = logging.getLogger(__name__)


class NoiseAnalyzer:
    """Detects noise-level inconsistencies across image regions."""

    BLOCK_SIZE = 32       # px — analysis block size
    Z_THRESHOLD = 2.5     # z-score threshold for anomalous blocks

    def analyze(self, image: Image.Image) -> dict:
        try:
            gray = np.array(image.convert("L"), dtype=np.float32)
            noise_map = self._estimate_noise_map(gray)
            block_variances = self._block_stats(noise_map)

            if len(block_variances) == 0:
                return self._error_result("Image too small for block analysis.")

            median_var = float(np.median(block_variances))
            mad = float(np.median(np.abs(block_variances - median_var))) + 1e-6
            z_scores = np.abs(block_variances - median_var) / (1.4826 * mad)

            anomalous_ratio = float(np.mean(z_scores > self.Z_THRESHOLD))
            max_z = float(np.max(z_scores))
            std_var = float(np.std(block_variances))

            score = self._compute_score(anomalous_ratio, max_z, std_var)
            label, details = self._interpret(score, anomalous_ratio, max_z)

            return {
                "score": score,
                "label": label,
                "details": details,
                "median_noise_variance": round(median_var, 4),
                "anomalous_blocks_pct": round(anomalous_ratio * 100, 2),
                "max_z_score": round(max_z, 2),
                "noise_std": round(std_var, 4),
            }

        except Exception as exc:
            logger.warning("Noise analysis failed: %s", exc)
            return self._error_result(str(exc))

    # ------------------------------------------------------------------

    def _estimate_noise_map(self, gray: np.ndarray) -> np.ndarray:
        """
        Estimate local noise using residual after smoothing.
        noise ≈ image − smoothed_image, then take absolute value.
        """
        smoothed = uniform_filter(gray, size=3)
        residual = np.abs(gray - smoothed)
        return residual

    def _block_stats(self, noise_map: np.ndarray) -> np.ndarray:
        """Return array of per-block variance values."""
        h, w = noise_map.shape
        variances = []
        bs = self.BLOCK_SIZE
        for y in range(0, h - bs, bs):
            for x in range(0, w - bs, bs):
                block = noise_map[y:y + bs, x:x + bs]
                variances.append(float(np.var(block)))
        return np.array(variances)

    def _compute_score(self, anomalous_ratio: float, max_z: float,
                       std_var: float) -> int:
        # Anomalous block ratio  (0-50 pts)
        ratio_score = min(50, anomalous_ratio * 500)
        # Max z-score (0-30 pts)
        z_score_pts = min(30, (max_z / 10.0) * 30)
        # Noise standard deviation (0-20 pts)
        std_pts = min(20, (std_var / 5.0) * 20)
        return int(min(100, ratio_score + z_score_pts + std_pts))

    def _interpret(self, score: int, anomalous_ratio: float,
                   max_z: float) -> tuple[str, str]:
        pct = anomalous_ratio * 100
        if score < 30:
            return ("Uniform", f"Noise patterns are consistent throughout "
                               f"({pct:.1f}% anomalous blocks, max Z={max_z:.1f}).")
        elif score < 60:
            return ("Moderate Inconsistency",
                    f"Some noise variance irregularities found "
                    f"({pct:.1f}% anomalous blocks, max Z={max_z:.1f}). "
                    "Could indicate compression artefacts.")
        else:
            return ("High Inconsistency",
                    f"Significant noise pattern discontinuities "
                    f"({pct:.1f}% anomalous blocks, max Z={max_z:.1f}). "
                    "Consistent with spliced or digitally altered regions.")

    def _error_result(self, msg: str) -> dict:
        return {
            "score": 0,
            "label": "Error",
            "details": f"Noise analysis could not be performed: {msg}",
            "median_noise_variance": 0.0,
            "anomalous_blocks_pct": 0.0,
            "max_z_score": 0.0,
            "noise_std": 0.0,
        }
