"""
Color & Lighting Uniformity Analysis
--------------------------------------
ID documents are printed under controlled conditions and photographed/scanned
with uniform lighting. Suspicious indicators:

  1. Sudden color hue shifts between regions (spliced from different sources)
  2. Unnatural lighting gradients (except for known top-lit scenarios)
  3. Colour channel imbalance / dominant unnatural tones
  4. Saturation outlier regions
  5. HSV histogram bimodality (two distinct colour populations → two source images)
"""

import logging
import numpy as np
import cv2
from PIL import Image

logger = logging.getLogger(__name__)


class ColorAnalyzer:
    """Checks colour and lighting consistency across the image."""

    BLOCK_SIZE = 64

    def analyze(self, image: Image.Image, id_type: str = None) -> dict:
        try:
            rgb = np.array(image.convert("RGB"))
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)

            h_channel = hsv[:, :, 0]
            s_channel = hsv[:, :, 1]
            v_channel = hsv[:, :, 2]

            # --- Block-level hue variance ---
            hue_block_var = self._block_channel_variance(h_channel)

            # --- Block-level saturation variance ---
            sat_block_var = self._block_channel_variance(s_channel)

            # --- Brightness gradient uniformity ---
            brightness_score = self._brightness_uniformity(v_channel)

            # --- Hue histogram bimodality (two-peak detection) ---
            bimodal_score = self._hue_bimodality(h_channel)

            # --- Channel imbalance ---
            r_mean, g_mean, b_mean = [rgb[:, :, i].mean() for i in range(3)]
            channel_imbalance = float(np.std([r_mean, g_mean, b_mean]))

            # --- ID-specific color signature ---
            id_color_score = self._id_color_signature(rgb, id_type) if id_type else 0.0

            score = int(min(100, (
                self._normalize(hue_block_var, 300) * 0.25
                + self._normalize(sat_block_var, 500) * 0.20
                + brightness_score * 0.20
                + bimodal_score * 0.15
                + self._normalize(channel_imbalance, 50) * 0.10
                + id_color_score * 0.10
            )))

            label, details = self._interpret(score, hue_block_var,
                                             bimodal_score, brightness_score)

            return {
                "score": score,
                "label": label,
                "details": details,
                "hue_block_variance": round(hue_block_var, 2),
                "saturation_block_variance": round(sat_block_var, 2),
                "brightness_uniformity_score": round(brightness_score, 2),
                "hue_bimodality_score": round(bimodal_score, 2),
                "channel_imbalance": round(channel_imbalance, 2),
            }

        except Exception as exc:
            logger.warning("Color analysis failed: %s", exc)
            return self._error_result(str(exc))

    # ------------------------------------------------------------------

    def _block_channel_variance(self, channel: np.ndarray) -> float:
        """Compute variance of per-block means for a single channel."""
        h, w = channel.shape
        bs = self.BLOCK_SIZE
        means = []
        for y in range(0, h - bs, bs):
            for x in range(0, w - bs, bs):
                means.append(channel[y:y + bs, x:x + bs].mean())
        return float(np.var(means)) if means else 0.0

    def _brightness_uniformity(self, v_channel: np.ndarray) -> float:
        """
        Score based on how non-uniform the brightness is.
        We divide into a grid and check if any quadrant deviates significantly.
        """
        h, w = v_channel.shape
        quadrants = [
            v_channel[:h//2, :w//2],
            v_channel[:h//2, w//2:],
            v_channel[h//2:, :w//2],
            v_channel[h//2:, w//2:],
        ]
        q_means = [q.mean() for q in quadrants]
        deviation = float(np.std(q_means))
        return min(100.0, (deviation / 40.0) * 100.0)

    def _hue_bimodality(self, h_channel: np.ndarray) -> float:
        """
        Detect two-peaked hue histogram (indicator of two image sources merged).
        Uses a simple valley-detection approach on the hue histogram.
        """
        # Hue in OpenCV is 0-180
        hist, _ = np.histogram(h_channel.flatten(), bins=36, range=(0, 180))
        hist = hist.astype(np.float32)
        hist /= (hist.sum() + 1e-6)

        # Smooth histogram
        from scipy.ndimage import gaussian_filter1d
        smoothed = gaussian_filter1d(hist, sigma=1.5)

        # Find local maxima
        peaks = []
        for i in range(1, len(smoothed) - 1):
            if smoothed[i] > smoothed[i-1] and smoothed[i] > smoothed[i+1]:
                if smoothed[i] > 0.02:   # significant peak
                    peaks.append((i, smoothed[i]))

        if len(peaks) >= 3:
            return 70.0   # many hue clusters → suspicious
        elif len(peaks) == 2:
            # Two dominant peaks well apart → bimodal → suspicious
            gap = abs(peaks[0][0] - peaks[1][0])
            if gap > 6:   # >30° apart in hue space
                return 50.0
            return 20.0
        return 5.0

    def _id_color_signature(self, rgb: np.ndarray, id_type: str) -> float:
        """
        Returns a penalty score (0-100) if the image does NOT match
        the known dominant color palette of the given Indian ID type.
        Higher score = colors don't match expected design = more suspicious.
        """
        if id_type == "aadhaar":
            # Must have dark-blue header → check top 15% for blue dominance
            h = rgb.shape[0]
            header = rgb[:int(h * 0.15), :]
            m = header.mean(axis=(0, 1))
            if m[2] > m[0] and m[2] > m[1] and m[2] < 180:
                return 0.0   # blue header found — no penalty
            return 60.0

        elif id_type == "pan":
            # Predominantly white/cream + some blue header
            mean_all = float(rgb.mean())
            return 0.0 if mean_all > 150 else 50.0

        elif id_type == "voter":
            # Must contain orange AND green ECI color tones
            orange = (
                (rgb[:,:,0].astype(int) - rgb[:,:,2].astype(int) > 40) &
                (rgb[:,:,0] > 150)
            ).mean()
            green  = (
                (rgb[:,:,1].astype(int) - rgb[:,:,0].astype(int) > 20) &
                (rgb[:,:,1] > 80)
            ).mean()
            missing = (0 if orange > 0.01 else 1) + (0 if green > 0.01 else 1)
            return float(missing * 30)

        elif id_type == "dl":
            # Indian DLs vary by state — just check color variety
            std = float(rgb.std())
            return 0.0 if std > 35 else 30.0

        return 0.0

    def _normalize(self, value: float, scale: float) -> float:
        return min(100.0, (value / scale) * 100.0)

    def _interpret(self, score: int, hue_var: float,
                   bimodal: float, brightness: float) -> tuple[str, str]:
        if score < 25:
            return ("Consistent",
                    "Colour and lighting are uniform across the document.")
        elif score < 55:
            return ("Moderate Anomaly",
                    f"Some colour inconsistencies detected "
                    f"(hue variance={hue_var:.1f}, bimodality={bimodal:.1f}). "
                    "Could indicate uneven scanning or minor edits.")
        else:
            return ("High Anomaly",
                    f"Significant colour or lighting discontinuities found "
                    f"(hue variance={hue_var:.1f}, bimodality={bimodal:.1f}, "
                    f"brightness non-uniformity={brightness:.1f}). "
                    "Consistent with image splicing from multiple sources.")

    def _error_result(self, msg: str) -> dict:
        return {
            "score": 0,
            "label": "Error",
            "details": f"Color analysis failed: {msg}",
            "hue_block_variance": 0.0,
            "saturation_block_variance": 0.0,
            "brightness_uniformity_score": 0.0,
            "hue_bimodality_score": 0.0,
            "channel_imbalance": 0.0,
        }