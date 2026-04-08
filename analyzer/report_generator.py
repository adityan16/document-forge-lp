"""
Report Generator
-----------------
Aggregates results from all individual analysers into a unified fraud detection report.

Weights (tuned for ID document forensics):
  ELA          35%  — strongest single signal for tampered regions
  Noise        25%  — reliable for splicing detection
  Edge         20%  — strong for composition inconsistencies
  Color        12%  — useful supporting signal
  Metadata      8%  — helpful but easily stripped
"""

from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any

WEIGHTS_DEFAULT = {
    "ela": 0.30,
    "noise": 0.22,
    "edge": 0.18,
    "color": 0.12,
    "metadata": 0.08,
    "id_structure": 0.10,
}

# Per-ID tuned weights — photo tampering vs structural forgery differ by ID type
WEIGHTS_BY_ID = {
    "aadhaar": {   # Photo + number tampering most common
        "ela": 0.35, "noise": 0.20, "edge": 0.18,
        "color": 0.10, "metadata": 0.07, "id_structure": 0.10,
    },
    "pan": {       # Text field tampering (name/DOB/PAN number)
        "ela": 0.30, "noise": 0.18, "edge": 0.22,
        "color": 0.08, "metadata": 0.07, "id_structure": 0.15,
    },
    "dl": {        # Address + photo tampering, state variation
        "ela": 0.28, "noise": 0.20, "edge": 0.20,
        "color": 0.10, "metadata": 0.07, "id_structure": 0.15,
    },
    "voter": {     # Color design + EPIC number tampering
        "ela": 0.28, "noise": 0.18, "edge": 0.18,
        "color": 0.16, "metadata": 0.05, "id_structure": 0.15,
    },
}

VERDICT_THRESHOLDS = [
    (0,  35,  "GENUINE",       "low",      "The document shows no significant signs of tampering. All forensic indicators are within normal ranges."),
    (36, 60,  "SUSPICIOUS",    "medium",   "The document exhibits anomalies that warrant manual review. Automated analysis cannot confirm authenticity."),
    (61, 80,  "LIKELY FORGED", "high",     "Multiple forensic indicators suggest the document has been digitally altered. High probability of tampering."),
    (81, 100, "FORGED",        "critical", "Strong and consistent evidence of document forgery across multiple independent checks."),
]


@dataclass
class FraudReport:
    # Top-level verdict
    overall_score: int = 0
    verdict: str = ""
    risk_level: str = ""
    summary: str = ""
    confidence: str = ""
    timestamp: str = ""

    # Per-check results
    ela: dict = field(default_factory=dict)
    noise: dict = field(default_factory=dict)
    edge: dict = field(default_factory=dict)
    color: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    id_validator: dict = field(default_factory=dict)

    # Image metadata
    image_info: dict = field(default_factory=dict)

    # Indian ID type
    id_type: str = ""

    # Key findings list
    key_findings: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class ReportGenerator:
    """Aggregates individual analyser results into a FraudReport."""

    def generate(
        self,
        ela_result: dict,
        noise_result: dict,
        edge_result: dict,
        color_result: dict,
        metadata_result: dict,
        image_info: dict,
        id_validator_result: dict = None,
        id_type: str = None,
    ) -> FraudReport:

        id_struct = id_validator_result or {"score": 0}
        weights = WEIGHTS_BY_ID.get(id_type, WEIGHTS_DEFAULT)

        scores = {
            "ela":          ela_result.get("score", 0),
            "noise":        noise_result.get("score", 0),
            "edge":         edge_result.get("score", 0),
            "color":        color_result.get("score", 0),
            "metadata":     metadata_result.get("score", 0),
            "id_structure": id_struct.get("score", 0),
        }

        overall = self._weighted_score(scores, weights)
        verdict, risk, summary = self._verdict(overall)
        confidence = self._confidence(scores)
        key_findings = self._extract_findings(
            ela_result, noise_result, edge_result,
            color_result, metadata_result, id_struct, scores
        )

        return FraudReport(
            overall_score=overall,
            verdict=verdict,
            risk_level=risk,
            summary=summary,
            confidence=confidence,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            ela=ela_result,
            noise=noise_result,
            edge=edge_result,
            color=color_result,
            metadata=metadata_result,
            image_info=image_info,
            key_findings=key_findings,
            id_validator=id_struct,
            id_type=id_type or "unknown",
        )

    # ------------------------------------------------------------------

    def _weighted_score(self, scores: dict[str, int], weights: dict) -> int:
        total = sum(scores.get(k, 0) * weights.get(k, 0) for k in weights)
        return int(min(100, max(0, round(total))))

    def _verdict(self, score: int) -> tuple[str, str, str]:
        for lo, hi, verdict, risk, summary in VERDICT_THRESHOLDS:
            if lo <= score <= hi:
                return verdict, risk, summary
        return "UNKNOWN", "unknown", "Unable to determine verdict."

    def _confidence(self, scores: dict[str, int]) -> str:
        """
        How consistent are the individual check scores?
        High agreement → high confidence.
        """
        values = list(scores.values())
        std = float(__import__("numpy").std(values))
        if std < 10:
            return "High"
        elif std < 25:
            return "Moderate"
        else:
            return "Low"

    def _extract_findings(self, ela, noise, edge, color, meta,
                          id_struct, scores: dict) -> list[str]:
        """Build a prioritised bullet-point list of the most notable findings."""
        findings = []

        # ELA
        if scores["ela"] >= 60:
            findings.append(
                f"ELA detected significant editing artefacts "
                f"(score {scores['ela']}/100, {ela.get('high_ratio', 0):.1f}% elevated pixels)."
            )
        elif scores["ela"] >= 35:
            findings.append(f"ELA shows moderate irregularities (score {scores['ela']}/100).")

        # Noise
        if scores["noise"] >= 60:
            findings.append(
                f"Noise inconsistency in {noise.get('anomalous_blocks_pct', 0):.1f}% of image blocks "
                f"(max Z-score {noise.get('max_z_score', 0):.1f})."
            )
        elif scores["noise"] >= 35:
            findings.append(f"Mild noise irregularities detected (score {scores['noise']}/100).")

        # Edge
        if scores["edge"] >= 60:
            findings.append(
                f"Edge/sharpness discontinuities found — JPEG artifact score "
                f"{edge.get('jpeg_artifact_score', 0):.1f}/100."
            )
        elif scores["edge"] >= 35:
            findings.append(f"Some edge anomalies present (score {scores['edge']}/100).")

        # Color
        if scores["color"] >= 55:
            findings.append(
                f"Colour inconsistencies: hue variance {color.get('hue_block_variance', 0):.1f}, "
                f"bimodality score {color.get('hue_bimodality_score', 0):.1f}."
            )
        elif scores["color"] >= 30:
            findings.append(f"Minor colour irregularities (score {scores['color']}/100).")

        # ID Structure
        if scores.get("id_structure", 0) >= 45:
            findings.append(
                f"Structural validation failed for {id_struct.get('id_name','this ID type')}: "
                f"{id_struct.get('details','')}"
            )
        elif scores.get("id_structure", 0) >= 20:
            findings.append(
                f"Minor structural issues detected for {id_struct.get('id_name','this ID type')}."
            )

        # Metadata
        for f_text in meta.get("findings", []):
            if any(kw in f_text.lower() for kw in
                   ["editing software", "no exif", "future", "implausibly"]):
                findings.append(f"Metadata: {f_text}")

        if not findings:
            findings.append("No significant forensic anomalies detected across all checks.")

        return findings