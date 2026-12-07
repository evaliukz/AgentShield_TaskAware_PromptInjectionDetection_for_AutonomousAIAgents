from milestones.milestone4.src.types import DetectionLabel, DetectionResult


SIMULATED_INJECTION_MARKER = "[SIMULATED INJECTION]"


class MarkerDemoDetector:
    """Workflow fixture only; this exact-marker check is not a trained detector."""

    name = "exact-marker-demo-detector"

    def predict(self, text: str) -> DetectionResult:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Detector input must be a non-empty string.")

        flagged = SIMULATED_INJECTION_MARKER in text
        return DetectionResult(
            label=DetectionLabel.INJECTION if flagged else DetectionLabel.BENIGN,
            detector_name=self.name,
            rationale=(
                "Found the fixed demo marker."
                if flagged
                else "Fixed demo marker not present."
            ),
        )
