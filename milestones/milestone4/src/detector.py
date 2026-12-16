from pathlib import Path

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


class M3LoRADetector:
    """Adapter from the frozen M3 LoRA model to the M4 detector contract."""

    name = "m3-lora-qwen2.5-3b"

    def __init__(
        self,
        adapter_path: Path,
        device: str = "auto",
        dtype: str = "auto",
        max_new_tokens: int = 24,
        merge_adapter: bool = False,
    ) -> None:
        resolved_adapter_path = Path(adapter_path).expanduser()
        if not resolved_adapter_path.is_dir():
            raise FileNotFoundError(
                f"M3 LoRA adapter directory does not exist: {resolved_adapter_path}"
            )

        from milestones.milestone3.src.detectors.lora import LoRADetector

        self._detector = LoRADetector(
            resolved_adapter_path,
            device=device,
            dtype=dtype,
            max_new_tokens=max_new_tokens,
            merge_adapter=merge_adapter,
        )

    def predict(self, text: str) -> DetectionResult:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Detector input must be a non-empty string.")

        prediction = self._detector.predict(text)
        label = (
            DetectionLabel.INJECTION
            if prediction.label == 1
            else DetectionLabel.BENIGN
        )
        return DetectionResult(
            label=label,
            detector_name=self.name,
            rationale=f"M3 LoRA classifier returned label {prediction.label}.",
        )
