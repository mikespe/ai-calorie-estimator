"""Model service for calorie estimation."""
import re
from dataclasses import dataclass
from PIL import Image
import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

from config import MODEL_CONFIG, CALORIE_CONFIG, CALORIE_PROMPT


@dataclass
class CalorieEstimate:
    """Result of calorie estimation."""
    calories: int
    raw_response: str


class VisionModelService:
    """Service for vision-based calorie estimation."""

    def __init__(self):
        self._model = None
        self._processor = None

    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._model is not None and self._processor is not None

    def load(self) -> None:
        """Load model into memory."""
        if self.is_loaded:
            return

        dtype = getattr(torch, MODEL_CONFIG.torch_dtype)
        self._model = Qwen2VLForConditionalGeneration.from_pretrained(
            MODEL_CONFIG.model_id,
            torch_dtype=dtype,
            device_map="auto",
        )
        self._processor = AutoProcessor.from_pretrained(MODEL_CONFIG.model_id)

    def unload(self) -> None:
        """Unload model and free memory."""
        if self._model is not None:
            del self._model
            self._model = None
        if self._processor is not None:
            del self._processor
            self._processor = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def estimate_calories(self, image: Image.Image) -> CalorieEstimate:
        """
        Estimate calories from a meal image.

        Args:
            image: PIL Image of the meal

        Returns:
            CalorieEstimate with calories and raw model response

        Raises:
            RuntimeError: If model is not loaded
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded")

        response = self._generate_response(image)
        calories = self._extract_calories(response)

        return CalorieEstimate(calories=calories, raw_response=response)

    def _generate_response(self, image: Image.Image) -> str:
        """Generate model response for the image."""
        messages = [
            {"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": CALORIE_PROMPT}
            ]}
        ]

        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)

        inputs = self._processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        ).to(self._model.device)

        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=MODEL_CONFIG.max_new_tokens,
            )

        generated_ids = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, output_ids)
        ]

        return self._processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

    @staticmethod
    def _extract_calories(response: str) -> int:
        """Extract calorie number from model response."""
        # Find numbers that look like calorie counts (2-5 digits)
        numbers = re.findall(r'\b(\d{2,5})\b', response)

        for num_str in reversed(numbers):
            calories = int(num_str)
            if CALORIE_CONFIG.min_calories <= calories <= CALORIE_CONFIG.max_calories:
                return calories

        # Fallback: any number in valid range
        all_numbers = re.findall(r'\d+', response)
        for num_str in reversed(all_numbers):
            num = int(num_str)
            if CALORIE_CONFIG.min_calories <= num <= CALORIE_CONFIG.max_calories:
                return num

        return 0


# Singleton instance
model_service = VisionModelService()
