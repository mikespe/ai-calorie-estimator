"""Application configuration."""
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    """Model configuration."""
    model_id: str = "Qwen/Qwen2-VL-2B-Instruct"
    max_new_tokens: int = 50
    torch_dtype: str = "float16"


@dataclass(frozen=True)
class APIConfig:
    """API configuration."""
    host: str = "0.0.0.0"
    port: int = 8000
    allowed_origins: tuple = (
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
    )
    max_file_size_mb: int = 10
    allowed_image_types: tuple = ("image/jpeg", "image/png", "image/webp", "image/gif")


@dataclass(frozen=True)
class CalorieConfig:
    """Calorie estimation configuration."""
    min_calories: int = 50
    max_calories: int = 5000


# Load from environment or use defaults
MODEL_CONFIG = ModelConfig(
    model_id=os.getenv("MODEL_ID", ModelConfig.model_id),
)

API_CONFIG = APIConfig(
    host=os.getenv("API_HOST", APIConfig.host),
    port=int(os.getenv("API_PORT", APIConfig.port)),
)

CALORIE_CONFIG = CalorieConfig()

# Few-shot prompt template
CALORIE_PROMPT = """You are an expert nutritionist and calorie estimation specialist. Analyze the food in this image and estimate the total calories.

Reference examples for calibration:
- Grilled chicken breast (6oz) with steamed broccoli (1 cup) and brown rice (1/2 cup): 450 calories
- Large slice of pepperoni pizza: 300 calories
- Caesar salad with grilled chicken and dressing: 470 calories
- Cheeseburger with fries (medium): 950 calories
- Bowl of oatmeal with banana and honey: 350 calories
- Plate of spaghetti with meat sauce (2 cups): 670 calories

Look at the portion sizes carefully. Estimate the total calories for the entire meal shown in the image.

Respond with ONLY a single integer number representing the estimated total calories. No other text."""
