from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import io
import re
from PIL import Image
import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

# Global model and processor
model = None
processor = None

# Model configuration - Qwen2-VL-2B fits easily in 8GB VRAM
MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"

# Few-shot prompt for calorie estimation
FEW_SHOT_PROMPT = """You are an expert nutritionist and calorie estimation specialist. Analyze the food in this image and estimate the total calories.

Reference examples for calibration:
- Grilled chicken breast (6oz) with steamed broccoli (1 cup) and brown rice (1/2 cup): 450 calories
- Large slice of pepperoni pizza: 300 calories
- Caesar salad with grilled chicken and dressing: 470 calories
- Cheeseburger with fries (medium): 950 calories
- Bowl of oatmeal with banana and honey: 350 calories
- Plate of spaghetti with meat sauce (2 cups): 670 calories

Look at the portion sizes carefully. Estimate the total calories for the entire meal shown in the image.

Respond with ONLY a single integer number representing the estimated total calories. No other text."""


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup, cleanup on shutdown."""
    global model, processor
    print(f"Loading model: {MODEL_ID}")

    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(MODEL_ID)

    print("Model loaded successfully!")
    yield

    # Cleanup
    del model
    del processor
    torch.cuda.empty_cache()


app = FastAPI(
    title="Calorie Estimator API",
    description="Upload a meal image to get a calorie estimate using Llama 3.2 Vision",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model_id": MODEL_ID,
    }


@app.post("/estimate_calories")
async def estimate_calories(file: UploadFile = File(...)):
    """
    Upload a meal image and get a calorie estimate.

    Returns:
        JSON with estimated_calories (int) and raw_response (str)
    """
    if model is None or processor is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    # Validate file type
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    try:
        # Read and open the image
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not process image: {str(e)}")

    # Prepare the prompt with few-shot examples (Qwen2-VL format)
    messages = [
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": FEW_SHOT_PROMPT}
        ]}
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt"
    ).to(model.device)

    # Generate response
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=50,
        )

    # Decode only the generated tokens (not the input)
    generated_ids = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(inputs.input_ids, output_ids)
    ]
    response = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

    # Extract the calorie estimate - find the last number in the response
    estimated_calories = extract_calories(response)

    return JSONResponse(content={
        "estimated_calories": estimated_calories,
        "raw_response": response,
    })


def extract_calories(response: str) -> int:
    """Extract calorie number from model response."""
    # Find all numbers in the response
    numbers = re.findall(r'\b(\d{2,5})\b', response)

    if numbers:
        # Take the last number (most likely the final answer)
        calories = int(numbers[-1])
        # Sanity check: meals typically 50-5000 calories
        if 50 <= calories <= 5000:
            return calories

    # Fallback: try to find any reasonable number
    all_numbers = re.findall(r'\d+', response)
    for num_str in reversed(all_numbers):
        num = int(num_str)
        if 50 <= num <= 5000:
            return num

    # Default if no valid number found
    return 0


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)