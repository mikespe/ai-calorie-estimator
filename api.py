"""FastAPI application for calorie estimation."""
import io
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image

from config import API_CONFIG, MODEL_CONFIG
from services import model_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage model lifecycle."""
    print(f"Loading model: {MODEL_CONFIG.model_id}")
    model_service.load()
    print("Model loaded successfully!")
    yield
    print("Shutting down...")
    model_service.unload()


app = FastAPI(
    title="Calorie Estimator API",
    description="Upload a meal image to get a calorie estimate",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(API_CONFIG.allowed_origins),
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Calorie Estimator API",
        "version": "1.0.0",
        "endpoints": {
            "/": "API information (this endpoint)",
            "/health": "Health check",
            "/estimate": "POST - Estimate calories from meal image",
            "/docs": "Interactive API documentation",
        },
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": model_service.is_loaded,
        "model_id": MODEL_CONFIG.model_id,
    }


@app.post("/estimate")
async def estimate_calories(file: UploadFile = File(...)):
    """
    Estimate calories from a meal image.

    Args:
        file: Image file (JPEG, PNG, WebP, GIF)

    Returns:
        JSON with estimated_calories and raw_response
    """
    _validate_model_ready()
    _validate_file_type(file)
    image = await _read_image(file)

    result = model_service.estimate_calories(image)

    return JSONResponse(content={
        "estimated_calories": result.calories,
        "raw_response": result.raw_response,
    })


def _validate_model_ready() -> None:
    """Raise if model is not ready."""
    if not model_service.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")


def _validate_file_type(file: UploadFile) -> None:
    """Validate uploaded file is an allowed image type."""
    if not file.content_type:
        raise HTTPException(status_code=400, detail="Missing content type")

    if file.content_type not in API_CONFIG.allowed_image_types:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Allowed: {', '.join(API_CONFIG.allowed_image_types)}"
        )


async def _read_image(file: UploadFile) -> Image.Image:
    """Read and validate image from upload."""
    try:
        data = await file.read()

        # Check file size
        size_mb = len(data) / (1024 * 1024)
        if size_mb > API_CONFIG.max_file_size_mb:
            raise HTTPException(
                status_code=400,
                detail=f"File too large. Max size: {API_CONFIG.max_file_size_mb}MB"
            )

        return Image.open(io.BytesIO(data)).convert("RGB")

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=API_CONFIG.host, port=API_CONFIG.port)
