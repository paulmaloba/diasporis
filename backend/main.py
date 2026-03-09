from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from detector import DiasporisDetector
import uvicorn
import os

app = FastAPI(title="Diasporis MVP")

# CORS for Vercel frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict in production
    allow_methods=["*"],
    allow_headers=["*"],
)

detector = DiasporisDetector()


@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    """
    Analyze uploaded image for AI-generated content
    """
    try:
        # Read image
        contents = await file.read()

        # Run detection
        result = await detector.analyze(contents)

        return {
            "success": True,
            "confidence": result["confidence"],
            "verdict": result["verdict"],
            "evidence": result["evidence"],
            "explanation": result["explanation"]
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }


@app.get("/health")
async def health_check():
    return {"status": "healthy", "version": "0.1.0-alpha"}


# if __name__ == "__main__":
#     uvicorn.run(app, host="0.0.0.0", port=8000)
if __name__ == "__main__":
    # Railway provides PORT environment variable
    # Default to 8000 for local development
    port = int(os.environ.get("PORT", 8000))

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=port,
        log_level="info"
    )