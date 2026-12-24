from fastapi import FastAPI

from tiktok_youtube_prediction.api.routes import router

app = FastAPI(
    title="TikTok / YouTube View Prediction API",
    description="Predict accumulated TikTok video views from Shofo features.",
    version="0.1.0",
)
app.include_router(router)
