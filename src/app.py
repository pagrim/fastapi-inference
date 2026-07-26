import logging
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI

from fastapi_inference.byte_io import build_bytes_io, fetch_labels
from fastapi_inference.predict import calculate_prediction
from fastapi_inference.transform import transform_to_input

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)


def load_model():
    model = torch.hub.load(
        repo_or_dir="pytorch/vision",
        model="resnet18",
        weights="ResNet18_Weights.IMAGENET1K_V1",
    )
    model.eval()
    return model


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model()
    app.state.labels = fetch_labels()
    logger.info("Started application, loaded model and labels")
    yield
    app.state.model = None
    app.state.labels = None
    logger.info("Finished application")


app = FastAPI(lifespan=lifespan)


@app.post("/predict")
def predict(request: dict):
    image_url = request["image_url"]
    logger.info("Received image_url: %s", image_url)
    bio = build_bytes_io(image_url)
    model = app.state.model
    model_input = transform_to_input(bio)
    output = model(model_input)
    logger.debug("Output shape: %s", output.shape)
    labels = app.state.labels
    predicted_category = calculate_prediction(output, labels)
    return {"prediction": predicted_category}
