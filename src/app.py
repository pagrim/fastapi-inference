from fastapi import FastAPI

import torch
from fastapi_inference.byte_io import build_bytes_io, fetch_labels
from fastapi_inference.transform import transform_to_input
import logging


logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)

def load_model():
    model = torch.hub.load(repo_or_dir="pytorch/vision", model="resnet18", weights="ResNet18_Weights.IMAGENET1K_V1")
    model.eval()
    return model

app = FastAPI()

@app.post('/predict')
def predict(request: dict):
    image_url = request['image_url']
    logger.info("Received image_url: %s", image_url)
    bio = build_bytes_io(image_url)
    model = load_model()
    model_input = transform_to_input(bio)
    output = model(model_input)
    logger.debug("Output shape: %s", output.shape)
    labels = fetch_labels()
    predicted_category = calculate_prediction(output, labels)
    return {"prediction": predicted_category}

def calculate_prediction(output, labels):
    logger.debug("Output shape: %s", output.shape)
    probs = torch.nn.functional.softmax(output[0], dim=0)
    logger.debug("Probs shape %s", probs.shape)
    max_idx = torch.argmax(probs)
    logger.debug("Max index: %d", max_idx)
    predicted_category = str(labels[max_idx])
    return predicted_category



