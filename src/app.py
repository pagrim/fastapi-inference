from fastapi import FastAPI

import torch
from torchvision import transforms
from PIL import Image
from fastapi_inference.byte_io import build_bytes_io, fetch_labels
import logging
from io import BytesIO


logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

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
    output = infer(bio)
    predicted_category = calculate_prediction(output)
    return {"prediction": predicted_category}

def infer(bio: BytesIO):
    img = Image.open(bio).convert('RGB')
    tsr = transform(img)
    input_batch = tsr.unsqueeze(0)
    logger.info("Input of shape %s", input_batch.shape)
    model = load_model()
    output = model(input_batch)
    return output

def calculate_prediction(output):
    probs = torch.nn.functional.softmax(output[0], dim=0)
    logger.debug("First 10 class probabilities: %s", probs[:10])
    max_idx = torch.argmax(probs)
    logger.debug("Max index: %d", max_idx)
    labels = fetch_labels()
    predicted_category = str(labels[max_idx])
    return predicted_category



