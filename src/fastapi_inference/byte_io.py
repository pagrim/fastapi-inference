from io import BytesIO

import requests
from fastapi import HTTPException


def build_bytes_io(image_url: str):
    response = requests.get(image_url)
    if response.status_code != 200 or not response.content:
        raise HTTPException(404, f"Unable to locate image at url {image_url}")
    img_bytes_io = BytesIO(response.content)
    return img_bytes_io


LABELS_URL = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"


def fetch_labels():
    label_bytes = requests.get(LABELS_URL).content
    bio = BytesIO(label_bytes)
    labels = [s.strip().decode() for s in bio.readlines()]
    return labels
