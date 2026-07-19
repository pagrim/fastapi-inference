import requests
from io import BytesIO

from fastapi import HTTPException


def build_bytes_io(image_url: str):
    try:
        img_bytes = requests.get(image_url).content
    except Exception as e:
        raise HTTPException(404, "Unable to locate image at url {}, caused {}".format(image_url, e))
    img_bytes_io = BytesIO(img_bytes)
    return img_bytes_io

LABELS_URL = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
def fetch_labels():
    label_bytes = requests.get(LABELS_URL).content
    bio = BytesIO(label_bytes)
    labels = [s.strip().decode() for s in bio.readlines()]
    return labels