import pytest
from fastapi.testclient import TestClient
from app import app, infer, calculate_prediction
from fastapi_inference.byte_io import build_bytes_io

client = TestClient(app)
TEST_URL = "https://github.com/pytorch/hub/raw/master/images/dog.jpg"

def test_predict():
    response = client.post("/predict", json={"image_url": TEST_URL})

    assert response.status_code == 200
    assert isinstance(response.json(), dict)
    assert isinstance(response.json().get("prediction"), str)

@pytest.fixture
def image_bio():
    return build_bytes_io(TEST_URL)

def test_infer(image_bio):
    output = infer(image_bio)
    assert output.shape == (1, 1000)

def test_calculate_prediction(image_bio):
    output = infer(image_bio)
    predicted_category = calculate_prediction(output)
    assert isinstance(predicted_category, str)
