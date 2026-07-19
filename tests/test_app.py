import torch
from fastapi.testclient import TestClient
from app import app, transform_to_input, calculate_prediction

client = TestClient(app)

def test_predict(test_url):
    response = client.post("/predict", json={"image_url": test_url})

    assert response.status_code == 200
    assert isinstance(response.json(), dict)
    assert isinstance(response.json().get("prediction"), str)

def test_calculate_prediction(test_labels):
    mock_probs = torch.tensor([0.1, 0.2, 0.4, 0.1, 0.2])
    mock_output = mock_probs.unsqueeze(0)
    predicted_category = calculate_prediction(mock_output, test_labels)
    assert predicted_category == "bear" # from fixture in conftest.py
