from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def test_predict(test_url):
    response = client.post("/predict", json={"image_url": test_url})

    assert response.status_code == 200
    assert isinstance(response.json(), dict)
    assert isinstance(response.json().get("prediction"), str)
