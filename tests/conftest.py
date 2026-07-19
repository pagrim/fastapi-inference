import pytest
from fastapi_inference.byte_io import build_bytes_io

@pytest.fixture
def test_url():
    return "https://github.com/pytorch/hub/raw/master/images/dog.jpg"

@pytest.fixture
def image_bio(test_url):
    return build_bytes_io(test_url)

@pytest.fixture
def test_labels():
    return ["cat", "dog", "bear", "lizard", "sealion"]