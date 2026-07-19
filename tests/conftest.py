import pytest
from pathlib import Path

@pytest.fixture
def test_url():
    return "https://github.com/pytorch/hub/raw/master/images/dog.jpg"

# Local fixture with the image above
@pytest.fixture
def test_image():
    f = open(Path(__file__).parent / "resources" / "dog.jpg", "rb")
    yield f
    f.close()


@pytest.fixture
def test_labels():
    return ["cat", "dog", "bear", "lizard", "sealion"]