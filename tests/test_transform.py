from fastapi_inference.transform import transform_to_input
import torch



def test_transform(image_bio):
    model_input = transform_to_input(image_bio)
    assert model_input.shape == torch.Size([1, 3, 224, 224])