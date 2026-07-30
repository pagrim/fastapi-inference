# FastAPI Inference

This repo contains an example FastAPI service that accompanies a [blog post available here](https://pagrim.github.io/post/fastapi/). The service loads the [ResNet18 model from torchhub](https://pytorch.org/hub/pytorch_vision_resnet/) and serves requests containing a URL of an image, returning a prediction of the type of object in the image (although many are animals). The main branch contains recommended improvements to the FastAPI application. The `feature/before` branch contains the state before applying improvments.

# Usage
For development related tasks this repo uses `task`.
```yaml
task: Available tasks for this project:
* default:                  List all tasks
* send-local-request:       Send a local inference request to dev server. Usage IMG_URL=https://www.myimg.com task send-request
* start-dev:                Start local FastAPI server
```
