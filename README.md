# Vision Explain

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab)](https://www.python.org/)
[![CI](https://github.com/altarbuyukdogan/vision-explain/actions/workflows/ci.yml/badge.svg)](https://github.com/altarbuyukdogan/vision-explain/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Inspect image classification predictions with Grad-CAM visual explanations.

Vision Explain is a local-first CLI and Python toolkit for visualizing which image regions influence PyTorch classification predictions.

![A Vision Explain report showing the original image, heatmap, and overlay](assets/report-preview.png)

It turns one image and a supported torchvision model into ranked predictions, a class-specific heatmap, an overlay, stable JSON, and a standalone HTML report. Everything runs locally: images, predictions, and metadata are never sent to Vision Explain or another remote service.

> **Important:** Grad-CAM is an attribution visualization. It highlights regions associated with a model output, but it is not a causal explanation and should not be treated as proof of reliable reasoning.

## Features

- Six explicitly supported torchvision classifiers with their official preprocessing
- Predicted-class or manually selected-class Grad-CAM
- CPU support and optional CUDA selection
- JPEG, PNG, WebP, BMP, and TIFF input with orientation and size validation
- Deterministic PNG, JSON, self-contained HTML, and concise terminal output
- Reusable Python API for official or already-instantiated custom models
- No telemetry, hosted component, arbitrary checkpoint loading, or third-party attribution package

## Install

Vision Explain requires Python 3.11 or newer.

```bash
python -m pip install -e .
```

For development:

```bash
python -m pip install -e ".[dev]"
```

This repository has not claimed a PyPI release. Torchvision may download official pretrained weights on the first run and caches them through PyTorch afterward. Your input image is never uploaded.

## Quick start

```bash
vision-explain analyze \
  --model resnet18 \
  --image examples/images/dog.jpg \
  --output-dir outputs/dog
```

The command writes:

```text
outputs/dog/
├── original.png
├── heatmap.png
├── overlay.png
├── result.json
└── report.html
```

Typical terminal output is intentionally compact:

```text
Vision Explain

Image: examples/images/dog.jpg (615x599)
Model: resnet18
Weights: DEFAULT
Device: cpu
Target layer: layer4.1.conv2

Top predictions
1  golden retriever       92.7%
2  Labrador retriever      2.4%

Explained class
golden retriever — 92.7% (class 207)
```

## CLI

```text
vision-explain analyze \
  --model MODEL_NAME \
  --image IMAGE_PATH \
  [--weights DEFAULT] \
  [--class-index CLASS_INDEX] \
  [--top-k 5] \
  [--device auto] \
  [--target-layer auto] \
  [--output-dir outputs] \
  [--output-json result.json] \
  [--output-html report.html] \
  [--alpha 0.45] \
  [--colormap jet] \
  [--no-color] [--debug]
```

`auto` target-layer selection is recommended. An explicit dotted child-module path such as `layer4.2.conv3` or `features.12` is resolved without evaluating Python. Available colormaps are `jet`, `inferno`, `magma`, and `viridis`.

### Supported models

| CLI name | Display name | Automatic target layer |
|---|---|---|
| `resnet18` | ResNet 18 | `layer4.1.conv2` |
| `resnet50` | ResNet 50 | `layer4.2.conv3` |
| `mobilenet_v3_small` | MobileNet V3 Small | `features.12.0` |
| `mobilenet_v3_large` | MobileNet V3 Large | `features.16.0` |
| `efficientnet_b0` | EfficientNet B0 | `features.8.0` |
| `densenet121` | DenseNet 121 | `features.norm5` |

## Python API

Official torchvision model:

```python
from vision_explain import analyze_image

result = analyze_image(
    image_path="photo.jpg",
    model_name="resnet50",
    weights="DEFAULT",
    top_k=5,
    device="auto",
)
print(result.top_predictions[0].label)
result.save_outputs("outputs/photo")
```

Already-instantiated custom classifier:

```python
from vision_explain import ImageExplainer

explainer = ImageExplainer(
    model=my_model,
    target_layer=my_model.features[-1],
    class_names=["cat", "dog", "bird"],
    preprocessing=my_transform,
    device="cpu",
)
result = explainer.explain("photo.jpg", class_index=1, top_k=3)
result.save_outputs("outputs/custom")
```

Custom outputs must be a logits tensor shaped `[1, num_classes]`; preprocessing must return `[C, H, W]`. Vision Explain does not infer custom architectures or output conventions. The model's original training/evaluation mode is restored after analysis.

## Reports and interpretation

`report.html` embeds all three PNGs as data URLs, so it opens locally without a server or network connection. It includes runtime versions, input dimensions, the selected class, predictions, warnings, and interpretation limits. `result.json` uses schema version `1.0`; probabilities remain numeric values from 0 to 1.

Grad-CAM spatially averages the gradient of a selected class logit with respect to the target feature maps, uses those averages as channel weights, applies ReLU, and normalizes the result. Attribution depends on the chosen layer. Later convolutional layers typically offer stronger semantics with coarser spatial resolution.

Device behavior is explicit: `auto` selects CUDA when available and otherwise reports its CPU fallback; `cpu` never selects CUDA; `cuda` fails if CUDA is unavailable.

## Security and privacy

The CLI only constructs the explicit torchvision models above and uses official weight enums. It intentionally does **not** call `torch.load()` on user paths or accept arbitrary `.pt`/`.pth` files because pickle-based checkpoints may execute code. Custom models are accepted only as already-instantiated Python objects. See [SECURITY.md](SECURITY.md).

Image processing is local and Vision Explain collects no telemetry. Official weights may be fetched through PyTorch infrastructure. Pillow decoding still processes untrusted binary input, so the tool enforces a default 50-million-pixel limit but cannot eliminate decoder risk.

## Architecture

- `torchvision_registry.py` defines supported models, official weights, transforms, and target layers.
- `image_io.py` owns decoding, EXIF orientation, RGB conversion, and limits.
- `prediction.py` validates classification logits and deterministically ranks probabilities.
- `gradcam.py` owns attribution and scoped hook cleanup.
- `layers.py` resolves target modules safely.
- `visualization.py` creates resized heatmaps and overlays.
- `models.py` contains stable typed report models.
- `reporting/` adapts results to terminal and standalone HTML.
- `api.py` exposes the pretrained and custom-model interfaces.
- `cli.py` is a thin Typer wrapper.

## Development

The test suite uses a deterministic tiny CNN and generated images; it does not need CUDA, internet access, or pretrained downloads.

```bash
ruff check .
ruff format --check .
mypy src
pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow.

## Limitations and roadmap

Version 0.1.0 analyzes one image at a time and only classification logits from the listed torchvision models or a deliberately configured custom model. It does not support model training, arbitrary checkpoints, batches, video, detection, segmentation, ONNX, TensorFlow, LIME, SHAP, Integrated Gradients, remote APIs, or a web application.

Potential later work, after the single-image contract remains stable, includes carefully tested additional torchvision classifiers and an exactly-two-class comparison report. Broader attribution frameworks are intentionally outside the current scope.

## Contributing and license

Issues and focused pull requests are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) and report sensitive findings as described in [SECURITY.md](SECURITY.md).

Vision Explain is available under the [MIT License](LICENSE).
