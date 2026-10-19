"""Minimal inference-only copy of MoGe-2 (https://github.com/microsoft/MoGe, commit 74fbce0).

MoGe is MIT licensed (see LICENSE in this folder); the DINOv2 backbone files under modules/dinov2 are
Apache-2.0 (Meta Platforms, Inc.), with their headers kept. Changes: training, ONNX, sparse/refiner
modules and the utils3d dependency removed; depth/intrinsics recovery reimplemented in model.py.
Weights are not included: they are downloaded from the official Hugging Face repo at run time."""
from .model import MoGeModel

__all__ = ["MoGeModel"]
