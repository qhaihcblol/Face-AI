import os
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import onnx
import onnxruntime as ort
from onnxruntime.tools import optimize_onnx_model as optimizer
import numpy as np
from src.models.iresnet_agrmodel import AdvancedAGRModel
from src.models.iresnet import iresnet50
from src.utils.utils import load_model


class AGRONNXWrapper(nn.Module):

    def __init__(self, model: AdvancedAGRModel):
        super().__init__()
        self.model = model

    @torch.no_grad()
    def forward(self, images: torch.Tensor):
        out = self.model(images)
        return (
            out["age"],
            out["gender"],
            out["race"],
        )


def export_to_onnx(model, output_path, device="cpu"):
    model.eval()

    wrapper = AGRONNXWrapper(model).to(device)
    dummy = torch.randn(1, 3, 112, 112, device=device)

    torch.onnx.export(
        wrapper,
        (dummy,),
        output_path,
        opset_version=18,
        input_names=["input"],
        output_names=["age", "gender", "race"],
        dynamic_axes={
            "input": {0: "batch"},
            "age": {0: "batch"},
            "gender": {0: "batch"},
            "race": {0: "batch"},
        },
    )

    print(f"[ONNX] Exported to {output_path}")


def test_pth_onnx(model, onnx_path, device="cpu", num_tests=5):
    model.eval()
    wrapper = AGRONNXWrapper(model).to(device)

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    for i in range(num_tests):
        x = torch.randn(1, 3, 112, 112, device=device)

        with torch.no_grad():
            pth_out = wrapper(x)
            pth_out = [t.cpu().numpy() for t in pth_out]

        ort_out = sess.run(None, {input_name: x.cpu().numpy()})

        for name, a, b in zip(["age", "gender", "race"], pth_out, ort_out):
            diff = np.abs(a - b)
            print(f"[{name}] mean={diff.mean():.6e}, max={diff.max():.6e}")


def parse_args():
    parser = argparse.ArgumentParser(description="Export iResNet model to ONNX")
    parser.add_argument(
        "--model-path",
        type=str,
        default="checkpoints/iresnet50/phase3_best.pth",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default="onnx/iresnet50/phase3_best.onnx",
    )
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def main(args):
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)

    # 1. Build backbone
    backbone = iresnet50()
    # 2. Build model
    model = AdvancedAGRModel(backbone=backbone)

    ckpt = load_model(args.model_path, model, device=torch.device(args.device))

    # 3. Export
    export_to_onnx(model, args.output_path, args.device)

    # 4. Verify
    test_pth_onnx(model, args.output_path, args.device)


if __name__ == "__main__":
    args = parse_args()
    main(args)
