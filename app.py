from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from transformers import SegformerForSemanticSegmentation


MODEL_PATH = Path("model/best_segformer.pth")
MODEL_NAME = "nvidia/segformer-b4-finetuned-ade-512-512"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 10
IMG_SIZE = 512

CLASS_NAMES = [
    "background",
    "building flooded",
    "building non-flooded",
    "grass",
    "pool",
    "road flooded",
    "road non-flooded",
    "tree",
    "vehicle",
    "water",
]

PALETTE = np.array(
    [
        [0, 0, 0],
        [220, 20, 60],
        [255, 160, 122],
        [60, 179, 113],
        [65, 105, 225],
        [255, 215, 0],
        [210, 180, 140],
        [34, 139, 34],
        [255, 140, 0],
        [0, 191, 255],
    ],
    dtype=np.uint8,
)


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ["model_state_dict", "state_dict", "model", "net", "weights"]:
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]
        return checkpoint

    raise ValueError("Unsupported checkpoint format.")


def clean_keys(state_dict):
    cleaned = {}

    for key, value in state_dict.items():
        new_key = key

        for prefix in ["module.", "model."]:
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix):]

        cleaned[new_key] = value

    return cleaned


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found at {MODEL_PATH}. "
            "Make sure model/best_segformer.pth exists."
        )

    model = SegformerForSemanticSegmentation.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_CLASSES,
        ignore_mismatched_sizes=True,
    )

    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    state_dict = clean_keys(extract_state_dict(checkpoint))

    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    model.to(DEVICE)
    model.eval()

    print(f"Loaded checkpoint from: {MODEL_PATH}")
    print(f"Backbone: {MODEL_NAME}")
    print(f"Device: {DEVICE}")

    if missing:
        print(f"Missing keys: {len(missing)}")
    if unexpected:
        print(f"Unexpected keys: {len(unexpected)}")

    return model


model = load_model()


def preprocess(image):
    image = ImageOps.exif_transpose(image).convert("RGB")
    original_size = image.size

    resized = image.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = np.array(resized).astype(np.float32) / 255.0

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    arr = (arr - mean) / std
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float()

    return tensor, original_size


def mask_to_color(mask):
    return PALETTE[mask]


def make_overlay(image, mask, alpha=0.45):
    image_np = np.array(image.convert("RGB"))

    color_mask = mask_to_color(mask)
    color_mask = cv2.resize(
        color_mask,
        (image_np.shape[1], image_np.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )

    overlay = cv2.addWeighted(image_np, 1 - alpha, color_mask, alpha, 0)
    return Image.fromarray(overlay)


def generate_report(mask):
    total_pixels = mask.size

    counts = {}
    percentages = {}

    for class_id in range(NUM_CLASSES):
        count = int((mask == class_id).sum())
        counts[class_id] = count
        percentages[class_id] = count / total_pixels * 100

    flooded_infrastructure = percentages[1] + percentages[5]
    water_related_coverage = (
        percentages[1]
        + percentages[4]
        + percentages[5]
        + percentages[9]
    )

    if flooded_infrastructure < 5:
        severity = "Low"
    elif flooded_infrastructure < 15:
        severity = "Moderate"
    elif flooded_infrastructure < 30:
        severity = "High"
    else:
        severity = "Critical"

    lines = [
        "## Flood Impact Summary",
        "",
        f"**Severity:** {severity}",
        f"**Flooded infrastructure:** {flooded_infrastructure:.2f}%",
        f"**Water-related coverage:** {water_related_coverage:.2f}%",
        "",
        "### Class Coverage",
    ]

    for class_id, class_name in enumerate(CLASS_NAMES):
        lines.append(
            f"- `{class_name}`: **{percentages[class_id]:.2f}%**"
        )

    lines.extend(
        [
            "",
            "### Interpretation",
            "This result is model-based decision support and should be verified with field data.",
        ]
    )

    return "\n".join(lines)


@torch.inference_mode()
def predict(image):
    if image is None:
        raise gr.Error("Upload gambar terlebih dahulu.")

    tensor, original_size = preprocess(image)
    tensor = tensor.to(DEVICE)

    outputs = model(pixel_values=tensor)
    logits = outputs.logits

    logits = F.interpolate(
        logits,
        size=(original_size[1], original_size[0]),
        mode="bilinear",
        align_corners=False,
    )

    pred_mask = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)

    overlay = make_overlay(image, pred_mask)
    color_mask = Image.fromarray(mask_to_color(pred_mask))
    report = generate_report(pred_mask)

    return overlay, color_mask, report


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload aerial flood image"),
    outputs=[
        gr.Image(type="pil", label="Overlay result"),
        gr.Image(type="pil", label="Segmentation mask"),
        gr.Markdown(label="Flood impact report"),
    ],
    title="FloodNet SegFormer Impact Analyzer",
    description=(
        "Upload aerial flood imagery to generate a semantic segmentation mask, "
        "overlay visualization, and flood impact summary."
    ),
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)