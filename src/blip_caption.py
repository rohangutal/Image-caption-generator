"""Lightweight BLIP image captioning with Hugging Face Transformers."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from PIL import Image


MODEL_NAME = "Salesforce/blip-image-captioning-base"


def _load_dependencies():
    """Import ML dependencies only when captioning is requested."""
    try:
        import torch
        from transformers import BlipForConditionalGeneration, BlipProcessor
    except ImportError as error:
        raise RuntimeError(
            "BLIP dependencies are missing. Install them with: "
            "python -m pip install torch transformers"
        ) from error

    return torch, BlipProcessor, BlipForConditionalGeneration


def get_device() -> str:
    """Return cuda when available, otherwise cpu."""
    torch, _, _ = _load_dependencies()
    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)
def load_blip_model() -> tuple[Any, Any, str]:
    """Load the BLIP processor and model once for better performance."""
    torch, BlipProcessor, BlipForConditionalGeneration = _load_dependencies()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    processor = BlipProcessor.from_pretrained(MODEL_NAME)
    model = BlipForConditionalGeneration.from_pretrained(MODEL_NAME)
    model.to(device)
    model.eval()

    return processor, model, device


def load_image(image: str | Path | Image.Image) -> Image.Image:
    """Accept an image path or PIL image and return an RGB PIL image."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")

    if isinstance(image, (str, Path)):
        image_path = Path(image)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        return Image.open(image_path).convert("RGB")

    raise TypeError("image must be a file path or PIL.Image.Image instance")


def generate_blip_caption(
    image: str | Path | Image.Image,
    max_new_tokens: int = 50,
    num_beams: int = 5,
) -> str:
    """Generate a caption using the lightweight pretrained BLIP model.

    Args:
        image: Image file path or PIL Image.
        max_new_tokens: Maximum number of new caption tokens to generate.
        num_beams: Beam-search width for stronger captions.

    Returns:
        A clean generated caption.
    """
    try:
        torch, _, _ = _load_dependencies()
        processor, model, device = load_blip_model()
        pil_image = load_image(image)

        inputs = processor(images=pil_image, return_tensors="pt").to(device)

        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
            )

        captions = processor.batch_decode(generated_ids, skip_special_tokens=True)
        return captions[0].strip() if captions else ""
    except Exception as error:
        raise RuntimeError(f"BLIP caption generation failed: {error}") from error


def generate_blip2_caption(image: str | Path | Image.Image, **kwargs) -> str:
    """Backward-compatible alias for older app code."""
    return generate_blip_caption(image, **kwargs)


def main() -> None:
    """Small CLI for testing BLIP captioning."""
    import argparse

    parser = argparse.ArgumentParser(description="Generate an image caption with BLIP.")
    parser.add_argument("image", type=Path, help="Path to the image to caption.")
    args = parser.parse_args()

    caption = generate_blip_caption(args.image)
    print(f"Caption: {caption}")


if __name__ == "__main__":
    main()
