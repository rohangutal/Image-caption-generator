"""Inference utilities for generating captions from new images."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array, load_img
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer


DEFAULT_START_TOKEN = "startseq"
DEFAULT_END_TOKEN = "endseq"


def load_pickle(path: Path):
    """Load a pickle artifact from disk."""
    with path.open("rb") as file:
        return pickle.load(file)


def create_index_to_word(tokenizer: Tokenizer) -> dict[int, str]:
    """Create a reverse lookup from tokenizer index to word."""
    return {index: word for word, index in tokenizer.word_index.items()}


def load_cnn_feature_extractor():
    """Load the same ResNet50 feature extractor used during preprocessing."""
    return ResNet50(weights="imagenet", include_top=False, pooling="avg")


def extract_image_feature(
    image_path: str | Path,
    cnn_model=None,
    image_size: tuple[int, int] = (224, 224),
) -> np.ndarray:
    """Extract a single ResNet50 feature vector from an image path."""
    image = load_img(image_path, target_size=image_size)
    image = img_to_array(image)
    image = np.expand_dims(image, axis=0)
    image = preprocess_input(image)

    if cnn_model is None:
        cnn_model = load_cnn_feature_extractor()

    return cnn_model.predict(image, verbose=0)[0]


def clean_generated_caption(
    words: list[str],
    start_token: str,
    end_token: str,
    unknown_token: str | None,
) -> str:
    """Remove boundary and unknown tokens from a generated caption."""
    tokens_to_remove = {start_token, end_token}
    if unknown_token:
        tokens_to_remove.add(unknown_token)

    clean_words = [word for word in words if word not in tokens_to_remove]
    return " ".join(clean_words).strip()


def generate_caption_from_feature(
    model,
    tokenizer: Tokenizer,
    max_length: int,
    image_feature: np.ndarray,
    start_token: str = DEFAULT_START_TOKEN,
    end_token: str = DEFAULT_END_TOKEN,
) -> str:
    """Generate a caption from an already extracted image feature vector.

    Greedy search starts with the start token, predicts one word at a time with
    argmax, and stops when the end token or max caption length is reached.
    """
    index_to_word = create_index_to_word(tokenizer)
    generated_words = [start_token]

    image_feature = np.asarray(image_feature, dtype=np.float32)
    if image_feature.ndim == 1:
        image_feature = np.expand_dims(image_feature, axis=0)

    for _ in range(max_length):
        sequence = tokenizer.texts_to_sequences([" ".join(generated_words)])[0]
        sequence = pad_sequences([sequence], maxlen=max_length, padding="post")

        predictions = model.predict([image_feature, sequence], verbose=0)
        predicted_index = int(np.argmax(predictions[0]))
        predicted_word = index_to_word.get(predicted_index)

        # Index 0 is padding, and missing indexes cannot be converted to words.
        if predicted_word is None:
            break

        generated_words.append(predicted_word)

        if predicted_word == end_token:
            break

    return clean_generated_caption(
        generated_words,
        start_token=start_token,
        end_token=end_token,
        unknown_token=tokenizer.oov_token,
    )


def predict_caption(
    image_path: str | Path,
    model,
    tokenizer: Tokenizer,
    max_length: int,
    cnn_model=None,
    start_token: str = DEFAULT_START_TOKEN,
    end_token: str = DEFAULT_END_TOKEN,
) -> str:
    """Extract image features and return a generated caption for one image."""
    image_feature = extract_image_feature(image_path, cnn_model=cnn_model)
    return generate_caption_from_feature(
        model=model,
        tokenizer=tokenizer,
        max_length=max_length,
        image_feature=image_feature,
        start_token=start_token,
        end_token=end_token,
    )


def load_inference_artifacts(
    model_path: str | Path = "models/best_caption_model.keras",
    tokenizer_path: str | Path = "data/tokenizer.pkl",
    metadata_path: str | Path = "data/metadata.pkl",
):
    """Load the trained model, tokenizer, and caption metadata for inference."""
    model = load_model(model_path)
    tokenizer = load_pickle(Path(tokenizer_path))
    metadata = load_pickle(Path(metadata_path))
    return model, tokenizer, metadata


def generate_caption(image_path: str | Path) -> str:
    """Convenience function using the project's default saved artifacts."""
    model, tokenizer, metadata = load_inference_artifacts()
    return predict_caption(
        image_path=image_path,
        model=model,
        tokenizer=tokenizer,
        max_length=metadata["max_length"],
        start_token=metadata.get("start_token", DEFAULT_START_TOKEN),
        end_token=metadata.get("end_token", DEFAULT_END_TOKEN),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a caption for an image.")
    parser.add_argument("image", type=Path, help="Path to the image to caption.")
    parser.add_argument(
        "--model",
        default="models/best_caption_model.keras",
        type=Path,
        help="Path to the trained Keras caption model.",
    )
    parser.add_argument(
        "--tokenizer",
        default="data/tokenizer.pkl",
        type=Path,
        help="Path to the fitted tokenizer pickle.",
    )
    parser.add_argument(
        "--metadata",
        default="data/metadata.pkl",
        type=Path,
        help="Path to preprocessing metadata pickle.",
    )
    args = parser.parse_args()

    model, tokenizer, metadata = load_inference_artifacts(
        model_path=args.model,
        tokenizer_path=args.tokenizer,
        metadata_path=args.metadata,
    )
    cnn_model = load_cnn_feature_extractor()

    caption = predict_caption(
        image_path=args.image,
        model=model,
        tokenizer=tokenizer,
        max_length=metadata["max_length"],
        cnn_model=cnn_model,
        start_token=metadata.get("start_token", DEFAULT_START_TOKEN),
        end_token=metadata.get("end_token", DEFAULT_END_TOKEN),
    )
    print(f"Caption: {caption}")


if __name__ == "__main__":
    main()
