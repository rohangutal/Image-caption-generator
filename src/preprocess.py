"""Preprocess Flickr8k captions and optionally extract CNN image features."""

from __future__ import annotations

import argparse
import pickle
import re
import string
from collections import defaultdict
from pathlib import Path

import numpy as np
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array, load_img
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer


START_TOKEN = "startseq"
END_TOKEN = "endseq"


def clean_caption(caption: str) -> str:
    """Normalize one caption and add sequence boundary tokens."""
    caption = caption.lower()
    caption = caption.translate(str.maketrans("", "", string.punctuation))
    caption = re.sub(r"\s+", " ", caption).strip()
    words = [
        word
        for word in caption.split()
        if len(word) > 1 and word.isalpha()
    ]
    return f"{START_TOKEN} {' '.join(words)} {END_TOKEN}"


def load_captions(captions_path: Path, image_dir: Path) -> dict[str, list[str]]:
    """Load pipe-delimited Flickr8k captions grouped by image filename."""
    captions_by_image: dict[str, list[str]] = defaultdict(list)

    with captions_path.open("r", encoding="utf-8") as file:
        header = file.readline().strip().split("|")
        if header != ["image_name", "caption_number", "caption_text"]:
            raise ValueError(
                "Expected captions header: image_name|caption_number|caption_text"
            )

        for line in file:
            parts = line.strip().split("|", maxsplit=2)
            if len(parts) != 3:
                continue

            image_name, _, caption_text = parts
            if (image_dir / image_name).exists():
                captions_by_image[image_name].append(clean_caption(caption_text))

    return dict(captions_by_image)


def build_tokenizer(captions_by_image: dict[str, list[str]]) -> Tokenizer:
    """Fit a Keras tokenizer on cleaned captions."""
    all_captions = [
        caption
        for image_captions in captions_by_image.values()
        for caption in image_captions
    ]
    tokenizer = Tokenizer(oov_token="unk")
    tokenizer.fit_on_texts(all_captions)
    return tokenizer


def max_caption_length(captions_by_image: dict[str, list[str]]) -> int:
    """Return the longest cleaned caption length."""
    return max(
        len(caption.split())
        for image_captions in captions_by_image.values()
        for caption in image_captions
    )


def create_sequences(
    tokenizer: Tokenizer,
    captions_by_image: dict[str, list[str]],
    max_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create image id, partial-caption, next-word training examples."""
    image_ids, input_sequences, output_words = [], [], []

    for image_name, captions in captions_by_image.items():
        for caption in captions:
            sequence = tokenizer.texts_to_sequences([caption])[0]
            for index in range(1, len(sequence)):
                in_sequence = sequence[:index]
                out_word = sequence[index]
                in_sequence = pad_sequences(
                    [in_sequence],
                    maxlen=max_length,
                    padding="post",
                )[0]

                image_ids.append(image_name)
                input_sequences.append(in_sequence)
                output_words.append(out_word)

    return (
        np.array(image_ids),
        np.array(input_sequences, dtype=np.int32),
        np.array(output_words, dtype=np.int32),
    )


def extract_image_features(
    image_dir: Path,
    image_names: list[str],
    image_size: tuple[int, int] = (224, 224),
) -> dict[str, np.ndarray]:
    """Extract ResNet50 feature vectors for all available dataset images."""
    model = ResNet50(weights="imagenet", include_top=False, pooling="avg")
    features = {}

    for index, image_name in enumerate(image_names, start=1):
        image_path = image_dir / image_name
        image = load_img(image_path, target_size=image_size)
        image = img_to_array(image)
        image = np.expand_dims(image, axis=0)
        image = preprocess_input(image)
        feature = model.predict(image, verbose=0)[0]
        features[image_name] = feature

        if index % 250 == 0:
            print(f"Extracted features for {index}/{len(image_names)} images")

    return features


def save_pickle(data, output_path: Path) -> None:
    """Persist Python data as a pickle file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as file:
        pickle.dump(data, file)


def main():
    parser = argparse.ArgumentParser(description="Preprocess Flickr8k captions.")
    parser.add_argument("--captions", default="captions.txt", type=Path)
    parser.add_argument("--image-dir", default="images", type=Path)
    parser.add_argument("--output-dir", default="data", type=Path)
    parser.add_argument(
        "--extract-features",
        action="store_true",
        help="Extract ResNet50 image features and save them as a pickle file.",
    )
    args = parser.parse_args()

    captions_by_image = load_captions(args.captions, args.image_dir)
    tokenizer = build_tokenizer(captions_by_image)
    max_length = max_caption_length(captions_by_image)
    image_ids, input_sequences, output_words = create_sequences(
        tokenizer,
        captions_by_image,
        max_length,
    )

    metadata = {
        "num_images": len(captions_by_image),
        "num_captions": sum(len(captions) for captions in captions_by_image.values()),
        "vocab_size": len(tokenizer.word_index) + 1,
        "max_length": max_length,
        "start_token": START_TOKEN,
        "end_token": END_TOKEN,
    }

    save_pickle(captions_by_image, args.output_dir / "cleaned_captions.pkl")
    save_pickle(tokenizer, args.output_dir / "tokenizer.pkl")
    save_pickle(metadata, args.output_dir / "metadata.pkl")
    save_pickle(
        {
            "image_ids": image_ids,
            "input_sequences": input_sequences,
            "output_words": output_words,
        },
        args.output_dir / "caption_sequences.pkl",
    )

    print("Caption preprocessing complete")
    print(metadata)

    if args.extract_features:
        features = extract_image_features(args.image_dir, sorted(captions_by_image))
        save_pickle(features, args.output_dir / "image_features_resnet50.pkl")
        print(f"Saved {len(features)} image feature vectors")


if __name__ == "__main__":
    main()
