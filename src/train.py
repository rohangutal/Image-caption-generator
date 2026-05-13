"""Train the CNN feature + LSTM image captioning model."""

from __future__ import annotations

import argparse
import math
import pickle
from pathlib import Path

import numpy as np
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.utils import to_categorical

from model import build_caption_model


def load_pickle(path: Path):
    """Load a pickle file from disk."""
    with path.open("rb") as file:
        return pickle.load(file)


def count_training_pairs(
    tokenizer: Tokenizer,
    captions_by_image: dict[str, list[str]],
    image_features: dict[str, np.ndarray],
) -> int:
    """Count partial-caption -> next-word examples available for training."""
    total_pairs = 0
    for image_name, captions in captions_by_image.items():
        if image_name not in image_features:
            continue

        for caption in captions:
            sequence = tokenizer.texts_to_sequences([caption])[0]
            total_pairs += max(len(sequence) - 1, 0)

    return total_pairs


def data_generator(
    tokenizer: Tokenizer,
    max_length: int,
    vocab_size: int,
    captions_by_image: dict[str, list[str]],
    image_features: dict[str, np.ndarray],
    batch_size: int = 32,
):
    """Yield batches of image features, partial captions, and next-word labels.

    Each training sample is built from one cleaned caption:
        startseq a dog runs endseq

    Examples produced:
        Input caption: startseq
        Output word: a

        Input caption: startseq a
        Output word: dog
    """
    image_names = list(captions_by_image.keys())

    while True:
        image_batch, sequence_batch, word_batch = [], [], []

        for image_name in image_names:
            feature = image_features.get(image_name)
            if feature is None:
                continue

            for caption in captions_by_image[image_name]:
                sequence = tokenizer.texts_to_sequences([caption])[0]

                for index in range(1, len(sequence)):
                    partial_sequence = sequence[:index]
                    next_word = sequence[index]

                    partial_sequence = pad_sequences(
                        [partial_sequence],
                        maxlen=max_length,
                        padding="post",
                    )[0]
                    next_word = to_categorical(
                        [next_word],
                        num_classes=vocab_size,
                    )[0]

                    image_batch.append(feature)
                    sequence_batch.append(partial_sequence)
                    word_batch.append(next_word)

                    if len(image_batch) == batch_size:
                        yield (
                            (
                                np.array(image_batch, dtype=np.float32),
                                np.array(sequence_batch, dtype=np.int32),
                            ),
                            np.array(word_batch, dtype=np.float32),
                        )
                        image_batch, sequence_batch, word_batch = [], [], []

        if image_batch:
            yield (
                (
                    np.array(image_batch, dtype=np.float32),
                    np.array(sequence_batch, dtype=np.int32),
                ),
                np.array(word_batch, dtype=np.float32),
            )


def train_model(
    tokenizer_path: Path,
    metadata_path: Path,
    captions_path: Path,
    features_path: Path,
    output_dir: Path,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    steps_per_epoch: int | None = None,
):
    """Load preprocessed data, train the caption model, and save results."""
    tokenizer = load_pickle(tokenizer_path)
    metadata = load_pickle(metadata_path)
    captions_by_image = load_pickle(captions_path)
    image_features = load_pickle(features_path)

    max_length = metadata["max_length"]
    vocab_size = metadata["vocab_size"]
    image_feature_size = next(iter(image_features.values())).shape[0]

    model = build_caption_model(
        vocab_size=vocab_size,
        max_length=max_length,
        image_feature_size=image_feature_size,
        learning_rate=learning_rate,
    )
    model.summary()

    total_pairs = count_training_pairs(tokenizer, captions_by_image, image_features)
    computed_steps = max(1, math.ceil(total_pairs / batch_size))
    steps = steps_per_epoch or computed_steps

    output_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = output_dir / "best_caption_model.keras"
    final_model_path = output_dir / "final_caption_model.keras"

    callbacks = [
        ModelCheckpoint(
            filepath=best_model_path,
            monitor="loss",
            save_best_only=True,
            save_weights_only=False,
            mode="min",
            verbose=1,
        ),
        EarlyStopping(
            monitor="loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    print(f"Total training pairs: {total_pairs}")
    print(f"Batch size: {batch_size}")
    print(f"Steps per epoch: {steps}")
    print(f"Epochs: {epochs}")

    generator = data_generator(
        tokenizer=tokenizer,
        max_length=max_length,
        vocab_size=vocab_size,
        captions_by_image=captions_by_image,
        image_features=image_features,
        batch_size=batch_size,
    )

    history = model.fit(
        generator,
        epochs=epochs,
        steps_per_epoch=steps,
        callbacks=callbacks,
        verbose=1,
    )

    model.save(final_model_path)
    print(f"Best model saved to: {best_model_path}")
    print(f"Final model saved to: {final_model_path}")
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the image caption generator.")
    parser.add_argument("--tokenizer", default="data/tokenizer.pkl", type=Path)
    parser.add_argument("--metadata", default="data/metadata.pkl", type=Path)
    parser.add_argument("--captions", default="data/cleaned_captions.pkl", type=Path)
    parser.add_argument(
        "--features",
        default="data/image_features_resnet50.pkl",
        type=Path,
    )
    parser.add_argument("--output-dir", default="models", type=Path)
    parser.add_argument("--batch-size", default=32, type=int)
    parser.add_argument("--epochs", default=20, type=int)
    parser.add_argument("--learning-rate", default=0.001, type=float)
    parser.add_argument(
        "--steps-per-epoch",
        default=None,
        type=int,
        help="Optional override, useful for quick smoke tests.",
    )
    args = parser.parse_args()

    train_model(
        tokenizer_path=args.tokenizer,
        metadata_path=args.metadata,
        captions_path=args.captions,
        features_path=args.features,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        steps_per_epoch=args.steps_per_epoch,
    )


if __name__ == "__main__":
    main()
