"""Dual-input CNN feature + LSTM caption decoder model."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

from tensorflow.keras.layers import LSTM, Add, Dense, Dropout, Embedding, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam


def build_caption_model(
    vocab_size: int,
    max_length: int,
    image_feature_size: int = 2048,
    embedding_dim: int = 256,
    hidden_units: int = 256,
    learning_rate: float = 0.001,
) -> Model:
    """Build a dual-input image captioning model.

    Inputs:
        1. ResNet50 image feature vector.
        2. Padded partial caption sequence.

    Output:
        Probability distribution over the next word in the vocabulary.
    """
    image_input = Input(shape=(image_feature_size,), name="image_features")
    image_branch = Dropout(0.5, name="image_dropout")(image_input)
    image_branch = Dense(
        embedding_dim,
        activation="relu",
        name="image_dense",
    )(image_branch)

    text_input = Input(shape=(max_length,), name="caption_sequence")
    text_branch = Embedding(
        input_dim=vocab_size,
        output_dim=embedding_dim,
        mask_zero=True,
        name="word_embedding",
    )(text_input)
    text_branch = Dropout(0.5, name="text_dropout")(text_branch)
    text_branch = LSTM(hidden_units, name="caption_lstm")(text_branch)

    merged = Add(name="merge_image_text")([image_branch, text_branch])
    merged = Dense(hidden_units, activation="relu", name="decoder_dense")(merged)
    output = Dense(vocab_size, activation="softmax", name="next_word")(merged)

    model = Model(
        inputs=[image_input, text_input],
        outputs=output,
        name="cnn_lstm_image_caption_generator",
    )
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def load_metadata(metadata_path: Path) -> dict:
    """Load preprocessing metadata needed to construct the model."""
    with metadata_path.open("rb") as file:
        return pickle.load(file)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and inspect the caption model.")
    parser.add_argument("--metadata", default="data/metadata.pkl", type=Path)
    parser.add_argument("--embedding-dim", default=256, type=int)
    parser.add_argument("--hidden-units", default=256, type=int)
    args = parser.parse_args()

    metadata = load_metadata(args.metadata)
    model = build_caption_model(
        vocab_size=metadata["vocab_size"],
        max_length=metadata["max_length"],
        embedding_dim=args.embedding_dim,
        hidden_units=args.hidden_units,
    )
    model.summary()


if __name__ == "__main__":
    main()
