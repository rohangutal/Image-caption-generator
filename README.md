# Image Caption Generator

This project generates a meaningful caption for an uploaded image.

## Goal

User uploads an image, and the model returns a caption such as:

> A group of people sitting at a restaurant table.

## Architecture

Current approach:

```text
Image -> BLIP processor -> Salesforce/blip-image-captioning-base -> Caption
```

Legacy training approach still included for reference:

```text
Image -> ResNet50 feature extractor -> LSTM decoder -> Caption
```

## Project Structure

```text
image-caption-generator/
+-- data/
+-- images/
+-- models/
+-- src/
|   +-- blip_caption.py
|   +-- model.py
|   +-- predict.py
|   +-- preprocess.py
|   +-- train.py
+-- app.py
+-- captions.txt
+-- requirements.txt
+-- README.md
```

Core runnable files:

- `app.py`: Streamlit frontend powered by lightweight BLIP.
- `src/blip_caption.py`: pretrained BLIP caption generation.
- `src/predict.py`: legacy trained LSTM caption generation/inference.
- `src/train.py`: model training.
- `src/preprocess.py`: caption cleaning, tokenizer creation, feature extraction.
- `src/model.py`: CNN feature + LSTM decoder architecture.
- `models/best_caption_model.keras`: legacy trained model.
- `data/tokenizer.pkl` and `data/metadata.pkl`: legacy tokenizer and max-length metadata.

Generated cache files, empty placeholders, and duplicate test model folders are intentionally not kept.

## Preprocessing

Run caption preprocessing:

```bash
python src/preprocess.py
```

This creates:

- `data/cleaned_captions.pkl`
- `data/tokenizer.pkl`
- `data/metadata.pkl`
- `data/caption_sequences.pkl`

Run caption preprocessing plus ResNet50 feature extraction:

```bash
python src/preprocess.py --extract-features
```

This also creates:

- `data/image_features_resnet50.pkl`

## Model Architecture

Inspect the CNN feature + LSTM model:

```bash
python src/model.py
```

The model has two inputs:

- image feature vector from ResNet50, shape `(2048,)`
- padded partial caption sequence, shape `(max_length,)`

The output is a softmax distribution over the vocabulary for the next word.

## Training

Run full training:

```bash
python src/train.py --epochs 20 --batch-size 32
```

The training pipeline uses a generator, so image-caption training pairs are streamed
batch by batch instead of being loaded into memory at once.

Saved model outputs:

- `models/best_caption_model.keras`
- `models/final_caption_model.keras`

Quick smoke test:

```bash
python src/train.py --epochs 1 --steps-per-epoch 1 --batch-size 4 --output-dir models
```

## Inference

Generate a caption for a new image with pretrained BLIP:

```bash
python src/blip_caption.py images/1000268201_693b08cb0e.jpg
```

The first run downloads `Salesforce/blip-image-captioning-base` from Hugging Face.

Legacy trained-model inference is still available:

```bash
python src/predict.py images/1000268201_693b08cb0e.jpg
```

Call the BLIP reusable function from Python:

```python
from src.blip_caption import generate_blip_caption

caption = generate_blip_caption("images/1000268201_693b08cb0e.jpg")
print(caption)
```

## Frontend

Launch the polished Streamlit frontend:

```bash
streamlit run app.py
```
