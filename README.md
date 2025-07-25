# Music Genre Classification

Classifies music into **10 genres** using audio features extracted with [librosa](https://librosa.org/) and an [XGBoost](https://xgboost.readthedocs.io/) classifier trained on the [GTZAN dataset](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification).

**Supported Genres:** Blues, Classical, Country, Disco, Hip-Hop, Jazz, Metal, Pop, Reggae, Rock

## Quick Start

```bash
git clone https://github.com/<your-username>/music-genre-classification.git
cd music-genre-classification
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Download the dataset

```bash
python -m src.download_data
```

Downloads the [GTZAN dataset](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification) from Kaggle and copies the feature CSVs into `data/`. Also places one sample audio file per genre into `data/sample_audio/`.

> A free Kaggle account is required. On first run `kagglehub` will prompt you to authenticate.

### Train the model

```bash
python -m src.train
```

Trains an XGBoost classifier (~91% accuracy) and saves the model, scaler, and label encoder to `models/`.

### Predict via CLI

```bash
python -m src.predict data/sample_audio/jazz.wav
```

### Launch the web app

```bash
streamlit run app/app.py
```

Upload an audio file (wav, mp3, ogg, flac) and get a genre prediction with confidence scores, a top-5 bar chart, and a mel spectrogram.

## Project Structure

```
music-genre-classification/
├── app/
│   └── app.py                 # Streamlit web interface
├── data/                      # Dataset CSVs and sample audio (auto-downloaded)
├── models/                    # Trained model artifacts
├── src/
│   ├── config.py              # Paths, feature names, constants
│   ├── download_data.py       # Downloads GTZAN dataset from Kaggle
│   ├── feature_extractor.py   # Extracts audio features with librosa
│   ├── model.py               # Loads model and runs inference
│   ├── predict.py             # CLI prediction tool
│   └── train.py               # Training script
├── requirements.txt
└── README.md
```

## How It Works

The audio file gets split into 3-second segments to match the training data. For each segment, librosa extracts 57 features (chroma, spectral centroid, bandwidth, rolloff, zero-crossing rate, MFCCs, etc.). These features are scaled with MinMaxScaler and fed to an XGBoost classifier. For files with multiple segments, the final genre is decided by majority vote across all segments.

The model was trained on the GTZAN `features_3_sec.csv` with a 70/30 split and reaches ~91% accuracy.
