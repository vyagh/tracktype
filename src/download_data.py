"""Download the GTZAN dataset from Kaggle and set up the data/ directory."""

import os
import shutil
import glob

from src.config import DATA_DIR, GENRES

KAGGLE_DATASET = "andradaolteanu/gtzan-dataset-music-genre-classification"
SAMPLE_AUDIO_DIR = os.path.join(DATA_DIR, "sample_audio")


def download():
    try:
        import kagglehub
    except ImportError:
        print("Error: kagglehub is not installed. Run: pip install kagglehub")
        return

    print("Downloading GTZAN dataset from Kaggle...")
    dataset_path = kagglehub.dataset_download(KAGGLE_DATASET)
    print(f"Dataset cached at: {dataset_path}")

    data_root = os.path.join(dataset_path, "Data")
    if not os.path.isdir(data_root):
        print(f"Error: expected folder not found: {data_root}")
        return

    # copy feature CSVs
    os.makedirs(DATA_DIR, exist_ok=True)
    for name in ["features_3_sec.csv", "features_30_sec.csv"]:
        src = os.path.join(data_root, name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(DATA_DIR, name))
            print(f"  Copied {name}")

    # grab one sample audio per genre for quick testing
    genres_dir = os.path.join(data_root, "genres_original")
    if os.path.isdir(genres_dir):
        os.makedirs(SAMPLE_AUDIO_DIR, exist_ok=True)
        for genre in GENRES:
            wavs = sorted(glob.glob(os.path.join(genres_dir, genre, "*.wav")))
            if wavs:
                shutil.copy2(wavs[0], os.path.join(SAMPLE_AUDIO_DIR, f"{genre}.wav"))
                print(f"  Sample: {genre}.wav")

    print("\nDone. Next steps:")
    print("  python -m src.train")
    print("  python -m src.predict data/sample_audio/jazz.wav")
    print("  streamlit run app/app.py")


if __name__ == "__main__":
    download()
