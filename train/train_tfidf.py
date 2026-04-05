from pathlib import Path
from model.tfidf import TfidfDetector

if __name__ == '__main__':
    train_path = Path(__file__).resolve().parents[1] / 'dataset' / 'train.jsonl'
    TfidfDetector.train(train_path)