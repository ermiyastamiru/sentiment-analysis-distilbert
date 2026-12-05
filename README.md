# Sentiment Analysis with DistilBERT

Fine-tunes **distilbert-base-uncased** for positive/negative sentiment classification using the Hugging Face **Trainer** API. Defaults to the IMDB movie-review dataset and a 5k-example subsample so it trains in minutes on a single GPU (or a free Colab T4).

## Pipeline
- Tokenize with dynamic padding (DataCollatorWithPadding), max 256 tokens
- Fine-tune with AdamW, lr 2e-5, weight decay 0.01
- Evaluate each epoch on accuracy and F1, keep the best checkpoint

## Usage
```bash
pip install -r requirements.txt
python train.py --train-size 5000 --epochs 2      # quick run
python train.py --train-size 25000 --epochs 3     # full IMDB
python predict.py "This movie was surprisingly good!"
```

## Swap in your own data
Any Hugging Face dataset with text and label columns works via --dataset (e.g. --dataset rotten_tomatoes).

## Roadmap
- [ ] Multilingual model (xlm-roberta-base) for Amharic sentiment
- [ ] LoRA fine-tuning with PEFT
- [ ] Export to ONNX for faster CPU inference
