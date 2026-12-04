# Stanford Natural Language Inference

Bowman, Angeli, Potts and Manning (2015), *A large annotated corpus for learning natural language inference*. SNLI 1.0 is licensed CC BY-SA 4.0. The literary transfer experiment uses the official training split. Entailed and contradictory caption pairs receive opposite signs when learning word relationships. Literary training authors supply the six-emotion labels.

The source is the Stanford NLP Hugging Face mirror, revision `cdb5c3d5eed6ead6e5a341c8e56e669bb666725b`, file `plain_text/train-00000-of-00001.parquet`. Save it at `data/snli/raw/train.parquet`. Use pyarrow 17.0.0 and run `python3 train_literary_entailment.py`. The loader verifies the SHA-256 and rejects protected-text overlaps on both sides of each pair.

[Stanford project](https://nlp.stanford.edu/projects/snli/) · [Dataset and license](https://archive.nyu.edu/handle/2451/41728)
