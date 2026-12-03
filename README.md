# Voice model training

Run the English emotion reader locally.

```sh
python3 -m pip install -r requirements.txt
python3 serve.py
```

Paste a passage into the [dialogue reader](http://127.0.0.1:18772/dialogue). It scores each grammatical segment with the v4 emotion and dislike classifiers.

| Experiment | Entry point |
|---|---|
| Literary cue classification · offline | [Training and results](evaluation/literary-segments/README.md) |
| GoEmotions reader votes | [Training and tester](evaluation/go-votes/README.md) |
| Whole-comment comparison | [v4 benchmark](evaluation/v4) |
| Dialogue turns | [DailyDialog data and reproduction](data/dialogue-v5/README.md) |

For the optional pretrained comparison, install the pinned checkpoint.

```sh
curl -fL "https://huggingface.co/SamLowe/roberta-base-go_emotions-onnx/resolve/$(cat models/goemotions/revision.txt)/onnx/model_quantized.onnx" -o models/goemotions/model_quantized.onnx
```
