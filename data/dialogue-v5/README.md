# Dialogue research data

DailyDialog is by Yanran Li, Hui Su, Xiaoyu Shen, Wenjie Li, Ziqiang Cao and Shuzi Niu (IJCNLP 2017). This noncommercial research experiment uses the ConvLab conversion of the English conversations and emotion labels, under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The model is a research checkpoint. The released test predictions pair those conversations with our labels and predictions under the same terms.

- [Paper](https://aclanthology.org/I17-1099/)
- [Source archive](https://huggingface.co/datasets/ConvLab/dailydialog/tree/745c1796cfe209b469394567f496815d2bc495d2)
- [Hartmann seven-label classifier](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base)
- [Quantized Hartmann checkpoint](https://huggingface.co/onnx-community/emotion-english-distilroberta-base-ONNX/tree/f4407dc20b99ae081ab2e4f089595e70c1609f59)

## Reproduce

From the repository root, install the pinned requirements and download the optional GoEmotions weights listed in the root README. Then run the commands below. Evaluation runs both open models locally. The training commands use only DailyDialog text and labels. In fresh runs the evaluator computes open-model logits directly.

```sh
mkdir -p data/dialogue-v5/raw models/dialogue-open-hartmann
curl -fL https://huggingface.co/datasets/ConvLab/dailydialog/resolve/745c1796cfe209b469394567f496815d2bc495d2/data.zip -o data/dialogue-v5/raw/data.zip
base=https://huggingface.co/onnx-community/emotion-english-distilroberta-base-ONNX/resolve/f4407dc20b99ae081ab2e4f089595e70c1609f59
for file in config.json tokenizer.json onnx/model_quantized.onnx; do
  curl -fL "$base/$file" -o "models/dialogue-open-hartmann/${file##*/}"
done
python3 dialogue_v5_data.py
python3 train_dialogue_v5.py
python3 train_dialogue_v5.py --extend
python3 evaluate_dialogue_v5.py
```
