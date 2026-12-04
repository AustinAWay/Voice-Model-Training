# EmpatheticDialogues

Rashkin et al., ACL 2019. Speaker-written situations and opening utterances from the official training split. The six directly corresponding situation labels supervise the whole text. Speakers wrote about a prompted emotion. This is a research-only transfer experiment under CC BY-NC 4.0. The literary baseline predates this source.

From the repository root, run:

```sh
mkdir -p data/empathetic-dialogues/raw
curl -fL https://dl.fbaipublicfiles.com/parlai/empatheticdialogues/empatheticdialogues.tar.gz -o data/empathetic-dialogues/raw/voice-empathic-narratives.tar.gz
python3 train_literary_situations.py
```

The trainer checks the archive digest and removes protected exact texts and eight-word overlaps. Crowdworker IDs are pseudonymous. Literary author separation is by source provenance.

[Project and license](https://github.com/facebookresearch/EmpatheticDialogues) · [Paper](https://aclanthology.org/P19-1534/)
