"""Batch the pinned open reader and preserve dialogue order after length bucketing."""
import numpy as np
from dialogue_v5_data import ARCHIVE, partitions
from emotion_reader import tokenizer, session, labels

def open_scores(dialogs, name='goemotions', batch_size=16):
    import json
    import onnxruntime as ort
    from tokenizers import Tokenizer
    from dialogue_v5_data import ROOT
    if name=='hartmann':
        root=ROOT/'models/dialogue-open-hartmann'
        tok=Tokenizer.from_file(str(root/'tokenizer.json'))
        tok.no_padding();tok.no_truncation()
        opts=ort.SessionOptions(); opts.intra_op_num_threads=2
        reader=ort.InferenceSession(str(root/'model_quantized.onnx'),opts,providers=['CPUExecutionProvider'])
        mapping=json.loads((root/'config.json').read_text())['id2label']
    else:
        tok,reader,mapping=tokenizer,session,labels
    names = ['neutral','anger','disgust','fear','joy','sadness','surprise']
    selected = [next(int(i) for i, label in mapping.items() if label == n) for n in names]
    inputs = [tok.encode(t).ids for _, turns, _ in dialogs for t in turns]
    result = np.zeros((len(inputs),len(names)))
    order = sorted(range(len(inputs)), key=lambda i:len(inputs[i]))
    for start in range(0,len(order),batch_size):
        ix = order[start:start+batch_size]
        size = max(len(inputs[i]) for i in ix)
        if size > 512: raise ValueError('Open reader token limit exceeded')
        ids = np.ones((len(ix),size), dtype=np.int64)
        mask = np.zeros_like(ids)
        for j,i in enumerate(ix):
            ids[j,:len(inputs[i])] = inputs[i]
            mask[j,:len(inputs[i])] = 1
        result[ix] = reader.run(None,{'input_ids':ids,'attention_mask':mask})[0][:,selected]
    return result

if __name__=='__main__':
    import sys
    name=sys.argv[1] if len(sys.argv)>1 else 'goemotions'
    path='open-validation.npy' if name=='goemotions' else 'hartmann-validation.npy'
    np.save(ARCHIVE.parent/path,open_scores(partitions()['validation'],name))
