"""Compare phrase-only emotion scores on labels assessed by both systems."""
import json
import time
from statistics import median
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from improve import OUT,ROOT,load_new,records,score,OLD,EM
from interpreter import STYLE

p=ROOT/'models/goemotions'
labels=list(json.loads((p/'config.json').read_text())['id2label'].values())
aliases={'amusement':'amused','surprise':'surprised','sadness':'sad'}
shared=set(aliases.get(a,a) for a in labels)&set(EM)
tok=Tokenizer.from_file(str(p/'tokenizer.json'));tok.enable_truncation(max_length=512)
opt=ort.SessionOptions();opt.intra_op_num_threads=2
session=ort.InferenceSession(str(p/'model_quantized.onnx'),opt,providers=['CPUExecutionProvider'])
models={k:load_new(k,emotion_only=True) for k in ['bigru','jev-like']}
def collect(split):
    out={k:[] for k in [*models,'RoBERTa']}
    times={k:[] for k in out}
    for r in records(split):
        if r['annotation_source']!='authored_spans':continue
        allowed=shared&set(EM if r['id'].startswith('performance/') else OLD if r['id'].startswith('scenes/') else STYLE)
        for span in r['spans']:
            gold=set(span['emotions'])&allowed
            if span['emotions'] and not gold:continue
            phrase=span['text']
            for k,(m,v) in models.items():
                start=time.perf_counter()
                row=dict(r,before=[],after=[],line=phrase,spans=[span])
                result=score(m,v,[row],m.labels)[0][2]
                times[k].append(time.perf_counter()-start)
                out[k].append((gold,{a:result[a] for a in allowed}))
            start=time.perf_counter()
            e=tok.encode(phrase)
            logits=session.run(None,{'input_ids':np.array([e.ids],dtype=np.int64),'attention_mask':np.array([e.attention_mask],dtype=np.int64)})[0][0]
            result={aliases.get(a,a):float(s) for a,s in zip(labels,1/(1+np.exp(-logits)))}
            times['RoBERTa'].append(time.perf_counter()-start)
            out['RoBERTa'].append((gold,{a:result[a] for a in allowed}))
    return out,times
def metrics(rows,t):
    tp=fp=miss=exact=0
    for gold,s in rows:
        pred={a for a,b in s.items() if b>=t}
        exact+=pred==gold;tp+=len(pred&gold);fp+=len(pred-gold);miss+=len(gold-pred)
    return dict(spans=len(rows),exact=exact,micro_f1=2*tp/max(1,2*tp+fp+miss))
dev,_=collect('validation');test,times=collect('test');results={}
for k in dev:
    threshold=max([x/100 for x in range(5,91,5)],key=lambda x:metrics(dev[k],x)['micro_f1'])
    results[k]=dict(**metrics(test[k],threshold),threshold=threshold,median_ms=1000*median(times[k]))
report=dict(shared_labels=sorted(shared),models=results)
(OUT/'pretrained-comparison.json').write_text(json.dumps(report,indent=2));print(report)
