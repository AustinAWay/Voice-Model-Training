"""Evaluate the locked readers and bootstrap paired differences by conversation."""
import hashlib
import json
import joblib
import numpy as np
from sklearn.metrics import confusion_matrix
from dialogue_v5 import calibrate,features,metric
from dialogue_v5_data import partitions,ARCHIVE,AUDIT,OUT,LABELS
from dialogue_v5_open import open_scores

def neighboring(scores,lengths):
    begin=0
    result=scores.copy()
    for n in lengths:
        block=scores[begin:begin+n]
        if n>1:
            result[begin:begin+n]=(block[np.maximum(0,np.arange(n)-1)]+block[np.minimum(n-1,np.arange(n)+1)])/2
        begin+=n
    return result

def summary(y,p):
    cm=confusion_matrix(y,p,labels=np.arange(7))
    tp=cm.diagonal()
    f=2*tp/np.maximum(1,cm.sum(1)+cm.sum(0))
    return dict(micro_f1=metric(y,p),macro_f1=float(f[1:].mean()),accuracy=float(np.mean(y==p)),
                per_label={k:dict(support=int(cm[i].sum()),f1=float(f[i])) for i,k in enumerate(LABELS)},
                confusion_matrix=cm.tolist())

def bootstrap(y,a,b,lengths):
    starts=np.cumsum([0]+lengths[:-1])
    def counts(p):
        return np.array([np.add.reduceat(v.astype(int),starts) for v in [2*((p==y)&(y!=0)),(p!=0).astype(int)+(y!=0)]])
    first,second=counts(a),counts(b)
    draw=np.random.default_rng(563).integers(len(lengths),size=(2000,len(lengths)))
    def scores(c):
        sums=c[:,draw].sum(2)
        return sums[0]/np.maximum(1,sums[1])
    return np.quantile(scores(first)-scores(second),[.025,.975]).tolist()

def run():
    ds=partitions()
    gold={s:np.concatenate([y for _,_,y in ds[s]]) for s in ['validation','test']}
    lengths={s:[len(t) for _,t,_ in ds[s]] for s in gold}
    selected=json.loads((AUDIT/'training.json').read_text())
    predictions={};settings={}
    for name in ('isolated','context'):
        path=OUT/(name+'.joblib')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==selected['hashes'][path.name]
        model=joblib.load(path)
        x=features(model['vectorizer'],[t for _,t,_ in ds['test']],model['context'])
        predictions[name]=(model['model'].decision_function(x)+model['offsets']).argmax(1)
    for name in ('v4','goemotions','hartmann'):
        def logits(split):
            if name=='v4':
                from reader_v4 import OUT as base_dir
                ck=json.loads((base_dir/'selection.json').read_text())['checkpoint']
                base=joblib.load(base_dir/ck)
                cols=[base['labels'].index(k) for k in ('neutral','anger','disgust','fear','joy','sadness','surprise')]
                turns=[t for _,dialog,_ in ds[split] for t in dialog]
                return base['vectorizer'].transform(turns) @ base['weight'][cols].T + base['intercept'][cols]
            prefix='open' if name=='goemotions' and split=='validation' else name
            path=ARCHIVE.parent/(prefix+'-'+split+'.npy')
            return np.load(path) if path.exists() else open_scores(ds[split],name)
        v=logits('validation'); adjacent=neighboring(v,lengths['validation'])
        options=[]
        for mix in (0,.15,.3,.5):
            score=(1-mix)*v+mix*adjacent;off=calibrate(score,gold['validation'])
            options.append((metric(gold['validation'],(score+off).argmax(1)),mix,off))
        f,mix,off=max(options,key=lambda item:item[0])
        settings[name]=dict(validation_micro_f1=f,mix=mix,offsets=off.tolist())
        raw=logits('test'); predictions[name+'_raw']=raw.argmax(1)
        predictions[name]=((1-mix)*raw+mix*neighboring(raw,lengths['test'])+off).argmax(1)
    y=gold['test']
    report={k:summary(y,p) for k,p in predictions.items()}
    chosen='context' if selected['selected']['context'] else 'isolated'
    intervals={k:bootstrap(y,predictions[chosen],p,lengths['test']) for k,p in predictions.items() if k!=chosen}
    (AUDIT/'results.json').write_text(json.dumps(dict(selected=chosen,metrics=report,paired_interval=intervals,open_calibration=settings),indent=2)+'\n')
    with (AUDIT/'predictions.jsonl').open('w') as f:
        start=0
        for key,turns,labels in ds['test']:
            end=start+len(turns)
            f.write(json.dumps(dict(id=key,turns=turns,gold=labels,predictions={k:p[start:end].tolist() for k,p in predictions.items()}))+'\n')
            start=end
    print({k:round(v['micro_f1'],3) for k,v in report.items()},intervals)
if __name__=='__main__':run()
