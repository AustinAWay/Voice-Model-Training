"""Final book-transfer measurement, including every prediction and source chapter."""
import json, joblib
from collections import Counter
from train_dislike_v4 import DB,AUDIT,OUT,reviewed,norm,dump,digest,read
from reader_v4 import predict,predict_stance
from evaluate_v4 import stats
def run():
    manifest=json.loads((OUT/'stance-transfer-training.json').read_text())
    assert manifest['test_sha256']==digest(AUDIT/'literary-gold.tsv') and manifest['pool_sha256']==digest(AUDIT/'literary-pool.json')
    st=joblib.load(OUT/'stance-transfer.joblib');base=joblib.load(OUT/json.loads((OUT/'selection.json').read_text())['checkpoint'])
    rows=json.loads((AUDIT/'literary-pool.json').read_text())
    db=json.loads((DB/'stance-transfer.json').read_text())
    training={norm(t) for rs in db.values() for t,_ in rs}
    for f in DB.glob('*.jsonl'):
        training.update(norm(r['text']) for r in read(f))
    records=[]
    for y,k in reviewed(AUDIT/'literary-gold.tsv'):
        src,t=rows[int(k)]
        assert norm(t) not in training
        record=dict(source=src,text=t,gold=int(y))
        for key,sp in [('v4',predict(base,t)),('revised',predict_stance(base,st,t))]:
            record[key]=any('dislike' in s['emotions'] for s in sp)
        records.append(record)
    metrics={}
    for model in ['v4','revised']:
        c=Counter(('tp' if r['gold'] else 'fp') if r[model] else ('fn' if r['gold'] else 'tn') for r in records)
        metrics[model]=dict(**stats(c),tn=c['tn'])
    dump(OUT/'literary-evaluation.json',dict(metrics=metrics,examples=records));print(metrics)
if __name__=='__main__':run()
