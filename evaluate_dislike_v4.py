import csv,json,joblib
from reader_v4 import predict_stance
from train_dislike_v4 import reviewed, OUT, DATA, DB, AUDIT, norm, read, digest, dump, predict
from evaluate_v4 import stats
from collections import Counter

def run():
    selection=json.loads((OUT/'selection.json').read_text())
    base=joblib.load(OUT/selection['checkpoint']);st=joblib.load(OUT/'stance.joblib')
    report=json.loads((OUT/'stance-training.json').read_text())
    assert report['fresh_sha256']==digest(AUDIT/'dislike-fresh.tsv')
    labels={k:int(y) for y,k in reviewed(AUDIT/'dislike-fresh.tsv')}
    data={}
    for f in sorted((DATA.parent/'raw').glob('goemotions*.csv')):
        for r in csv.DictReader(f.open()):
            if r['id'] in labels:data[r['id']]=r
    threads={r['link_id'] for r in data.values()}
    blocked={norm(r[0]) for r in json.loads((DB/'stance-training.json').read_text())}
    for f in DATA.glob('comments-*.jsonl'):
        for r in read(f):
            assert r['thread'] not in threads
            blocked.add(norm(r['text']))
    assert set(data)==set(labels) and not blocked & {norm(r['text']) for r in data.values()}
    checks=[]
    for k,r in data.items():
        t=r['text']
        checks.append(dict(id=k,text=t,gold=labels[k],v4=any('dislike' in s['emotions'] for s in predict(base,t)),revised=any('dislike' in s['emotions'] for s in predict_stance(base,st,t))))
    metrics={}
    for model in ('v4','revised'):
        c=Counter(('tp' if r['gold'] else 'fp') if r[model] else ('fn' if r['gold'] else 'tn') for r in checks)
        metrics[model]=dict(**stats(c),tn=c['tn'])
    dump(OUT/'stance-test.json',dict(metrics=metrics,examples=checks));print(metrics)
if __name__=='__main__':run()
