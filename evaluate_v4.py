"""Score all locked texts after selecting a checkpoint on development data."""
import csv,json
from collections import Counter,defaultdict
import joblib, torch
from reader_v4 import ROOT, OUT, predict
from passage_v3 import DATA, read, Predictor
from local_v2 import OUT as OLD, boundary, predict as predict_old
from emotion_reader import interpret
from train_v4 import AUDIT, digest, dump

def stats(c):
    t,p,n=(c[k] for k in ('tp','fp','fn'))
    return dict(tp=t,fp=p,fn=n,precision=t/max(1,t+p),recall=t/max(1,t+n),micro_f1=2*t/max(1,2*t+p+n))
def run():
    selection=json.loads((OUT/'selection.json').read_text())
    assert selection['challenge_sha256']==digest(AUDIT/'challenge.tsv')
    assert selection['test_ids_sha256']==digest(AUDIT/'test-ids.json')
    ids=set(json.loads((AUDIT/'test-ids.json').read_text()))
    rows=[r for r in read(DATA/'comments-test.jsonl') if r['id'] in ids]
    checks=list(csv.DictReader((AUDIT/'challenge.tsv').open(),delimiter='\t'))
    common=set(json.loads((DATA/'manifest.json').read_text())['comment_assessed'])-{'neutral'}
    torch.set_num_threads(2)
    old=joblib.load(OLD/'reader.joblib');v3=Predictor();v4=joblib.load(OUT/selection['checkpoint'])
    readers={'v4':lambda t:predict(v4,t),'v2':lambda t:predict_old(old,t,t if boundary.search(t.strip()) else ''),'v3':v3.predict,'pretrained':interpret}
    results={};details=[dict(id=r['id'],text=r['text'],gold=sorted(e for e,v in r['positive_votes'].items() if v>=2 and e in common),models={}) for r in rows]
    for name,reader in readers.items():
        counts=defaultdict(Counter);exact=0
        for r in details:
            pred=set(e for s in reader(r['text']) for e in s['emotions']) & common
            gold=set(r['gold']);r['models'][name]=sorted(pred);exact+=gold==pred
            for e in pred|gold:
                counts[e]['tp' if e in pred&gold else 'fp' if e in pred else 'fn']+=1
        scored=[]
        for c in checks:
            a=c['passage'].index(c['target']);b=a+len(c['target'])
            actual={e for s in reader(c['passage']) if s['start']<b and s['end']>a for e in s['emotions']}
            required=set(c['required_any'].split('|'));forbid=set(c['forbidden'].split('|'))
            ok=('-' in required or bool(actual & required)) and not (actual & forbid) and not ('*' in forbid and actual)
            scored.append(dict(**c,actual=sorted(actual),passed=ok))
        results[name]=dict(**stats(sum(counts.values(),Counter())),n=len(rows),exact=exact,challenge_passed=sum(c['passed'] for c in scored),challenge=scored,per_label={e:stats(counts[e]) for e in sorted(common)})
        print(name,{k:v for k,v in results[name].items() if k not in ('per_label','challenge')},flush=True)
    dump(OUT/'evaluation.json',results)
    with (AUDIT/'comment-predictions.jsonl').open('w') as f:
        for r in details:f.write(json.dumps(r)+'\n')
if __name__=='__main__':run()
