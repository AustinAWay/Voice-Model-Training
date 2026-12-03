"""Frozen evaluation slice, shared input text and identical scoring across readers."""
import joblib
from passage_v3 import *
from local_v2 import predict as old_predict, OUT as OLD
from emotion_reader import interpret

def run():
    torch.set_num_threads(3);reader=Predictor()
    old=joblib.load(OLD/'reader.joblib')
    candidates={'v3': reader.predict,
                'v2':lambda t:old_predict(old,t,t if len(list(spans(t)))>1 else ''),
                'pretrained':interpret}
    all_test=read(DATA/'comments-test.jsonl')
    previously_used={r['id'] for seed,n in [(7913,768),(319,256)] for r in random.Random(seed).sample(all_test,n)}
    prior=random.Random(70451).sample([r for r in all_test if r['id'] not in previously_used],768)
    previously_used.update(r['id'] for r in prior)
    last=random.Random(88173).sample([r for r in all_test if r['id'] not in previously_used],768)
    previously_used.update(r['id'] for r in last)
    comments=random.Random(4869).sample([r for r in all_test if r['id'] not in previously_used],768)
    validation=[r for r in read(DATA/'spans-validation.jsonl') if r['source'] in ('authored context triplet','authored shifts','original request')]
    report={}
    for name,predict in candidates.items():
        tp=fp=fn=0;exact=0
        for r in comments:
            gold={e for e,n in r['positive_votes'].items() if e!='neutral' and n>=2}
            pred={e for s in predict(r['text']) for e in s['emotions']}
            tp+=len(pred&gold);fp+=len(pred-gold);fn+=len(gold-pred);exact+=gold==pred
        cases={}
        for r in validation:
            left=(' '.join(r['before']).rstrip()+'\n') if r['before'] else ''
            text=left+r['line']+('\n'+' '.join(r['after']) if r['after'] else '')
            predicted=predict(text)
            for t in r['targets']:
                start=len(left)+t['start'];end=len(left)+t['end']
                em={e for s in predicted if s['start']<end and s['end']>start for e in s['emotions']}
                pair=cases.setdefault(r['source'],[0,0]);pair[0]+=em==set(t['positive']);pair[1]+=1
        report[name]=dict(n=len(comments),tp=tp,fp=fp,fn=fn,micro_f1=2*tp/(2*tp+fp+fn),exact=exact,cases=cases)
    samples=["Dude, I actually like hate Geetesh Parrelly.","I don't hate him.","Can you open my email for me and go to my latest email?",
             "I love you, but I'm scared.","Type the words 'I hate this' into the search box."]
    report['v3_examples']={t:reader.predict(t) for t in samples}
    train=json.loads((OUT/'training.json').read_text())
    audio=[r for r in read(SPEECH/'narrated.jsonl') if r['split']=='validation']
    pred=[]
    with torch.no_grad():
        for i in range(0,len(audio),128):
            batch=audio[i:i+128];words=pad([ids(reader.tok,r['text'])[:96] for r in batch]);blank=torch.zeros((len(batch),1),dtype=torch.long)
            pred.extend(reader.model(words,blank,blank)[2].tolist())
    mu=np.array(train['acoustic_mean']);sd=np.array(train['acoustic_std'])
    gold=np.array([[r['log_seconds_per_word'],r['rms_db']] for r in audio])
    report['audio_holdout']=dict(recordings=len(gold),speakers=len({r['speaker'] for r in audio}),model_mae=np.abs(gold-(np.array(pred)*sd+mu)).mean(0).tolist(),constant_mae=np.abs(gold-mu).mean(0).tolist())
    performed=read(SPEECH/'performed.jsonl')
    base=np.sum([[r['listener_votes'][k] for k in VOICE] for r in performed if r['split']=='train'],axis=0).astype(float)
    base/=base.sum()
    scripts=sorted({r['text'] for r in performed})
    with torch.no_grad():
        tokens=pad([ids(reader.tok,t) for t in scripts]);blank=torch.zeros((len(scripts),1),dtype=torch.long)
        logp=reader.model(tokens,blank,blank)[1].log_softmax(1).numpy()
    nll=null=total=0
    for r in performed:
        if r['split']!='validation':continue
        votes=np.array([r['listener_votes'][k] for k in VOICE])
        nll-=votes@logp[scripts.index(r['text'])];null-=votes@np.log(base);total+=votes.sum()
    report['perceived_reading_holdout']=dict(recordings=sum(r['split']=='validation' for r in performed),
        voice_only_votes=int(total),model_nll=float(nll/total),constant_nll=float(null/total))
    report['test_selection']='seed 4869 after excluding 7913, 319, 70451, 88173 samples'
    (OUT/'evaluation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':run()
