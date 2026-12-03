"""Rank affirmed literary cue labels on held-out REMAN passages, independent of training."""
import json
from collections import Counter
from go_votes_data import DATA,OUT
from predict_go_votes import predict

def run():
    labels={'anger','disgust','fear','joy','sadness','surprise'}
    passages=0;seen=set();totals=Counter();max_chars=0
    for line in (DATA/'roles-validation.jsonl').open():
        r=json.loads(line);text=r['text']
        if text in seen:continue
        seen.add(text)
        cues={(c['start'],c['end'],c['type']) for rel in r['relations'] for c in [rel['cue']]
              if c['type'] in labels and c['modifier']!='negated' and rel['relation_annotators']}
        if not cues:continue
        out=predict(text);passages+=1;max_chars=max(max_chars,len(text))
        for a,b,label in cues:
            overlaps=[(max(0,min(b,s['end'])-max(a,s['start'])),s) for s in out['segments']]
            n,s=max(overlaps,key=lambda pair:pair[0])
            assert n>0
            for name,scores in [('whole',out['passage']),('segment',s['rates'])]:
                ranked=[k for k in scores if k in labels]
                totals[name+'_top1']+=label==ranked[0];totals[name+'_top3']+=label in ranked[:3]
            totals['cue_labels']+=1
    result=dict(passages=passages,max_characters=max_chars,**totals)
    (OUT/'literature.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
if __name__=='__main__':run()
