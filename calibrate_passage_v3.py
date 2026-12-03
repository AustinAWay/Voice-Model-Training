"""Choose operating points on dev data using the same phrase path as the local server."""
from passage_v3 import *
def main():
    torch.set_num_threads(2);model=Predictor()
    dev=read(DATA/'comments-dev.jsonl');keys=model.labels[:-1]
    # Retain the individual phrase scores: a whole-comment label is predicted if any phrase emits it.
    pieces=[];owners=[]
    for i,r in enumerate(dev):
        for item in model.predict(r['text'],include_scores=True):
            pieces.append([item['scores'][k] for k in model.labels]);owners.append(i)
    scores=np.array(pieces);owners=np.array(owners)
    gold=np.array([[r['positive_votes'].get(k,0)>=2 for k in keys] for r in dev])
    best=(-1,None)
    for ratio in [.6,1.,1.4]:
        matrix=np.zeros(gold.shape)
        np.maximum.at(matrix,owners,np.where(scores[:,:-1]>scores[:,-1:]*ratio,scores[:,:-1],0))
        grid=np.arange(.15,.82,.035)
        def f(p,g):return 2*(p&g).sum()/max(1,p.sum()+g.sum())
        global_cut=max(grid,key=lambda c:f(matrix>=c,gold))
        cut=[]
        for j in range(len(keys)):
            n=gold[:,j].sum()
            label_cut=max(grid,key=lambda c:f(matrix[:,j]>=c,gold[:,j]))
            cut.append((n*label_cut+70*global_cut)/(70+n))
        metric=f(matrix>=cut,gold)
        if metric>best[0]:best=(metric,dict(zip(keys,cut)),ratio)
    config=dict(checkpoint_sha256=hashlib.sha256((OUT/'reader.pt').read_bytes()).hexdigest(),dev_rows=len(dev),dev_f1=best[0],thresholds=best[1],neutral_weight=best[2])
    (OUT/'calibration.json').write_text(json.dumps(config,indent=2));print('Calibrated dev F1',best[0],flush=True)
if __name__=='__main__':main()
