import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from dialogue_v5_data import LABELS

def vectorizer():
    return FeatureUnion([
        ('word', TfidfVectorizer(ngram_range=(1,2), min_df=2, sublinear_tf=True)),
        ('character', TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), min_df=3, max_features=45000))
    ])

def features(vec, dialogs, context):
    turns = [t for d in dialogs for t in d]
    x = vec.transform(turns).tocsr()
    if not context: return x
    # Each context position has its own weights. Missing neighbors use an empty row.
    padding = len(turns)
    padded = sparse.vstack([x, sparse.csr_matrix((1,x.shape[1]))], format='csr')
    start=0
    left,right,earlier,later,position=[],[],[],[],[]
    for d in dialogs:
        for j in range(len(d)):
            for dest,delta in ((left,-1),(right,1),(earlier,-2),(later,2)):
                dest.append(start+j+delta if 0<=j+delta<len(d) else padding)
            position.append([j==0,j==len(d)-1,j/max(1,len(d)-1),min(1,len(d[j])/180)])
        start+=len(d)
    return sparse.hstack([x, .65*padded[left], .65*padded[right], .28*padded[earlier],
                          .28*padded[later],sparse.csr_matrix(position)],format='csr')

def metric(y,p):
    tp=np.sum((y==p)&(y!=0))
    return float(2*tp/max(1,np.sum(y!=0)+np.sum(p!=0)))

def calibrate(scores,y):
    # Scale per-class search increments to the score scale of each model.
    steps=np.maximum(.05,np.std(scores,axis=0))*.25
    offsets=np.zeros(len(LABELS))
    for _ in range(2):
        for j in range(len(LABELS)):
            options=[]
            for delta in range(-8,9):
                trial=offsets.copy();trial[j]+=delta*steps[j]
                options.append((metric(y,(scores+trial).argmax(1)),-abs(delta),trial[j]))
            offsets[j]=max(options)[2]
    return offsets

def predict(bundle,turns):
    x=features(bundle['vectorizer'],[turns],bundle['context'])
    margins=bundle['model'].decision_function(x)+bundle['offsets']
    return [dict(text=t,label=LABELS[i],scores=dict(zip(LABELS,row.tolist())))
            for t,i,row in zip(turns,margins.argmax(1),margins)]
