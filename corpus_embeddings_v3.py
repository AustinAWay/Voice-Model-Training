"""Initialize embeddings using co-occurrence observed only in this run's training texts."""
import numpy as np
from scipy.sparse import coo_matrix
from sklearn.decomposition import TruncatedSVD

def initialize(tokenizer, texts, dims, seed):
    size=tokenizer.get_vocab_size()
    table=np.zeros(size*size,np.int32)
    for base in range(0,len(texts),1000):
        pairs=[]
        for enc in tokenizer.encode_batch(texts[base:base+1000]):
            t=np.asarray(enc.ids,dtype=np.int64)
            for gap in range(1,min(6,len(t))):
                pairs.append(t[:-gap]*size+t[gap:])
        if pairs:np.add.at(table,np.concatenate(pairs),1)
    counts=coo_matrix(table.reshape(size,size)).tocsr()
    counts=(counts+counts.T).tocoo();del table
    totals=np.asarray(counts.sum(1)).ravel().clip(min=1)
    pmi=np.log(counts.data.astype(float)*totals.sum()/(totals[counts.row].astype(float)*totals[counts.col]))
    positive=coo_matrix((np.maximum(0,pmi),(counts.row,counts.col)),shape=counts.shape).tocsr()
    positive.eliminate_zeros()
    emb=TruncatedSVD(n_components=dims,n_iter=6,random_state=seed).fit_transform(positive)
    emb/=np.maximum(1e-5,np.linalg.norm(emb,axis=1,keepdims=True))
    emb*=np.sqrt(dims);emb[0]=0
    return emb.astype('float32')
