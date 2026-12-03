from passage_v3 import *
from corpus_embeddings_v3 import initialize
import os
import time

def train():
    torch.manual_seed(183);torch.set_num_threads(3);random.seed(183)
    OUT.mkdir(exist_ok=True)
    meta=json.loads((DATA/'manifest.json').read_text());labels=[k for k in meta['comment_assessed'] if k!='neutral']+['neutral']
    comments=read(DATA/'comments-train.jsonl')
    local=read(DATA/'spans-train.jsonl')
    performed=read(SPEECH/'performed.jsonl')
    narrated=read(SPEECH/'narrated.jsonl')
    train_voice=[r for r in performed if r['split']=='train']
    train_audio=[r for r in narrated if r['split']=='train']
    roles=read(DATA/'roles-train.jsonl')
    tok=Tokenizer(models.BPE(unk_token='[UNK]'))
    tok.normalizer=normalizers.Sequence([normalizers.NFKC(),normalizers.Lowercase()])
    tok.pre_tokenizer=pre_tokenizers.Whitespace()
    texts=[r['text'] for r in comments+train_voice+train_audio+roles]+[' '.join(r['before']+[r['line']]+r['after']) for r in local]
    tok.train_from_iterator(texts,trainers.BpeTrainer(vocab_size=7200,min_frequency=2,special_tokens=['[PAD]','[UNK]'],show_progress=False))
    tok.save(str(OUT/'tokenizer.json'))
    n=len(labels); X=[];Y=[];M=[];V=[];A=[];kinds=[]
    def add(phrase,left='',right='',pos=None,assessed=(),voice=None,acoustic=None,kind='comment'):
        tokens=ids(tok,phrase)
        if not tokens:return
        X.append((tokens[:96],ids(tok,left)[-48:],ids(tok,right)[:48]))
        Y.append([(pos or {}).get(e,0) for e in labels]);M.append([int(e in assessed) for e in labels])
        V.append(voice if voice is not None else [0]*6);A.append(acoustic if acoustic is not None else [0,0]);kinds.append(kind)
    for r in comments:
        add(r['text'],pos={k:v/r['valid_readers'] for k,v in r['positive_votes'].items()},assessed=meta['comment_assessed'])
    # Conversational invariance across all labels, with human targets carried over.
    # These derived rows stay in the training split.
    rng=random.Random(940)
    introductions=["Honestly, ", "Well, ", "I mean, ", "Look, ", "So, ", "Okay, ", "You know, "]
    for r in rng.sample(comments,4500):
        other=rng.choice(comments)['text']
        add(rng.choice(introductions)+r['text'],left=other,
            pos={k:v/r['valid_readers'] for k,v in r['positive_votes'].items()},
            assessed=meta['comment_assessed'],kind='augmented')
    # Authored contrast judgments. Only assess the named feeling for denials.
    for row in (SPEECH/'scope-examples.tsv').read_text().splitlines():
        label,*phrases=row.split('\t')
        for phrase in phrases:
            for prefix in ['I ', 'Honestly, I ', 'I really ', 'Sometimes I ', 'You know, I ']:
                add(prefix+phrase+'.',pos={label:1},assessed=[label,'neutral'],kind='contrast')
            for prefix in ["I don't ", "I definitely do not ", "I never said I ", "Why would anyone assume I "]:
                add(prefix+phrase+'.',pos={},assessed=[label],kind='contrast')
    for r in local:
        for s in r['targets']:
            if s['state']=='unclear':continue
            a,b=s['start'],s['end'];line=r['line']
            add(line[a:b],' '.join(r['before']+[line[:a]]),' '.join([line[b:]]+r['after']),
                {**dict.fromkeys(s['positive'],1),'neutral':int(s['state']=='neutral')},set(s['assessed'])|{'neutral'},kind='span')
    for r in roles:
        for edge in r['relations']:
            c=edge['cue'];e=c['type']
            if e in labels and c['modifier']!='negated':add(c['text'],pos={e:1},assessed=[e],kind='cue')
    # Pool voice-only votes by identical transcript. Text cannot identify a particular take.
    totals={}
    for r in train_voice:
        votes=totals.setdefault(r['text'],np.zeros(6))
        votes+=np.array([r['listener_votes'][e] for e in VOICE])
    for text,count in totals.items():add(text,voice=(count/count.sum()).tolist(),kind='voice')
    metrics=['log_seconds_per_word','rms_db']
    measures=np.array([[r[k] for k in metrics] for r in train_audio]);mu=measures.mean(0);sd=measures.std(0)
    for r,z in zip(train_audio,(measures-mu)/sd):add(r['text'],acoustic=z.tolist(),kind='acoustic')
    validation=read(DATA/'comments-dev.jsonl')
    dev_x=pad([ids(tok,r['text'])[:96] for r in validation])
    blank=torch.zeros((len(dev_x),1),dtype=torch.long)
    gold=np.array([[r['positive_votes'].get(e,0)>=2 for e in labels[:-1]] for r in validation])
    x=[pad(v) for v in zip(*X)]
    y,m,v,a=[torch.tensor(arr,dtype=torch.float) for arr in [Y,M,V,A]]
    groups={k:torch.tensor([i for i,s in enumerate(kinds) if s==k]) for k in set(kinds)}
    mdl=Reader(tok.get_vocab_size(),n)
    with torch.no_grad():mdl.emb.weight.copy_(torch.from_numpy(initialize(tok,texts,72,183)))
    opt=torch.optim.AdamW(mdl.parameters(),lr=.002,weight_decay=.015)
    report=dict(seed=183,classes=labels,speech_train_recordings=len(train_voice),narrated_train=len(train_audio),examples={k:len(g) for k,g in groups.items()},acoustic_mean=mu.tolist(),acoustic_std=sd.tolist(),epochs=[])
    best=0;start=time.monotonic()
    for epoch in range(12):
        mdl.train()
        pool=torch.cat([groups['comment'],groups['augmented'],groups['contrast'],groups['span'].repeat(2),groups['cue'],groups['voice'].repeat(10),groups['acoustic']])
        for batch in pool[torch.randperm(len(pool))].split(192):
            inputs=[]
            for col in x:
                part=col[batch];inputs.append(part[:,:max(1,part.ne(0).sum(1).max().item())])
            logits,voice,ac=mdl(*inputs)
            masked=F.binary_cross_entropy_with_logits(logits,y[batch],reduction='none')*m[batch]
            # Average only assessed dimensions; dilute positives-only source rows less aggressively.
            class_loss=(masked.sum(1)/m[batch].sum(1).clamp_min(6)).mean()
            speech_loss=-(v[batch]*voice.log_softmax(1)).sum(1).mean()
            audio_mask=torch.tensor([kinds[i]=='acoustic' for i in batch.tolist()])
            acoustic_loss=(F.smooth_l1_loss(ac,a[batch],reduction='none').mean(1)*audio_mask).mean()
            loss=class_loss+.25*speech_loss+.12*acoustic_loss
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(mdl.parameters(),2);opt.step()
        mdl.eval()
        with torch.no_grad():scores=torch.cat([mdl(dev_x[i:i+192],blank[i:i+192],blank[i:i+192])[0].sigmoid() for i in range(0,len(dev_x),192)]).numpy()
        candidates=[]
        for t in np.arange(.12,.52,.025):
            pred=(scores[:,:-1]>=t)&(scores[:,:-1]>scores[:,-1:])
            f=2*(gold&pred).sum()/max(1,gold.sum()+pred.sum());candidates.append((float(f),float(t)))
        f,cut=max(candidates);report['epochs'].append(dict(epoch=epoch+1,validation_f1=f,cutoff=cut))
        if f>best:
            best=f;report['selected_epoch']=epoch+1
            torch.save(dict(weights=mdl.state_dict(),labels=labels,threshold=cut),OUT/'reader.tmp');os.replace(OUT/'reader.tmp',OUT/'reader.pt')
        print(epoch+1,round(f,3),round(cut,3),round(time.monotonic()-start),flush=True)
        if epoch+1-report['selected_epoch']>=3:break
    report['seconds']=time.monotonic()-start
    report['sha256']=hashlib.sha256((OUT/'reader.pt').read_bytes()).hexdigest()
    (OUT/'training.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':train()
