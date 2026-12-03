"""Preserve recorded readings and extract measured utterance-level training targets."""
import csv, hashlib, io, json, re, sys, tarfile, wave, zipfile
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import requests

ROOT=Path(__file__).resolve().parent/'data/readings-v3'
REV='1658cd342dff90010aa843eaeebd53610a08b1dc'
def save(name, rows):
    tmp=ROOT/(name+'.tmp')
    tmp.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows));tmp.replace(ROOT/name)
def split(speaker):
    return 'validation' if int(hashlib.sha256(speaker.encode()).hexdigest()[:8],16)%5==0 else 'train'
def crema():
    scripts={key:line for line,key in re.findall(r'^- (.*?) \(([A-Z]{3})\)\.?$',(ROOT/'crema-source.md').read_text().split('Actors spoke from a selection of 12 sentences (in parentheses')[1].split('The sentences were presented')[0],re.M)}
    assert len(scripts)==12
    summary={r['FileName']:r for r in csv.DictReader((ROOT/'crema-summary.csv').open())}
    rows=[]
    for r in csv.DictReader((ROOT/'crema-votes.csv').open()):
        if not r[''].startswith('1'):continue
        clip=r['fileName'];speaker,script,acted,level=clip.split('_')
        assert set(summary[clip]['VoiceVote'].split(':'))==set(r['emoVote'].split(':'))
        votes={k:int(r[c]) for k,c in zip(['anger','disgust','fear','joy','neutral','sadness'],'ADFHNS')}
        url=f'https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/{REV}/AudioWAV/{clip}.wav'
        rows.append(dict(clip=clip,text=scripts[script],speaker=speaker,split=split(speaker),intended=acted,listener_votes=votes,audio_url=url))
    assert len(rows)==7442
    save('performed.jsonl',rows)
    subset=sorted(rows,key=lambda r:hashlib.sha256(r['clip'].encode()).digest())[:96]
    def fetch(r):
        p=ROOT/'crema-audio'/(r['clip']+'.wav');p.parent.mkdir(exist_ok=True)
        if not p.exists():
            res=requests.get(r['audio_url'],timeout=35);res.raise_for_status()
            with wave.open(io.BytesIO(res.content)) as w:assert w.getnframes()>0
            p.write_bytes(res.content)
        return p
    with ThreadPoolExecutor(8) as pool:list(pool.map(fetch,subset))
    print('CREMA-D:',len(rows),'recordings indexed,',len(subset),'waveforms saved',flush=True)
def libri(path):
    text={};measure={};sources={}
    with tarfile.open(path,'r|gz') as tar:
        for m in tar:
            p=Path(m.name);key=p.name.split('.')[0]
            if p.name.endswith('.normalized.txt'):
                text[key]=tar.extractfile(m).read().decode().strip()
            if p.suffix=='.wav':
                with wave.open(io.BytesIO(tar.extractfile(m).read())) as w:
                    assert w.getsampwidth()==2 and w.getnchannels()==1
                    audio=np.frombuffer(w.readframes(w.getnframes()),'<i2').astype(float)/32768
                    rate=w.getframerate()
                measure[key]=(len(audio)/rate,20*np.log10(max(1e-6,np.sqrt(np.mean(audio**2)))))
                sources[key]=m.name
    assert len(text)==len(measure) and len(text)>3000
    rows=[]
    for k,line in sorted(text.items()):
        duration,rms=measure[k];words=len(line.split())
        if not words or duration<=0:continue
        speaker=k.split('_')[0]
        rows.append(dict(id=k,text=line,speaker=speaker,split=split(speaker),seconds=duration,
                         log_seconds_per_word=float(np.log(duration/words)),rms_db=rms,audio_member=sources[k]))
    save('narrated.jsonl',rows)
    print('LibriTTS:',len(rows),'measured pairs',flush=True)
if __name__=='__main__':
    if sys.argv[1]=='crema':crema()
    else:libri(sys.argv[2])
