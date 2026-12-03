"""Join locally available speech to transcripts, human evidence and text conditioning."""
import json
from pathlib import Path
from zipfile import ZipFile
from passage_v3 import OUT, SPEECH, Predictor, read, torch

def main():
    torch.set_num_threads(2)
    predictor=Predictor()
    revision=json.loads((OUT/'training.json').read_text())['sha256']
    with ZipFile(SPEECH/'contours.zip') as z:
        available=set(z.namelist())
    records={'train':[], 'validation':[]}
    for source,filename in [('libri','narrated.jsonl'), ('crema','performed.jsonl')]:
        for r in read(SPEECH/filename):
            key=r['id'] if source=='libri' else r['clip']
            member=f'{source}/{key}.npy'
            if member not in available:continue
            audio=({'archive':'dev-clean.tar.gz','member':r['audio_member']} if source=='libri'
                   else {'file':f'crema-audio/{key}.wav'})
            fragments=predictor.predict(r['text'],include_scores=True)
            records[r['split']].append(dict(id=f'{source}/{key}',speaker=f"{source}/{r['speaker']}",
                transcript=r['text'],audio=audio,contour={'archive':'contours.zip','member':member},
                seconds=r.get('seconds'),rms_db=r.get('rms_db'),voice_only_listener_votes=r.get('listener_votes'),
                actor_instruction=r.get('intended'),text_model_sha256=revision,predicted_text_spans=fragments))
    assert not {r['speaker'] for r in records['train']}&{r['speaker'] for r in records['validation']}
    assert sum(map(len,records.values()))==len(available)
    for split,items in records.items():
        destination=SPEECH/f'voice-pairs-{split}.jsonl'
        temp=destination.with_suffix('.tmp')
        with temp.open('w') as f:
            for r in items:f.write(json.dumps(r,separators=(',',':'),ensure_ascii=False)+'\n')
        temp.replace(destination)
        print(split,len(items))
if __name__=='__main__':main()
