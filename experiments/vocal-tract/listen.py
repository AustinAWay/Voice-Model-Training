"""Package a self-contained listener form. Supply pilot output, then source records."""

import base64
import io
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

out, records = map(Path, sys.argv[1:])
split = json.loads((out / "split.json").read_text())
arms = ["reference", "copy", "baseline", "feedback"]


def clip(paths):
    if any(not p.exists() for p in paths):
        return None
    parts = []
    for p in paths:
        rate, samples = wavfile.read(p)
        parts.append(resample_poly(samples.astype(float), 16000, rate))
    samples = np.concatenate(parts)
    # Match playback level across conditions.
    gain = min(
        2900 / max(1, np.sqrt(np.mean(samples**2))),
        31000 / max(1, np.max(abs(samples))),
    )
    buf = io.BytesIO()
    wavfile.write(buf, 16000, (samples * gain).astype("<i2"))
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode()


anchor = clip([records / (split["train"][0] + ".wav")])
sets = [[i] for i in split["test"]] + [split["paragraph"]]
items = [[clip([out / f"{i}-{arm}.wav" for i in ids]) for arm in arms] for ids in sets]
for arm in ("baseline", "feedback"):
    items[-1][arms.index(arm)] = clip([out / f"paragraph-{arm}.wav"])
page = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width">
<title>Voice listening test</title><style>body{font:18px system-ui;max-width:42rem;margin:3rem auto;padding:1rem;color:#1e302a}audio,textarea,button{display:block;margin:.6rem 0 1rem}textarea{width:95%;height:5rem}button,select{font:inherit}label{display:block;margin:.8rem 0}</style>
<h1>Voice listening test</h1><p>Listen to this speaker reference first. For each trial, write what you hear, then score the voice. Each text appears once.</p><audio controls src="ANCHOR"></audio><hr><section id="trial"></section>
<small>Recordings and adaptations from LibriTTS, Heiga Zen et al., speaker 6313. <a href="https://www.openslr.org/60/">Source</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Synthesized clips use VocalTractLab.</small>
<script>
const clips=ITEMS, arms=ARMS, key='tract-pilot-listen-v1';
function shuffle(a){for(let i=a.length-1;i>0;i--){const j=Math.floor(Math.random()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
let assignments;
do {assignments=shuffle([0,1,2,3,...shuffle([0,1,2,3]).slice(0,3)])} while(assignments.some((arm,i)=>!clips[i][arm]));
let state=JSON.parse(localStorage.getItem(key)||'null')||{order:shuffle(clips.map((_,i)=>i)),assignments,answers:[]};
function save(){localStorage.setItem(key,JSON.stringify(state))}
function draw(){
 const n=state.answers.length;
 if(n===clips.length){trial.innerHTML='<h2>Complete</h2><button id="download">Download ratings</button>';download.onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(state,null,2)]));a.download='voice-ratings.json';a.click()};return}
 const i=state.order[n],arm=state.assignments[i];
 trial.innerHTML='<h2>Clip '+(n+1)+' of '+clips.length+'</h2><audio controls></audio><form><label>What did you hear? <textarea required placeholder="Write unclear for words you missed"></textarea></label></form>';
 trial.querySelector('audio').src=clips[i][arm];
 const form=trial.querySelector('form');
 for(const label of ['Naturalness (1 robotic, 5 human)','Speaker resemblance (1 different, 5 same)']){
 const el=document.createElement('label');el.textContent=label+' ';el.insertAdjacentHTML('beforeend','<select required><option value="">Choose</option>'+[1,2,3,4,5].map(v=>'<option>'+v+'</option>').join('')+'</select>');form.append(el)}
 form.insertAdjacentHTML('beforeend','<button>Save and continue</button>');
 form.onsubmit=e=>{e.preventDefault();const ratings=[...form.querySelectorAll('select')].map(s=>Number(s.value));state.answers.push({item:i,arm:arms[arm],transcript:form.querySelector('textarea').value,naturalness:ratings[0],resemblance:ratings[1]});save();draw()}
}
save();draw()
</script>"""
(out / "listen.html").write_text(
    page.replace("ANCHOR", anchor)
    .replace("ITEMS", json.dumps(items))
    .replace("ARMS", json.dumps(arms))
)
