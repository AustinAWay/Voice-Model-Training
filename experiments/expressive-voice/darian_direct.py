"""Restore the original waveform head, checking that its performer matches exactly."""
import argparse
from pathlib import Path
import shutil

import torch


def extract(parent_path, bundle, destination):
    parent = torch.load(parent_path,weights_only=True,mmap=True,map_location='cpu')['system']
    speech = torch.load(bundle/'voice.pt',weights_only=True,map_location='cpu')['speech']
    for key,value in speech.items():
        if not key.startswith('vocoder.') and not torch.equal(value,parent['model.'+key]):
            raise ValueError(f'Performer checkpoint differs at {key}')
    prefix = 'model.vocoder.'
    state = {k:v for k,v in speech.items() if not k.startswith('vocoder.')}
    state.update({k.removeprefix('model.'):v for k,v in parent.items() if k.startswith(prefix)})
    saved = torch.load(bundle/'voice.pt',weights_only=True,map_location='cpu')
    saved.update(speech=state,renderer='direct')
    del saved['head_inputs']
    destination.mkdir()
    torch.save(saved,destination/'voice.pt')
    shutil.copytree(bundle/'dictionary',destination/'dictionary')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for key in ('parent','bundle','destination'):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    extract(args.parent,args.bundle,args.destination)
