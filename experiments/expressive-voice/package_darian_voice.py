"""Add inference code and its licensed dependencies to a trained Darian bundle."""
import argparse
from pathlib import Path
import shutil


def package(bundle,vendor):
    app=bundle/'app'
    app.mkdir(exist_ok=True)
    for source in ('darian_voice.py','darian_excitation.py','darian_pronunciation.py','native_acoustics.py','voice_tester.py','darian_vowel_filter.py','darian_vowel_mask.py','darian_cycle_balance.py','darian_vowel_resynthesis.py','darian_vowel_pulse_shape.py','darian_vowel_context.py','darian_vowel_sandbox.html'):
        shutil.copyfile(Path(__file__).with_name(source),app/source)
    for directory,package_name in [('tiny-voca','tiny_voca'),('dizione','dizione')]:
        shutil.copytree(vendor/directory/'src'/package_name,app/package_name,dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        shutil.copyfile(vendor/directory/'LICENSE',bundle/('LICENSE.'+directory))
    (bundle/'run.py').write_text("""from pathlib import Path
import sys
root = Path(__file__).resolve().parent
sys.path.insert(0,str(root/'app'))
from darian_voice import Voice, STYLES, VOICE_PATHS
from voice_tester import serve
weights = root/'vowels.pt'
voice = Voice(root, weights if weights.exists() else None)
serve(voice,int(sys.argv[1]) if len(sys.argv)>1 else 18791,
      styles_list=STYLES, choices=[('direct','Direct waveform')] if voice.direct else VOICE_PATHS,title='Darian voice',
      comparison_template=root/'app/darian_vowel_sandbox.html' if weights.exists() else None)
""")
    (bundle/'README.md').write_text("""# Darian voice

In a Python environment with PyTorch, NumPy and SoundFile installed, run
`python run.py 18792` and open http://127.0.0.1:18792/ . All synthesis runs locally on CPU.

`voice.pt` contains project-trained speech, native acoustic head, waveform decoder
and fallback pronunciation weights. The corpus includes synthetic speech. TinyVoca
and Dizione provide open-source model and text-processing code. The pronunciation
dictionary and accompanying tables are under dictionary/ with their notices.
""")

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('bundle',type=Path)
    p.add_argument('vendor',type=Path)
    args=p.parse_args()
    package(args.bundle,args.vendor)
