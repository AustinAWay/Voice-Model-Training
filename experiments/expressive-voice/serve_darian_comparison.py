"""Compare the previous trained-vowel sandbox and the direct waveform renderer."""
import argparse
from pathlib import Path

from darian_voice import Voice, STYLES
from voice_tester import serve

PATHS = [('direct','Direct waveform'),('vowels','Previous trained vowels')]


class Comparison:
    def __init__(self, direct_bundle, previous_bundle):
        self.direct = Voice(direct_bundle)
        self.previous = Voice(previous_bundle,previous_bundle/'vowels.pt')

    def say(self,text,style,mode):
        if mode == 'direct':
            return self.direct.say(text,style,mode)
        return self.previous.say(text,style,mode)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('direct',type=Path)
    parser.add_argument('previous',type=Path)
    parser.add_argument('--port',type=int,default=18792)
    args = parser.parse_args()
    serve(Comparison(args.direct,args.previous),args.port,styles_list=STYLES,choices=PATHS,
          title='Darian voice',comparison_paths=PATHS,
          comparison_template=Path(__file__).with_name('darian_vowel_sandbox.html'))
