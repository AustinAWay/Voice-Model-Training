"""Compare the previous trained-vowel sandbox and the direct waveform renderer."""
import argparse
from pathlib import Path

from darian_voice import Voice, STYLES
from voice_tester import serve

PATHS = [('direct','Direct waveform'),('vowels','Previous trained vowels')]


class Comparison:
    def __init__(self, direct_bundle, previous_bundle, balance=None):
        self.corrected = Voice(direct_bundle,cycle_balance=balance) if balance else None
        self.direct = Voice(direct_bundle)
        self.previous = Voice(previous_bundle,previous_bundle/'vowels.pt')

    def say(self,text,style,mode):
        if mode == 'balance' and self.corrected is not None:
            return self.corrected.say(text,style,'direct')
        if mode == 'direct':
            return self.direct.say(text,style,mode)
        return self.previous.say(text,style,mode)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('direct',type=Path)
    parser.add_argument('previous',type=Path)
    parser.add_argument('--port',type=int,default=18792)
    parser.add_argument('--balance',type=Path)
    args = parser.parse_args()
    paths = [('balance','Corrected vowels'),('direct','Previous direct voice')] if args.balance else PATHS
    serve(Comparison(args.direct,args.previous,args.balance),args.port,styles_list=STYLES,choices=paths,
          title='Darian voice',comparison_paths=paths,
          comparison_template=Path(__file__).with_name('darian_vowel_sandbox.html'))
