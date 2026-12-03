"""Estimate reader selection rates for a passage and its individual segments."""
import argparse
from functools import lru_cache
import joblib
from scipy.special import expit
from go_votes_data import ROOT
from segment_reader import segment_ranges

@lru_cache(maxsize=1)
def model():
    return joblib.load(ROOT/'models/go-votes/reader.joblib')

def predict(text):
    m=model()
    bounds=list(segment_ranges(text))
    pieces=[text[a:b] for a,b in bounds]
    rates=expit(m['vectorizer'].transform([text,*pieces])@m['weights'].T+m['intercept'])
    def ranked(row):
        return dict(sorted(zip(m['labels'],map(float,row)),key=lambda p:-p[1]))
    return dict(passage=ranked(rates[0]),segments=[dict(start=a,end=b,text=t,rates=ranked(row))
                for (a,b),t,row in zip(bounds,pieces,rates[1:])])

if __name__=='__main__':
    import json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('text')
    print(json.dumps(predict(parser.parse_args().text),indent=2))
