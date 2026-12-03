"""Locate grammatical segments and score each with the fitted local emotion readers."""
from functools import lru_cache
import re

from scipy.special import expit

@lru_cache(maxsize=1)
def parser():
    import spacy
    return spacy.load('en_core_web_sm', exclude=['ner','lemmatizer'])

def sentence_cuts(sentence):
    cuts = {sentence.start, sentence.end}
    for token in sentence:
        if token.text in {';', '—'} and token.i+1 < sentence.end:
            cuts.add(token.i+1)
        independent = token.dep_ in {'advcl','parataxis'} or (
            token.dep_ == 'conj' and token.pos_ in {'VERB','AUX','ADJ'}
        )
        if independent:
            left = token.left_edge.i
            if left > sentence.start and sentence.doc[left-1].pos_ == 'CCONJ':
                left -= 1
            if left > sentence.start:
                cuts.add(left)
            elif token.right_edge.i < token.head.i:
                end = token.right_edge.i+1
                while end < sentence.end and sentence.doc[end].is_punct:
                    end += 1
                cuts.add(end)
        if token.dep_ in {'intj','discourse','vocative'} and token.left_edge.i == sentence.start:
            end = token.right_edge.i+1
            if end < sentence.end and sentence.doc[end].text == ',':
                cuts.add(end+1)
    return sorted(cuts)

def segment_ranges(text):
    for line in re.finditer(r'[^\r\n]+', text):
        body = line.group().strip()
        if not body:
            continue
        offset = line.start()+len(line.group())-len(line.group().lstrip())
        doc = parser()(body)
        for sentence in doc.sents:
            cuts = sentence_cuts(sentence)
            for left,right in zip(cuts,cuts[1:]):
                span = doc[left:right]
                yield offset+span.start_char, offset+span.end_char

def interpret(model, stance, text):
    bounds = list(segment_ranges(text))
    if not bounds:
        return []
    pieces = [text[a:b] for a,b in bounds]
    x = model['vectorizer'].transform(pieces)
    scores = expit(x @ model['weight'].T + model['intercept'])
    dislike = stance['model'].predict_proba(stance['vec'].transform(pieces))[:,1]
    cuts = {**model['cuts'], 'dislike':stance['cut']}
    outputs = []
    for (a,b),piece,row,value in zip(bounds,pieces,scores,dislike):
        values = dict(zip(model['labels'],map(float,row)))
        values['dislike'] = float(value)
        ranked = sorted(values,key=values.get,reverse=True)
        emotions = {k:values[k] for k in ranked if k!='neutral' and values[k]>=cuts[k]}
        outputs.append(dict(start=a,end=b,text=piece,emotions=emotions,scores=values))
    return outputs
