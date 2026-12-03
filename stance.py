"""A narrow trained scope classifier for explicit statements of dislike."""
import json
import re
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

ROOT=Path(__file__).resolve().parent
MODEL=ROOT/'models/local-v2/stance.joblib'
cue=re.compile(r"\b(?:hat(?:e|es|ed|ing)|despis(?:e|es|ed|ing)|dislik(?:e|es|ed|ing)|loath(?:e|es|ed|ing)|detest(?:s|ed|ing)?|(?:can't|cannot) stand)\b",re.I)
def features(text):
    text=text.lower().replace('’',"'")
    text=cue.sub(' aversion ',text)
    return ' '.join(re.findall(r"[a-z]+(?:'[a-z]+)?|[?\"“”]",text))

def train():
    examples=[line.split('\t') for line in (ROOT/'stance_examples.tsv').read_text().splitlines()]
    model=make_pipeline(CountVectorizer(ngram_range=(1,3),binary=True,token_pattern=r"[^ ]+"),LogisticRegression(C=4,max_iter=500,random_state=31))
    model.fit([features(t) for _,t in examples],[label for label,_ in examples])
    joblib.dump(model,MODEL)
    # Embed this small linear layer so already-running local v2 servers can use it.
    vectorizer, classifier = model.steps[0][1], model.steps[1][1]
    payload=dict(classes=classifier.classes_.tolist(),bias=classifier.intercept_.tolist(),
                 weights=dict(zip(vectorizer.get_feature_names_out(),classifier.coef_.T.tolist())))
    page=ROOT/'compare.html'
    html,count=re.subn(r'(<script id="stance-weights" type="application/json">).*?(</script>)',
                      lambda m:m[1]+json.dumps(payload,separators=(',',':'))+m[2],page.read_text(),count=1,flags=re.S)
    if count!=1:raise RuntimeError('Missing stance model slot')
    page.write_text(html)

def refine(spans,model):
    for span in spans:
        text=span['text']
        if not cue.search(text.lower().replace('’',"'")):continue
        scores=dict(zip(model.classes_,model.predict_proba([features(text)])[0]))
        if scores['direct']>=.58:
            span['emotions']['dislike']=float(scores['direct'])
        elif max(scores['denied'],scores['mention'])>=.55:
            for label in ('anger','annoyance','disgust','disapproval'):
                span['emotions'].pop(label,None)
    return spans
if __name__=='__main__':train()
