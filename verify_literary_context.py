"""Independently replay saved contextual-head scores with scalar-product summation."""
import hashlib
import json

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix

from literary_segments import LABELS, partitions
from train_literary_context import CK, OUT, design, extract, inputs

report = json.loads((OUT/'context.json').read_text())
assert hashlib.sha256(CK.read_bytes()).hexdigest() == report['checkpoint_sha256']
bundle = joblib.load(CK)
items, labels = inputs(partitions()[3])
settings = bundle['options']
x = design(extract(items), settings['names'], settings['context'])
scaler, classifier = bundle['head'].steps[0][1], bundle['head'].steps[1][1]
z = scaler.transform(x).toarray()
scores = np.einsum('ij,kj->ik', z, classifier.coef_, optimize=False) + classifier.intercept_
assert np.isfinite(scores).all()
pred = classifier.classes_[scores.argmax(axis=1)]
assert confusion_matrix(labels, pred, labels=LABELS).tolist() == report['test']['confusion']
print('Independent checkpoint replay:', sum(pred==labels), '/', len(labels))
