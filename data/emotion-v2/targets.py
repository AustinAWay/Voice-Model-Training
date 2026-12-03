"""Return target values and loss masks, both in the caller's label order."""
def span_target(span, labels):
    positives=set(span['positive'])
    assessed=set(span['assessed'])
    if not positives<=assessed:
        raise ValueError('Positive label missing from assessed labels')
    return [float(e in positives) for e in labels],[e in assessed for e in labels]


def comment_target(comment, labels, public_inventory):
    valid=comment['valid_readers']
    if not valid:
        return [0.0]*len(labels),[False]*len(labels)
    counts=comment['positive_votes']
    return [counts.get(e,0)/valid for e in labels],[e in public_inventory for e in labels]
