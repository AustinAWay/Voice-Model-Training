"""Compare additional optimization passes with a frozen copy of the live checkpoint."""
import argparse
import fcntl
from hashlib import sha256
import json
import shutil

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from evaluate_student import evaluate
from pilot import OUTPUT, fingerprint, save_json
from student import CHECKPOINT, ROOT


def cached_examples(metadata, cache, groups):
    used=set(metadata["training_audio_ids"])
    x=[]; y=[]; found=set()
    for group in groups:
        folder=OUTPUT/group
        manifest=json.loads((folder/"manifest.json").read_text())
        rows=manifest["scripts"] if isinstance(manifest,dict) else manifest
        for r in rows:
            if r["id"] not in used: continue
            assert r["split"]=="train"
            digest=sha256((fingerprint(folder/(r["id"]+".wav"))+json.dumps(r,sort_keys=True)).encode()).hexdigest()
            features,targets=joblib.load(cache/(digest+".joblib"))
            x.extend(features);y.append(targets);found.add(r["id"])
    if found != used or len(x) != metadata["phone_examples"]:
        raise ValueError("Training cache does not match the parent checkpoint.")
    return x, np.vstack(y)


def compare(passes,expanded=False):
    source=ROOT/"expanded-300k" if expanded else ROOT
    cache=ROOT/("features-padded-v1" if expanded else "features-v1")
    metadata=json.loads((source/"training.json").read_text())
    out=ROOT/("continuation-"+metadata["sha256"][:12])
    out.mkdir(exist_ok=True)
    base=out/"base.joblib"
    shutil.copyfile(source/CHECKPOINT.name,base)
    assert fingerprint(base)==metadata["sha256"]
    x, y = cached_examples(metadata, cache, ("live","student-data"))
    vec,scaler,model=joblib.load(base)
    X=vec.transform(x).astype("float32");Y=scaler.transform(y).astype("float32")
    model.early_stopping=False
    model.best_loss_=model.loss_
    model.learning_rate_init=.0002
    del model._optimizer
    report={"base":metadata["sha256"],"phone_examples":len(X),"additional_learning_rate":model.learning_rate_init,"trials":[]}
    for epoch in range(max(passes)+1):
        if epoch:
            model.partial_fit(X,Y)
        if epoch==0 or epoch in passes:
            p=base if epoch==0 else out/f"plus-{epoch}.joblib"
            if epoch:joblib.dump((vec,scaler,model),p,compress=3)
            report["trials"].append(dict(extra_passes=epoch,train_mse=float(np.mean((model.predict(X)-Y)**2)),dev=evaluate(p)))
            save_json(out/"comparison.json",report)
            print(epoch,report["trials"][-1]["train_mse"],report["trials"][-1]["dev"]["student_edits"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passes",type=int,nargs="+",default=[20,60])
    parser.add_argument("--expanded",action="store_true")
    args=parser.parse_args()
    if min(args.passes)<1: parser.error("Pass counts must be positive.")
    with (ROOT/"compute.lock").open("a") as lock, threadpool_limits(limits=2):
        fcntl.flock(lock,fcntl.LOCK_EX)
        compare(args.passes,args.expanded)
