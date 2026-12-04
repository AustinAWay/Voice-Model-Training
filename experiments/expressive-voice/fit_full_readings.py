"""Continue the sequence pilot with a waveform loss covering each complete aligned reading."""
import fcntl
import random
import time

import torch

from pilot import fingerprint, save_json
from sequence_voice import OUT, ROOT, WINDOW, batch, load, loss, restore

FULL = OUT.parent / "sequence-full"


def windows(rows):
    examples = []
    for row in rows:
        last = len(row["pitch"]) - WINDOW
        if last < 0:
            continue
        # A shared boundary frame preserves the waveform between adjacent crops.
        starts = list(range(0, last + 1, WINDOW - 1))
        if starts[-1] != last:
            starts.append(last)
        examples.extend((row, start) for start in starts)
    return examples


def batches(examples, vocabulary):
    for i in range(0, len(examples), 8):
        rows, starts = zip(*examples[i:i+8])
        yield len(rows), batch(rows, vocabulary, None, starts)


@torch.no_grad()
def validation(model, examples):
    model.eval()
    with torch.random.fork_rng():
        torch.manual_seed(61)
        return sum(n * loss(model, data).item() for n, data in batches(examples, model.vocabulary)) / len(examples)


def train():
    parent = OUT / "reader.pt"
    parent_hash = fingerprint(parent)
    model = restore(parent)
    rows, _ = load()
    training = windows(r for r in rows if r["split"] == "train")
    development = windows(r for r in rows if r["split"] == "dev")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00012)
    rng = random.Random(241)
    FULL.mkdir(exist_ok=True)
    curve = [validation(model, development)]
    best_epoch = 0
    started = time.monotonic()
    temporary = FULL / "reader.tmp"
    temporary.write_bytes(parent.read_bytes())
    temporary.replace(FULL / "reader.pt")
    for epoch in range(1, 17):
        model.train()
        rng.shuffle(training)
        for _, data in batches(training, model.vocabulary):
            optimizer.zero_grad()
            loss(model, data).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
        score = validation(model, development)
        curve.append(score)
        if score < curve[best_epoch]:
            best_epoch = epoch
            torch.save(dict(state=model.state_dict(), vocabulary=model.vocabulary), temporary)
            temporary.replace(FULL / "reader.pt")
        print(epoch, round(score, 4), flush=True)
        if epoch - best_epoch >= 5:
            break
    save_json(FULL / "training.json", dict(parent_sha256=parent_hash, sha256=fingerprint(FULL / "reader.pt"),
              train_windows=len(training), dev_windows=len(development), best_epoch=best_epoch,
              optimizer_steps=(len(curve)-1)*((len(training)+7)//8), loss_curve=curve,
              wall_seconds=time.monotonic()-started))


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.manual_seed(241)
    with (ROOT / "compute.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        train()
