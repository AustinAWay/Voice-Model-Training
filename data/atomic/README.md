# ATOMIC reaction annotations

Sap et al. (2019), *ATOMIC: An Atlas of Machine Commonsense for If-Then Reasoning*. The release includes the CC BY 4.0 license. Download the archive from the authors into `data/atomic/raw/atomic_data.tgz`. The loader verifies its SHA-256.

The events were extracted partly from books whose authors the archive does not identify. Only original crowdsourced reaction answers become training terms. An event identifies answers to the same question about the same person. The model receives none of the event wording. Actor and observer ballots remain separate. Additional six-emotion labels are inferred from co-occurrence and are weak supervision.

[Dataset and paper](https://maartensap.com/atomic/) · [Pinned archive](https://maartensap.com/atomic/data/atomic_data.tgz)
