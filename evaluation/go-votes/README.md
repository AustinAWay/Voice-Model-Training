# How the GoEmotions reader learned

The voice project needs to know where readers can reasonably hear more than one emotion in the same words. This experiment estimates the share of readers who would select each of 27 emotions plus neutral. A sadness score of 25% means the model expects about one reader in four to choose sadness. Emotional intensity and vocal delivery require separate evidence.

## Follow one training example

Take the real training comment `eczca53`: “My.. friend.. wants him to upload it, if he did!” Three readers chose neutral and one chose desire. The targets were 75% neutral and 25% desire. Under our previous two-vote rule, the desire target would have been zero. Readers could choose several labels, so the 28 percentages can add up to more than 100%.

1. We fetched Google's three raw annotation files and verified their checksums. We removed invalid judgments and counted each valid reader once per comment. The project splits keep Reddit discussion threads separate.
2. We converted each comment into numbers representing individual words, adjacent word pairs, and short character sequences. A pattern common across many comments receives less weight in this representation.
3. We trained a separate logistic regression for each label. For desire in the example above, the comment contributes a positive example with weight 0.25 and a negative example with weight 0.75. If the model predicts 5% desire, this example pushes it upward. At 80%, it pushes it downward. The final weights balance these pressures across all 37,339 training comments and 131,987 valid judgments. Each comment counts equally.
4. We ran the same model with the two-vote rule as a comparison. For each approach we tried two settings controlling how large the weights could grow. Validation on 4,963 comments selected C=2 for both. We then scored the models on the same 5,408 test comments.

## What improved

Mean log loss measures how well the predictions match the observed votes. Confident mistakes cost more, and lower is better. Predicting training-set averages scored 0.1576. The two-vote model scored 0.1218 and the vote-share model scored 0.1170, a 3.9% relative reduction in loss. Earlier project experiments also used this test partition.

## What happens to a passage

The tester scores the whole passage once, then uses an English syntax parser to identify segments and scores each segment independently with the same weights. The segment model cannot use the preceding sentence to resolve sarcasm or attribution. Google supplied labels for whole comments. Applying those weights to clauses is a separate assumption.

On 213 literary passages, we compared six shared emotion labels at 256 annotated cues. The top label matched 83 times using the whole passage and 121 times using the overlapping segment. That test supplied the cue locations. We have not established accuracy for hearing a character's delivery or choosing how a voice model should perform the line.

## Reproduce

From the repository root, run the following commands with the project dependencies installed.

```sh
python3 go_votes_data.py
python3 train_go_votes.py
python3 evaluate_go_passages.py
python3 evaluate_go_literature.py
python3 go_votes_tester.py
```

[Local tester](http://127.0.0.1:18773/) · [Individual annotation source](https://github.com/google-research/google-research/tree/master/goemotions/data/full_dataset) · [All validation and test scores](results.json) · [Long-passage check](passages.json) · [Literary cue check](literature.json)
