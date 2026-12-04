# One-voice expressive audition

Can three listeners recognize the intended delivery from one licensed Eleven v4 voice? Forty original lines each have three readings, including ten lines that change delivery in the second sentence. Text before the cue stays untagged. These scripts test explicit direction. They do not test inference from a preceding narrative. Five whole scenes each go to development and reserved test, thirty to training. The pilot tests teacher quality. It is too short for a production voice fit.

Run from this directory using Python 3.9+ on the Mac. No extra packages.

    python3 pilot.py plan
    python3 -m unittest -v
    python3 pilot.py rehearse --limit 120
    python3 review.py rehearsal ballots

Rehearsal uses local test tones and never calls ElevenLabs. Its ledger and ballot IDs are separate. All generated outputs are ignored by Git. Do not place the API key in this checkout or paste it into chat. For agent-run generation, create a password item in macOS Keychain Access named `Voice-Model-Training ElevenLabs` and put the API key in the password field. Alternatively, enter it in the same local zsh session that launches live generation:

    read -rs 'ELEVENLABS_API_KEY?ElevenLabs key: ' && export ELEVENLABS_API_KEY

Use the voice ID covered by your agreement. Set VOICE_ID and RATE to that ID and the effective USD price per 1,000 characters including any voice multiplier. At the public standard rate (0.08), all 120 requests total about $0.36 for 4,499 characters. Actual accepted duration and invoice cost must be measured. The $10 application ceiling uses the supplied price and covers this ledger. Account charges outside this run are separate. Count tags. Regenerations consume budget. Preserve the ledger.

    python3 pilot.py generate --voice "$VOICE_ID" --usd-per-1000 "$RATE" --limit 1

Listen to that first WAV and check history, credit use and voice before continuing. Each invocation defaults to one new clip. On verification:

    python3 pilot.py generate --voice "$VOICE_ID" --usd-per-1000 "$RATE" --limit 119
    unset ELEVENLABS_API_KEY
    python3 review.py live ballots

The create-speech API returns 24 kHz mono PCM. The generator wraps the original samples in WAV. A process lock serializes workers. A SQLite reservation is committed before each network call. A timeout, invalid audio or crash can leave the last charge unresolved. The runner pauses there across restarts. Compare the exact request, text and time with ElevenLabs history and recover the original response where available. Never delete the ledger to retry. A known-good WAV with a mismatched hash needs restoration. Preserve the complete live folder including manifest, ledger and WAVs in a second private location permitted by the license; verify it with the backup command below.

Give the three individual listener HTML files to three different people through a license-permitted channel. The files embed the recordings and work locally. Assign each file once. Each person rates 105 clips in three shuffled blocks and can resume in the same browser. The 15 reserved clips stay out of the development ballots. Ratings include intended delivery, naturalness and whether all the words were clear. The second-sentence items ask about the second sentence. Each person downloads their completed JSON.

    python3 review.py live score path/to/audition-1.json path/to/audition-2.json path/to/audition-3.json
    python3 backup.py live /path/to/private/backup.zip

A clip passes if at least two listeners each identify the cue, score naturalness at least 4/5 and confirm the transcript. Inspect counts by cue and require 84/105 overall before expanding. Each approved JSONL record includes the clean text, cue and character offset, original tagged text, split, model, voice, WAV path, duration, SHA-256 and votes. Keep train and development files separate. The validation rule measures cue recognition among three options, with a fourth “none” option. It does not establish general emotional speech quality.

Provider references: [create speech](https://elevenlabs.io/docs/api-reference/text-to-speech/convert), [v4 audio tags](https://elevenlabs.io/docs/help-center/product/core-capabilities/text-to-speech/how-do-audio-tags-work-with-eleven-v3-and-v4), [custom rates](https://elevenlabs.io/docs/help-center/product/voices/voice-library/what-are-custom-rates-and-credit-multipliers), [API pricing](https://elevenlabs.io/pricing/api).
