"""Synthesize English text locally with a Darian Tiny-Voca export."""
import argparse
import os
from pathlib import Path
import wave

import torch
from tiny_voca.infer import finished, limit_peak, load_model, sentences, speak, speak_text as upstream_speak
from tiny_voca.model import UtteranceTooLong
from tiny_voca.text import NothingToPronounce, phonemize, set_frontend


def load_voice(path, phonemizer):
    os.environ["DIZIONE_DATA"] = str(phonemizer)
    set_frontend("own")
    metadata = torch.load(path, map_location="cpu", weights_only=True)
    if metadata.get("format_version") == "darian-multirate-v1":
        from darian_multirate import load_export
        model = load_export(metadata)
    else:
        model = load_model(path)
    if "pulse_shape" in metadata:
        from darian_pulse import PulseVocoder
        model.vocoder = PulseVocoder(model.vocoder)
        model.vocoder.pulse.load_state_dict(metadata["pulse_shape"])
        if "pitch_smoothing" in metadata:
            model.vocoder.pitch_smoothing = float(metadata["pitch_smoothing"])
        model.vocoder.eval()
    if "waveform_residual" in metadata:
        from darian_waveform_residual import ResidualVocoder, WaveformResidual
        residual = WaveformResidual(model.config.channels, model.config.hop)
        residual.load_state_dict(metadata["waveform_residual"])
        model.vocoder = ResidualVocoder(model.vocoder, residual).eval()
    if "envelope_head" in metadata:
        from darian_envelope import EnvelopeVocoder
        model.vocoder = EnvelopeVocoder(model.vocoder, model.config)
        model.vocoder.head.load_state_dict(metadata["envelope_head"])
        model.vocoder.eval()
    if "envelope_modulation" in metadata:
        from darian_envelope import EnvelopeVocoder, ModulationHead
        model.vocoder = EnvelopeVocoder(model.vocoder, model.config, ModulationHead)
        model.vocoder.head.load_state_dict(metadata["envelope_modulation"])
        model.vocoder.eval()
    if "speaker_color" in metadata:
        from darian_envelope import EnvelopeVocoder, SpeakerColorHead
        model.vocoder = EnvelopeVocoder(model.vocoder, model.config, SpeakerColorHead)
        model.vocoder.head.load_state_dict(metadata["speaker_color"])
        model.vocoder.eval()
    if "phone_tone" in metadata:
        from darian_envelope import EnvelopeVocoder, PhoneToneHead
        model.vocoder = EnvelopeVocoder(model.vocoder, model.config, PhoneToneHead)
        model.vocoder.head.load_state_dict(metadata["phone_tone"])
        model.vocoder.eval()
    if "wave_detail" in metadata:
        from darian_detail import DetailFilter
        model.vocoder = DetailFilter(model.vocoder, model.config.sample_rate)
        with torch.no_grad():
            model.vocoder.scales.copy_(metadata["wave_detail"])
        model.vocoder.eval()
    model.delivery = metadata.get("delivery", {})
    model.whole_script = metadata.get("whole_script", False)
    model.context_tokens = metadata.get("context_tokens")
    return model


def sentence_groups(text, token_limit):
    """Keep adjacent sentences together when their combined phones fit the trained context."""
    pending = []
    for sentence in sentences(finished(text)):
        if pending:
            joined = " ".join([*pending, sentence])
            # Long individual sentences go through the native recursive splitter.
            if len(joined.split(None, token_limit)) <= token_limit:
                try:
                    if len(phonemize(joined)) <= token_limit:
                        pending.append(sentence)
                        continue
                except NothingToPronounce:
                    pass
            yield pending
        pending = [sentence]
    if pending:
        yield pending


def speak_groups(model, text, style, seed, controls, token_limit):
    waves, spoken = [], []
    for parts in sentence_groups(text, token_limit):
        group = " ".join(parts)
        try:
            if len(parts) > 1:
                try:
                    wave, phones, _ = speak(model, group, style, seed=seed + len(spoken), **controls)
                    waves.append(wave)
                    spoken.append(phones)
                    continue
                except UtteranceTooLong:
                    pass
            wave, phones = upstream_speak(model, group, style, seed=seed + len(spoken), peak=None, **controls)
        except NothingToPronounce:
            continue
        waves.append(wave)
        spoken.extend(phones)
    if not waves:
        raise NothingToPronounce("No pronounceable English in this text.")
    return limit_peak(torch.cat(waves)), spoken


def speak_text(model, text, style, seed=73, whole_script=None):
    controls = getattr(model, "delivery", {}).get(style, {})
    context = getattr(model, "context_tokens", None)
    if context is not None and whole_script is None:
        return speak_groups(model, text, style, seed, controls, min(context, model.config.max_tokens - 12))
    continuous = getattr(model, "whole_script", False) if whole_script is None else whole_script
    # Avoid running the full phonemizer over an entire chapter only to split it again.
    limit = model.config.max_tokens
    if continuous and len(text.split(None, limit)) <= limit:
        parts = sentences(finished(text))
        if len(parts) > 1:
            script = " ".join(parts)
            try:
                if len(phonemize(script)) <= limit:
                    wave, spoken, _ = speak(model, script, style, seed=seed, **controls)
                    return limit_peak(wave), [spoken]
            except (UtteranceTooLong, NothingToPronounce):
                # An utterance can fit the token budget but exceed the duration budget.
                pass
    return upstream_speak(model, text, style, seed=seed, **controls)


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", help="English text. Quote a passage containing spaces.")
    parser.add_argument("--style", default="curious")
    parser.add_argument("--checkpoint", type=Path, default=here / "darian.pt")
    parser.add_argument("--phonemizer", type=Path, default=here / "phonemizer")
    parser.add_argument("--output", type=Path, default=Path("reading.wav"))
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--whole-script", action=argparse.BooleanOptionalAction, default=None,
                        help="Read a short multi-sentence passage in a single synthesis pass.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    voice = load_voice(args.checkpoint, args.phonemizer)
    if args.style not in voice.config.speakers:
        parser.error("Choose a style from " + ", ".join(voice.config.speakers))
    samples, _ = speak_text(voice, args.text, args.style, seed=args.seed, whole_script=args.whole_script)
    pcm = (samples * 32767).round().short().numpy().astype("<i2", copy=False)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with wave.open(str(args.output), "wb") as dest:
        dest.setparams((1, 2, voice.config.sample_rate, 0, "NONE", ""))
        dest.writeframes(pcm.tobytes())
    print(f"Saved {len(pcm) / voice.config.sample_rate:.2f} seconds to {args.output}")


if __name__ == "__main__":
    main()
