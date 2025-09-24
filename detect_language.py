import os
import torch
import torchaudio
import operator
import time
from datetime import datetime, timedelta
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    WhisperTokenizer,
    AutoProcessor,
    AutoModelForSpeechSeq2Seq,
)
import torchaudio.transforms as T

from typing import Collection, Dict, List, Optional
import json


def __detect_language(
    model: WhisperForConditionalGeneration,
    tokenizer: WhisperTokenizer,
    input_features,
    possible_languages: Optional[Collection[str]] = None,
) -> List[Dict[str, float]]:
    # Filter tokens (language tokens are exactly 6 characters long)
    language_tokens = [t for t in tokenizer.additional_special_tokens if len(t) == 6]
    if possible_languages is not None:
        language_tokens = [t for t in language_tokens if t[2:-2] in possible_languages]
        if len(language_tokens) < len(possible_languages):
            raise RuntimeError(
                f"Some languages in {possible_languages} did not have associated language tokens"
            )

    # Convert language tokens to IDs
    language_token_ids = tokenizer.convert_tokens_to_ids(language_tokens)

    # Generate logits for tokens
    logits = model(
        input_features,
        decoder_input_ids=torch.tensor(
            [[50258] for _ in range(input_features.shape[0])]
        ),
    ).logits

    # Mask all tokens except language-specific ones
    mask = torch.ones(logits.shape[-1], dtype=torch.bool)
    mask[language_token_ids] = (
        False  # Set language-specific token IDs as False (unmasked)
    )
    logits[:, :, mask] = -float("inf")  # All unwanted tokens have logit -inf

    # Compute probabilities using softmax
    output_probs = logits.softmax(dim=-1).cpu()

    # Return probabilities for each input feature
    return [
        {
            lang: output_probs[input_idx, 0, token_id].item()
            for token_id, lang in zip(language_token_ids, language_tokens)
        }
        for input_idx in range(logits.shape[0])
    ]


def classify_language_whisper(
    wav_filepath: str, model: str = "medium"
) -> tuple[str, float]:
    """
    Classify the language of a WAV file using Whisper
    """
    # Validate model name
    assert model in [
        "tiny",
        "base",
        "small",
        "medium",
        "large-v2",
    ], "Invalid model name. Choose from: tiny, base, small, medium, large-v2"

    # Load Whisper processor, model, and tokenizer
    model_name = f"openai/whisper-{model}"
    processor = AutoProcessor.from_pretrained(model_name)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_name)
    tokenizer = WhisperTokenizer.from_pretrained(model_name)

    try:
        # Load waveform
        waveform, sample_rate = torchaudio.load(wav_filepath)

        target_sample_rate = 16000
        if sample_rate != target_sample_rate:
            resampler = T.Resample(orig_freq=sample_rate, new_freq=target_sample_rate)
            waveform = resampler(waveform)
            sample_rate = target_sample_rate

        # Preprocess
        input_features = processor(
            waveform.squeeze().numpy(), sampling_rate=sample_rate, return_tensors="pt"
        ).input_features

        # Detect languages and get confidences
        language_probs = __detect_language(model, tokenizer, input_features)

        # Pick the best match
        lang_token, probability = sorted(
            language_probs[0].items(), key=operator.itemgetter(1), reverse=True
        )[0]

        return lang_token[2:4], round(probability, 4)

    except Exception as e:
        raise RuntimeError(f"Failed to classify language: {e}")


if __name__ == "__main__":
    # change these paths
    audio_directory = "/scratch3/workspace/oyilmazel_umass_edu-yt-lang-detect/wavs"
    target_directory = "/scratch3/workspace/oyilmazel_umass_edu-yt-lang-detect/lang-ids"
    os.makedirs(target_directory, exist_ok=True)

    files = os.listdir(audio_directory)

    start_time = datetime.now()
    timeout = timedelta(hours=6, minutes=50)

    for file in files:
        # Check if timeout has been reached
        if datetime.now() - start_time > timeout:
            print("Timeout reached. Terminating script.")
            break

        try:
            detected_language, detect_language_prob = classify_language_whisper(
                os.path.join(audio_directory, file)
            )
            video_id = file.removesuffix(".wav")
            json_data = {
                "video_id": video_id,
                "detected_language": detected_language,
                "detect_language_prob": detect_language_prob,
            }

            print(json_data)
            with open(
                os.path.join(target_directory, f"{video_id}_lang_id.json"), "w"
            ) as f:
                json.dump(json_data, f)
            os.remove(os.path.join(audio_directory, file))
        except Exception as e:
            print(f"Error: {e}")
