"""Local reference management, voice synthesis, and audio export."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
from threading import Lock
from time import perf_counter

import numpy as np
import soundfile as sf

from male_narration import (
    APPROVED_SPEAKERS, KOKORO_MODELS, KOKORO_PYTHON, ROOT,
    convert_voice, load_converter, normalization_gain,
)
from voice_poc import ffmpeg


DEFAULT_REFERENCE = ROOT / "samples" / "my-voice.wav"
REPLACEMENT_REFERENCE = ROOT / "samples" / "studio-reference.wav"
EMBEDDINGS = ROOT / ".cache" / "voice-embeddings"
_generation = Lock()


@dataclass(frozen=True)
class Narration:
    wav: bytes
    mp3: bytes
    duration: float
    seconds: float
    cached_embedding: bool


def active_reference():
    return REPLACEMENT_REFERENCE if REPLACEMENT_REFERENCE.is_file() else DEFAULT_REFERENCE


def _normalize_reference(recording, work):
    source = work / "recording.wav"
    target = work / "reference.wav"
    source.write_bytes(recording)
    ffmpeg("-i", source, "-map", "0:a:0", "-t", "31", "-ac", "1", "-ar", "22050",
           "-c:a", "pcm_s16le", target)
    signal, rate = sf.read(target, dtype="float32")
    if not 3 <= len(signal) / rate <= 30:
        raise ValueError("Record 3 to 30 seconds of speech for your voice reference.")
    if np.sqrt(np.mean(signal**2)) < 10 ** (-45 / 20):
        raise ValueError("The voice reference is too quiet. Record a clear clip of your speech.")
    return target


def save_reference(recording):
    REPLACEMENT_REFERENCE.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=REPLACEMENT_REFERENCE.parent) as directory:
        work = Path(directory)
        _normalize_reference(recording, work)
        os.replace(work / "recording.wav", REPLACEMENT_REFERENCE)


@lru_cache(maxsize=1)
def _converter():
    import torch

    if torch.version.cuda is not None:
        raise RuntimeError("Use the CPU PyTorch environment created by the setup script.")
    return load_converter()


def _reference_embedding(converter, recording, work):
    import torch

    fingerprint = sha256(b"openvoice-v2-fd98110-mono-22050-v1\0" + recording).hexdigest()
    cached = EMBEDDINGS / f"{fingerprint}.npy"
    expected_shape = (1, converter.hps.model.gin_channels, 1)
    if cached.is_file():
        try:
            value = np.load(cached, allow_pickle=False)
            if value.shape == expected_shape and value.dtype == np.float32 and np.isfinite(value).all():
                return torch.from_numpy(value), True
        except (OSError, ValueError):
            pass

    embedding = converter.extract_se(str(_normalize_reference(recording, work)))
    if tuple(embedding.shape) != expected_shape or not torch.isfinite(embedding).all():
        raise RuntimeError("OpenVoice could not extract a usable voice embedding from the reference.")
    EMBEDDINGS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=EMBEDDINGS) as directory:
        temporary = Path(directory) / "embedding.npy"
        np.save(temporary, embedding.detach().cpu().numpy(), allow_pickle=False)
        os.replace(temporary, cached)
    return embedding, False


def _synthesize(text, accent, speed, output):
    program = ROOT / "male_narration.py"
    for path in (KOKORO_PYTHON, KOKORO_MODELS / "kokoro-v1.0.onnx", KOKORO_MODELS / "voices-v1.0.bin"):
        if not path.is_file():
            raise RuntimeError(f"Missing {path.name}. Run the Windows setup from the README.")
    result = subprocess.run(
        [str(KOKORO_PYTHON), "-X", "utf8", str(program), "--approved", str(output)],
        input=json.dumps({"text": text, "accent": accent, "speed": speed}),
        capture_output=True, encoding="utf-8", errors="replace",
    )
    if result.returncode:
        details = (result.stderr or result.stdout).strip().splitlines()
        raise RuntimeError(f"Kokoro failed. {details[-1] if details else 'Check the model files and setup.'}")


def generate_narration(text, reference, accent, speed):
    import torch

    if not text.strip():
        raise ValueError("Enter a script before generating narration.")
    if accent not in APPROVED_SPEAKERS or not 0.9 <= speed <= 1.2:
        raise ValueError("Choose American or British English and a speed from 0.9× to 1.2×.")
    started = perf_counter()
    with _generation, tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        converter = _converter()
        target, cached = _reference_embedding(converter, reference, work)
        candidates = work / "speech.npz"
        _synthesize(text, accent, speed, candidates)
        with np.load(candidates, allow_pickle=False) as data, torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            narration = convert_voice(converter, data["audio"], int(data["sample_rate"]), target)
        rate = converter.hps.data.sampling_rate
        gain = normalization_gain(narration, rate)
        wav = work / "narration.wav"
        mp3 = work / "narration.mp3"
        sf.write(wav, narration * 10 ** (gain / 20), rate, subtype="PCM_16")
        ffmpeg("-i", wav, "-c:a", "libmp3lame", "-b:a", "128k", mp3)
        return Narration(wav.read_bytes(), mp3.read_bytes(), len(narration) / rate,
                         perf_counter() - started, cached)


def preview_audio(recording):
    """Decode common audio inputs to a browser-playable WAV for local preview."""
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        source = work / "recording"
        target = work / "preview.wav"
        source.write_bytes(recording)
        ffmpeg("-i", source, "-map", "0:a:0", "-ac", "1", "-ar", "16000",
               "-c:a", "pcm_s16le", target)
        return target.read_bytes()
