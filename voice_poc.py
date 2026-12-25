"""Run MeloTTS and OpenVoice V2 on CPU for a short listening test."""

import argparse
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time


ROOT = Path(__file__).resolve().parent
ACCENTS = {"us": "EN-US", "uk": "EN-BR"}


def ffmpeg(*args):
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *args],
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "FFmpeg could not process the audio.")


def normalize(source, destination):
    ffmpeg(
        "-i", source, "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
        "-ar", "48000", "-c:a", "pcm_s16le", destination,
    )


def generate(args):
    started = time.perf_counter()
    if not shutil.which("ffmpeg"):
        raise RuntimeError("FFmpeg is required on PATH.")
    if not args.reference.is_file():
        raise RuntimeError(f"Reference audio does not exist: {args.reference}")
    if not args.text.strip():
        raise RuntimeError("Supply the short English passage to synthesize with --text.")

    speaker = ACCENTS[args.accent]
    model_dir = ROOT / "models" / "openvoice-v2"
    config = model_dir / "converter" / "config.json"
    checkpoint = model_dir / "converter" / "checkpoint.pth"
    embedding = model_dir / "base_speakers" / "ses" / f"{speaker.lower()}.pth"
    melo_config = ROOT / "models" / "melo-en" / "config.json"
    melo_checkpoint = ROOT / "models" / "melo-en" / "checkpoint.pth"
    for asset in (config, checkpoint, embedding, melo_config, melo_checkpoint):
        if not asset.is_file():
            raise RuntimeError(f"Missing model file: {asset}. Run setup_cpu.ps1.")

    os.environ["HF_HOME"] = str(ROOT / ".cache" / "huggingface")
    os.environ["HF_HUB_CACHE"] = str(ROOT / ".cache" / "huggingface" / "hub")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["NLTK_DATA"] = str(ROOT / ".cache" / "nltk")

    import numpy as np
    import soundfile as sf
    import torch
    import unidic
    import unidic_lite

    # MeCab 1.0.9 picks the first installed package even if its dictionary is absent.
    if not (Path(unidic.DICDIR) / "mecabrc").is_file():
        unidic.DICDIR = unidic_lite.DICDIR

    from melo.api import TTS
    from openvoice.api import ToneColorConverter

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output) as temp:
        work = Path(temp)
        reference = work / "reference.wav"
        base = work / "base.wav"
        converted = work / "converted.wav"
        ffmpeg(
            "-i", args.reference, "-map", "0:a:0", "-t", "31", "-ac", "1",
            "-ar", "22050", "-c:a", "pcm_s16le", reference,
        )
        samples, rate = sf.read(reference)
        if not 3 <= len(samples) / rate <= 30:
            raise RuntimeError("Use a clean reference recording between 3 and 30 seconds long.")
        if np.sqrt(np.mean(samples**2)) < 10 ** (-45 / 20):
            raise RuntimeError("The reference is too quiet. Use a clear recording of one speaker.")

        print(f"Synthesizing {speaker} speech with MeloTTS on CPU...", flush=True)
        tts = TTS(language="EN", device="cpu", config_path=melo_config, ckpt_path=melo_checkpoint)
        tts.tts_to_file(args.text.strip(), tts.hps.data.spk2id[speaker], str(base))
        del tts

        print("Extracting the reference voice and converting with OpenVoice V2 on CPU...", flush=True)
        converter = ToneColorConverter(str(config), device="cpu")
        if converter.version != "v2":
            raise RuntimeError(f"Expected an OpenVoice V2 checkpoint, got {converter.version}.")
        converter.load_ckpt(str(checkpoint))
        source_se = torch.load(embedding, map_location="cpu", weights_only=True)
        target_se = converter.extract_se(str(reference))
        result = converter.convert(str(base), source_se, target_se, message="@MyShell")
        if not np.isfinite(result).all() or not result.size or np.max(np.abs(result)) < 0.001:
            raise RuntimeError("OpenVoice did not produce usable audio.")
        sf.write(converted, result, converter.hps.data.sampling_rate, subtype="FLOAT")

        normalize(base, work / "melotts.wav")
        normalize(converted, work / "openvoice.wav")
        for name in ("melotts", "openvoice"):
            os.replace(work / f"{name}.wav", args.output / f"{args.accent}-{name}.wav")

    print(f"Saved both clips to {args.output.resolve()} in {math.ceil(time.perf_counter() - started)} s.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path, help="Clean speech audio (3–30 seconds).")
    parser.add_argument("--text", required=True, help="Short English passage to synthesize.")
    parser.add_argument("--accent", choices=ACCENTS, default="us")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    try:
        generate(args)
    except Exception as exc:
        parser.exit(1, f"Voice test failed: {exc}\n")


if __name__ == "__main__":
    main()
