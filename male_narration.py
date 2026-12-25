"""Render two normal-speed, voice-matched English narrations on the CPU."""

import argparse
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent
KOKORO_PYTHON = ROOT / ".cache" / "kokoro-venv" / "Scripts" / "python.exe"
KOKORO_MODELS = ROOT / "models" / "kokoro-male"
APPROVED_SPEAKERS = {"en-us": "am_michael", "en-gb": "bm_george"}
# The Kokoro voice card documents these speakers as male and lists their accents.
SPEAKERS = {
    "en-us": ("am_michael", "am_fenrir", "am_puck"),
    "en-gb": ("bm_george", "bm_fable"),
}


def load_kokoro():
    import onnxruntime as ort
    from kokoro_onnx import Kokoro

    options = ort.SessionOptions()
    options.intra_op_num_threads = min(4, os.cpu_count() or 1)
    session = ort.InferenceSession(str(KOKORO_MODELS / "kokoro-v1.0.onnx"), options,
                                   providers=["CPUExecutionProvider"])
    return Kokoro.from_session(session, str(KOKORO_MODELS / "voices-v1.0.bin"))


def synthesize(model, text, speaker, accent, speed=1.0):
    import numpy as np

    audio, rate = model.create(text, voice=speaker, lang=accent, speed=speed)
    if not audio.size or not np.isfinite(audio).all() or np.max(np.abs(audio)) < 0.001:
        raise RuntimeError(f"Kokoro did not produce usable speech for {speaker}.")
    return audio, rate


def synthesize_approved(destination):
    import numpy as np

    request = json.load(sys.stdin)
    accent = request["accent"]
    audio, rate = synthesize(load_kokoro(), request["text"], APPROVED_SPEAKERS[accent],
                             accent, request["speed"])
    np.savez(destination, audio=audio, sample_rate=rate)


def synthesize_candidates(destination):
    import numpy as np

    text = json.load(sys.stdin)
    model = load_kokoro()
    results = {}
    for accent, speakers in SPEAKERS.items():
        for speaker in speakers:
            audio, sample_rate = synthesize(model, text, speaker, accent)
            results[speaker] = audio
    np.savez(destination, sample_rate=sample_rate, **results)


def pitch_profile(audio, sample_rate):
    import librosa
    import numpy as np

    audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
    pitch, voiced, confidence = librosa.pyin(audio, fmin=65, fmax=450, sr=16000,
                                              frame_length=1024, hop_length=160)
    frames = pitch[voiced & (confidence >= 0.3) & np.isfinite(pitch)]
    if len(frames) < 20:
        raise RuntimeError("The recording contains too little clearly voiced speech for pitch matching.")
    return np.percentile(frames, [10, 50, 90])


def normalization_gain(audio, sample_rate):
    import numpy as np

    measured = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-f", "f32le", "-ar", str(sample_rate),
         "-ac", "1", "-i", "pipe:0", "-af", "loudnorm=print_format=json", "-f", "null", "-"],
        input=np.asarray(audio, dtype="<f4").tobytes(), capture_output=True, check=True,
    )
    match = re.search(rb'\{\s*"input_i"[\s\S]*?\}', measured.stderr)
    if match is None:
        raise RuntimeError("FFmpeg did not report speech loudness.")
    levels = json.loads(match.group())
    loudness, true_peak = float(levels["input_i"]), float(levels["input_tp"])
    if not np.isfinite([loudness, true_peak]).all():
        raise RuntimeError("Could not measure usable speech loudness.")
    return min(-19 - loudness, -1.6 - true_peak)


def load_converter():
    os.environ["HF_HOME"] = str(ROOT / ".cache" / "huggingface")
    os.environ["HF_HUB_CACHE"] = str(ROOT / ".cache" / "huggingface" / "hub")
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from openvoice.api import ToneColorConverter

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    model_dir = ROOT / "models" / "openvoice-v2" / "converter"
    converter = ToneColorConverter(str(model_dir / "config.json"), device="cpu")
    if converter.version != "v2":
        raise RuntimeError("Expected the OpenVoice V2 converter.")
    converter.load_ckpt(str(model_dir / "checkpoint.pth"))
    return converter


def convert_voice(converter, base_audio, base_rate, target_embedding):
    import numpy as np
    import soundfile as sf

    with io.BytesIO() as source:
        sf.write(source, base_audio, base_rate, format="WAV", subtype="FLOAT")
        source.seek(0)
        source_embedding = converter.extract_se([source])
        source.seek(0)
        audio = converter.convert(source, source_embedding, target_embedding, message="@MyShell")
    if not audio.size or not np.isfinite(audio).all() or np.max(np.abs(audio)) < 0.001:
        raise RuntimeError("OpenVoice did not produce usable speech.")
    return audio


def render(reference, script, output):
    import numpy as np
    import soundfile as sf
    from voice_poc import ffmpeg

    for asset in (reference, KOKORO_PYTHON, KOKORO_MODELS / "kokoro-v1.0.onnx",
                  KOKORO_MODELS / "voices-v1.0.bin"):
        if not asset.is_file():
            raise RuntimeError(f"Missing file: {asset}")
    if not script.strip():
        raise RuntimeError("Provide the original script with --text.")
    output.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=output) as temporary:
        work = Path(temporary)
        normalized_reference = work / "reference.wav"
        ffmpeg("-i", reference, "-map", "0:a:0", "-ac", "1", "-ar", "22050",
               "-c:a", "pcm_s16le", normalized_reference)
        recording, rate = sf.read(normalized_reference, dtype="float32")
        if not 3 <= len(recording) / rate <= 30:
            raise RuntimeError("Use a reference recording between 3 and 30 seconds long.")
        target_pitch = pitch_profile(recording, rate)
        print(f"Reference voiced pitch: {target_pitch.round(1).tolist()} Hz (P10, median, P90).", flush=True)

        candidates_path = work / "candidates.npz"
        subprocess.run([str(KOKORO_PYTHON), "-X", "utf8", str(Path(__file__).resolve()),
                        "--synthesize", str(candidates_path)], check=True,
                       input=json.dumps(script), text=True, encoding="utf-8")

        import torch

        torch.manual_seed(42)
        converter = load_converter()
        target_embedding = converter.extract_se(str(normalized_reference))
        output_rate = converter.hps.data.sampling_rate
        final_clips = []

        with np.load(candidates_path) as candidates:
            source_rate = int(candidates["sample_rate"])
            for accent, speakers in SPEAKERS.items():
                scores = {}
                for speaker in speakers:
                    profile = pitch_profile(candidates[speaker], source_rate)
                    scores[speaker] = np.average(np.abs(np.log2(profile / target_pitch)),
                                                 weights=[1, 2, 1])
                    print(f"{speaker}: {profile.round(1).tolist()} Hz, {len(candidates[speaker]) / source_rate:.2f} s.", flush=True)
                selected = min(scores, key=scores.get)

                audio = convert_voice(converter, candidates[selected], source_rate, target_embedding)

                gain = normalization_gain(audio, output_rate)
                final = work / f"natural-{accent}-male.wav"
                sf.write(final, audio * 10 ** (gain / 20), output_rate, subtype="PCM_16")
                final_clips.append(final)
                final_pitch = pitch_profile(audio, output_rate)
                print(f"{accent}: selected {selected}; {final.name}, {len(audio) / output_rate:.2f} s, "
                      f"median pitch {final_pitch[1]:.1f} Hz, static gain {gain:+.1f} dB.", flush=True)

        for clip in final_clips:
            os.replace(clip, output / clip.name)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--synthesize"]:
        synthesize_candidates(sys.argv[2])
    elif sys.argv[1:2] == ["--approved"]:
        synthesize_approved(sys.argv[2])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--reference", type=Path, required=True)
        parser.add_argument("--text", required=True)
        parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "male-narration")
        args = parser.parse_args()
        render(args.reference, args.text, args.output)
