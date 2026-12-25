# Personal Voice Studio V1

A local Windows app for turning a script or narration recording into a YouTube Shorts voiceover. American English uses Kokoro Michael. British English uses Kokoro George. OpenVoice V2 transfers the tone of your saved voice reference to both voices.

## Set up and launch on Windows

1. Install `uv`, Git, and FFmpeg and ensure they are on `PATH`. The setup script creates the project’s Python 3.10 environment, installs CPU-only PyTorch, and reuses existing model files.
2. Run these commands in PowerShell from the project folder.

   ```powershell
   .\setup_cpu.ps1 -Studio
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```

3. Open the local URL printed by Streamlit if the browser does not open automatically. The default is [Personal Voice Studio](http://127.0.0.1:8501). Allow microphone access when recording. The app uses `samples/my-voice.wav` by default. If you are setting up on a new computer, copy that file over or record a replacement in the app.

Setup needs internet access to install packages and download model files. After setup, pasting a script, dubbing it, playing the result, and exporting files work offline.

## Optional transcription and script improvement

If you do not already have `.env`, copy `.env.example` to `.env`. Fill in only the keys you plan to use and restart Streamlit after updating the file. Use keys from free-tier projects with billing disabled. The app makes one request per click and reports quota errors.

```powershell
Copy-Item .env.example .env
```

- `GROQ_API_KEY` enables **Transcribe with Groq** for microphone and uploaded narration. This sends only the selected narration audio to Groq Whisper Large V3 Turbo. You can edit the returned transcript in the script editor. [Groq speech-to-text documentation](https://console.groq.com/docs/speech-to-text)
- `GEMINI_API_KEY` enables **Suggest improvements with Gemini**. Gemini 3.5 Flash-Lite receives only the current script and names to preserve. The app checks that links, numbers, and protected names remain intact. Review the wording and meaning before approving. **Keep original wording** discards the suggestion. [Gemini free-tier pricing](https://ai.google.dev/gemini-api/docs/pricing#gemini-3.5-flash-lite)

## Create a voiceover

1. Paste a script, record narration, or upload WAV, MP3, M4A, FLAC, OGG, or WebM. For a recording, preview it and transcribe it if needed.
2. Review the script. The original wording is the default. Choose an accent and a speed from 0.9× to 1.2×. The approved settings use 1.0×.
3. Generate narration, listen to the result, and download WAV or MP3 for Remotion.

The **Voice reference** panel lets you preview the saved voice and replace it with a 3–30 second recording. The replacement becomes the default on the next launch. Voice references and their cached embeddings stay on this computer. Local secrets, model weights, personal audio, output files, and caches are excluded from Git.

The renderer uses the approved Kokoro and OpenVoice V2 checkpoints and voice settings. It measures integrated loudness, then applies a single gain targeting −19 LUFS with a −1.6 dBTP ceiling. If the peak limits the gain, the clip stays quieter. There is no pitch shifting, dynamic compression, or limiting. [Kokoro voice documentation](https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md) · [OpenVoice V2 model](https://huggingface.co/myshell-ai/OpenVoiceV2)
