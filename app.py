"""Local Streamlit interface for Personal Voice Studio."""

from hashlib import sha256
import os
import subprocess

from dotenv import load_dotenv
import streamlit as st

from male_narration import ROOT
from studio_api import suggest_script, transcribe
from studio_voice import active_reference, generate_narration, preview_audio, save_reference


st.set_page_config(page_title="Personal Voice Studio", layout="centered")
load_dotenv(ROOT / ".env")
state = st.session_state
st.title("Personal Voice Studio")
st.caption("Create a voiceover with your saved voice. Text-to-voice runs locally on your CPU.")

with st.expander("Voice reference"):
    st.caption("Your saved reference is used for both accents. To replace it, record 3 to 30 seconds of clear speech.")
    version = state.get("reference_widget_version", 0)
    replacement = st.audio_input("Record a new voice reference", sample_rate=48000,
                                 key=f"reference_recording_{version}")
    if st.button("Save new voice reference", disabled=replacement is None):
        try:
            save_reference(replacement.getvalue())
        except (RuntimeError, OSError, ValueError) as exc:
            st.error(str(exc))
        else:
            state.reference_widget_version = version + 1
            state.reference_saved = True
            st.rerun()
    if state.pop("reference_saved", False):
        st.success("Voice reference saved on this computer.")
    path = active_reference()
    if path.is_file():
        st.audio(path.read_bytes(), format="audio/wav")
    else:
        st.warning("No saved voice reference found. Record and save one above.")

st.header("Narration input")
mode = st.radio("Input source", ["Paste script", "Record narration", "Upload audio"], horizontal=True)
recording = None
if mode == "Record narration":
    recording = st.audio_input("Record narration", key="narration_recording")
elif mode == "Upload audio":
    recording = st.file_uploader("Upload a narration recording", type=["wav", "mp3", "m4a", "flac", "ogg", "webm"],
                                 key="narration_upload")

if recording is not None:
    original = recording.getvalue()
    digest = sha256(original).digest()
    if state.get("source_preview_key") != digest:
        try:
            state.source_preview = preview_audio(original)
        except (RuntimeError, OSError):
            state.source_preview = None
        state.source_preview_key = digest
    preview = state.source_preview
    if preview is None:
        st.error("This recording could not be decoded. Try another audio file or paste a script.")
    else:
        st.caption("Original narration")
        st.audio(preview, format="audio/wav")
    st.caption("Transcribing sends this narration recording to Groq. Your voice reference stays local.")
    if st.button("Transcribe with Groq", disabled=preview is None):
        try:
            with st.spinner("Transcribing narration…"):
                state.script = transcribe(preview)
        except (RuntimeError, ValueError) as exc:
            st.error(str(exc))
        else:
            state.pop("proposal", None)
            st.success("Transcript loaded below. Review and edit it before generating.")

original_script = st.text_area("Script", key="script", height=180,
                               help="Paste your script or review and edit the transcript here.")
proposal = state.get("proposal")
if proposal and proposal[0] != original_script:
    state.pop("proposal", None)
    proposal = None

with st.expander("Optional script improvement"):
    st.caption("Original wording is used by default. A suggestion sends only the script and protected names to Gemini.")
    protected = st.text_input("Website names to keep verbatim", help="Enter names separated by commas if needed.")
    if st.button("Suggest improvements with Gemini", disabled=not original_script.strip()):
        try:
            names = tuple(name.strip() for name in protected.split(",") if name.strip())
            with st.spinner("Preparing a script suggestion…"):
                suggestion = suggest_script(original_script, names)
        except (RuntimeError, ValueError) as exc:
            st.error(str(exc))
        else:
            proposal = state.proposal = (original_script, suggestion, False)

script = original_script
waiting_for_approval = False
if proposal:
    st.subheader("Review the Gemini suggestion")
    st.text(proposal[1])
    left, right = st.columns(2)
    if left.button("Approve improved script", disabled=proposal[2]):
        proposal = state.proposal = (*proposal[:2], True)
    if right.button("Keep original wording"):
        state.pop("proposal", None)
        st.rerun()
    if proposal[2]:
        script = proposal[1]
        st.caption("The approved improvement will be used for generation.")
    else:
        waiting_for_approval = True
        st.caption("Check website names, facts, and meaning before approving the suggestion.")

st.header("Voice and export")
accent_label = st.radio("Accent", ["American English · Michael", "British English · George"], horizontal=True)
accent = "en-us" if accent_label.startswith("American") else "en-gb"
speed = st.slider("Speaking speed", 0.9, 1.2, 1.0, step=0.05, format="%.2fx")
reference_path = active_reference()
try:
    reference = reference_path.read_bytes()
except OSError:
    reference = b""
    st.warning("Save a voice reference before generating audio.")

job = (script, accent, speed, sha256(reference).digest())
if st.button("Generate narration", type="primary",
             disabled=waiting_for_approval or not script.strip() or not reference):
    state.pop("generation", None)
    try:
        with st.spinner("Generating narration on CPU…"):
            state.generation = (job, generate_narration(script, reference, accent, speed))
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
        st.error(str(exc))

result = state.get("generation")
if result and result[0] == job and not waiting_for_approval:
    audio = result[1]
    st.subheader("Generated narration")
    st.caption(f"{audio.duration:.2f} s of audio · {audio.seconds:.1f} s processing time")
    st.audio(audio.wav, format="audio/wav")
    left, right = st.columns(2)
    left.download_button("Download WAV", audio.wav, f"narration-{accent}.wav", "audio/wav", on_click="ignore")
    right.download_button("Download MP3", audio.mp3, f"narration-{accent}.mp3", "audio/mpeg", on_click="ignore")
