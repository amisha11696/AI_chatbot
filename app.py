
import streamlit as st
import whisper
import ollama
import edge_tts
import asyncio
import tempfile
import os
import hashlib
import uuid
import re

from audio_recorder_streamlit import audio_recorder


# ==========================================
# 1. CONFIGURATION
# ==========================================

OLLAMA_MODEL = "llama3.2:3b"
WHISPER_MODEL = "small"

DEFAULT_VOICE = "American English"

VOICE_OPTIONS = {
    "American English": "en-US-AriaNeural",
    "British English": "en-GB-SoniaNeural",
    "Indian English": "en-IN-NeerjaNeural",
    "Normal English": "en-US-JennyNeural"
}


# ==========================================
# 2. STREAMLIT PAGE
# ==========================================

st.set_page_config(
    page_title="Research AI Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 Research AI Chatbot")
st.caption("Ask research questions using text or voice")


# ==========================================
# 3. SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "last_audio_hash" not in st.session_state:
    st.session_state.last_audio_hash = None

if "audio_widget_version" not in st.session_state:
    st.session_state.audio_widget_version = 0


# ==========================================
# 4. LOAD WHISPER MODEL
# ==========================================

@st.cache_resource
def load_whisper_model():
    return whisper.load_model(WHISPER_MODEL)


# ==========================================
# 5. GET ANSWER FROM RAG CHATBOT
# ==========================================

def get_research_answer(question):

    try:
        from rag_chatbot import get_answer

        result = get_answer(question)

        if isinstance(result, tuple):
            answer = result[0]

        elif isinstance(result, dict):
            answer = result.get("answer", "")

        else:
            answer = result

        answer = str(answer).strip()

        # Remove citation labels such as [1] or [2]
        answer = re.sub(
            r"\[\s*\d+\s*(?:,\s*Page\s*\d+)?\s*\]",
            "",
            answer
        )

        return answer.strip()

    except Exception as error:

        st.error(f"RAG chatbot error: {error}")

        return (
            "Sorry, I could not generate an answer. "
            "Please check your RAG chatbot."
        )


# ==========================================
# 6. GENERATE SPEECH
# ==========================================

def generate_speech(answer, selected_voice):

    voice_id = VOICE_OPTIONS[selected_voice]

    # Create temporary MP3 file
    temp_file = tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".mp3"
    )

    audio_path = temp_file.name
    temp_file.close()

    async def create_audio():

        communicate = edge_tts.Communicate(
            text=answer,
            voice=voice_id
        )

        await communicate.save(audio_path)

    try:
        asyncio.run(create_audio())

        return audio_path

    except Exception:
        if os.path.exists(audio_path):
            os.remove(audio_path)
        raise


# ==========================================
# 7. DELETE OLD AUDIO
# ==========================================

def delete_audio_file(audio_path):

    if audio_path and os.path.exists(audio_path):

        try:
            os.remove(audio_path)

        except OSError:
            pass


# ==========================================
# 8. PROCESS NEW QUESTION
# ==========================================

def process_question(question):

    question = question.strip()

    if not question:
        return

    # Store user question
    st.session_state.messages.append({
        "id": uuid.uuid4().hex,
        "role": "user",
        "content": question
    })

    # Generate research answer
    with st.spinner("Searching research documents..."):

        answer = get_research_answer(question)

    # Create independent assistant message
    assistant_message = {
        "id": uuid.uuid4().hex,
        "role": "assistant",
        "content": answer,
        "voice": DEFAULT_VOICE,
        "audio": None,
        "audio_error": None
    }

    st.session_state.messages.append(assistant_message)

    # Generate default audio
    try:

        with st.spinner("Generating answer voice..."):

            assistant_message["audio"] = generate_speech(
                answer,
                DEFAULT_VOICE
            )

    except Exception as error:

        assistant_message["audio_error"] = str(error)


# ==========================================
# 9. DISPLAY CHAT HISTORY
# ==========================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            message_id = message["id"]

            current_voice = message.get(
                "voice",
                DEFAULT_VOICE
            )

            # Separate voice selector for each answer
            selected_voice = st.selectbox(
                "🔊 Choose voice for this answer",
                options=list(VOICE_OPTIONS.keys()),
                index=list(VOICE_OPTIONS.keys()).index(
                    current_voice
                ),
                key=f"voice_{message_id}"
            )

            # Check whether the user changed this answer's voice
            if selected_voice != current_voice:

                old_audio = message.get("audio")

                try:

                    with st.spinner(
                        f"Changing to {selected_voice}..."
                    ):

                        new_audio = generate_speech(
                            message["content"],
                            selected_voice
                        )

                    message["audio"] = new_audio
                    message["voice"] = selected_voice
                    message["audio_error"] = None

                    delete_audio_file(old_audio)

                except Exception as error:

                    message["audio_error"] = str(error)

            # Play the selected voice
            audio_path = message.get("audio")

            if audio_path and os.path.exists(audio_path):

                st.audio(
                    audio_path,
                    format="audio/mp3"
                )

            elif message.get("audio_error"):

                st.warning(
                    f"Could not generate audio: "
                    f"{message['audio_error']}"
                )


# ==========================================
# 10. TEXT QUESTION INPUT
# ==========================================

typed_question = st.chat_input(
    "Type your research question..."
)

if typed_question:

    process_question(typed_question)

    st.rerun()


# ==========================================
# 11. MICROPHONE INPUT
# ==========================================

st.divider()

st.subheader("🎤 Ask using your voice")

st.write(
    "Speak in English or Nepali. "
    "Recording automatically stops after a short silence."
)

audio_bytes = audio_recorder(
    text="",
    recording_color="#e74c3c",
    neutral_color="#6aa36f",
    icon_name="microphone",
    icon_size="2x",
    pause_threshold=2.0,
    sample_rate=16000,
    key=f"microphone_{st.session_state.audio_widget_version}"
)


# ==========================================
# 12. VOICE TO TEXT
# ==========================================

if audio_bytes:

    current_hash = hashlib.md5(
        audio_bytes
    ).hexdigest()

    # Prevent duplicate recording processing
    if current_hash != st.session_state.last_audio_hash:

        st.session_state.last_audio_hash = current_hash

        audio_path = None

        try:

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".wav"
            ) as temp_audio:

                temp_audio.write(audio_bytes)

                audio_path = temp_audio.name

            # Load Whisper
            with st.spinner("Recognizing your voice..."):

                model = load_whisper_model()

                result = model.transcribe(
                    audio_path,
                    task="transcribe",
                    language=None,
                    fp16=False,
                    temperature=0,
                    condition_on_previous_text=False
                )

            detected_language = result.get(
                "language",
                ""
            )

            recognized_text = result.get(
                "text",
                ""
            ).strip()

            # Accept only English and Nepali
            if detected_language not in ["en", "ne"]:

                st.warning(
                    "Please speak in English or Nepali. "
                    "Other languages are not supported."
                )

            elif not recognized_text:

                st.warning(
                    "No speech was recognized. Please try again."
                )

            else:

                st.markdown("**Recognized question:**")

                st.write(recognized_text)

                process_question(recognized_text)

        except Exception as error:

            st.error(
                f"Voice processing error: {error}"
            )

        finally:

            if audio_path:
                delete_audio_file(audio_path)

        # Reset microphone for next recording
        st.session_state.audio_widget_version += 1

        st.rerun()
