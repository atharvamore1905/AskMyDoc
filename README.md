# AskMyDoc — AI-Powered PDF Study Companion

AskMyDoc is a Retrieval-Augmented Generation (RAG) Streamlit application for interactive studying from PDF documents.

## Features

- **💬 Chat Q&A:** Ask typed or voice questions over uploaded PDFs using FAISS vector retrieval and local `google/flan-t5-base` inference.
- **📋 Smart Summary:** Generate concise document bullet points with audio playback.
- **🔀 Concept Flowchart:** Extract key document flow into an interactive Mermaid diagram.
- **📒 Smart Notes:** Generate **Quick Revision** flashcards, structured **Study Notes** (definitions, formulas, comparisons), and **Deep Notes** using Groq (`openai/gpt-oss-20b`) with automatic local `google/flan-t5-base` fallback.
- **📝 MCQ Quiz:** Auto-generated multiple-choice quiz with instant scoring and answer review.
- **📊 Smart Session Analysis:** Tracks readiness score, curiosity score, knowledge depth, topic coverage, and personalized study suggestions.
- **🌐 Multilingual Audio & Voice Input:** Read-aloud audio generation in English, Hindi, and Marathi (`gTTS` + `deep-translator`) and microphone voice questions (`SpeechRecognition`).

## Setup & Local Development

1. **Python version:** Python `3.11` is recommended (and used on Streamlit Community Cloud).
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Configure Groq API key (optional for enhanced Notes & Quiz generation):**
   - Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and set `GROQ_API_KEY`, or export `GROQ_API_KEY` as an environment variable.
   - Never commit `.streamlit/secrets.toml`, `secrets.toml`, or `.env` files.
4. **Run the app:**
   ```bash
   streamlit run app.py
   ```

## Privacy & Limits Notice

- Uploaded PDFs are limited to **200 MB**, **100 pages**, and **500 chunks** per document.
- When you use Notes, Quiz, Translation, Text-to-Speech, or Voice Transcription features, extracted text or audio may be sent to external third-party APIs (Groq, Google Translate, Google TTS, and Google Web Speech). Do not upload confidential or sensitive personal documents.
