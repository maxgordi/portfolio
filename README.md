# Maksym Hordiienko · AI / ML Engineer

I build systems that search private documents, translate live conversations and prepare audio for machine learning. My main tools are Python and Rust.

## Selected projects

| Project | Engineering focus | Start with |
| --- | --- | --- |
| [Local RAG assistant](ai-assistants/rag-knowledge-assistant) | Answers cite local documents. A similarity threshold lets the API decline a question before calling the model. | [Retrieval and concurrency](ai-assistants/rag-knowledge-assistant/rag/assistant.py) · [Tests](ai-assistants/rag-knowledge-assistant/tests/test_rag.py) |
| [PressVoice Live](voice-translation/realtime-translator-gemini) | Two-way translation on macOS. A short audio buffer preserves the start of a phrase when the speaker presses the hotkey late. | [Audio pipeline](voice-translation/realtime-translator-gemini/src/translator.rs) · [Latency measurement](voice-translation/realtime-translator-gemini/src/simulate.rs) |
| [Voice Dataset Builder](audio-tools/voice-dataset-builder) | Turns raw singing takes into training clips. Combines signal quality, pitch and speaker similarity with a listening report for manual review. | [Speaker verification](audio-tools/voice-dataset-builder/voiceset/speaker.py) · [Clip export](audio-tools/voice-dataset-builder/voiceset/rvc.py) |

## How the RAG assistant handles uncertainty

The demo runs FastAPI, Qdrant and Ollama locally. A low retrieval score and a model failure need different responses.

```mermaid
flowchart TD
    A[Question] --> B[Embed with Ollama]
    B --> C[Search Qdrant]
    C --> D{Relevant chunks?}
    D -->|No| E[Return not_found]
    D -->|Yes| F[Limit concurrency]
    F --> G[Qwen 7B]
    G -->|Valid response| H[Answer with sources]
    G -->|Timeout or invalid output| I[Qwen 3B]
    I -->|Valid response| H
    I -->|Failure| J[Report model error]
```

[Run the local demo](ai-assistants/rag-knowledge-assistant/README.md) with the fictional company policies. Try a question about annual leave, then ask about a topic the documents do not cover.

## Audio and speech experiments

| Project | What to look for |
| --- | --- |
| [VocalSync](audio-tools/vocal-sync) | Dynamic time warping aligns a vocal double to a guide. [Synthetic tests](audio-tools/vocal-sync/tests/test_alignment.py) compare the estimated timing map against a known warp. |
| [PressVoice with Soniox](voice-translation/realtime-translator) | Rust implementation with separate streaming recognition, translation and speech synthesis stages. |
| [BabelLang](voice-translation/babellang) | Python prototype that routes each side of a call through voice activity detection, transcription, translation and speech synthesis. |
| [PressVoice Dictation](voice-translation/pressvoice-dictation) | A desktop hotkey captures speech and inserts the transcript into the focused application. |

[Reproduce the checks and explore the audio pipelines](ENGINEERING.md)
