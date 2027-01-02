# Engineering notes

Run each example from the repository root in a separate shell. Use a fresh virtual environment for each Python project.

## VocalSync · testing with a known answer

A useful alignment test needs a reference timing map. The [signal generator](audio-tools/vocal-sync/tests/synth.py) creates a guide and a second take with controlled changes to offset and tempo. The [test suite](audio-tools/vocal-sync/tests/test_alignment.py) compares the recovered map with the original.

**Local result on macOS — 9 passed in 31.04 seconds.** The synthetic alignment cases require median error below 20 ms and 95th-percentile error below 50 ms on voiced regions. These are acceptance thresholds for the synthetic fixtures. Real singers can omit phrases, change articulation or sing in a different key.

After installing the [VocalSync dependencies](audio-tools/vocal-sync/README.md), run

```bash
cd audio-tools/vocal-sync
python -m pytest tests/test_alignment.py -q
```

## PressVoice Live · measuring speech latency

```mermaid
flowchart TD
    A[Microphone] --> B[Pre-roll and echo control]
    B --> C[Outgoing Gemini Live session]
    C --> D[Virtual microphone]
    D --> E[Call application]
    E --> F[Capture incoming audio]
    F --> G[Incoming Gemini Live session]
    G --> H[Headphones]
```

The [simulator](voice-translation/realtime-translator-gemini/src/simulate.rs) records separate arrival times for source text, translated text and translated speech. The last measurement is the one a listener experiences as the start of the reply.

```bash
cd voice-translation/realtime-translator-gemini
cargo test --release --locked
```

For a live measurement on macOS, follow the [configuration instructions](voice-translation/realtime-translator-gemini/README.md). The next command sends audio to an external service and may incur API charges. Use a recording you have permission to share.

```bash
cargo build --release --locked
./target/release/pressvoice-live --simulate input.wav --to en --save translated.wav
```

For a before/after comparison, keep the WAV file, target language, model and network conditions fixed. Report cold starts separately from reused sessions. Include the number of runs, median time to first speech and p95.

## Voice Dataset Builder · inspecting training data

```mermaid
flowchart TD
    A[Dry vocal takes] --> B[Segment phrases]
    B --> C[Pitch and quality analysis]
    C --> D[Speaker similarity]
    D --> E[Select and order phrases]
    D --> F[Export clean RVC clips]
    E --> G[Two-minute reference]
    F --> H[Listening report]
    G --> H
```

The [speaker module](audio-tools/voice-dataset-builder/voiceset/speaker.py) supports SpeechBrain ECAPA embeddings and an MFCC fallback. Review low-similarity clips by ear before using the data. This project covers dataset preparation. Training a voice model is a separate step.

```bash
cd audio-tools/voice-dataset-builder
python -m pip install -e '.[dev]'
python -m pytest -q
python scripts/make_samples.py --out samples
voiceset all samples -o out
```

Open `out/report/report.html` to inspect the synthetic run. The generated tones exercise the pipeline but cannot establish speaker recognition quality.

## Local RAG · testing without a model server

```bash
cd ai-assistants/rag-knowledge-assistant
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The [tests](ai-assistants/rag-knowledge-assistant/tests/test_rag.py) use stand-ins for embeddings and generation. They cover reindexing, rejection of weak matches, source attribution, malformed responses and concurrency limits. For a full integration run, follow the [Docker instructions](ai-assistants/rag-knowledge-assistant/README.md).
