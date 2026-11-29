# Frequently asked questions

## What does the program do?

It extracts two audio streams from a recording, transcribes each independently with six Python ASR engines, compares their outputs, and combines the candidate readings into one time-ordered labelled transcript and SRT caption file. It is designed for recordings where a human microphone and a screen reader are recorded separately.

## Why six engines?

Different model families make different mistakes. Independent outputs provide candidate readings for the voting stage and make disagreement visible. More models are not automatically better: correlated errors reduce the value of another vote, and no voting system can detect an error shared by every engine.

## Which models are actually run?

The six tags registered for `translate` are `whisper`, `qwen`, `granite`, `granite41`, `parakeet` and `kyutai`. Their default checkpoint IDs, runtimes, supported options and limitations are documented in [Speech engines](../guide/engines.md). The original whisper.cpp Bash pipeline is a separate application, not an additional engine in the default Python run.

## Do I have to run every engine?

No. Use `--engines qwen,granite41,parakeet` to select a subset, or `--skip-engines whisper` to omit one from the default set. Three or more independent engines are preferable for useful strict-majority voting. Completed engine outputs are skipped on later runs, so you can add engines and re-run fusion.

## Does the program send audio or transcripts to a service?

The application performs inference locally. It downloads model files from Hugging Face on first use and stores them in the local cache. It does not send recordings to a hosted transcription API. To prohibit model downloads after pre-caching, set `HF_HUB_OFFLINE=1`.

## Why are there two audio tracks?

The program does not perform diarization on one mixed waveform. It expects the microphone and screen-reader audio to be isolated in different audio streams (or, for a single stereo stream, different channels). Each track is transcribed and fused separately, then the results are interleaved by timestamp.

## Can I process an ordinary audio file?

Yes, provided the two sources are available as separate streams or channels. A mono file with both voices already mixed cannot be separated by this program. You can still process one source by mapping the desired stream to one of the input tracks, but the second transcript track may be empty or invalid depending on the media layout.

## Why does stream 0 not get transcribed?

In the recommended OBS layout, stream 0 is the full playback mix. Streams 1 and 2 are the isolated microphone and desktop audio. The mix is intentionally skipped to avoid duplicating both sources in the final transcript. Stream indexes are zero-based audio stream indexes, not OBS track labels.

## What if my file has only two streams?

If the two audio streams are microphone then screen-reader, run:

```bash
uv run translate DIR --mic-track 0 --nvda-track 1 --force
```

Use `ffmpeg -i file.mkv` to inspect the stream list first.

## Why are some engines CPU-only?

Parakeet runs through `onnx-asr` and ONNX Runtime to avoid NeMo or Transformers 5.x dependencies that conflict with the project's pinned ROCm PyTorch environment. The configured ONNX runtime has no ROCm execution provider, so Parakeet is CPU-only. Other PyTorch engines can use ROCm where available.

## Does the LLM write or rewrite transcript text?

No. By default the judge is used only when a region has no strict majority. It sees surrounding context and the alternative strings produced by the ASR engines, then scores option letters from its next-token probabilities. It cannot invent a new passage. With `--judge-all`, it may review disagreement regions even when one candidate has a strict majority.

## Which LLM is the judge?

The default alias `--judge granite` resolves to `ibm-granite/granite-4.0-micro`. `--judge qwen` uses `Qwen/Qwen3-1.7B`; `--judge qwen-4b` uses `Qwen/Qwen3-4B`. These are language models for adjudication, not the ASR models.

## Is the comparison report an accuracy score?

Only when you supply a checked reference transcript. Without a reference, the report measures disagreement between engines. An engine can agree with the others and still be wrong. Use WER/CER against ground truth to estimate accuracy on your own recordings.

## Why did a re-run skip a file?

Completed outputs are reused when their completion marker is non-empty and newer than the source (and, for fusion, newer than the selected engine inputs). Use `--force` to regenerate. If you changed stream indexes, labels or upstream segmentation, force the affected stage.

## Can I use another model checkpoint?

Many wrappers accept `--model-id`. The replacement must be compatible with the wrapper's loader and the pinned dependencies; a Hugging Face model with a similar name is not necessarily compatible. See the model-specific notes in [Speech engines](../guide/engines.md). Parakeet's ID is an `onnx-asr` model name, not a Hugging Face repository ID.

## What are the final files?

`<name>.final.txt` is a plain labelled transcript, and `<name>.final.srt` is the corresponding timed caption file. Intermediate model JSON, per-engine TXT/SRT, comparison reports and the fusion audit are stored in the folder named after the recording. See [Output files](../guide/outputs.md).

## Does this replace whisper.cpp?

No. The original `scripts/whisperCPPPipeline.sh` remains independently usable. It is not required for the six Python ASR engines and is not launched by `translate`. See [The whisper.cpp shell script](../guide/shell-script.md).
