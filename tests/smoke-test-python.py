#!/usr/bin/env python3
"""End-to-end smoke test: preprocessing, engine folders, fusion, comparison and run_all.py.

Builds a synthetic OBS-style .mkv (audio stream 0 = mix, 1 = mic, 2 = screen reader) and uses
stub engines, so it needs only ffmpeg, numpy, soundfile and rapidfuzz: no GPU, no downloads.

    uv run python tests/smoke-test-python.py
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "scripts"))
sys.path.insert(0, str(HERE))

import common  # noqa: E402
import compare_models  # noqa: E402
import engines  # noqa: E402
import fuse_transcripts as fuse  # noqa: E402
import layout  # noqa: E402
import preprocess  # noqa: E402
import run_all  # noqa: E402
import download_models  # noqa: E402

failures: list[str] = []


def clear_wop_environment() -> None:
    """Keep parser-default assertions independent of repository or host WOP_* settings."""
    for key in tuple(os.environ):
        if key.startswith("WOP_"):
            os.environ.pop(key)


def check(cond: bool, msg: str) -> None:
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        failures.append(msg)


def burst(offset: float) -> str:
    return f"0.5*sin(2*PI*440*t)*lt(mod(t+{6 - offset},6),1.5)"  # 1.5 s tone every 6 s


def make_mkv(path: Path) -> None:
    def a(expr: str) -> list[str]:
        return ["-f", "lavfi", "-i", f"aevalsrc='{expr}':s=48000:d=30"]
    cmd = (["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=30:r=5"]
           + a(burst(0)) + a(burst(3)) + a(f"{burst(0)}+{burst(3)}")
           + ["-map", "0:v", "-map", "3:a", "-map", "1:a", "-map", "2:a",  # 0 = mix, 1 = mic, 2 = nvda
              "-c:v", "mpeg4", "-c:a", "pcm_s16le", str(path)])
    subprocess.run(cmd, check=True)


class Stub:
    calls: list[float] = []


def stub_spec(fail_on_gpu: bool = False) -> common.ModelSpec:
    def load(model_id, device, args):
        if fail_on_gpu and device == "cuda":
            raise RuntimeError("HIP error: invalid device function")
        return object()

    def infer(model, wav, device, args):
        Stub.calls.append(len(wav) / common.SR)
        return f"chunk of {len(wav) / common.SR:.0f} seconds", {"language": "en"}

    return common.ModelSpec(key="stub", default_model_id="stub/model", default_chunk_s=30.0,
                            load=load, infer=infer, gpu=fail_on_gpu)


def first_region_start(wav_path: Path) -> float:
    b = common.segment_speech(common._read_wav(wav_path), max_s=30, target_s=2, silence_db=-50)
    return b[0][0] / common.SR


# =========================================================================================== #
with tempfile.TemporaryDirectory() as td:
    tmp = Path(td)
    folder = tmp / "recs"
    folder.mkdir()
    mkv = folder / "2026-10-24 12-25-06.mkv"
    make_mkv(mkv)
    stem = mkv.stem

    # ---- preprocessing: only the requested streams, into <name>/audio/ ----------------------
    check(preprocess.count_audio_streams(mkv) == 3, "ffmpeg sees 3 audio streams")
    check(preprocess.split_one(mkv, 1, 2) == "converted", "split converts on first run")
    mic_w, nv_w = layout.wav_path(mkv, "mic"), layout.wav_path(mkv, "nvda")
    check(mic_w.is_file() and nv_w.is_file() and mic_w.parent == folder / stem / "audio",
          "mic.wav / nvda.wav written under <name>/audio/")
    check(layout.marker_path(mkv).read_text().strip() == "mic=1 nvda=2", "split-tracks marker written")
    check(first_region_start(mic_w) < 0.5 and 2.5 < first_region_start(nv_w) < 3.5,
          "mic.wav is stream 1 and nvda.wav is stream 2 (not the mix)")
    check(preprocess.split_one(mkv, 1, 2) == "skipped", "second split is skipped")
    check(preprocess.split_one(mkv, 1, 2, force=True) == "converted", "--force re-splits")
    st = preprocess.remux_one(mkv)
    check(mkv.with_suffix(".mp4").is_file() and st.startswith("converted"), f"mkv -> mp4 remux ({st})")
    check([p.name for p in layout.list_media(folder)] == [mkv.name], "the remux .mp4 is not listed as media")
    try:
        preprocess.split_one(mkv, 1, 7, force=True)
        check(False, "out-of-range track should fail")
    except RuntimeError:
        check(True, "out-of-range track reports an error")

    # ---- engine run: <name>/<tag>/ with whisper.cpp-shaped files ------------------------------
    spec = stub_spec()
    common.run(spec, [str(folder), "--device", "cpu", "--target-s", "8", "--tag", "stub"])
    edir = folder / stem / "stub"
    expect = {f"{stem}.{s}" for s in ("mic.json", "nvda.json", "merged.srt", "merged.txt")}
    got = {p.name for p in edir.iterdir()}
    check(got == expect, f"engine outputs in <name>/stub/: {sorted(got)}")

    mic = json.loads((edir / f"{stem}.mic.json").read_text())
    seg = mic["transcription"][0]
    check({"timestamps", "offsets", "text"} <= set(seg)
          and re.fullmatch(r"\d\d:\d\d:\d\d,\d{3}", seg["timestamps"]["from"]) is not None,
          "JSON has whisper.cpp transcription[].offsets/timestamps/text")
    check(mic["pipeline"]["device"] == "cpu" and mic["pipeline"]["audio_s"] > 29, "pipeline meta recorded")
    check(sum(Stub.calls) < 40, f"only speech regions transcribed ({sum(Stub.calls):.0f}s sent of 60s)")

    sh = (HERE / "scripts" / "whisperCPPPipeline.sh").read_text()
    code = re.search(r"python3 - \"\$1\" \"\$mic_label\" \"\$nvda_label\" <<'PY'\n(.*?)\nPY\n", sh, re.S).group(1)
    ref = tmp / "shell"
    ref.mkdir()
    for kind in ("mic", "nvda"):
        (ref / f"x.{kind}.json").write_text((edir / f"{stem}.{kind}.json").read_text())
    subprocess.run([sys.executable, "-", str(ref / "x"), "MRH", "NVDA"], input=code, text=True,
                   check=True, capture_output=True)
    for ext in ("txt", "srt"):
        check((edir / f"{stem}.merged.{ext}").read_text() == (ref / f"x.merged.{ext}").read_text(),
              f"merged.{ext} byte-identical to the shell script's merge")

    Stub.calls.clear()
    common.run(spec, [str(folder), "--device", "cpu", "--tag", "stub"])
    check(Stub.calls == [], "second run skips already-transcribed recording")
    common.run(spec, [str(folder), "--device", "cpu", "--tag", "stub", "--force", "--target-s", "8"])
    check(len(Stub.calls) > 0, "--force re-transcribes")

    # ---- GPU failure -> CPU fallback ----------------------------------------------------------
    real_resolve = common.resolve_device
    common.resolve_device = lambda pref, gpu_ok=True: "cuda"
    fb = stub_spec(fail_on_gpu=True)
    common.run(fb, [str(folder), "--tag", "fb", "--force"])
    meta = json.loads((folder / stem / "fb" / f"{stem}.mic.json").read_text())["pipeline"]
    check(meta["device"] == "cpu" and meta["fell_back_to_cpu"] is True, "GPU load failure falls back to CPU")
    try:
        common.run(fb, [str(folder), "--tag", "fb2", "--no-cpu-fallback"])
        check(False, "--no-cpu-fallback should fail")
    except SystemExit:
        check(True, "--no-cpu-fallback reports the failure")
    common.resolve_device = real_resolve

    # ---- fusion: majority, LLM tie-break, fallback, outputs ----------------------------------
    for t in ("stub", "fb", "fb2"):
        shutil.rmtree(layout.engine_dir(mkv, t), ignore_errors=True)

    def put(tag: str, mic_text: str, nvda_text: str) -> None:
        d = layout.engine_dir(mkv, tag)
        d.mkdir(parents=True, exist_ok=True)
        for kind, txt in (("mic", mic_text), ("nvda", nvda_text)):
            segs = [{"offsets": {"from": 0, "to": 3500}, "text": " " + txt}]
            (d / f"{stem}.{kind}.json").write_text(
                json.dumps({"transcription": segs, "pipeline": {"rtf": 0.1, "device": "cuda"}}))

    base = "Okay I'm opening the worksheet now and reading the first question"
    put("granite41", base + ".", "Heading level one beginning worksheet")
    put("sensevoice", base, "Heading level 1 beginning worksheet")
    put("parakeet", "okay I'm opening the work sheet now and reading the first question",
        "heading level one beginning work sheet")
    put("whisper", "Okay, I'm opening the worksheet now and reading the first question.",
        "Heading level one, beginning worksheet.")
    put("kyutai", "okay i'm opening the worksheet now and reading the first questions",
        "heading level one beginning worksheet")

    class FakeJudge:
        calls: list = []

        def score(self, hint, left, right, options, n_total):
            FakeJudge.calls.append((hint, left, right, options, n_total))
            return [0.9 if "worksheet" in t else 0.1 for t, _ in options]

    five = ["--force", "--engines", "granite41,sensevoice,parakeet,whisper,kyutai"]
    rc = fuse.run([str(folder), *five], judge_factory=lambda a: FakeJudge())
    check(rc == 0, "fuse run succeeds")
    final = layout.final_txt(mkv).read_text()
    check(layout.final_txt(mkv).parent == folder and layout.final_srt(mkv).is_file(),
          "final .txt/.srt sit beside the recording")
    check("[MRH] " in final and "[NVDA] " in final, "final has both speaker labels")
    check("worksheet" in final and "work sheet" not in final, "majority picked 'worksheet' over 'work sheet'")
    check("questions" not in final and "first question" in final, "outlier engine overruled by majority")
    check("level one" in final and "level 1" not in final, "'1' and 'one' treated as agreement")
    dec = json.loads((folder / stem / "final" / "decisions.json").read_text())
    regions = [r for t in dec["tracks"].values() for r in t["regions"]]
    check(dec["tracks"]["mic"]["counts"].get("majority", 0) >= 1, f"majority regions recorded {dec['tracks']['mic']['counts']}")
    check(all(r["method"] in ("majority", "llm", "plurality", "priority", "fallback-plurality", "unanimous")
              for r in regions), "every region has a decision method")
    check(len(FakeJudge.calls) == sum(1 for r in regions if r["method"] in ("llm", "fallback-plurality")),
          "the LLM is consulted only for contested regions")

    # contested region (2 vs 2 vs 1): judge decides when confident, plurality/priority when not
    for t in ("granite41", "sensevoice", "parakeet", "whisper", "kyutai"):
        shutil.rmtree(layout.engine_dir(mkv, t))
    put("granite41", "we saw a red car", "x")
    put("sensevoice", "we saw a red car", "x")
    put("parakeet", "we saw a read car", "x")
    put("whisper", "we saw a read car", "x")
    put("kyutai", "we saw a reed car", "x")
    rank = {t: i for i, t in enumerate(engines.PRIORITY)}
    cands = [fuse.load_candidate(mkv, t, "mic") for t in ("granite41", "sensevoice", "parakeet", "whisper", "kyutai")]

    class PicksRed:
        def score(self, hint, left, right, options, n):
            assert "saw a" in left and left.endswith("a") and right.startswith("car"), (left, right)
            return [0.8 if t == "red" else 0.1 for t, _ in options]

    segs, rep = fuse.fuse_track(cands, PicksRed(), "x", rank)
    check(rep["counts"] == {"llm": 1} and "red car" in segs[0][2], "LLM resolves a 2-2-1 tie using the surrounding words")

    class Shy:
        def score(self, hint, left, right, options, n):
            return [1 / len(options)] * len(options)

    segs, rep = fuse.fuse_track(cands, Shy(), "x", rank, min_conf=0.5)
    check(rep["counts"] == {"fallback-plurality": 1} and "red car" in segs[0][2],
          "unconfident LLM falls back to plurality, tie broken by the accuracy prior")
    segs, rep = fuse.fuse_track(cands, None, "x", rank)
    check(rep["counts"] == {"priority": 1}, "no judge: plurality/priority decides")

    # An alignment boundary can map to the candidate's end position, which is not a word index.
    short_donor = fuse.Cand("short", fuse.units_from_segments(["alpha"]), [(0, 1000, "alpha")], 1.0)
    long_pivot = fuse.Cand("long", fuse.units_from_segments(["alpha beta"]), [(0, 1000, "alpha beta")], 0.0)
    check(fuse._mapped_surface(long_pivot, short_donor, [0, 1, 1], 1) == "beta",
          "out-of-range donor boundary falls back to pivot surface")

    built = []
    fuse.run([str(folder), "--force", "--engines", "granite41,sensevoice,parakeet", "--no-llm"],
             judge_factory=lambda a: built.append(1) or FakeJudge())
    check(not built, "--no-llm never builds a judge")

    # A failed track must not abort the other track; record traceback and continue.
    real_fuse_track = fuse.fuse_track
    def fail_nvda_track(candidates, judge, hint, *args, **kwargs):
        if hint == fuse.HINTS["nvda"]:
            raise IndexError("synthetic NVDA alignment failure")
        return real_fuse_track(candidates, judge, hint, *args, **kwargs)
    fuse.fuse_track = fail_nvda_track
    try:
        rc = fuse.run([str(mkv), "--force", "--engines", "granite41,sensevoice,parakeet", "--no-llm"])
    finally:
        fuse.fuse_track = real_fuse_track
    failed_decisions = json.loads((folder / stem / "final" / "decisions.json").read_text())
    check(rc == 1 and "nvda" in failed_decisions["track_errors"],
          "a failed track is recorded without aborting fusion of the other track")
    check(layout.engine_json(mkv, "final", "mic").is_file(),
          "successful track output is retained when its sibling track fails")

    # A recording-level exception must not stop later recordings in the input batch.
    second_mkv = folder / "second.mkv"
    shutil.copy2(mkv, second_mkv)
    real_fuse_recording = fuse.fuse_recording
    visited = []
    def fail_first_recording(src, args, get_judge):
        visited.append(src.name)
        if src.name == mkv.name:
            raise IndexError("synthetic recording failure")
        return {"mic": {}}
    fuse.fuse_recording = fail_first_recording
    stderr = io.StringIO()
    try:
        with contextlib.redirect_stderr(stderr):
            rc = fuse.run([str(folder), "--force", "--no-llm"])
    finally:
        fuse.fuse_recording = real_fuse_recording
        second_mkv.unlink(missing_ok=True)
    check(rc == 1 and second_mkv.name in visited,
          "fusion continues to later recordings after a recording-level exception")
    check("Traceback (most recent call last)" in stderr.getvalue()
          and "synthetic recording failure" in stderr.getvalue(),
          "recording-level failures include a full traceback")

    one, rep1 = fuse.fuse_track([cands[0]], None, "x", rank)
    check(len(one) == 1 and "only one engine" in rep1["note"], "single-engine track copied unchanged")

    # ---- compare ------------------------------------------------------------------------------
    for t in ("granite41", "sensevoice", "parakeet", "whisper", "kyutai"):
        shutil.rmtree(layout.engine_dir(mkv, t))
    put("granite41", base + ".", "Heading level one beginning worksheet")
    put("sensevoice", base, "Heading level 1 beginning worksheet")
    put("parakeet", "okay I'm opening the work sheet now and reading the first question",
        "heading level one beginning work sheet")
    (folder / stem / "ref.mic.txt").write_text(base)
    res = compare_models.compare_recording(mkv, ["granite41", "sensevoice", "parakeet"], {})
    sc = res["sources"]["mic"]["scores"]
    check(sc["sensevoice"]["wer"] == 0.0 and sc["granite41"]["wer"] == 0.0, "WER ignores punctuation/case")
    check(sc["parakeet"]["wer"] > 0, "WER catches real differences")
    check(res["sources"]["nvda"]["scores"]["sensevoice"].get("consensus_disagreement") is not None,
          "consensus scoring works without a reference")
    check("final" in compare_models.ENGINES, "'final' can be compared via --engines")

    # ---- run_all with stub engines (real subprocesses) -----------------------------------------
    for t in ("granite41", "sensevoice", "parakeet"):
        shutil.rmtree(layout.engine_dir(mkv, t))
    shutil.rmtree(layout.engine_dir(mkv, "final"))
    layout.final_txt(mkv).unlink()
    layout.final_srt(mkv).unlink()
    stubs = {f"stub_{v}": engines.EngineDef(f"stub_{v}", "python", str(HERE / "tests" / "stub_engine.py"),
                                           ("--variant", v), "stub") for v in "abcd"}
    engines.ENGINES.update(stubs)
    tags = ",".join(stubs)

    run_all_messages = []
    real_run_all_log = run_all.log
    run_all.log = lambda *parts: run_all_messages.append(" ".join(map(str, parts)))
    try:
        rc = run_all.main([str(folder), "--engines", tags, "--no-llm", "--device", "cpu", "--target-s", "8"])
    finally:
        run_all.log = real_run_all_log
    check(rc == 0, "run_all: full pipeline exit code 0")
    check(any("stub_a: OK (1/1 recordings)" in line for line in run_all_messages),
          "run_all: summary reports per-engine health and output coverage")
    check(any("ENGINE 1/4 | STUB_A | stub" in line for line in run_all_messages)
          and any("ENGINE RESULT | stub_a | OK" in line for line in run_all_messages)
          and any(line == "=" * 88 for line in run_all_messages),
          "run_all: transcription engines have clear start/end separators and result lines")
    check(run_all.colorize("ENGINE", run_all.ANSI_YELLOW, enabled=True).startswith(run_all.ANSI_YELLOW)
          and run_all.colorize("SUCCESS", run_all.ANSI_GREEN, enabled=True).startswith(run_all.ANSI_GREEN)
          and run_all.colorize("FAILURE", run_all.ANSI_RED, enabled=True).startswith(run_all.ANSI_RED),
          "run_all: engine blocks and final success/failure statements have distinct terminal colors")
    compact = run_all.format_command(["python", "engine.py", "--prompt", "a very long vocabulary list"])
    check('--prompt "<dictionary omitted: 27 characters>"' in compact and "a very long vocabulary list" not in compact,
          "run_all: command logging redacts long dictionary prompt text")
    for t in stubs:
        check(layout.engine_merged(mkv, t, "txt").is_file(), f"run_all produced <name>/{t}/")
    final = layout.final_txt(mkv).read_text()
    check("fox" in final and "box" not in final and "socks" not in final,
          "run_all: final took the 2-of-4 plurality reading over the singletons")
    check((folder / stem / "compare.md").is_file() and (folder / stem / "final" / "decisions.json").is_file(),
          "run_all: compare.md and decisions.json written")

    mtime = layout.final_txt(mkv).stat().st_mtime
    rc = run_all.main([str(folder), "--engines", tags, "--no-llm", "--device", "cpu"])
    check(rc == 0 and layout.final_txt(mkv).stat().st_mtime == mtime, "run_all: re-run skips finished work")

    shutil.rmtree(folder / stem / "stub_d")
    rc = run_all.main([str(folder), "--engines", "stub_d", "--dry-run", "--steps", "transcribe"])
    check(rc == 0 and not (folder / stem / "stub_d").exists(), "run_all --dry-run runs nothing")

    check(run_all.main([str(folder), "--engines", "nonsense", "--dry-run"]) == 2, "unknown engine is rejected")
    check("whispercpp" not in engines.ALL_TAGS, "run_all registry excludes the shell-based whisper.cpp engine")
    check("qwen" in engines.DEFAULT_TAGS and engines.ENGINES["qwen"].script == "qwen_pipeline.py",
          "native Qwen3-ASR is registered as a default engine")
    check("qwen06" in engines.ALL_TAGS and "qwen06" not in engines.DEFAULT_TAGS
          and engines.ENGINES["qwen06"].script == "qwen06_pipeline.py",
          "Qwen3-ASR 0.6B is registered as an optional engine")
    check("nemotron" in engines.DEFAULT_TAGS and "sensevoice" not in engines.DEFAULT_TAGS
          and "funasr" not in engines.ALL_TAGS
          and not (HERE / "scripts" / "funasr_pipeline.py").exists()
          and "vibevoice" not in engines.ALL_TAGS
          and not (HERE / "scripts" / "vibevoice_pipeline.py").exists(),
          "new Transformers 5.x engines are part of the default engine set")
    check("canary-qwen" not in engines.ALL_TAGS,
          "Canary-Qwen is not registered")
    check(not engines.ENGINES["sensevoice"].supports_prompt
          and not engines.ENGINES["nemotron"].supports_prompt,
          "dictionary forwarding follows supported prompt inputs")
    check("distil" in engines.ALL_TAGS and "distil" not in engines.DEFAULT_TAGS
          and "whisper" in engines.DEFAULT_TAGS,
          "distil is registered as an optional engine to avoid overweighting correlated Whisper votes")
    clear_wop_environment()
    check(run_all.build_parser().get_default("engines") == "default",
          "run_all defaults to core engines; --engines all opts into optional models")
    check(not any("--whisper-home" in action.option_strings for action in run_all.build_parser()._actions),
          "run_all has no whisper.cpp executable/model options")



    # ---- unified decoding options -------------------------------------------------------------
    import importlib
    import argparse as _ap

    ALL_FLAGS = ["--language", "en", "--temperature", "0.3", "--beam-size", "4", "--prompt", "NVDA, JAWS",
                 "--max-new-tokens", "200", "--threads", "6", "--seed", "7", "--no-speech-threshold", "0.5",
                 "--logprob-threshold", "-1.0", "--compression-ratio-threshold", "2.4"]
    for modname in ("qwen_pipeline", "sensevoice_pipeline", "moonshine_pipeline", "nemotron_pipeline", "canary_pipeline", "granite_pipeline", "whisper_pipeline", "distil_pipeline", "qwen06_pipeline", "parakeet_pipeline", "kyutai_pipeline"):
        mod = importlib.import_module(modname)
        ns = common.build_parser(mod.SPEC).parse_args([str(folder), *ALL_FLAGS])
        check(ns.temperature == 0.3 and ns.beam_size == 4 and ns.prompt == "NVDA, JAWS" and ns.threads == 6
              and ns.seed == 7 and ns.max_new_tokens == 200 and ns.no_speech_threshold == 0.5,
              f"{modname}: accepts every shared option")
        check(mod.SPEC.supports <= set(common.SHARED_OPTIONS), f"{modname}: supports only known options")

    qw = importlib.import_module("qwen_pipeline")
    check(qw.SPEC.default_model_id == "Qwen/Qwen3-ASR-1.7B-hf" and "prompt" in qw.SPEC.supports,
          "qwen: uses the native Transformers checkpoint and context input")
    qw06 = importlib.import_module("qwen06_pipeline")
    check(qw06.SPEC.default_model_id == "Qwen/Qwen3-ASR-0.6B-hf"
          and qw06.SPEC.supports == qw.SPEC.supports,
          "qwen06: uses the native 0.6B checkpoint and shared Qwen adapter options")
    qwen_load = qw.model_load_kwargs("bf16", _ap.Namespace(offline=True))
    check(qwen_load == {"dtype": "bf16", "attn_implementation": "sdpa",
                        "trust_remote_code": False, "token": False,
                        "local_files_only": True, "low_cpu_mem_usage": True},
          "qwen: ROCm-safe SDPA load settings and strict offline model loading")
    class QwenBatch:
        def to(self, device, dtype):
            self.to_args = (device, dtype)
            return self
    class QwenProcessor:
        def apply_transcription_request(self, **kwargs):
            self.kwargs = kwargs
            return QwenBatch()
    class QwenModel:
        device, dtype = "cpu", "float32"
    qproc = QwenProcessor()
    qbatch = qw.prepare_inputs(qproc, "sample.wav", QwenModel(), common.build_parser(qw.SPEC).parse_args([str(folder), "--language", "en", "--prompt", "NVDA, JAWS"]))
    check(qproc.kwargs == {"audio": "sample.wav", "language": "English", "prompt": "Vocabulary: NVDA, JAWS"}
          and qbatch.to_args == ("cpu", "float32"),
          "qwen: native request forwards audio, language and vocabulary and uses model device/dtype")
    wh = importlib.import_module("whisper_pipeline")
    di = importlib.import_module("distil_pipeline")
    gr = importlib.import_module("granite_pipeline")
    ky = importlib.import_module("kyutai_pipeline")
    pk = importlib.import_module("parakeet_pipeline")

    # Kyutai processor regression: audio must bind to the named audio parameter, and the
    # BatchFeature returned by .to() must be the one passed to generate().
    class Batch:
        def __init__(self, keys):
            self._keys = keys
            self.moved = False

        def to(self, device, dtype=None):
            self.to_args = (device, dtype)
            moved = Batch(self._keys)
            moved.moved = True
            moved.to_args = self.to_args
            return moved

        def keys(self):
            return self._keys

    class Processor:
        def __init__(self):
            self.kwargs = None

        def __call__(self, **kwargs):
            self.kwargs = kwargs
            return Batch({"input_values"})

    class Model:
        device = "cpu"
        dtype = "float32"

    processor = Processor()
    prepared = ky.prepare_inputs(processor, [0.1, 0.2], Model())
    check(processor.kwargs == {"audio": [0.1, 0.2]} and prepared.moved,
          "kyutai: audio is passed by keyword and moved BatchFeature is retained")
    check(prepared.to_args == ("cpu", None),
          "kyutai: processor codec inputs retain native float32 dtype instead of being cast to bfloat16")
    try:
        ky.prepare_inputs(lambda **kwargs: Batch({"attention_mask"}), [0.1], Model())
        check(False, "kyutai: missing input_values is rejected before generate")
    except RuntimeError as e:
        check("input_values" in str(e), "kyutai: missing processor input is diagnosed")

    # Whisper prompt regression: the long vocabulary dictionary is clipped before inference.
    class PromptTokenizer:
        def get_prompt_ids(self, prompt, return_tensors):
            return common.np.arange(400)[None, :]

    prompt_ids = wh.build_prompt_ids(PromptTokenizer(), "long terminology list")
    check(prompt_ids.shape[-1] == wh.MAX_PROMPT_TOKENS,
          "whisper: oversized vocabulary prompt is capped at 224 decoder tokens")
    distil_prompt = wh.build_prompt_ids(PromptTokenizer(), "NVDA, JAWS, ARIA", engine_key="distil")
    check(distil_prompt.shape[-1] == wh.MAX_PROMPT_TOKENS and "prompt" in di.SPEC.supports,
          "distil: shares bounded Whisper initial-prompt dictionary support")
    check(di.SPEC.default_model_id == "distil-whisper/distil-large-v3" and di.SPEC.english_only,
          "distil: registers the English-only large-v3 checkpoint")
    distil_args = common.build_parser(di.SPEC).parse_args([str(folder), "--language", "de"])
    try:
        di.infer(None, common.np.zeros(16000, dtype="float32"), "cpu", distil_args)
        check(False, "distil: non-English language is rejected before model inference")
    except ValueError as e:
        check("English-only" in str(e), "distil: non-English language is rejected clearly")

    # GPU fallback is reserved for hardware/runtime failures, not deterministic input errors.
    check(not common.is_device_error(ValueError("decoder prompt exceeds context"))
          and not common.is_device_error(ValueError("CUDA error in invalid configuration"))
          and common.is_device_error(RuntimeError("HIP error: invalid device function")),
          "device-error classifier separates configuration failures from ROCm failures")
    class InvalidInputSpec:
        infer = staticmethod(lambda model, wav, device, args: (_ for _ in ()).throw(
            ValueError("invalid input shape")))
    engine = common.Engine.__new__(common.Engine)
    engine.spec, engine.model, engine.device = InvalidInputSpec(), object(), "cuda"
    engine.args, engine.fallback_ok, engine.fell_back = None, True, False
    try:
        engine.transcribe(common.np.zeros(100, dtype="float32"))
        check(False, "configuration errors must not trigger CPU fallback")
    except ValueError:
        check(engine.device == "cuda" and not engine.fell_back,
              "configuration errors propagate without retrying on CPU")

    class InvalidLoadSpec:
        load = staticmethod(lambda model_id, device, args: (_ for _ in ()).throw(
            ValueError("invalid model configuration")))
    loader = common.Engine.__new__(common.Engine)
    loader.spec, loader.args, loader.model = InvalidLoadSpec(), None, None
    loader.model_id, loader.device, loader.fallback_ok = "bad/model", "cuda", True
    try:
        loader._load()
        check(False, "configuration errors during model load must not trigger CPU fallback")
    except ValueError:
        check(loader.device == "cuda", "configuration errors during model load propagate without CPU retry")

    plain_calls = []
    try:
        common.with_decode_fallback(
            "whisper",
            lambda: (_ for _ in ()).throw(ValueError(
                "decoder_input_ids exceeds max_target_positions")),
            lambda: plain_calls.append(True))
        check(False, "Whisper prompt overflow must not retry with unchanged prompt")
    except ValueError:
        check(not plain_calls, "Whisper prompt overflow propagates instead of retrying unchanged context")

    def ns_for(mod, *flags):
        return common.build_parser(mod.SPEC).parse_args([str(folder), *flags])

    # engine-native mapping
    check(common.gen_kwargs(ns_for(qw)) == {}, "no options -> engine defaults untouched")
    check(common.gen_kwargs(ns_for(qw, "--temperature", "0")) == {"do_sample": False}, "temperature 0 -> greedy")
    check(common.gen_kwargs(ns_for(qw, "--temperature", "0.3", "--beam-size", "4"))
          == {"do_sample": True, "temperature": 0.3, "num_beams": 4}, "temperature/beam -> HF generate kwargs")
    k = wh.tuned_kwargs(ns_for(wh, "--temperature", "0.3", "--max-new-tokens", "99"))
    check(k == {"do_sample": True, "temperature": 0.3, "max_new_tokens": 99}, "whisper: temperature + max_new_tokens")
    k = wh.tuned_kwargs(ns_for(wh, "--logprob-threshold", "-1", "--compression-ratio-threshold", "2.4"))
    check(k["logprob_threshold"] == -1 and k["compression_ratio_threshold"] == 2.4
          and k["temperature"] == (0.0, 0.2, 0.4, 0.6, 0.8, 1.0) and "do_sample" not in k,
          "whisper: thresholds enable the temperature fallback ladder")
    check(gr.build_prompt(ns_for(gr)) == gr.PROMPT_PUNCT, "granite: English default uses the punctuating prompt")
    check(gr.build_prompt(ns_for(gr, "--language", "en", "--prompt", "NVDA, JAWS"))
          == "transcribe the speech to text. Keywords: NVDA, JAWS", "granite: --prompt becomes a keyword list")
    check("The speech is in German" in gr.build_prompt(ns_for(gr, "--language", "de")),
          "granite: other languages use the language prompt")
    check(common.language_name("en") == "English" and common.language_code("English") == "en"
          and common.language_name("auto") is None, "language code/name mapping, 'auto' = detect")

    # decode fallback: argument errors fall back once, other errors propagate
    seen = []
    r = common.with_decode_fallback("t", lambda: (_ for _ in ()).throw(TypeError("bad kwarg")),
                                    lambda: seen.append("plain") or "ok")
    check(r == "ok" and seen == ["plain"], "decoding options rejected by a model fall back to defaults")
    try:
        common.with_decode_fallback("t", lambda: (_ for _ in ()).throw(RuntimeError("HIP error")), lambda: "x")
        check(False, "GPU errors must propagate to the CPU fallback")
    except RuntimeError:
        check(True, "GPU errors still propagate to the CPU fallback")

    # unsupported options are reported, not silently dropped
    msgs = []
    real_log = common.log
    common.log = lambda *a: msgs.append(" ".join(map(str, a)))
    common._ONCE.clear()
    common.warn_unsupported(ky.SPEC, ns_for(ky, "--language", "en", "--beam-size", "4", "--prompt", "x"))
    common.warn_unsupported(pk.SPEC, ns_for(pk, "--language", "en", "--temperature", "0.5"))
    common.log = real_log
    text = "\n".join(msgs)
    check("--beam-size 4 is ignored" in text and "--prompt x is ignored" in text and "--language" not in text,
          "kyutai: beam/prompt reported as ignored, English language accepted silently")
    check("--temperature 0.5 is ignored" in text and "[parakeet]" in text, "parakeet: unsupported options reported")

    # run_all: defaults and passthrough
    pa = run_all.build_parser()
    d = pa.parse_args([str(folder)])
    cache_args = pa.parse_args(["--download-models", "--engines", "all", "--judge", "qwen",
                                "--model-cache", str(tmp / "model-cache")])
    check(cache_args.download_models and cache_args.engines == "all" and cache_args.judge == "qwen"
          and cache_args.model_cache == tmp / "model-cache",
          "run_all: model prefetch accepts engine, judge and cache selection")
    direct_args = common.build_parser(wh.SPEC).parse_args(
        [str(folder), "--offline", "--model-cache", str(tmp / "model-cache")])
    check(direct_args.offline and direct_args.model_cache == tmp / "model-cache",
          "direct engine wrappers expose offline and cache options")
    offline_args = pa.parse_args([str(folder), "--offline", "--model-cache", str(tmp / "model-cache")])
    offline_cmd = run_all.python_engine_cmd(engines.ENGINES["sensevoice"], offline_args)
    check("--offline" in offline_cmd and "--model-cache" in offline_cmd
          and offline_cmd[offline_cmd.index("--model-cache") + 1] == str((tmp / "model-cache").resolve()),
          "run_all forwards strict offline and cache settings to CPU ONNX engine subprocesses")
    dl_args = download_models.parse_args(["--engines", "all", "--judge", "qwen"])
    check(dl_args.engines == "all" and download_models.JUDGES["qwen"] == "Qwen/Qwen3-1.7B",
          "model downloader resolves the Qwen fusion-judge alias")
    check(download_models.engine_model_id("qwen", engines.ENGINES["qwen"])
          == "Qwen/Qwen3-ASR-1.7B-hf",
          "model downloader prefetches the native Qwen3-ASR checkpoint for offline use")
    check(download_models.engine_model_id("qwen06", engines.ENGINES["qwen06"])
          == "Qwen/Qwen3-ASR-0.6B-hf",
          "model downloader prefetches optional Qwen3-ASR 0.6B for offline use")
    check(download_models.engine_model_id("moonshine", engines.ENGINES["moonshine"])
          == "csukuangfj/sherpa-onnx-moonshine-base-en-int8"
          and download_models.ENGINE_ALLOW_PATTERNS["moonshine"]
          == ["preprocess.onnx", "encode.int8.onnx", "uncached_decode.int8.onnx",
              "cached_decode.int8.onnx", "tokens.txt"],
          "model downloader fetches only Moonshine int8 ONNX runtime files")
    check(download_models.engine_model_id("sensevoice", engines.ENGINES["sensevoice"])
          == "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
          and download_models.ENGINE_ALLOW_PATTERNS["sensevoice"]
          == ["model.int8.onnx", "tokens.txt"],
          "model downloader fetches only SenseVoice int8 ONNX runtime files")
    import moonshine_pipeline, sensevoice_pipeline
    check(not moonshine_pipeline.SPEC.gpu and not sensevoice_pipeline.SPEC.gpu
          and "moonshine" not in engines.DEFAULT_TAGS and "sensevoice" not in engines.DEFAULT_TAGS,
          "Moonshine and SenseVoice are optional CPU-only engines")
    check(moonshine_pipeline.SPEC.english_only
          and sensevoice_pipeline.LANGUAGES == {"auto", "zh", "en", "ja", "ko", "yue"},
          "mobile-oriented CPU engines expose their documented language scope")
    fusion_cache = fuse.build_parser().parse_args(
        [str(folder), "--offline", "--model-cache", str(tmp / "model-cache")])
    check(fusion_cache.offline and fusion_cache.model_cache == tmp / "model-cache",
          "standalone fusion exposes offline and cache options")
    battery_args = pa.parse_args([str(folder), "--min-battery", "30"])
    check(battery_args.min_battery == 30, "run_all: minimum battery guard is optional and accepts a threshold")
    real_battery = run_all.get_battery_percent
    run_all.get_battery_percent = lambda: 29
    check(not run_all.battery_allows_next(30), "battery guard blocks the next engine below threshold")
    run_all.get_battery_percent = lambda: 30
    check(run_all.battery_allows_next(30), "battery guard permits an engine at the exact threshold")
    run_all.get_battery_percent = lambda: (_ for _ in ()).throw(RuntimeError("unavailable"))
    check(not run_all.battery_allows_next(30), "battery guard stops safely when battery status is unavailable")
    run_all.get_battery_percent = real_battery
    check(pa.prog == "translate" and d.engines == "default" and d.judge == "granite" and d.language == "en",
          "run_all defaults: core engines, granite judge, English, prog 'translate'")
    check(fuse.build_parser().parse_args([str(folder)]).judge == "granite" and fuse.JUDGES["granite"] == "ibm-granite/granite-4.0-micro",
          "fuse default judge is Granite 4.0 micro")
    a = pa.parse_args([str(folder), "--temperature", "0", "--beam-size", "2", "--prompt", "NVDA", "--threads", "3", "--seed", "5"])
    cmd = run_all.python_engine_cmd(engines.ENGINES["granite"], a)
    for flag, val in (("--temperature", "0.0"), ("--beam-size", "2"), ("--prompt", "NVDA"), ("--threads", "3"),
                      ("--seed", "5"), ("--language", "en")):
        check(flag in cmd and cmd[cmd.index(flag) + 1] == val, f"run_all passes {flag} {val} to prompt-capable engines")
    for tag in ("nemotron", "parakeet", "kyutai"):
        cmd = run_all.python_engine_cmd(engines.ENGINES[tag], a)
        check("--prompt" not in cmd, f"run_all does not pass dictionary/prompt input to {tag}")
    for tag in ("qwen",):
        cmd = run_all.python_engine_cmd(engines.ENGINES[tag], a)
        check("--prompt" in cmd, f"run_all forwards vocabulary/context to {tag}")
    for tag in ("moonshine", "sensevoice"):
        cmd = run_all.python_engine_cmd(engines.ENGINES[tag], a)
        check("--prompt" not in cmd, f"run_all omits unsupported vocabulary hints for {tag}")


print()
if failures:
    print(f"{len(failures)} check(s) FAILED")
    sys.exit(1)
print("all checks passed")
