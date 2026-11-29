# Building whisper.cpp

This is optional setup for the original standalone Bash program, `scripts/whisperCPPPipeline.sh`. It is **not required** by the Python `translate` application, which uses six other model wrappers and does not launch whisper.cpp.

Upstream project and current build instructions: <https://github.com/ggml-org/whisper.cpp>. The commands below describe a typical Linux build; check upstream documentation if CMake options change.

## 1. Install build tools

Debian / Ubuntu:

```bash
sudo apt install git build-essential cmake ffmpeg python3
```

Fedora:

```bash
sudo dnf install git cmake gcc-c++ python3
```

macOS with Homebrew:

```bash
brew install git cmake ffmpeg
```

## 2. Clone whisper.cpp

```bash
git clone https://github.com/ggml-org/whisper.cpp.git ~/whisper.cpp
cd ~/whisper.cpp
```

## 3. Build one backend

CPU-only:

```bash
cmake -B build
cmake --build build -j --config Release
```

AMD ROCm/HIP (use the architecture reported by `rocminfo`):

```bash
rocminfo | grep gfx
cmake -B build -DGGML_HIP=1 -DAMDGPU_TARGETS="gfx1102"
cmake --build build -j --config Release
```

NVIDIA CUDA:

```bash
cmake -B build -DGGML_CUDA=1
cmake --build build -j --config Release
```

Vulkan:

```bash
cmake -B build -DGGML_VULKAN=1
cmake --build build -j --config Release
```

Use the backend flags documented by the upstream version you cloned. A GPU binary must include the target architecture it will run on.

## 4. Download a model

```bash
./models/download-ggml-model.sh large-v3
./models/download-ggml-model.sh large-v3-turbo
./models/download-ggml-model.sh base.en
```

The model files are stored in `models/`. The standalone pipeline defaults to the large-v3 model in speaker-split mode unless configured otherwise.

For split mode, a Silero VAD model is recommended to suppress hallucinated text on silent tracks:

```bash
./models/download-vad-model.sh silero-v5.1.2
```

## 5. Verify the executable

```bash
./build/bin/whisper-cli -h | head
./build/bin/whisper-cli -m models/ggml-base.en.bin -f samples/jfk.wav
```

## 6. Run the standalone pipeline

```bash
cd /path/to/whisper-obs-pipeline
./scripts/whisperCPPPipeline.sh --split-speakers \
  --folder-home ~/Videos/recordings \
  --whisper-home ~/whisper.cpp \
  --mic-track 1 --nvda-track 2
```

For its outputs and full option list, see [The whisper.cpp shell script](../guide/shell-script.md).

## Updating whisper.cpp

```bash
cd ~/whisper.cpp
git pull
cmake --build build -j --config Release
```

If you change backend or target architectures, reconfigure with the corresponding CMake flags before rebuilding.
