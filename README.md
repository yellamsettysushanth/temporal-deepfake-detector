# Temporal Deepfake & Video Manipulation Detector

A reproducible comparison of frame-independent and sequence-based face classifiers. It includes an offline synthetic demo, an API and a local review dashboard. Bring labeled footage to train a detector for real use. No trained forensic weights or real-world accuracy claims are included.

## Run the demo

From the repository root, use Python 3.10–3.12. The CPU path below works on Linux x86-64. On Apple Silicon omit the CPU wheel command and install the requirements directly. On Windows use `.venv\Scripts\activate` for activation. For CUDA use a matching torch and torchvision wheel pair in place of the CPU wheels. The pinned pair is constrained by facenet-pytorch. Check GPU support first, especially on newer architectures. If unsupported, use CPU or a separately validated newer stack.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
python -m pip check
export NO_ALBUMENTATIONS_UPDATE=1
export OMP_NUM_THREADS=4
pytest -v tests/test_pipeline.py
python -m scripts.generate_synthetic_smoke_test --skip-mtcnn
python -m scripts.benchmark --root artifacts/smoke --runs 10
python -m streamlit run app/streamlit_app.py --theme.base dark
```

Open [localhost:8501](http://localhost:8501) and enable **Load Sample Test Video**. Toggle PyTorch and ONNX to compare. The synthetic path is isolated under `data/smoke` and `artifacts/smoke`. It generates six paired identities, 12 H.264 videos with 16 samples each, performs a grouped split, trains both EfficientNet-B0 models for two epochs, exports and checks ONNX, runs both predictors and exercises both dashboard selections with Streamlit AppTest. It uses 64×64 whole frames, 16 hidden units per direction, one frozen epoch and no pretrained download. Omitting the flag tries MTCNN on drawings and can leave too few examples. Run time depends on hardware and excludes installation. A result near 50% is entirely plausible.

## Why temporal modeling might help

A single frame may look convincing while texture flickers or a jawline slips between frames. The baseline averages per-frame probabilities and is invariant to order. A bidirectional sequence model can use the surrounding samples to distinguish a persistent feature from a brief inconsistency. It can also learn camera motion, codec artifacts or identity shortcuts. Prove the benefit with the held-out comparison below and an additional shuffled-frame evaluation before claiming an improvement.

```mermaid
flowchart TD
    A[Video] --> B[Uniform samples and timestamps]
    B --> C[Largest face and margin]
    C --> D[Nearest valid crop]
    D --> E[Grouped split for training]
    E --> F[Shared clip augmentation and normalization]
    F --> G[Frame encoder]
    G --> H[Mean frame probability]
    G --> I[BiLSTM or Transformer]
    I --> J[Frame logits]
    I --> K[Attention pooling]
    K --> L[Video logit]
    J --> M[PyTorch Grad-CAM]
    L --> N[PyTorch or ONNX inference]
    N --> O[REST API and Streamlit]
    M --> O
```

The default clip shape is B × 16 × 3 × 224 × 224. The shared encoder produces a feature per frame. Two 256-unit bidirectional layers produce 512 features per timestep. Normalized attention pools them into one vector. An auxiliary classifier predicts from each contextualized timestep. The Transformer alternative adds sinusoidal positions. Both heads use video labels, so frame scores are weakly supervised. Live inference goes directly from crops to normalization and the trained model.

## Kaggle T4 training

1. Import [the seven-step notebook](notebooks/train_kaggle_celebdf.ipynb) into Kaggle. Attach this project ZIP or its extracted directory and an authorized copy of Celeb-DF v2 as dataset inputs.
2. Enable a T4 accelerator and Internet for dependencies and pretrained weights. Start a fresh session. The first cell creates an isolated environment, installs the project with editable imports, and checks a CUDA allocation. No PYTHONPATH change is needed.
3. Run cells in order. The default experiment uses up to 400 real and 400 fake clips, 16 frames at 224×224, batch size two and eight epochs. Lower the cap for a trial. Check the printed per-split counts before training. Face extraction and two training runs can exceed a session budget.
4. Download `/kaggle/working/trained_artifacts.zip` and extract it at the repository root. It includes the configuration, both best checkpoints, ONNX graph and sidecar, histories, plots and comparison summary. Use a fresh artifacts directory to avoid mixing runs.

## Prepare licensed footage

The adapters read the original folders directly. Choose one workflow and use separate output directories for different experiments. Commands assume the project root and a Bash shell.

**Celeb-DF v2 with custom identity pools**

```bash
CELEB="$HOME/datasets/Celeb-DF-v2"
python -m src.data.extract_faces "$CELEB" --dataset-format celebdf --actor-pools --max-per-class 400 --seed 42
python -m src.data.splits
```

Celeb-real and YouTube-real map to label 0. Celeb-synthesis maps to label 1. With a cap, candidates are shuffled reproducibly and failed detections are replaced from the remaining candidates. After extraction, both classes are trimmed to the smaller valid count per pool. If a requested quota cannot be reached, a warning reports the shortfall. The manifest defines the included videos. With no cap, all eligible candidates are attempted and natural class frequencies are retained.

The actor-pools option assigns known identities before sampling. It tries 64 seeded assignments using class counts alone, keeps a plan with good coverage and excludes cross-pool swaps. This avoids joining the whole swap graph. Unknown identities receive video-level protection only. The planned_split column carries the assignments into the split validator. Without this option the default splitter retains connected groups and can fail on a densely linked dataset.

**Optional official Celeb-DF holdout**

```bash
python -m src.data.extract_faces "$CELEB" --dataset-format celebdf --official-test "$CELEB/List_of_testing_videos.txt" --max-per-class 400
python -m src.data.splits
```

This reserves every listed video and applies the cap only to the remaining training and validation pools. Labels come from directories. Missing or undecodable official clips stop the run. Train and validation have disjoint known actors. Official test identities may overlap either partition, so report this protocol separately from the fully grouped experiment.

**FaceForensics++ c23**

```bash
FF="$HOME/datasets/FaceForensics++"
python -m src.data.extract_faces "$FF" --dataset-format ffpp --max-per-class 500
python -m src.data.splits
```

The adapter discovers original_sequences/*/c23/videos and manipulated_sequences/*/c23/videos. For other collections, place files in raw/real and raw/fake, then run the generic commands below.

**Extract and split**

```bash
python -m src.data.extract_faces raw
python -m src.data.splits
```

Review `data/processed/manifest.csv` between commands. The extractor expands each side by 20%, requires four distinct valid detections and retains the sampled timestamps even for substituted crops. Frame indices in the API are zero-based sample positions. Timestamp precision depends on the decoder and source time base.

Three-digit names such as `001_002` link source videos. Celeb names such as `id3_id8_0001` link both identities. Source numbers are proxies and may miss repeated people. Unknown names fall back to video IDs. Audit aliases, duplicates, re-encodes and unknowns before evaluation. Replace actor_id with verified identity IDs separated by a vertical bar where necessary.

The default generic splitter joins all connected IDs and uses integer optimization to minimize proportional class-count error while requiring each class in every partition. A densely connected swap dataset can link nearly everyone. If infeasible, preassign identities to three disjoint pools and exclude cross-pool swaps before extraction. Document exclusions. Never break identity groups to improve the numbers. Only the explicit official-test option fixes the published video list.

## Train, export and measure

Edit `configs/config.yaml` before extraction. Set pretrained to false for offline training, or allow the initial timm weights download. Set temporal_head to transformer or backbone to xception to run alternatives. Reduce batch_size and num_workers first if memory is tight. Keep comparison runs on the same splits and move prior artifacts aside before changing experiments.

```bash
python -m scripts.train_baseline
python -m scripts.train_temporal
python -m src.inference.export_onnx
python -m scripts.benchmark --runs 100
```

Training uses CUDA, then MPS, then CPU. AMP is enabled only on CUDA. MTCNN uses CPU on Apple Silicon. Seeds cover Python, NumPy, torch and clip augmentation. Torch warns about unsupported deterministic kernels. Results can vary across platforms. The default two frozen epochs keep encoder batch statistics fixed. AdamW uses separate encoder and head rates, cosine decay and gradient clipping. The training partition supplies the negative-to-positive weight. The loss adds 0.3 times frame BCE to video BCE, optionally using focal modulation with gamma 2.

Best validation ROC-AUC selects `artifacts/checkpoints/best_baseline.pt` and `best_temporal.pt`. Each model's artifact folder contains history in JSON and CSV, validation ROC and PR plots, training curves and a held-out test.json. Validation Youden J fixes the test decision threshold. PR-AUC uses trapezoidal integration. EER uses linear interpolation. The demo defaults to 0.5 and API uses the checkpoint's configured inference threshold. Set that threshold in your experiment configuration for a specific operating point.

The ONNX graph and matching JSON configuration belong together in `artifacts/onnx`. Only batch size is dynamic. Export checks all three outputs at batch sizes one and two with maximum absolute error below 0.001. The CPU benchmark measures batch-one forward execution after five warmups, excluding decode, detection and explanations. Sizes are serialized files in decimal MB. The dashboard reports end-to-end processing time.

| Held-out videos | ROC-AUC ↑ | PR-AUC ↑ | F1 ↑ | EER ↓ | Log-loss ↓ | CPU p95 ms ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Spatial EfficientNet-B0 | — | — | — | — | — | — |
| EfficientNet-B0 + BiLSTM + attention | — | — | — | — | — | — |

Populate the table only after real training. Record dataset revision, split counts, exclusions, hardware and thread count. Evaluate unseen generators and compression levels separately.

## Compare both checkpoints

```bash
python scripts/evaluate_comparison.py \
  --baseline-ckpt artifacts/checkpoints/best_baseline.pt \
  --temporal-ckpt artifacts/checkpoints/best_temporal.pt \
  --splits-csv data/processed/splits.csv \
  --output-dir artifacts/comparison
```

Both classifiers receive the same ordered test tensors. F1 and accuracy use each checkpoint's saved validation threshold. Copy the printed Markdown table into an experiment report. The output directory contains `comparison_summary.json` with test IDs and `comparison_roc_pr.png` with overlaid ROC and precision–recall curves. The synthetic smoke command also creates these under `artifacts/smoke/comparison`. Never use toy scores as real accuracy measurements.

## Run both services with Docker Compose

```bash
docker compose config
docker compose up --build -d
curl http://127.0.0.1:8000/health
docker compose logs api dashboard
docker compose down
```

Open [the dashboard](http://127.0.0.1:8501). Both services mount local artifacts and synthetic clips read-only. Train first for real uploads. With smoke artifacts alone, use the sample toggle. The API stays unavailable until the real checkpoint exists. To serve the exported graph, start with `BACKEND=onnx docker compose up -d`.

## Serve a trained model

```bash
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
# In another terminal
curl http://127.0.0.1:8000/health
curl -F 'file=@raw/real/001.mp4' http://127.0.0.1:8000/analyze
python -m streamlit run app/streamlit_app.py --theme.base dark
```

Set BACKEND=onnx for CPU ONNX serving. ARTIFACTS overrides the API model root. Restart after replacing model files. Check model_status before routing traffic. An unavailable model returns 503 on analysis. ONNX returns an empty heatmap list. Browser playback depends on the codec, with H.264 MP4 preferred. Both backends need PyTorch for MTCNN.

```bash
docker build -t temporal-detector .
docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/artifacts:/project/artifacts:ro" temporal-detector
docker run --rm -p 127.0.0.1:8501:8501 -v "$PWD/artifacts:/project/artifacts:ro" temporal-detector python -m streamlit run app/streamlit_app.py --server.address 0.0.0.0 --theme.base dark
```

## Limitations and responsible use

- This is a local research service. Before public deployment, review and update dependencies, isolate video decoding, restrict ingress size before multipart parsing, enforce authentication, rate limits and timeouts, and load only trusted weights. The application-level 100 MiB file limit alone cannot protect a public endpoint.
- The largest face may switch people. Nearest-crop substitution can hide motion. Sparse samples miss short edits. Non-face manipulations, audio and provenance are outside scope.
- Compression, illumination, demographic imbalance and unseen generators can change error rates. Scores are uncalibrated. Heatmaps show local sensitivity to a frame score and can highlight irrelevant cues.
- Obtain consent and dataset authorization. Protect crops, manifests and base64 images as sensitive data. Delete retained files when no longer needed. Verify provenance and seek human review before acting on a result.

## Verification snapshot

On Linux CPU with Python 3.12.16 and torch 2.2.2+cpu, editable installation and dependency checks succeeded. All 19 tests passed with 20 warnings. The synthetic workflow completed in 50.43 seconds inside the script. ONNX maximum absolute error was 8.94e-8. The comparison CLI and CPU benchmark ran on both smoke checkpoints. The notebook passed nbformat validation. The Compose file was checked for YAML structure, ports and mounts. Docker containers, Kaggle, real footage, CUDA and actual MPS hardware were not exercised. The MPS policy test simulates availability.
