# Smart O&M Agent: An Anomaly Detection Architecture for System Operation and Maintenance Based on RAG

**Smart O&M Agent** is a system log anomaly detection framework that combines a Large Language Model (LLM) with Retrieval-Augmented Generation (RAG). It understands complex log semantics, detects high-density log anomalies, and determines the current system status (`Normal` / `Abnormal`) from a window of system logs.

> **Status:** research code. The last commit is from 2025-08-14 and the repository is not actively maintained.

## Workflow

<image src="https://raw.githubusercontent.com/SDPM-lab/smart-om-agent/refs/heads/main/docs/images/workflow.png" alt="workflow.png">

The agent (`modules/agents.py`, `SmartOperationAndMaintenanceAgent`) is a LangGraph pipeline with four steps:

1. **Log semantic extraction** – variable parts of each log line are replaced with `<*>` by regular expressions (`modules/utils/log_utils.py`).
2. **Remove duplicate semantics** – identical log semantics in the window are merged.
3. **Log embedding and abnormal ranking** – a BERT-based Log Embed Model (LEM) scores each log and ranks the most abnormal ones first.
4. **Prompt building and anomaly detection** – the top 5 logs are put into a prompt for the LoRA-fine-tuned Anomaly Detection LLM (ADLLM), which answers with the system state.

Both models are trained in two stages by `train.py`: stage one trains the LEM, stage two fine-tunes the base LLM with LoRA (4-bit quantization via bitsandbytes).

## Experiment Results

Experimental Results on BGL, Liberty, and Thunderbird datasets. The best results are indicated using bold typeface.

|       Methods        |    BGL    |    BGL    |    BGL    |  Liberty  |  Liberty  |  Liberty  | Thunderbird | Thunderbird | Thunderbird |             |
| :------------------: | :-------: | :-------: | :-------: | :-------: | :-------: | :-------: | :---------: | :---------: | :---------: | :---------: |
|                      | **Prec.** | **Rec.**  |  **F1**   | **Prec.** | **Rec.**  |  **F1**   |  **Prec.**  |  **Rec.**   |   **F1**    | **Avg. F1** |
|       DeepLog        |   0.166   |   0.988   |   0.285   |   0.751   |   0.855   |   0.800   |    0.017    |    0.966    |    0.033    |    0.373    |
|      LogAnomaly      |   0.176   |   0.985   |   0.299   |   0.684   |   0.876   |   0.768   |    0.025    |    0.966    |    0.050    |    0.372    |
|        PLELog        |   0.595   |   0.880   |   0.710   |   0.795   |   0.874   |   0.832   |    0.808    |    0.724    |    0.764    |    0.769    |
|      FastLogAD       |   0.167   | **1.000** |   0.287   |   0.151   | **0.999** |   0.263   |    0.008    |    0.931    |    0.017    |    0.189    |
|       LogBERT        |   0.165   |   0.989   |   0.283   |   0.902   |   0.633   |   0.744   |    0.022    |    0.172    |    0.039    |    0.355    |
|      LogRobust       |   0.696   |   0.968   |   0.810   |   0.695   |   0.979   |   0.813   |    0.318    |  **1.000**  |    0.482    |    0.702    |
|         CNN          |   0.698   |   0.965   |   0.810   |   0.580   |   0.914   |   0.709   |    0.870    |    0.690    |    0.769    |    0.763    |
|      NeuralLog       |   0.792   |   0.884   |   0.835   |   0.875   |   0.926   |   0.900   |    0.794    |    0.931    |    0.857    |    0.864    |
|        RAPID         |   0.874   |   0.399   |   0.548   |   0.911   |   0.611   |   0.732   |    0.200    |    0.207    |    0.203    |    0.494    |
|        LogLLM        |   0.861   |   0.979   |   0.916   | **0.992** |   0.926   |   0.958   |    0.966    |    0.966    |    0.966    |    0.947    |
| Smart O&M Agent(our) | **0.981** |   0.989   | **0.985** |   0.983   |   0.958   | **0.970** |  **1.000**  |  **1.000**  |  **1.000**  |  **0.985**  |

## Datasets

Benchmark datasets used in the experiments.

|  Datasets   |  \# Logs   | Training Data | Training Data | Training Data | Testing Data | Testing Data | Testing Data |
| :---------: | :--------: | :-----------: | :-----------: | :-----------: | :----------: | :----------: | :----------: |
|             |            |    \# Logs    |    Normal     |   Abnormal    |   \# Logs    |    Normal    |   Abnormal   |
|     BGL     | 4,747,963  |   3,798,387   |   3,519,603   |    278,784    |   949,576    |   879,900    |    69,676    |
|   Liberty   | 5,000,000  |   4,000,007   |   2,719,580   |   1,280,427   |   999,993    |   679,895    |   320,098    |
| Thunderbird | 10,000,000 |   8,000,003   |   7,996,051   |     3,952     |  1,999,997   |  1,999,012   |     985      |

## Requirements

- Python 3.12 (developed with 3.12.11)
- An NVIDIA GPU with CUDA 12
- The benchmark logs and base models downloaded locally (see [Download benchmarks](#download-benchmarks) and [Download base LLMs](#download-base-llms))

## Installation

There is no `requirements.txt`; install the packages the code imports:

```bash
pip install transformers bitsandbytes peft accelerate pandas torch scikit-learn pydantic matplotlib langgraph seaborn tqdm
pip install -U "huggingface_hub[cli]"
```

`accelerate` is needed because the models are loaded with `device_map="auto"`.

## Usage

### Class UML diagram

<image src="https://raw.githubusercontent.com/SDPM-lab/smart-om-agent/refs/heads/main/docs/uml/class/smart-om-agent.png" alt="smart-om-agent.png">

### 1. Two-stage training

Edit the settings block at the top of `train.py`. The values below are the ones in the file (note that `DATASET_TYPE` defaults to `"test"`, a small slice of BGL, lines 30000–35000):

```python
# Smart O&M Agent Train settings
CASE_NAME: str = "bgl-cw-gemma2-9b" # Customize your train case name
DATASET_TYPE: types.DatasetTypes = "test" # "BGL" | "Liberty" | "Thunderbird" | "test" (based on BGL)
SAMPLING_TYPE: types.SamplingTypes = "our" # "our" | "logllm"
SLIDING_WIN_TYPE: types.SlidingWindowTypes = "count" # "count" | "time"
BASE_LLM: types.BaseLLMTypes = "gemma-2-9b" # "gemma-2-9b" | "gemma-3-4b-it" | "Llama-3.1-8B-Instruct" | "Llama-3.2-3B-Instruct"

# Stage one training settings
LEM_TRAIN_EPOCHS: int = 10 # Log Embed Model training epochs
LEM_TRAIN_LR: float = 5e-5 # Log Embed Model learning rate
LEM_SAFE_BATCH_SIZE: int = 256 # Log Embed Model safe batch size

# Stage two training settings
ADLLM_TRAIN_EPOCHS: int = 5 # Anomaly Detection LLM training epochs
ADLLM_TRAIN_LR: float = 5e-5 # Anomaly Detection LLM learning rate
ADLLM_SAFE_BATCH_SIZE: int = 3 # Anomaly Detection LLM safe GPU single batch memory usage
ADLLM_TOP_K_LOGS: int = 5 # Anomaly Detection LLM top K abnormal logs for each window
```

Then run it from the repository root:

```bash
python train.py
```

Training writes:

- `./data/<Dataset>/<Dataset>.log-struct-logs.csv` and `...-semantic-logs.csv` – parsed logs
- `./output/<CASE_NAME>/lem/` – Log Embed Model checkpoints (`best` is used later)
- `./output/<CASE_NAME>/adllm/` – LoRA adapter checkpoints of the Anomaly Detection LLM

Dataset paths, log formats and line ranges are defined in `modules/configs.py`; the train/test split ratio (`0.8`) and random seed (`42`) are in `modules/environments.py`.

#### Optional: analysis notebooks

- `oversampling.ipynb` – shows the oversampling distribution of a dataset
- `metrics.ipynb` – plots the training history (`./output/<CASE_NAME>/lem/history.csv` and `adllm/history.csv`)

### 2. System anomaly detection

Set the trained case in `use.py`:

```python
CASE_NAME: str = "bgl-cw-gemma2-9b" # Name of the trained case
DATASET_TYPE: types.DatasetTypes = "test" # "BGL" | "Liberty" | "Thunderbird" | "test"
BASE_LLM: types.BaseLLMTypes = "gemma-2-9b" # "gemma-2-9b" | "gemma-3-4b-it" | "Llama-3.1-8B-Instruct" | "Llama-3.2-3B-Instruct"
```

```bash
python use.py
```

`use.py` loads both models from `./output/<CASE_NAME>/.../best`, splits the test part of the structured logs into windows of 100 lines, runs the agent on each window and prints the prediction next to the label, followed by the overall accuracy. To use the agent in your own code:

```python
from modules import agents, models

agent = agents.SmartOperationAndMaintenanceAgent(lem=log_embed_model, adllm=anomaly_detection_llm)
state = agent.process_logs(list_of_log_lines)  # "Normal" or "Abnormal"
```

## Project Layout

```
├── train.py              # two-stage training (LEM, then ADLLM)
├── use.py                # anomaly detection with a trained case
├── metrics.ipynb         # training history plots
├── oversampling.ipynb    # oversampling distribution plots
├── modules/
│   ├── agents.py         # SmartOperationAndMaintenanceAgent (LangGraph workflow)
│   ├── models.py         # LogEmbedModel, AnomalyDetectionLLM
│   ├── trainers.py       # training loops for both models
│   ├── configs.py        # dataset paths, log formats, line ranges
│   ├── environments.py   # TRAIN_RATIO, RANDOM_STATE
│   ├── types.py          # dataset / window / sampling / base-LLM types
│   ├── prompts.py, datasets.py, recorders.py, ...
│   └── utils/            # log parsing, sampling, training and plotting helpers
└── docs/                 # workflow figures, training history, UML (PlantUML)
```

`data/`, `hf_models/` and `output/` are created locally and ignored by git.

<h2 id="download-benchmarks">Download benchmarks</h2>

The code expects the logs at `./data/BGL/BGL.log`, `./data/Liberty/Liberty.log` and `./data/Thunderbird/Thunderbird.log`.

### [BGL](https://zenodo.org/records/8196385/files/BGL.zip?download=1)
```bash
export DATA_DIR=data
export DATA_NAME=BGL
mkdir -p ${DATA_DIR}/${DATA_NAME} && curl -L https://zenodo.org/records/8196385/files/BGL.zip?download=1 -o ${DATA_DIR}/${DATA_NAME}.zip && unzip ${DATA_DIR}/${DATA_NAME}.zip -d ${DATA_DIR}/${DATA_NAME} && rm ${DATA_DIR}/${DATA_NAME}.zip
```

### [Thunderbird](https://zenodo.org/records/8196385/files/Thunderbird.tar.gz?download=1)
```bash
export DATA_DIR=data
export DATA_NAME=Thunderbird
mkdir -p ${DATA_DIR}/${DATA_NAME} && curl -L https://zenodo.org/records/8196385/files/Thunderbird.tar.gz?download=1 -o ${DATA_DIR}/${DATA_NAME}.tar.gz && tar -xzvf ${DATA_DIR}/${DATA_NAME}.tar.gz -C ${DATA_DIR}/${DATA_NAME} && rm ${DATA_DIR}/${DATA_NAME}.tar.gz
```

### [Liberty](http://0b4af6cdc2f0c5998459-c0245c5c937c5dedcca3f1764ecc9b2f.r43.cf2.rackcdn.com/hpc4/liberty2.gz)
```bash
export DATA_DIR=data
export DATA_NAME=Liberty
mkdir -p ${DATA_DIR}/${DATA_NAME} && curl -L http://0b4af6cdc2f0c5998459-c0245c5c937c5dedcca3f1764ecc9b2f.r43.cf2.rackcdn.com/hpc4/liberty2.gz -o ${DATA_DIR}/${DATA_NAME}.gz && gunzip -c ${DATA_DIR}/${DATA_NAME}.gz > ${DATA_DIR}/${DATA_NAME}/${DATA_NAME}.log && rm ${DATA_DIR}/${DATA_NAME}.gz
```

<h2 id="download-base-llms">Download base LLMs</h2>

Models are loaded from `./hf_models/<name>`. Gemma and Llama models are gated on Hugging Face, so accept their licenses and log in first.

### Log in to Hugging Face
```bash
export HF_TOKEN=<your-huggingface-token>
huggingface-cli login --token ${HF_TOKEN}
```

### [BERT](https://huggingface.co/google-bert/bert-base-uncased)
```bash
export SAVE_PATH=hf_models/bert-base-uncased
export MODEL_NAME=google-bert/bert-base-uncased
nohup bash -c "huggingface-cli download ${MODEL_NAME} --local-dir ${SAVE_PATH}" &
```

### [Gemma2-9B](https://huggingface.co/google/gemma-2-9b)
```bash
export SAVE_PATH=hf_models/gemma-2-9b
export MODEL_NAME=google/gemma-2-9b
nohup bash -c "huggingface-cli download ${MODEL_NAME} --local-dir ${SAVE_PATH}" &
```

### [Gemma3-4B-IT](https://huggingface.co/google/gemma-3-4b-it)
```bash
export SAVE_PATH=hf_models/gemma-3-4b-it
export MODEL_NAME=google/gemma-3-4b-it
nohup bash -c "huggingface-cli download ${MODEL_NAME} --local-dir ${SAVE_PATH}" &
```

### [Llama3.2-3B](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)
```bash
export SAVE_PATH=hf_models/Llama-3.2-3B-Instruct
export MODEL_NAME=meta-llama/Llama-3.2-3B-Instruct
nohup bash -c "huggingface-cli download ${MODEL_NAME} --local-dir ${SAVE_PATH}" &
```

### [Llama3.1-8B](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)
```bash
export SAVE_PATH=hf_models/Llama-3.1-8B-Instruct
export MODEL_NAME=meta-llama/Llama-3.1-8B-Instruct
nohup bash -c "huggingface-cli download ${MODEL_NAME} --local-dir ${SAVE_PATH}" &
```
