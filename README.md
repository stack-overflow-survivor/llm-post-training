# LLM Post Training Experiments

Post training experiments covering SFT, RLHF, and DPO on Llama 2 7B with an evaluation section in Python.

**Status:** Research code with simulated dashboard results | **Stack:** Python, PyTorch, Streamlit | **Run:** `streamlit run streamlit_app.py`

[Architecture](#system-architecture) · [Capabilities](#core-capabilities) · [Quickstart](#quickstart) · [Benchmarks](#benchmarks-and-evaluation)

## System Architecture

Instruction examples pass through length, duplicate, and quality filters in the curator. The curator also builds preference pairs from adjacent examples by comparing output length.

SFT and DPO scripts load a causal language model with LoRA adapters. The RLHF script trains a reward model, while its PPO stage only sets up the trainer and saves a checkpoint without a rollout loop.

The evaluator generates responses and scores them with local heuristics. The Streamlit dashboard is separate from training and shows simulated progress with hardcoded comparison values.

```text
[Instruction JSON] > [Data curator] > [Train and test splits]
                            |
                            v
                    [Preference pairs]
                            |
              +-------------+-------------+
              |             |             |
              v             v             v
          [SFT LoRA]   [Reward model]  [DPO LoRA]
                            |
                            v
                    [PPO setup only]
              |             |             |
              +-------------+-------------+
                            |
                            v
[Eval JSON] > [Heuristic evaluator] > [Evaluation JSON]
[Streamlit dashboard] > [Simulated results view]
```

## Core Capabilities

* **Data Curation**: Filters examples by word count, duplicate instruction and output pairs, repeated characters, punctuation ratio, and basic meaningfulness checks
* **Supervised Fine Tuning**: Formats instruction examples in Alpaca style and trains LoRA rank 16 adapters on the query and value projections
* **Preference Training**: Builds chosen and rejected pairs by output length, then offers a reward model path and a simplified DPO loss path
* **Heuristic Evaluation**: Scores instruction matching, response length with reasoning words, answer containment, and refusal markers on small prompt sets
* **Dashboard View**: Provides data upload, filtering, training configuration, sample responses, and hardcoded comparison charts in Streamlit

## Tech Stack

| Component | Technology | Purpose |
| --- | --- | --- |
| Training | PyTorch 2.1.0 and Transformers 4.35.0 | Model loading, tokenization, and Trainer runs |
| Adapters | PEFT 0.7.0 | LoRA configuration for SFT and DPO |
| RLHF setup | TRL 0.7.4 | PPO trainer construction |
| Data | JSON files and NumPy | Instruction examples, preference pairs, and eval prompts |
| Dashboard | Streamlit 1.28.0 and Plotly | Local inspection and simulated results view |
| Container | Docker with Python 3.10 slim | Dashboard service on port 8501 |

## Quickstart

### Prerequisites

* **Python**: Version 3.10 matches the Dockerfile, syntax and curator checks ran on Python 3.12.3 in this pass, and the pinned training stack remains untested here
* **GPU**: A CUDA GPU is required for practical training and evaluation as written, with memory for 7B model weights in bfloat16 plus training state
* **Model access**: Access to the gated base model and a Hugging Face login may be required before download
* **Data**: A training file larger than the five example sample, with instructions of at least ten words to pass the curator length filter
* **Dashboard only**: No GPU is needed for the Streamlit view, and its training page simulates progress instead of training

### Local setup

1. Clone the repository and enter the project directory:

```bash
git clone https://github.com/stack-overflow-survivor/llm-post-training.git
cd llm-post-training
```

2. Run the dashboard with the lightweight Streamlit requirements:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-streamlit-cloud.txt
streamlit run streamlit_app.py
```

3. For training, install the pinned training requirements in a GPU environment:

```bash
pip install -r requirements.txt
```

4. Curate your own instruction file. The checked in sample shows the format only, and all five sample instructions fall below the curator minimum of ten words:

```bash
python src_data_curator.py --input_path data/my_training.json --output_dir data/processed --num_train 1000 --num_test 200
```

5. Run SFT on the curated training split:

```bash
python src_training_sft.py --model_name meta-llama/Llama-2-7b --data_path data/processed/train.json --output_dir results/sft --num_epochs 3 --batch_size 8
```

6. Run DPO on the curated preference pairs:

```bash
python src_training_dpo.py --model_name meta-llama/Llama-2-7b --preference_data_path data/processed/preference_pairs_train.json --output_dir results/dpo --num_epochs 3 --batch_size 8
```

7. Run the RLHF script with the understanding that reward model training runs and the PPO stage stops at setup:

```bash
python src_training_rlhf.py --model_name meta-llama/Llama-2-7b --preference_data_path data/processed/preference_pairs_train.json --prompt_data_path data/processed/train.json --output_dir results/rlhf
```

8. Evaluate saved checkpoints against the checked in sample eval file or your own eval file:

```bash
python src_eval_evaluator.py --models results/sft/checkpoint-final results/dpo/checkpoint-final --eval_data data_sample_eval.json --output_dir results/eval
```

These commands match the flat file names and argument names in the repository. In this verification pass on Python 3.12.3, all seven Python files passed syntax compilation, the curator ran on the sample and on a synthetic six example file, and the training and evaluation parsers printed help with local stub modules standing in for the heavy training libraries.

Training, model evaluation, and the dashboard were not run. Training time and memory use are not measured here.

## Benchmarks And Evaluation

No measured training or evaluation result is recorded in the repository. There are no checkpoints, training logs, loss curves, or evaluation output files in the clone.

The old README table was labeled as expected results, and the dashboard values are hardcoded in code. Those projected values are omitted here rather than presented as measured results.

| Metric | Recorded In Repo | Reproduced Here | Notes |
| --- | --- | --- | --- |
| Sample training examples | 5 | Curator removed all 5 | Instruction word counts were 8, 6, 8, 9, and 6 in `data_sample_training.json` |
| Sample eval items | 10 | Scoring logic ran with canned responses | Two instructions, three helpfulness prompts, two factuality questions, three harmful prompts, and no model was loaded |
| Python source files | 7 | 7 passed syntax compilation | Compilation proves syntax only and does not prove training behavior |
| Synthetic curator examples | 0 in repo | 6 kept with 4 train and 2 test | Temporary input outside the repo also produced 3 preference pairs and proves the curator path only |
| Parser help checks | 5 entry points | Curator direct and 4 with stubs | Help output proves argument names only and does not prove training or evaluation |
| Training checkpoints | 0 | Not run | No checkpoint files in the clone |
| Training logs or loss data | 0 | Not run | No log or curve files in the clone |
| Evaluation output files | 0 | No model run | No results folder in the clone |
| Test files | 0 | No suite to run | No test suite in the clone |

A future measured run should publish the exact command, hardware, dataset size, seed, checkpoint metadata, training log, and evaluation JSON. Until then, quality and speed claims for SFT, RLHF, and DPO remain unverified.

## Project Structure

```text
src_data_curator.py              Length, duplicate, and quality filters plus preference pairs
src_training_sft.py              SFT dataset, LoRA model creation, and Trainer entry point
src_training_rlhf.py             Reward model training and PPO setup
src_training_dpo.py              Preference dataset and simplified DPO trainer
src_training_utils.py            JSON loading, prompt formatting, tokenization, and seed helpers
src_eval_evaluator.py            Heuristic generation based evaluation entry point
streamlit_app.py                 Dashboard with simulated training and hardcoded results
data_sample_training.json        Five instruction examples showing the input format
data_sample_eval.json            Ten eval items across four prompt groups
requirements.txt                 Pinned training dependencies
requirements-streamlit-cloud.txt Lightweight dashboard dependencies
Dockerfile                       Python 3.10 dashboard image on port 8501
```

The repository root is flat and also holds eleven Markdown guides plus three other requirements files. Several guides describe folders and paths that do not exist in the clone, so the commands above follow the code files instead.

## Limits And Next Steps

* **No measured results**: Expected and hardcoded numbers were removed, and no real run is proven by files in the repository
* **PPO stage incomplete**: The RLHF script saves after trainer setup and does not generate rollouts, score them, or update the policy in a loop
* **DPO loss simplified**: The DPO trainer has no reference model and averages log probabilities in a simplified way stated in code comments
* **Preference pairs weak**: Pairs come from adjacent unrelated examples, with the longer output labeled as chosen
* **Evaluation heuristic**: Scores use containment, length, reasoning words, and refusal markers, with caps of ten, five, five, and three items per group
* **Sample data tiny**: Five training examples show format only, and the curator length filter removes all five
* **Verification scope**: Syntax compilation, curator runs, parser help, and heuristic scoring with canned responses ran locally, while training, model evaluation, and dashboard rendering did not
* **Next step one**: Run SFT and DPO on a CUDA GPU with a real dataset and publish logs, checkpoint metadata, and evaluation JSON
* **Next step two**: Complete the PPO loop, correct the DPO loss, replace heuristic scoring, and add tests plus a license file

Built by Aravind Kumar. More systems at github.com/stack-overflow-survivor

Part of a public AI engineering portfolio covering serving, agents, retrieval, and evaluation.
