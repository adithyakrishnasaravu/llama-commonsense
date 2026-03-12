# llama-commonsense

Evaluates a locally-running Llama model on CommonsenseQA under zero-shot, few-shot, and chain-of-thought prompting strategies.

## Overview

CommonsenseQA is a 5-way multiple-choice benchmark requiring everyday reasoning that large language models handle with varying reliability depending on how questions are framed. This project structures ChatML-format prompts for three prompting strategies — zero-shot, n-shot with examples, and chain-of-thought — runs inference via `llama_cpp`, extracts single-letter answer labels (A–E) from raw model output using regex, and reports accuracy per mode.

## Tech Stack

- **Python 3** — core language
- `llama_cpp_python` — local GGUF model inference
- `polars` — tabular data handling for the QA dataset
- `tqdm` — inference progress bar
- ChatML prompt format — `<|im_start|>` / `<|im_end|>` system/user/assistant turns
- Regex answer extraction — matches isolated A–E labels in model output
- Dataset: CommonsenseQA (`commonsense_qa_test.json`)

## Project Structure

```
llama-commonsense/
├── commonsense.py              # Prompt builders, inference runner, answer extractor, evaluator
├── commonsense_qa_test.json    # CommonsenseQA test set (JSON)
├── sample_output.json          # Example model prediction output
├── example.json                # Single QA example for debugging
└── requirements.txt            # llama_cpp_python, polars, tqdm, transformers, etc.
```

## Usage

```bash
pip install -r requirements.txt

# Run zero-shot evaluation (default mode)
python commonsense.py --fname commonsense_qa_test.json

# Switch mode in the script by setting:
#   mode = 'zero-shot' | 'few-shot' | 'cot'
```

A local GGUF model must be loaded inside `load_model()`. Predictions are written to `commonsense_qa_test_{mode}.json`.

## Results / Output

The script prints a results block per mode:

```
--- Results ---
Mode: zero-shot
Accuracy: XX.XX%
----------------
```

Accuracy is measured as the fraction of CommonsenseQA questions where the extracted letter matches the ground-truth answer key.
