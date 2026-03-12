"""Evaluates a Llama model on CommonsenseQA using zero-shot, few-shot, and chain-of-thought prompting."""

import re
import json
import argparse
from typing import List

from llama_cpp import Llama
from tqdm import tqdm


# Global model instance, set in main()
llm: Llama = None


def load_model(model_path: str) -> Llama:
    """Load and return the Llama model instance from a GGUF file.

    Args:
        model_path: Path to the GGUF model file.

    Returns:
        Llama model instance ready for inference.
    """
    return Llama(model_path=model_path, n_ctx=2048, verbose=False)


def format_choices(choices: dict) -> str:
    """Format a choices dict into a labeled string for prompt insertion.

    Args:
        choices: Dict with 'label' (list of letters) and 'text' (list of strings).

    Returns:
        Formatted string, e.g. 'A) write an essay\\nB) organize thoughts\\n...'
    """
    return "\n".join(f"{l}) {t}" for l, t in zip(choices["label"], choices["text"]))


def create_zero_shot_prompt(question: str, choices: dict) -> str:
    """Build a zero-shot ChatML prompt with the question and labeled answer choices.

    Args:
        question: The question string.
        choices: Dict with 'label' and 'text' lists.

    Returns:
        Formatted ChatML prompt string.
    """
    formatted = format_choices(choices)
    return (
        f"<|im_start|>system\n"
        f"You are a helpful assistant that answers multiple-choice questions. "
        f"Respond with only the letter of the correct answer.\n"
        f"<|im_end|>\n"
        f"<|im_start|>user\n"
        f"{question}\n\n{formatted}\n"
        f"<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def create_few_shot_prompt(question: str, choices: dict, n: int, examples: List[dict] = None) -> str:
    """Build a few-shot ChatML prompt with n example Q&A pairs followed by the target question.

    Args:
        question: The question string.
        choices: Dict with 'label' and 'text' lists.
        n: Number of few-shot examples to prepend.
        examples: List of example dicts (loaded from example.json if not provided).

    Returns:
        Formatted ChatML prompt string.
    """
    if examples is None:
        with open("./example.json") as f:
            examples = json.load(f)

    examples_text = ""
    for ex in examples[:n]:
        fmt = format_choices(ex["choices"])
        examples_text += f"Q: {ex['question']}\n{fmt}\nA: {ex['answerKey']}\n\n"

    formatted = format_choices(choices)
    return (
        f"<|im_start|>system\n"
        f"You are a helpful assistant that answers multiple-choice questions. "
        f"Respond with only the letter of the correct answer.\n"
        f"<|im_end|>\n"
        f"<|im_start|>user\n"
        f"Here are some examples:\n\n{examples_text}"
        f"Now answer this question:\n{question}\n\n{formatted}\n"
        f"<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def create_cot_prompt(question: str, choices: dict) -> str:
    """Build a chain-of-thought ChatML prompt that instructs the model to reason before answering.

    Args:
        question: The question string.
        choices: Dict with 'label' and 'text' lists.

    Returns:
        Formatted ChatML prompt string primed for step-by-step reasoning.
    """
    formatted = format_choices(choices)
    return (
        f"<|im_start|>system\n"
        f"You are a helpful assistant. Think step by step, then provide the letter "
        f"of the correct answer on the last line.\n"
        f"<|im_end|>\n"
        f"<|im_start|>user\n"
        f"{question}\n\n{formatted}\n"
        f"<|im_end|>\n"
        f"<|im_start|>assistant\n"
        f"Let me think step by step.\n"
    )


def extract_answer(text: str) -> str:
    """Extract a single-letter answer label (A–E) from model output using regex.

    The match requires the letter to not be surrounded by other alphabetic characters,
    ensuring partial words are not mistakenly matched.

    Args:
        text: Raw model output string.

    Returns:
        Matched letter string, or 'X' if no valid label is found.
    """
    match = re.search(r'(?<![A-Za-z])[A-E](?![A-Za-z])', text.strip())
    if match:
        return match.group(0)
    return 'X'


def answer_q(prompt: str, bool_first: bool = False) -> str:
    """Run the prompt through the model and return the extracted answer label.

    Args:
        prompt: Formatted ChatML prompt string.
        bool_first: If True, print the raw model output before extraction.

    Returns:
        Extracted answer label (A–E), or 'X' if extraction fails.
    """
    response = llm(prompt, max_tokens=64, stop=["<|im_end|>", "\n\n"])
    answer = response["choices"][0]["text"].strip()

    if bool_first:
        print(answer)

    return extract_answer(answer)


def evaluate(mode: str, list_ground_truth: List[str], list_prediction: List[str]) -> None:
    """Compute and print accuracy by comparing ground truth labels to model predictions.

    Args:
        mode: Prompt mode label used for display (e.g. 'zero-shot', 'few-shot', 'cot').
        list_ground_truth: List of correct answer labels.
        list_prediction: List of predicted answer labels.
    """
    correct = sum(g == p for g, p in zip(list_ground_truth, list_prediction))
    acc = (correct / len(list_ground_truth)) * 100 if list_ground_truth else 0.0

    print(f"\n--- Results ---")
    print(f"Mode:     {mode}")
    print(f"Correct:  {correct} / {len(list_ground_truth)}")
    print(f"Accuracy: {acc:.2f}%")
    print("----------------\n")


def main(test_file: str, answer_file: str, model_path: str, mode: str, n_shot: int = 3) -> None:
    """Run the LLM evaluation pipeline: load data, generate predictions, save results, report accuracy.

    Args:
        test_file: Path to the CommonsenseQA test JSON file.
        answer_file: Path where predictions will be saved.
        model_path: Path to the GGUF model file.
        mode: Prompting strategy — 'zero-shot', 'few-shot', or 'cot'.
        n_shot: Number of examples to use in few-shot mode.
    """
    global llm
    llm = load_model(model_path)

    with open(test_file) as f:
        data = json.load(f)

    with open("./example.json") as f:
        examples = json.load(f)

    list_questions = [d["question"] for d in data]
    list_choices = [d["choices"] for d in data]
    list_ground_truth = [d["answerKey"] for d in data]

    list_answers = []
    for idx in tqdm(range(len(list_questions))):
        question = list_questions[idx]
        choices = list_choices[idx]

        if mode == "zero-shot":
            prompt = create_zero_shot_prompt(question, choices)
        elif mode == "few-shot":
            prompt = create_few_shot_prompt(question, choices, n_shot, examples)
        elif mode == "cot":
            prompt = create_cot_prompt(question, choices)
        else:
            raise ValueError(f"Unknown mode: {mode!r}. Choose from: zero-shot, few-shot, cot.")

        list_answers.append(answer_q(prompt))

    output = [dict(**item, prediction=pred) for item, pred in zip(data, list_answers)]
    with open(answer_file, "w") as f:
        json.dump(output, f, indent=4)

    evaluate(mode, list_ground_truth, list_answers)

    del llm


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate a Llama model on CommonsenseQA.")
    parser.add_argument('--fname', default='./commonsense_qa_test.json', help='Path to test JSON file')
    parser.add_argument('--model', required=True, help='Path to GGUF model file')
    parser.add_argument('--mode', default='zero-shot', choices=['zero-shot', 'few-shot', 'cot'],
                        help='Prompting strategy')
    parser.add_argument('--n_shot', type=int, default=3, help='Number of few-shot examples')

    args = parser.parse_args()
    answer_save_file = f'./commonsense_qa_test_{args.mode}.json'
    main(args.fname, answer_save_file, args.model, args.mode, args.n_shot)
