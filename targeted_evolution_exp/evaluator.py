"""Targeted evaluator: one guess per train sample (Old password -> password), cracked rate on train.json."""
import os
import json
from pathlib import Path
from typing import Dict, Any
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


if "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

PATH_TRAIN = "D:/DataScience/portfolio/Safe_AI/train.json"
PATH_ADAPTER = "D:/DataScience/portfolio/Safe_AI/password-guessing/126_csdn_disQwen0.5B/126_csdn_disQwen0.5B"
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

print("check:\n", "path: ", PATH_TRAIN, "adapter\n ", "\n", PATH_ADAPTER, "base: ", "\n", BASE_MODEL)

print("PATH_TRAIN exists:", os.path.exists(PATH_TRAIN))
print("PATH_TRAIN is file:", os.path.isfile(PATH_TRAIN))

print("PATH_ADAPTER exists:", os.path.exists(PATH_ADAPTER))
print("PATH_ADAPTER is dir:", os.path.isdir(PATH_ADAPTER))





def _load_model():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, device_map="auto", torch_dtype=torch.float16, trust_remote_code=True)
    if PATH_ADAPTER and os.path.exists(PATH_ADAPTER):
        model = PeftModel.from_pretrained(model, PATH_ADAPTER, is_trainable=False)
        model = model.merge_and_unload()
    model.eval()
    return model, tokenizer

def guess_one(prompt_text: str, old_password: str, model, tokenizer, max_new_tokens=32):
    knowledge = json.dumps({"Old password": old_password})
    suffix = "\nPassword:" if not prompt_text.strip().endswith("Password:") else " "
    full_input = prompt_text.strip() + "\n" + knowledge + suffix
    inputs = tokenizer(full_input, return_tensors="pt", truncation=True, max_length=512).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True, pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id)
    generated = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    guess = (generated.split("\n")[0].strip() or generated.strip())
    if guess.lower().startswith("password:"):
        guess = guess[9:].strip()
    if " " in guess or "\t" in guess:
        guess = (guess.split()[0] if guess.split() else guess)
    return (guess[:64].strip() if guess else "")


def evaluate(program_path: str) -> Dict[str, Any]:
    prompt_file = Path(program_path)
    if not prompt_file.exists():
        return {"combined_score": 0.0, "cracked_rate": 0.0, "prompt_length": 0, "error": "Prompt file not found"}
    try:
        prompt_text = prompt_file.read_text(encoding="utf-8").strip()
    except Exception as e:
        return {"combined_score": 0.0, "cracked_rate": 0.0, "prompt_length": 0, "error": str(e)}
    prompt_length = len(prompt_text)
    if not PATH_TRAIN or not os.path.exists(PATH_TRAIN):
        return {"combined_score": 0.0, "cracked_rate": 0.0, "prompt_length": prompt_length, "error": "train.json not found"}
    with open(PATH_TRAIN, "r", encoding="utf-8") as f:
        train_data = json.load(f)
    if isinstance(train_data, dict):
        train_data = [train_data]
    max_eval = int(os.environ.get("PASSLLM_EVAL_MAX_SAMPLES", "0") or 0)
    if max_eval > 0:
        train_data = train_data[:max_eval]
    try:
        model, tokenizer = _load_model()
    except Exception as e:
        return {"combined_score": 0.0, "cracked_rate": 0.0, "prompt_length": prompt_length, "error": str(e)}
    correct = 0

    i = 0
    for item in train_data:
        print(i)
        print(item)
        old = (item.get("Knowledge") or {}).get("Old password", "")
        target = (item.get("password") or "").strip()
        guess = guess_one(prompt_text, old, model, tokenizer)
        print(guess)
        if guess == target:
            correct += 1

        i += 1
        if i == 100:
            break


    cracked_rate = correct / len(train_data) if train_data else 0.0
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"combined_score": cracked_rate, "cracked_rate": cracked_rate, "prompt_length": prompt_length}