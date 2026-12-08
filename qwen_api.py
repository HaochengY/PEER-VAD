import math
import torch
from PIL import Image
from transformers import Qwen2VLProcessor, Qwen2VLForConditionalGeneration,AutoTokenizer

import time

from PIL import Image
from huisu import *
from logger import setup_logger, get_logger

def build_messages(image, question, lang="en", prob=True):
    """Build the model input messages."""
    if lang == "zh":
        instr = "Answer only Yes or No. Do not output anything else."
    else:
        if prob:
            instr = "You must answer with 'Yes' or 'No' only."
        else:
            instr = ""
    q = f"{question}\n\n{instr}"
    return [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": q}]}]


def to_device(batch, device):
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def forward_last_logits(model, inputs):
    """Return the logits for the final token only."""
    with torch.no_grad():
        outputs = model(**inputs)
        return outputs.logits[:, -1, :]


def append_token(inputs, token_id):
    """Append one token to the input sequence."""
    device = inputs["input_ids"].device
    new_id = torch.tensor([[token_id]], device=device, dtype=inputs["input_ids"].dtype)
    new_mask = torch.ones((1, 1), device=device, dtype=inputs["attention_mask"].dtype)
    inputs["input_ids"] = torch.cat([inputs["input_ids"], new_id], dim=1)
    inputs["attention_mask"] = torch.cat([inputs["attention_mask"], new_mask], dim=1)
    return inputs


def seq_logprob(model, tokenizer, base_inputs, text):
    """Compute the sequence log-probability."""
    token_ids = tokenizer(text, add_special_tokens=False).input_ids
    if len(token_ids) == 0:
        return float("-inf")

    inputs = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in base_inputs.items()}

    total = 0.0
    for tid in token_ids:
        logits = forward_last_logits(model, inputs)
        logprobs = torch.log_softmax(logits, dim=-1)
        total += float(logprobs[0, tid].item())
        inputs = append_token(inputs, tid)
    return total


def yes_no_probability_and_answer(model, tokenizer, processor, image_path, question, STATS, lang="en", device="cuda"):
    """Return the Yes/No probabilities and answer for one image."""
    STATS["INVOKE_LLM"] += 1
    llm_start_time = time.time()
    image = Image.open(image_path).convert("RGB")
    messages = build_messages(image, question, lang=lang)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    batch = processor(text=[text], images=[image], return_tensors="pt")
    batch = to_device(batch, device)

    lp_yes = seq_logprob(model, tokenizer, batch, "Yes")
    lp_no = seq_logprob(model, tokenizer, batch, "No")

    m = max(lp_yes, lp_no)
    p_yes = math.exp(lp_yes - m)
    p_no = math.exp(lp_no - m)
    z = p_yes + p_no

    with torch.no_grad():
        gen_ids = model.generate(**batch, max_new_tokens=50)
        real_answer = tokenizer.decode(gen_ids[0][batch["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        full_output = tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()
    STATS["LLM_TIME"] += (time.time() - llm_start_time)
    return {
        "Yes": round(p_yes / z, 4),
        "No": round(p_no / z, 4),
        "Answer": real_answer,
        "FullOutput": full_output
    }
