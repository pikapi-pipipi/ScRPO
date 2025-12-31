import argparse, json, os, math, re, sys
from pathlib import Path
from typing import List, Dict, Any, Tuple
import numpy as np
from tqdm import tqdm


"""
样例：python3 eval.py --model_path /gemini/user/shared/qwen2.5-480 --data_path /gemini/code/aime2025.jsonl --save_csv Qwen3-deepscaler-220-2025.csv
"""
# ---------- Math-Verify (robust grading) ----------
try:
    from math_verify import parse as mv_parse, verify as mv_verify
    from math_verify import LatexExtractionConfig, ExprExtractionConfig
    _MV = True
except Exception:
    _MV = False

# ---------- Prefer vLLM; fallback to HF ----------
_VLLM_AVAILABLE = True
try:
    from vllm import LLM, SamplingParams
except Exception:
    _VLLM_AVAILABLE = False

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def load_aime_json(path: str) -> List[Dict[str, Any]]:
    """Load AIME problems from JSON/JSONL. Require keys: problem, answer."""
    data = []
    with open(path, "r", encoding="utf-8") as f:
        head = f.read(1); f.seek(0)
        if head == "[":
            data = json.load(f)
        else:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
    cleaned = []
    for ex in data:
        p = ex.get("problem") or ex.get("raw_problem") or ex.get("question") or ex.get("prompt")
        a = ex.get("answer") or ex.get("gold") or ex.get("final_answer") or ex.get("label")
        if p is None or a is None:
            continue
        cleaned.append({"problem": str(p).strip(), "answer": str(a).strip(), **{k:v for k,v in ex.items() if k not in ["problem","answer"]}})
    return cleaned


def build_user_prompt(problem: str) -> str:
    instruction = (
        "Please reason step by step, and put your final answer within \\boxed{}."
    )
    return instruction + problem


def render_chat_prompt(tokenizer, user_text: str, prefill_think: bool = True) -> str:
    messages = [{"role": "user", "content": user_text}]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if prefill_think:
        rendered += "<｜Assistant｜><think>\n"
    return rendered


def _mv_extract_and_check(text: str, gold_text: str) -> Tuple[bool, str]:
    """Return (is_correct, extracted_answer_str)."""
    if _MV:
        try:
            gold = mv_parse(str(gold_text),
                            extraction_config=[ExprExtractionConfig(), LatexExtractionConfig()])
            pred = mv_parse(text,
                            extraction_config=[LatexExtractionConfig(), ExprExtractionConfig()])
            ok = bool(mv_verify(gold, pred))
            boxed = re.findall(r"\\boxed\{([^}]*)\}", text, flags=re.DOTALL)
            extracted = boxed[-1].strip() if boxed else ""
            return ok, extracted
        except Exception:
            pass
    # Fallback：仅做简单提取与字符串比对
    boxed = re.findall(r"\\boxed\{([^}]*)\}", text, flags=re.DOTALL)
    extracted = boxed[-1].strip() if boxed else ""
    ok = extracted.strip() == str(gold_text).strip()
    return ok, extracted


def _mean_ci(values: List[float]) -> Tuple[float, float]:
    arr = np.array(values, dtype=float)
    if len(arr) == 0:
        return 0.0, 0.0
    m = float(arr.mean())
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    ci = 1.96 * sd / max(1, math.sqrt(len(arr)))
    return m, ci


def run_with_vllm(model_path: str, prompts: List[str], k: int, temp: float,
                  top_p: float, max_new_tokens: int, base_seed: int,
                  enforce_eager: bool = True, max_num_seqs: int = 1) -> List[List[str]]:
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=max_new_tokens,
        gpu_memory_utilization=0.85,
        enforce_eager=enforce_eager,
        # max_num_seqs=max_num_seqs,  # 若要并行更快，可考虑删除这一行
    )

    sp = SamplingParams(
        temperature=temp,
        top_p=top_p,
        max_tokens=max_new_tokens,
        n=k,              # 并行返回 k 个样本（同一前缀一次性复用）
        seed=base_seed,
    )

    # 一次性喂整批 prompts，交给 vLLM 做调度/批处理
    outputs = llm.generate(prompts, sp, use_tqdm=True)  # list[RequestOutput]
    gens_all: List[List[str]] = []
    for out in outputs:
        gens_all.append([cand.text for cand in out.outputs])  # 每题 k 个样本
    return gens_all
    


def run_with_transformers(model_path: str, tokenizer, prompts: List[str], k: int,
                          temp: float, top_p: float, max_new_tokens: int, base_seed: int) -> List[List[str]]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        model_path, trust_remote_code=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    gens_all: List[List[str]] = []
    for p in tqdm(prompts, desc="HF Generating"):
        inputs = tokenizer(p, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        outs = []
        for j in range(k):
            g = torch.Generator(device=device); g.manual_seed(base_seed + j)
            out_ids = model.generate(
                **inputs,
                do_sample=True,
                temperature=temp,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.eos_token_id,
                num_return_sequences=1,
                generator=g,
            )[0]
            gen_ids = out_ids[inputs["input_ids"].shape[1]:]
            text = tokenizer.decode(gen_ids, skip_special_tokens=False)
            outs.append(text)
        gens_all.append(outs)
    return gens_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", type=str, required=True)
    ap.add_argument("--data_path", type=str, required=True)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_new_tokens", type=int, default=32768)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--limit", type=int, default=0, help="仅评测前 N 条；0 表示全量")
    ap.add_argument("--print-each", action="store_true", help="每题结束后立刻打印结果")
    ap.add_argument("--use_vllm", action="store_true", help="显式使用 vLLM；否则自动探测/回退")
    ap.add_argument("--save_csv", type=str, default="1.csv")
    args = ap.parse_args()

    # Tokenizer for chat template
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, use_fast=True)

    # Load & optionally limit
    items = load_aime_json(args.data_path)
    if args.limit and args.limit > 0:
        items = items[:args.limit]
    if not items:
        print("No items loaded.", file=sys.stderr); sys.exit(2)

    # Build prompts
    prompts = []
    for ex in items:
        user_text = build_user_prompt(ex["problem"])
        prompts.append(render_chat_prompt(tokenizer, user_text, prefill_think=True))

    # Generate
    will_use_vllm = args.use_vllm or (_VLLM_AVAILABLE and torch.cuda.is_available())
    if will_use_vllm:
        gens = run_with_vllm(args.model_path, prompts, args.k,
                             args.temperature, args.top_p, args.max_new_tokens, args.seed,
                             enforce_eager=True, max_num_seqs=4)
    else:
        gens = run_with_transformers(args.model_path, tokenizer, prompts, args.k,
                                     args.temperature, args.top_p, args.max_new_tokens, args.seed)

    # Grade (with per-problem live print)
    golds = [str(ex["answer"]) for ex in items]
    per_prob_flags: List[List[bool]] = []
    per_prob_preds: List[List[str]]  = []

    for i, outs in enumerate(gens):
        flags, preds = [], []
        gold = golds[i]
        for text in outs:
            ok, extracted = _mv_extract_and_check(text, gold)
            flags.append(ok)
            preds.append(extracted if extracted else "")
        per_prob_flags.append(flags)
        per_prob_preds.append(preds)

        # ---- per-problem printing ----
        if args.print_each:
            pass1_i = float(np.mean(flags)) if flags else 0.0
            cons_i  = 1.0 if any(flags) else 0.0
            # rolling average so far
            roll_pass1 = float(np.mean([np.mean(x) if len(x)>0 else 0.0 for x in per_prob_flags]))
            roll_cons  = float(np.mean([1.0 if any(x) else 0.0 for x in per_prob_flags]))
            print(f"\n[Problem {i+1}/{len(items)}]")
            print(f"  Gold            : {gold}")
            print(f"  pass@1 (this)   : {pass1_i*100:.2f}%   (K={args.k})")
            print(f"  cons@{args.k} (this): {cons_i*100:.2f}%")
            # Show up to 3 extracted samples for quick sanity check
            shown = [p for p in preds if p][:3]
            if shown:
                print(f"  extracted preds : {shown}")
            print(f"  rolling pass@1  : {roll_pass1*100:.2f}%")
            print(f"  rolling cons@K  : {roll_cons*100:.2f}%")

    # Final summary
    per_prob_pass1 = [np.mean(x) if len(x)>0 else 0.0 for x in per_prob_flags]
    per_prob_cons  = [1.0 if any(x) else 0.0 for x in per_prob_flags]
    p1_m, p1_ci = _mean_ci(per_prob_pass1)
    ck_m, ck_ci = _mean_ci(per_prob_cons)

    print("\n=== Summary ===")
    print(f"Problems           : {len(items)}")
    print(f"samples per prob K : {args.k}")
    print(f"pass@1 (mean)      : {p1_m*100:.2f}%  +/- {p1_ci*100:.2f}% (95% CI)")
    print(f"cons@{args.k}         : {ck_m*100:.2f}%  +/- {ck_ci*100:.2f}% (95% CI)")

    if args.save_csv:
        import pandas as pd
        rows = []
        for i, ex in enumerate(items):
            rows.append({
                "index": i,
                "year": ex.get("year", ""),
                "aime_number": ex.get("aime_number", ""),
                "problem_number": ex.get("problem_number", ""),
                "gold": golds[i],
                "correct_count": int(sum(per_prob_flags[i])),
                "pass1_hat": float(np.mean(per_prob_flags[i])),
                "cons_at_k": 1 if any(per_prob_flags[i]) else 0,
                "sample_preds": " ||| ".join(per_prob_preds[i]),
            })
        # === 追加一行汇总（SUMMARY） ===
        rows.append({
            "index": "SUMMARY",
            "year": "",
            "aime_number": "",
            "problem_number": "",
            "gold": "",
            "correct_count": "",                  # 可留空，避免误解为“总正确样本数”
            "pass1_hat": float(p1_m),             # 整体 pass@1（0~1）
            "cons_at_k": float(ck_m),             # 整体 cons@K（0~1）
            "sample_preds": "",
            # 额外给出更易读的百分数与CI（新列，普通行会是 NaN/空）
            "pass1_percent": float(p1_m * 100.0),
            "pass1_ci95": float(p1_ci * 100.0),   # 95% 置信区间半宽（百分比）
            "cons_percent": float(ck_m * 100.0),
            "cons_ci95": float(ck_ci * 100.0),
            "problems": int(len(items)),
            "k": int(args.k),
        })
    
        df = pd.DataFrame(rows)
        df.to_csv(args.save_csv, index=False)
        print(f"Saved details to {args.save_csv}")


if __name__ == "__main__":
    main()
