"""End-to-end SGLang evaluation for Qwen4-35B-A3B-NVFP4 SM120 FP4 prefill:
1. TTFT (natural text 8K/32K/64K/131K + random tokens 8K/32K/131K)
2. 32K natural continuation + first-token logprob parity (novel & code)
3. Needle-in-a-Haystack (NIAH) at 32K (5 depths), 64K (5 depths), 128K (3 depths)
4. GSM8K accuracy (first N official test questions, 4-shot / chat CoT, greedy)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import time
from typing import Any, Dict, List, Optional

import requests
from transformers import AutoTokenizer

URL = "http://127.0.0.1:30000"


def post_generate(
    input_ids: List[int],
    max_new_tokens: int = 1,
    return_logprob: bool = False,
    stop_token_ids: Optional[List[int]] = None,
) -> Dict[str, Any]:
    sp: Dict[str, Any] = {"max_new_tokens": max_new_tokens, "temperature": 0.0}
    if stop_token_ids:
        sp["stop_token_ids"] = stop_token_ids
    payload: Dict[str, Any] = {"input_ids": input_ids, "sampling_params": sp}
    if return_logprob:
        payload["return_logprob"] = True
        payload["top_logprobs_num"] = 5
    r = requests.post(URL + "/generate", json=payload, timeout=300)
    r.raise_for_status()
    return r.json()


def make_chat_ids(tok, user_text: str) -> List[int]:
    msgs = [{"role": "user", "content": user_text}]
    try:
        ids = tok.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False
        )
        if isinstance(ids, dict):
            ids = ids["input_ids"]
        return list(ids)
    except Exception:
        pass
    try:
        ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        if isinstance(ids, dict):
            ids = ids["input_ids"]
        return list(ids)
    except Exception:
        return tok(user_text, add_special_tokens=False)["input_ids"]


def extract_number(text: str) -> Optional[str]:
    # Look for #### <num> first, else last number in text
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    m2 = re.findall(r"\\boxed\{(-?[\d,]+(?:\.\d+)?)\}", text)
    if m2:
        return m2[-1].replace(",", "").strip()
    nums = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
    if nums:
        return nums[-1].replace(",", "").strip()
    return None


def norm_num(s: Optional[str]) -> Optional[str]:
    if s is None:
        return None
    try:
        v = float(s)
        if abs(v - round(v)) < 1e-6:
            return str(int(round(v)))
        return f"{v:.6g}"
    except Exception:
        return s.strip()


def run_ttft(prompts: Dict[str, List[int]], reps: int = 3) -> Dict[str, Any]:
    novel = prompts["novel"]
    res: Dict[str, Any] = {"natural": {}, "random": {}}
    # Warmup
    post_generate(novel[:2048], max_new_tokens=1)

    for length in (8192, 32768, 65536, 131072):
        # Tile novel text cleanly to exact length
        ids = (novel * ((length // len(novel)) + 1))[:length]
        # Shift starting offset slightly each rep just in case
        post_generate(ids, max_new_tokens=1)  # warmup at this length
        ts = []
        for rep in range(reps):
            shifted = ids[rep * 17 :] + ids[: rep * 17]
            t0 = time.perf_counter()
            post_generate(shifted, max_new_tokens=1)
            ts.append(time.perf_counter() - t0)
        med = sorted(ts)[len(ts) // 2]
        res["natural"][str(length)] = {"ttft_s": ts, "median": med}
        print(f"  [TTFT natural] L={length:6d}: median={med:.4f}s ({[round(x,4) for x in ts]})", flush=True)

    for length in (8192, 32768, 131072):
        rnd = random.Random(1)
        ids_w = [rnd.randrange(1000, 150000) for _ in range(length)]
        post_generate(ids_w, max_new_tokens=1)
        ts = []
        for rep in range(reps):
            rnd = random.Random(10 + rep)
            ids = [rnd.randrange(1000, 150000) for _ in range(length)]
            t0 = time.perf_counter()
            post_generate(ids, max_new_tokens=1)
            ts.append(time.perf_counter() - t0)
        med = sorted(ts)[len(ts) // 2]
        res["random"][str(length)] = {"ttft_s": ts, "median": med}
        print(f"  [TTFT random ] L={length:6d}: median={med:.4f}s ({[round(x,4) for x in ts]})", flush=True)
    return res


def run_continuation_parity(tok, prompts: Dict[str, List[int]]) -> Dict[str, Any]:
    out = {}
    for name in ("novel", "code"):
        ids = prompts[name][:32768]
        r = post_generate(ids, max_new_tokens=32, return_logprob=True)
        out_ids = r.get("output_ids", [])
        text = tok.decode(out_ids, skip_special_tokens=False)
        meta = r.get("meta_info", {})
        out[name] = {
            "output_ids": out_ids,
            "text": text,
            "output_token_logprobs": meta.get("output_token_logprobs", [])[:8],
        }
        print(f"  [32K cont {name:5s}] {text[:90]!r}", flush=True)
    return out


def run_niah(tok, prompts: Dict[str, List[int]]) -> Dict[str, Any]:
    haystack_ids = prompts["novel"]
    tests = [
        (32768, [0.10, 0.30, 0.50, 0.70, 0.90]),
        (65536, [0.10, 0.30, 0.50, 0.70, 0.90]),
        (128000, [0.15, 0.50, 0.85]),
    ]
    results = []
    passed = 0
    total = 0
    for ctx_len, depths in tests:
        for idx_d, depth in enumerate(depths):
            code = str(1000000 + (ctx_len * 13 + idx_d * 91873) % 8999999)
            needle = f"\n\n[SECRET NOTE: The special passkey for this document is {code}. Remember {code}.]\n\n"
            question = "\n\nQuestion: What is the 7-digit special passkey mentioned in the SECRET NOTE above? Reply with ONLY the 7-digit number."
            needle_ids = tok(needle, add_special_tokens=False)["input_ids"]
            q_ids = tok(question, add_special_tokens=False)["input_ids"]
            # Build chat wrapper around empty content to get prefix/suffix chat ids
            prefix_ids = make_chat_ids(tok, "PLACEHOLDER")
            ph_ids = tok("PLACEHOLDER", add_special_tokens=False)["input_ids"]
            # Locate placeholder cleanly
            split_at = -1
            for i in range(len(prefix_ids) - len(ph_ids) + 1):
                if prefix_ids[i : i + len(ph_ids)] == ph_ids:
                    split_at = i
                    break
            if split_at >= 0:
                chat_pre = prefix_ids[:split_at]
                chat_post = prefix_ids[split_at + len(ph_ids) :]
            else:
                chat_pre, chat_post = [], []
            body_budget = ctx_len - len(chat_pre) - len(chat_post) - len(needle_ids) - len(q_ids)
            hay = (haystack_ids * ((body_budget // len(haystack_ids)) + 1))[:body_budget]
            ins = int(body_budget * depth)
            full_ids = chat_pre + hay[:ins] + needle_ids + hay[ins:] + q_ids + chat_post
            r = post_generate(full_ids, max_new_tokens=32)
            ans = tok.decode(r.get("output_ids", []), skip_special_tokens=True).strip()
            ok = code in ans
            passed += int(ok)
            total += 1
            results.append({"ctx_len": ctx_len, "depth": depth, "expected": code, "answer": ans, "ok": ok})
            print(f"  [NIAH {ctx_len:6d} @{int(depth*100):2d}%] expected={code} got={ans[:40]!r} -> {'PASS' if ok else 'FAIL'}", flush=True)
    print(f"  [NIAH TOTAL] {passed}/{total} ({100.0*passed/max(total,1):.1f}%)", flush=True)
    return {"passed": passed, "total": total, "cases": results}


def run_gsm8k(tok, n_questions: int = 100, concurrency: int = 4) -> Dict[str, Any]:
    rows = [json.loads(line) for line in open("/root/zq/gsm8k_test.jsonl")][:n_questions]
    eos_ids = [tok.eos_token_id] if tok.eos_token_id is not None else None

    def solve_one(i: int, row: Dict[str, Any]) -> Dict[str, Any]:
        gold = norm_num(extract_number(row["answer"]))
        prompt = (
            "Solve the following grade-school math problem step by step. "
            "End your response with '#### <final numeric answer>'.\n\n"
            f"Question: {row['question']}"
        )
        ids = make_chat_ids(tok, prompt)
        r = post_generate(ids, max_new_tokens=512, stop_token_ids=eos_ids)
        text = tok.decode(r.get("output_ids", []), skip_special_tokens=True)
        pred = norm_num(extract_number(text))
        ok = (pred == gold) and (gold is not None)
        return {"idx": i, "gold": gold, "pred": pred, "ok": ok, "n_out": len(r.get("output_ids", []))}

    t0 = time.perf_counter()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(solve_one, i, row) for i, row in enumerate(rows)]
        for f in concurrent.futures.as_completed(futs):
            results.append(f.result())
    results.sort(key=lambda x: x["idx"])
    dt = time.perf_counter() - t0
    passed = sum(1 for r in results if r["ok"])
    acc = passed / len(results)
    print(f"  [GSM8K] {passed}/{len(results)} = {acc*100:.2f}% in {dt:.1f}s", flush=True)
    return {"passed": passed, "total": len(results), "accuracy": acc, "time_s": dt, "cases": results}


def run_profile_32k(prompts: Dict[str, List[int]], profile_dir: str) -> None:
    os.makedirs(profile_dir, exist_ok=True)
    H = {"Authorization": "Bearer " + open("/root/zq/.admin_key").read().strip()}
    ids = prompts["novel"][:32768]
    post_generate(ids, max_new_tokens=1)  # warm
    requests.post(URL + "/start_profile", headers=H, json={"output_dir": profile_dir, "activities": ["GPU"]}).raise_for_status()
    time.sleep(1)
    t0 = time.perf_counter()
    post_generate(ids, max_new_tokens=1)
    dt = time.perf_counter() - t0
    time.sleep(1)
    requests.post(URL + "/stop_profile", headers=H).raise_for_status()
    time.sleep(12)
    print(f"  [PROFILE 32K novel] dt={dt:.4f}s saved to {profile_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--gsm8k", type=int, default=100)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--profile_dir", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained("/root/zq/ckpt/nvfp4", trust_remote_code=True)
    prompts = json.load(open("/root/zq/prompts.json"))

    print(f"=== EVAL START: {args.tag} ===", flush=True)
    out: Dict[str, Any] = {"tag": args.tag}
    out["ttft"] = run_ttft(prompts, reps=args.reps)
    out["continuation_32k"] = run_continuation_parity(tok, prompts)
    out["niah"] = run_niah(tok, prompts)
    out["gsm8k"] = run_gsm8k(tok, n_questions=args.gsm8k, concurrency=args.concurrency)
    if args.profile_dir:
        run_profile_32k(prompts, args.profile_dir)

    out_path = args.out or f"/root/zq/logs/eval_{args.tag}.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"=== EVAL SAVED: {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
