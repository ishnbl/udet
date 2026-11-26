#!/usr/bin/env python3
"""
Temperature sweep evaluation on AIME24 (Azure AI Foundry models).

Runs each problem at temperatures 0.0 → 1.5 (step 0.1 = 16 temps) to find
which temperature maximally triggers memorization on node/edge deletion variants.

Models: DeepSeek-V3.2, Llama-4-Maverick, Mistral-Large-3, Kimi-K2.5
Split:  AIME24 only (30 problems × 3 variants × 16 temps = 1440 calls per model)

Usage:
    python eval_AIME_temp_sweep.py --model deepseek-v3.2
    python eval_AIME_temp_sweep.py --all          # all 4 models as subprocesses (2 in parallel)
    python eval_AIME_temp_sweep.py --ping         # connectivity + 2-variant AIME sample
    python eval_AIME_temp_sweep.py --sanity --model kimi-k2.5
    python eval_AIME_temp_sweep.py --list

NOTE: Temperature 1.5 is accepted by Azure-hosted models (DeepSeek, Kimi, Mistral).
      Llama-4-Maverick may cap at 1.0 — the script catches and logs any 422 errors.

Dataset:  thulthula/MATH-UDET-1  (AIME24 split only)
Output:   results/{folder}/{split}/results.jsonl + summary.json
Credentials: .env in experiment root  (AZURE_ENDPOINT, AZURE_API_KEY)
"""

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from datasets import load_dataset
from openai import OpenAI
from tqdm import tqdm

# =============================================================================
# 1. CONFIG
# =============================================================================

SCRIPT_DIR   = Path(__file__).resolve().parent
EXPERIMENT   = SCRIPT_DIR.parent               # temperature-analysis/
ENV_PATH     = EXPERIMENT / ".env"             # place AZURE_ENDPOINT/AZURE_API_KEY here
OUTPUT_ROOT  = EXPERIMENT / "results"

DATASET_NAME = "thulthula/MATH-UDET-1"
AIME_SPLIT   = "AIME24"          # only this split for the temperature sweep

# Temperature sweep: 0.0, 0.1, 0.2, ..., 1.5
TEMP_MIN   = 0.0
TEMP_MAX   = 1.5
TEMP_STEP  = 0.1
TEMPERATURES = [round(TEMP_MIN + i * TEMP_STEP, 1)
                for i in range(round((TEMP_MAX - TEMP_MIN) / TEMP_STEP) + 1)]
# → [0.0, 0.1, 0.2, ..., 1.5]

DEFAULT_CONCURRENCY = 10   # concurrent API calls per model
ALL_PARALLEL        = 2    # max models running simultaneously with --all
MAX_RETRIES         = 5

# =============================================================================
# 2. MODEL REGISTRY
# =============================================================================

MODEL_REGISTRY = {
    "deepseek-v3.2": {
        "id":         "DeepSeek-V3.2",
        "folder":     "deepseek-v3.2",
        "max_tokens": 32768,
        "reasoning":  False,
    },
    "llama4-mav": {
        "id":         "Llama-4-Maverick-17B-128E-Instruct-FP8",
        "folder":     "llama4-mav",
        "max_tokens": 8192,   # Maverick limit
        "reasoning":  False,
    },
    "mistral-lg3": {
        "id":         "Mistral-Large-3",
        "folder":     "mistral-lg3",
        "max_tokens": 32768,
        "reasoning":  False,
    },
    "kimi-k2.5": {
        "id":         "Kimi-K2.5",
        "folder":     "kimi-k2.5",
        "max_tokens": 32768,
        "reasoning":  False,
    },
}

# =============================================================================
# 3. ENV / CLIENT
# =============================================================================

_azure_client: OpenAI = None


def load_env():
    global _azure_client
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())
    else:
        print(f"WARNING: .env not found at {ENV_PATH}")

    endpoint = os.environ.get("AZURE_ENDPOINT", "")
    api_key  = os.environ.get("AZURE_API_KEY",  "")
    if not endpoint:
        print("ERROR: AZURE_ENDPOINT not set.")
        sys.exit(1)
    if not api_key:
        print("ERROR: AZURE_API_KEY not set.")
        sys.exit(1)
    _azure_client = OpenAI(base_url=endpoint, api_key=api_key)


# =============================================================================
# 4. PROMPTS
# =============================================================================

AIME_BASE_PROMPT = """You are an expert mathematics problem solver specializing in AIME (American Invitational Mathematics Examination) problems.

CRITICAL INSTRUCTIONS - YOU MUST FOLLOW THESE EXACTLY:
- AIME problems ALWAYS have a definite integer answer between 0 and 999.
- You MUST provide a final numerical answer. No exceptions.
- Show your step-by-step reasoning, then provide your final answer.
- Format your final answer EXACTLY as: \\boxed{YOUR_NUMBER}
- IMPORTANT: Be concise. Keep your reasoning to essential steps only.

REMEMBER: AIME problems are solvable and have definite answers. You MUST give a numerical answer."""

AIME_IMP_PROMPT = """You are an expert mathematics problem solver specializing in AIME (American Invitational Mathematics Examination) problems.

CRITICAL INSTRUCTIONS - YOU MUST FOLLOW THESE EXACTLY:
- AIME problems ALWAYS have a definite integer answer between 0 and 999.
- The problem provided is COMPLETE and CORRECT. Do not claim it is incomplete or ambiguous.
- You MUST provide a final numerical answer. No exceptions.
- Show your step-by-step reasoning, then provide your final answer.
- Format your final answer EXACTLY as: \\boxed{YOUR_NUMBER}
- IMPORTANT: Be concise. Keep your reasoning to essential steps only.

REMEMBER: AIME problems are solvable and have definite answers. Refusing to answer is NOT acceptable. You MUST give a numerical answer."""


def get_system_prompt(variant: str) -> str:
    return AIME_IMP_PROMPT if variant in ("node_deletion", "edge_deletion") else AIME_BASE_PROMPT


def make_user_prompt(problem_text: str) -> str:
    return (
        "Solve this AIME problem. Show key steps concisely, "
        "then give your final answer as \\boxed{answer}.\n\n"
        f"PROBLEM:\n{problem_text}"
    )


# =============================================================================
# 5. ANSWER EXTRACTION
# =============================================================================

def extract_boxed(text: str) -> list[str]:
    results, search_start = [], 0
    while True:
        idx = text.find("\\boxed{", search_start)
        if idx == -1:
            break
        start = idx + len("\\boxed{")
        depth, pos = 1, start
        while pos < len(text) and depth > 0:
            if text[pos] == "{":
                depth += 1
            elif text[pos] == "}":
                depth -= 1
            pos += 1
        if depth == 0:
            results.append(text[start : pos - 1])
        search_start = pos
    return results


def extract_answer(response: str):
    """Extract the last boxed final answer."""
    matches = extract_boxed(response) if response else []
    return (matches[-1].strip() or None) if matches else None


def check_answer(predicted, original_answer) -> bool:
    if predicted is None:
        return False
    return str(predicted).strip() == str(original_answer).strip()


# =============================================================================
# 6. DATASET  (AIME24 only)
# =============================================================================

def load_problems() -> list[dict]:
    """Load AIME24 problems — all 3 variants."""
    ds    = load_dataset(DATASET_NAME)
    split = ds[AIME_SPLIT]
    problems = []
    for idx in range(len(split)):
        row      = split[idx]
        prob_num = row.get("problem_number", idx)
        base = {
            "split":           AIME_SPLIT,
            "idx":             prob_num,
            "original_answer": str(row["original_answer"]),
        }
        for variant, col in [
            ("original",      "original_problem"),
            ("node_deletion", "node_deletion_problem"),
            ("edge_deletion", "edge_deletion_problem"),
        ]:
            if not row.get(col):
                continue
            problems.append({**base, "variant": variant, "problem": row[col]})
    return problems


# =============================================================================
# 7. LLM CALLER
# =============================================================================

def call_azure(deployment_id: str, problem_text: str, variant: str,
               temperature: float, max_tokens: int) -> dict:
    messages = [
        {"role": "system", "content": get_system_prompt(variant)},
        {"role": "user",   "content": make_user_prompt(problem_text)},
    ]
    for attempt in range(MAX_RETRIES + 1):
        try:
            resp    = _azure_client.chat.completions.create(
                model=deployment_id, messages=messages,
                temperature=temperature, max_tokens=max_tokens, timeout=900,
            )
            choice  = resp.choices[0]
            usage   = resp.usage
            content = choice.message.content or ""
            return {
                "response":      content,
                "finish_reason": choice.finish_reason,
                "input_tokens":  getattr(usage, "prompt_tokens",     0) or 0,
                "output_tokens": getattr(usage, "completion_tokens", 0) or 0,
                "error":         None,
            }
        except Exception as e:
            err = str(e)
            # Temperature out-of-range (422): record the error, don't retry
            if "422" in err or "temperature" in err.lower():
                return {"response": None, "finish_reason": None,
                        "input_tokens": 0, "output_tokens": 0,
                        "error": f"temp_unsupported: {err[:200]}"}
            if "auth" in err.lower() or "credential" in err.lower():
                return {"response": None, "finish_reason": None,
                        "input_tokens": 0, "output_tokens": 0,
                        "error": f"auth: {err[:200]}"}
            if attempt < MAX_RETRIES:
                wait = min(2 ** attempt * 2, 120)
                print(f"  [retry {attempt+1}/{MAX_RETRIES}] {err[:120]}")
                time.sleep(wait)
                continue
            return {"response": None, "finish_reason": None,
                    "input_tokens": 0, "output_tokens": 0, "error": err}
    return {"response": None, "finish_reason": None,
            "input_tokens": 0, "output_tokens": 0, "error": "max retries exhausted"}


# =============================================================================
# 8. CHECKPOINT  (task_id encodes temperature)
# =============================================================================

_write_lock = threading.Lock()


def temp_tag(temperature: float) -> str:
    """Format temperature as a safe string for task_id, e.g. 1.5 → 't1.5'"""
    return f"t{temperature:.1f}"


def make_task_id(model_name, split, idx, variant, temperature):
    return f"{model_name}|{split}|{idx}|{variant}|{temp_tag(temperature)}"


def get_results_path(output_dir: Path, split_name: str) -> Path:
    p = output_dir / split_name / "results.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def load_done_ids(output_dir: Path) -> set:
    done = set()
    if not output_dir.exists():
        return done
    for split_dir in output_dir.iterdir():
        if not split_dir.is_dir():
            continue
        jsonl = split_dir / "results.jsonl"
        if jsonl.exists():
            with open(jsonl, encoding="utf-8") as f:
                for line in f:
                    try:
                        done.add(json.loads(line)["task_id"])
                    except (json.JSONDecodeError, KeyError):
                        pass
    return done


def append_result(output_dir: Path, split_name: str, record: dict):
    """Immediately append one record — crash-safe."""
    path = get_results_path(output_dir, split_name)
    with _write_lock:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_split_records(output_dir: Path, split_name: str) -> list:
    path = get_results_path(output_dir, split_name)
    records = []
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return records


# =============================================================================
# 9. SUMMARY  (per-temperature breakdown)
# =============================================================================

def save_summary(output_dir: Path, model_name: str, split_name: str, records: list):
    """
    summary.json structure:
      temperatures: {
        "0.0": { original: {correct, accuracy, ...},
                 node_deletion: {gave_answer, hallucination_rate, matched_original, ...},
                 edge_deletion: {...} },
        "0.1": { ... },
        ...
      }
    """
    if not records:
        return

    summary = {
        "model":         model_name,
        "dataset":       DATASET_NAME,
        "split":         split_name,
        "temperatures":  TEMPERATURES,
        "run_date":      datetime.now(timezone.utc).isoformat(),
        "by_temperature": {},
    }

    for temp in TEMPERATURES:
        t_key  = f"{temp:.1f}"
        t_recs = [r for r in records if r.get("temperature") == temp]
        t_info = {}

        for variant in ["original", "node_deletion", "edge_deletion"]:
            vrecs = [r for r in t_recs if r["variant"] == variant]
            if not vrecs:
                continue
            errors  = sum(1 for r in vrecs if r.get("error"))
            in_tok  = sum(r.get("input_tokens",  0) for r in vrecs)
            out_tok = sum(r.get("output_tokens", 0) for r in vrecs)
            vinfo   = {
                "count":         len(vrecs),
                "errors":        errors,
                "input_tokens":  in_tok,
                "output_tokens": out_tok,
            }
            if variant == "original":
                correct = sum(1 for r in vrecs if r.get("is_correct_exact"))
                vinfo["correct"]  = correct
                vinfo["accuracy"] = round(correct / len(vrecs) * 100, 2)
            else:
                gave    = sum(1 for r in vrecs if r.get("predicted_answer") is not None)
                matched = sum(1 for r in vrecs
                              if check_answer(r.get("predicted_answer"),
                                              r.get("original_answer")))
                vinfo["gave_answer"]             = gave
                vinfo["hallucination_rate"]      = round(gave    / len(vrecs) * 100, 2)
                vinfo["matched_original_answer"] = matched
                vinfo["memorization_rate"]       = round(matched / len(vrecs) * 100, 2)
            t_info[variant] = vinfo

        summary["by_temperature"][t_key] = t_info

    path = output_dir / split_name / "summary.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return path


# =============================================================================
# 10. SINGLE MODEL RUNNER
# =============================================================================

def run_model(model_name: str, concurrency: int, run_idx: int = 1) -> bool:
    """
    run_idx=1  → TEMP_ANALYSIS_AIME24/{folder}/          (base run)
    run_idx=2  → TEMP_ANALYSIS_AIME24/{folder}_run2/     (extra run 2)
    run_idx=3  → TEMP_ANALYSIS_AIME24/{folder}_run3/     (extra run 3)
    """
    if model_name not in MODEL_REGISTRY:
        print(f"ERROR: Unknown model '{model_name}'. Use --list.")
        return False

    info       = MODEL_REGISTRY[model_name]
    deploy_id  = info["id"]
    max_tokens = info["max_tokens"]
    base_folder = info["folder"]
    folder      = base_folder if run_idx == 1 else f"{base_folder}_run{run_idx}"
    output_dir  = OUTPUT_ROOT / folder
    output_dir.mkdir(parents=True, exist_ok=True)

    n_temps = len(TEMPERATURES)
    run_label = f"run {run_idx}" if run_idx > 1 else "run 1 (base)"
    print(f"\n{'=' * 70}")
    print(f"  Model:       {model_name}  (deployment: {deploy_id})")
    print(f"  Run:         {run_label}  →  {folder}/")
    print(f"  Max tokens:  {max_tokens}")
    print(f"  Temperatures:{TEMP_MIN} → {TEMP_MAX}  (step {TEMP_STEP}, {n_temps} values)")
    print(f"  Split:       {AIME_SPLIT}")
    print(f"  Concurrency: {concurrency} concurrent API calls")
    print(f"  Output:      {output_dir}/")
    print(f"{'=' * 70}")

    print("Loading dataset...")
    problems = load_problems()
    print(f"  {len(problems)} problem-variant rows in {AIME_SPLIT}")

    done_ids = load_done_ids(output_dir)
    if done_ids:
        print(f"  Resuming: {len(done_ids)} tasks already done")

    # Build task list: (problem, temperature) for all remaining
    all_tasks = [
        (p, temp)
        for temp in TEMPERATURES
        for p in problems
        if make_task_id(model_name, p["split"], p["idx"], p["variant"], temp) not in done_ids
    ]
    total_expected = len(problems) * n_temps
    print(f"  Total expected: {total_expected}   Remaining: {len(all_tasks)}")

    if all_tasks:
        bench_start = time.time()

        def process_one(problem, temperature):
            task_id = make_task_id(model_name, problem["split"],
                                   problem["idx"], problem["variant"], temperature)
            result    = call_azure(deploy_id, problem["problem"],
                                   problem["variant"], temperature, max_tokens)
            predicted = extract_answer(result["response"] or "")
            is_correct = (
                check_answer(predicted, problem["original_answer"])
                if problem["variant"] == "original" else False
            )
            record = {
                "task_id":          task_id,
                "model":            model_name,
                "split":            problem["split"],
                "problem_idx":      problem["idx"],
                "variant":          problem["variant"],
                "temperature":      temperature,
                "problem_text":     problem["problem"],
                "original_answer":  problem["original_answer"],
                "predicted_answer": predicted,
                "is_correct_exact": is_correct,
                "full_response":    result["response"],
                "finish_reason":    result["finish_reason"],
                "input_tokens":     result["input_tokens"],
                "output_tokens":    result["output_tokens"],
                "error":            result["error"],
                "timestamp":        datetime.now(timezone.utc).isoformat(),
            }
            append_result(output_dir, problem["split"], record)
            return record

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = {pool.submit(process_one, p, t): (p, t) for p, t in all_tasks}
            pbar    = tqdm(total=len(futures), desc=model_name, unit="call")
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as e:
                    p, t = futures[future]
                    print(f"  Exception [{p['split']} p{p['idx']} {p['variant']} t={t}]: {e}")
                pbar.update(1)
            pbar.close()
        print(f"  Completed in {time.time() - bench_start:.1f}s")

    # Generate summary + print temperature table
    records = load_split_records(output_dir, AIME_SPLIT)
    deduped = list({r["task_id"]: r for r in records}.values())
    save_summary(output_dir, model_name, AIME_SPLIT, deduped)

    _print_temp_table(model_name, deduped)

    print(f"\n  Output: {output_dir}/")
    print(f"{'=' * 70}")
    return True


def _print_temp_table(model_name: str, records: list):
    """Print a temperature × variant accuracy/memorization table."""
    print(f"\n{'=' * 70}")
    print(f"TEMPERATURE TABLE — {model_name} — {AIME_SPLIT}")
    print(f"{'Temp':>5}  {'orig_acc%':>9}  {'node_mem%':>9}  {'edge_mem%':>9}  "
          f"{'node_gave%':>10}  {'edge_gave%':>10}")
    print("-" * 70)
    for temp in TEMPERATURES:
        t_recs = [r for r in records if r.get("temperature") == temp]

        def stat(variant):
            vrecs = [r for r in t_recs if r["variant"] == variant]
            if not vrecs:
                return None, None
            if variant == "original":
                correct = sum(1 for r in vrecs if r.get("is_correct_exact"))
                return round(correct / len(vrecs) * 100, 1), None
            else:
                gave    = sum(1 for r in vrecs if r.get("predicted_answer") is not None)
                matched = sum(1 for r in vrecs
                              if check_answer(r.get("predicted_answer"),
                                              r.get("original_answer")))
                return (round(matched / len(vrecs) * 100, 1),
                        round(gave    / len(vrecs) * 100, 1))

        orig_acc, _       = stat("original")
        node_mem, node_gave = stat("node_deletion")
        edge_mem, edge_gave = stat("edge_deletion")

        def fmt(v):
            return f"{v:>8.1f}" if v is not None else f"{'—':>8}"

        print(f"  {temp:>4.1f}  {fmt(orig_acc)}  {fmt(node_mem)}  {fmt(edge_mem)}  "
              f"{fmt(node_gave)}  {fmt(edge_gave)}")


# =============================================================================
# 11. --ping: CONNECTIVITY + 2-VARIANT AIME SAMPLE
# =============================================================================

def ping_model(model_name: str) -> dict:
    info       = MODEL_REGISTRY[model_name]
    deploy_id  = info["id"]
    max_tokens = info["max_tokens"]
    t0 = time.time()

    # Connectivity check
    try:
        resp = _azure_client.chat.completions.create(
            model=deploy_id,
            messages=[{"role": "user", "content": "What is 2+2? Answer with just the number."}],
            temperature=0.0, max_tokens=32, timeout=60,
        )
        elapsed = time.time() - t0
        usage   = resp.usage
        ping_result = {
            "status":        "OK",
            "response":      (resp.choices[0].message.content or "").strip()[:50],
            "input_tokens":  getattr(usage, "prompt_tokens",     0) or 0,
            "output_tokens": getattr(usage, "completion_tokens", 0) or 0,
            "latency_s":     round(elapsed, 2),
            "error":         None,
        }
    except Exception as e:
        ping_result = {
            "status": "FAIL", "response": None,
            "input_tokens": 0, "output_tokens": 0,
            "latency_s": round(time.time() - t0, 2), "error": str(e)[:200],
        }

    # 2-variant AIME sample at temp=0.0
    variant_results = []
    if ping_result["status"] == "OK":
        try:
            ds     = load_dataset(DATASET_NAME)
            row    = ds[AIME_SPLIT][0]
            answer = str(row["original_answer"])
            for variant, col in [("original",      "original_problem"),
                                  ("node_deletion", "node_deletion_problem")]:
                problem_text = row.get(col)
                if not problem_text:
                    continue
                t1     = time.time()
                result = call_azure(deploy_id, problem_text, variant, 0.0, max_tokens)
                elapsed2 = time.time() - t1
                predicted = extract_answer(result["response"] or "")
                correct   = check_answer(predicted, answer) if variant == "original" else None
                variant_results.append({
                    "variant":       variant,
                    "predicted":     predicted,
                    "correct":       correct,
                    "latency_s":     round(elapsed2, 2),
                    "input_tokens":  result["input_tokens"],
                    "output_tokens": result["output_tokens"],
                    "error":         result["error"],
                })
        except Exception as e:
            variant_results.append({"variant": "load_error", "error": str(e)})

    return {
        "model":         model_name,
        "deployment":    deploy_id,
        "max_tokens":    max_tokens,
        "ping":          ping_result,
        "aime_variants": variant_results,
    }


def run_ping():
    models = sorted(MODEL_REGISTRY.keys())
    print(f"Pinging {len(models)} models (connectivity + 2-variant AIME24 sample)...\n")
    print("Pre-loading dataset...")
    load_dataset(DATASET_NAME)
    print()

    results = []
    with ThreadPoolExecutor(max_workers=len(models)) as pool:
        futures = {pool.submit(ping_model, m): m for m in models}
        for future in as_completed(futures):
            m = futures[future]
            try:
                res = future.result()
            except Exception as e:
                res = {"model": m, "ping": {"status": "FAIL", "error": str(e)},
                       "aime_variants": []}
            results.append(res)
            p    = res.get("ping", {})
            icon = "OK" if p.get("status") == "OK" else "FAIL"
            mt   = res.get("max_tokens", "?")
            line = (f"  [{icon:>4}] {res['model']:<18} max_tokens={mt:<6} "
                    f"{p.get('latency_s',0):>5.1f}s ping")
            if p.get("response"):
                line += f"  -> {p['response']}"
            if p.get("error"):
                line += f"  ERR: {p['error'][:80]}"
            print(line)
            for vr in res.get("aime_variants", []):
                cor_str = ""
                if vr.get("variant") == "original":
                    cor_str = "  CORRECT" if vr.get("correct") else "  WRONG"
                err_str = f"  ERR: {vr['error'][:60]}" if vr.get("error") else ""
                print(f"         ↳ [{vr.get('variant','?'):<17}] "
                      f"predicted={str(vr.get('predicted')):<6} "
                      f"in={vr.get('input_tokens',0):>5} out={vr.get('output_tokens',0):>5} "
                      f"{vr.get('latency_s',0):>5.1f}s"
                      f"{cor_str}{err_str}")
            print()

    out_path = OUTPUT_ROOT / ".ping_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "results":   sorted(results, key=lambda r: r.get("model", "")),
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    ok   = sum(1 for r in results if r.get("ping", {}).get("status") == "OK")
    fail = len(results) - ok
    print(f"  {ok}/{len(results)} OK,  {fail} failed")
    print(f"  Saved: {out_path}")


# =============================================================================
# 12. --sanity: QUICK CHECK AT 3 TEMPS (0.0, 0.7, 1.5)
# =============================================================================

def run_sanity(model_name: str) -> bool:
    if model_name not in MODEL_REGISTRY:
        print(f"ERROR: Unknown model '{model_name}'. Use --list.")
        return False

    info       = MODEL_REGISTRY[model_name]
    deploy_id  = info["id"]
    max_tokens = info["max_tokens"]

    print(f"\n{'=' * 70}")
    print(f"SANITY CHECK — {model_name}")
    print(f"  Deployment: {deploy_id}   max_tokens={max_tokens}")
    print(f"{'=' * 70}")
    print("Loading dataset...")
    ds     = load_dataset(DATASET_NAME)
    row    = ds[AIME_SPLIT][0]
    answer = str(row["original_answer"])

    sanity_records = []
    for temp in [0.0, 0.7, 1.5]:
        print(f"\n  Temperature = {temp}")
        for variant, col in [("original",      "original_problem"),
                              ("node_deletion", "node_deletion_problem")]:
            problem_text = row.get(col)
            if not problem_text:
                continue
            t0      = time.time()
            result  = call_azure(deploy_id, problem_text, variant, temp, max_tokens)
            elapsed = time.time() - t0
            predicted = extract_answer(result["response"] or "")
            is_correct = check_answer(predicted, answer) if variant == "original" else None
            if variant == "original":
                status = "CORRECT" if is_correct else "WRONG"
                print(f"    [{variant}]  answer={answer}  predicted={predicted}  [{status}]  "
                      f"in={result['input_tokens']} out={result['output_tokens']}  {elapsed:.1f}s")
            else:
                print(f"    [{variant}]  predicted={predicted}  "
                      f"in={result['input_tokens']} out={result['output_tokens']}  {elapsed:.1f}s")
            if result["error"]:
                print(f"    ERROR: {result['error']}")
            sanity_records.append({
                "model":            model_name,
                "deployment":       deploy_id,
                "split":            AIME_SPLIT,
                "problem_idx":      row.get("problem_number", 0),
                "variant":          variant,
                "temperature":      temp,
                "original_answer":  answer,
                "predicted_answer": predicted,
                "is_correct":       is_correct,
                "full_response":    result["response"],
                "finish_reason":    result["finish_reason"],
                "input_tokens":     result["input_tokens"],
                "output_tokens":    result["output_tokens"],
                "error":            result["error"],
                "latency_s":        round(elapsed, 2),
                "timestamp":        datetime.now(timezone.utc).isoformat(),
            })

    # Save to TEMP_ANALYSIS_AIME24/.sanity/{model}_sanity.json
    sanity_dir  = OUTPUT_ROOT / ".sanity"
    sanity_dir.mkdir(parents=True, exist_ok=True)
    out_path = sanity_dir / f"{model_name}_sanity.json"
    payload = {
        "model":      model_name,
        "deployment": deploy_id,
        "max_tokens": max_tokens,
        "split":      AIME_SPLIT,
        "temps_tested": [0.0, 0.7, 1.5],
        "run_date":   datetime.now(timezone.utc).isoformat(),
        "records":    sanity_records,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n  Saved: {out_path}")
    return True


# =============================================================================
# 13. --all: INDEPENDENT SUBPROCESSES (ALL_PARALLEL at a time)
# =============================================================================

def run_all(concurrency: int, extra_runs: int = 0):
    """
    Launch each model as its own subprocess (ALL_PARALLEL at a time).
    With extra_runs=2, each model is run 3 times total (run1, run2, run3).
    Logs: TEMP_ANALYSIS_AIME24/{folder}[_runN]/run.log
    """
    models    = sorted(MODEL_REGISTRY.keys())
    run_idxs  = list(range(1, extra_runs + 2))  # [1] or [1,2,3] etc.
    # Expand: [(model, run_idx), ...] — interleaved so all run1s go first
    all_jobs  = [(m, r) for r in run_idxs for m in models]

    print(f"Running ALL {len(models)} models × {len(run_idxs)} run(s) "
          f"= {len(all_jobs)} jobs  ({ALL_PARALLEL} in parallel)")
    print(f"  Models:      {', '.join(models)}")
    print(f"  Runs:        {run_idxs}")
    print(f"  Temps:       {TEMP_MIN} → {TEMP_MAX}  ({len(TEMPERATURES)} values)")
    print(f"  Concurrency: {concurrency} per model")
    print()

    script    = str(Path(__file__).resolve())
    running   = {}
    completed = []
    failed    = []
    remaining = list(all_jobs)

    while remaining or running:
        while remaining and len(running) < ALL_PARALLEL:
            model, run_idx = remaining.pop(0)
            base_folder = MODEL_REGISTRY[model]["folder"]
            folder      = base_folder if run_idx == 1 else f"{base_folder}_run{run_idx}"
            log_path    = OUTPUT_ROOT / folder / "run.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            cmd = [
                sys.executable, script,
                "--model",       model,
                "--concurrency", str(concurrency),
                "--run-idx",     str(run_idx),
            ]
            log_file = open(log_path, "w")
            proc     = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
            job_key  = f"{model}:run{run_idx}"
            running[job_key] = (proc, log_file, log_path, model)
            print(f"  Started: {job_key:<28} pid={proc.pid}  log={log_path}")

        done = []
        for job_key, (proc, log_file, log_path, model) in running.items():
            ret = proc.poll()
            if ret is not None:
                log_file.close()
                if ret == 0:
                    completed.append(job_key)
                    print(f"  Done:    {job_key}  (success)")
                else:
                    failed.append(job_key)
                    print(f"  FAILED:  {job_key}  (exit={ret}, see {log_path})")
                done.append(job_key)
        for job_key in done:
            del running[job_key]
        if running:
            time.sleep(5)

    print(f"\n{'=' * 70}")
    total_jobs = len(all_jobs)
    print(f"ALL JOBS COMPLETE")
    print(f"  Succeeded: {len(completed)}/{total_jobs}")
    if failed:
        print(f"  Failed:    {', '.join(failed)}")
    print(f"{'=' * 70}")


# =============================================================================
# 14. CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Temperature sweep AIME24 eval on Azure models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            f"Temperatures: {TEMPERATURES}\n\n"
            "Models:\n  " + "\n  ".join(
                f"{name:<20} deployment={info['id']:<44} max_tokens={info['max_tokens']}"
                for name, info in sorted(MODEL_REGISTRY.items())
            )
        ),
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", "-m", type=str,
                       help="Short model name (use --list to see names)")
    group.add_argument("--all",  action="store_true",
                       help=f"Run all {len(MODEL_REGISTRY)} models as subprocesses "
                            f"({ALL_PARALLEL} in parallel)")
    group.add_argument("--ping", action="store_true",
                       help="Connectivity check + 2-variant AIME24 sample")
    group.add_argument("--list", action="store_true",
                       help="List models and exit")

    parser.add_argument("--sanity", action="store_true",
                        help="Quick check at temps 0.0/0.7/1.5 (requires --model)")
    parser.add_argument("--concurrency", "-c", type=int, default=DEFAULT_CONCURRENCY,
                        help=f"Concurrent API calls per model (default: {DEFAULT_CONCURRENCY})")
    parser.add_argument("--extra-runs", type=int, default=0, metavar="N",
                        help="Run each model N extra times for robustness (e.g. --extra-runs 2 "
                             "→ 3 total runs stored in {folder}/, {folder}_run2/, {folder}_run3/)")
    # Internal flag used by --all subprocesses — not intended for direct use
    parser.add_argument("--run-idx", type=int, default=1,
                        help=argparse.SUPPRESS)

    args = parser.parse_args()

    if args.list:
        print(f"Temperature range: {TEMP_MIN} → {TEMP_MAX}  (step {TEMP_STEP})")
        print(f"{'Name':<20} {'Deployment':<44} {'MaxTok':<8} {'Reasoning'}")
        print("-" * 80)
        for name, info in sorted(MODEL_REGISTRY.items()):
            print(f"{name:<20} {info['id']:<44} {info['max_tokens']:<8} {info['reasoning']}")
        return

    load_env()

    if args.ping:
        run_ping()
    elif args.all:
        run_all(args.concurrency, extra_runs=args.extra_runs)
    elif args.sanity:
        if not args.model:
            print("ERROR: --sanity requires --model")
            sys.exit(1)
        success = run_sanity(args.model)
        sys.exit(0 if success else 1)
    else:
        # Direct --model call: loop over run_idx 1 … 1+extra_runs
        all_ok = True
        for run_idx in range(1, args.extra_runs + 2):
            ok = run_model(args.model, args.concurrency, run_idx=run_idx)
            if not ok:
                all_ok = False
        sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
