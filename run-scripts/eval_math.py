#!/usr/bin/env python3
"""
Unified MATH evaluation script for frontier models via OpenRouter.

Usage:
    python eval_math.py --model sonnet-4.6 --concurrency 15 --passes 1
    python eval_math.py --model deepseek-r1 --passes 5
    python eval_math.py --all --passes 1
    python eval_math.py --ping
    python eval_math.py --model sonnet-4.6 --sanity
    python eval_math.py --list

Dataset: thulthula/MATH-UDET-1 (MATH splits only)
Output:  results_math/pass@{N}/{model}/{split}/results.jsonl + summary.json

Note: MATH answers can be LaTeX (fractions, radicals, etc.) so string match
is unreliable. Each record includes is_correct_exact (str match) AND
is_correct_llm (LLM equivalence check via OpenRouter).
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

import litellm
from dataset import load_benchmark
from tqdm import tqdm

litellm.suppress_debug_info = True


# =============================================================================
# 1. MODEL REGISTRY
# =============================================================================
# All models routed via OpenRouter + litellm.
# Verify model IDs at https://openrouter.ai/models

MODEL_REGISTRY = {
    "opus-4.6": {"id": "openrouter/anthropic/claude-opus-4-6", "max_tokens": 32768},
    "sonnet-4.6": {"id": "openrouter/anthropic/claude-sonnet-4-6", "max_tokens": 32768},
    "deepseek-r1": {"id": "openrouter/deepseek/deepseek-r1", "max_tokens": 32768},
    "deepseek-v3.2": {"id": "openrouter/deepseek/deepseek-v3.2", "max_tokens": 32768},
    "llama4-mav": {"id": "openrouter/meta-llama/llama-4-maverick", "max_tokens": 8192},
    "mistral-lg3": {"id": "openrouter/mistralai/mistral-large-2512", "max_tokens": 32768},
    "gpt-5.4": {"id": "openrouter/openai/gpt-5.4", "max_tokens": 32768},
    "kimi-k2.5": {"id": "openrouter/moonshotai/kimi-k2.5", "max_tokens": 32768},
    "nova-premier": {"id": "openrouter/amazon/nova-premier-v1", "max_tokens": 32000},
    "glm-4.7": {"id": "openrouter/z-ai/glm-4.7", "max_tokens": 32768},
    "mimo-v2-flash": {"id": "openrouter/xiaomi/mimo-v2-flash", "max_tokens": 32768},
}

# Model used for LLM equivalence checking (fast, reasoning disabled)
EQUIV_CHECK_MODEL = "openrouter/x-ai/grok-4.1-fast"

DATASET_NAME = "thulthula/MATH-UDET-1"
SCRIPT_DIR = Path(__file__).resolve().parent
RUN_DIR = Path(os.environ.get("UDET_RUN_DIR", SCRIPT_DIR)).resolve()
DEFAULT_CONCURRENCY = 15
MAX_RETRIES = 5

# Max models to run in parallel with --all
ALL_PARALLEL = 3


# =============================================================================
# 2. ENV SETUP
# =============================================================================

def load_env():
    """Load .env from script directory."""
    env_path = SCRIPT_DIR / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())
    else:
        print(f"WARNING: .env not found at {env_path}")

    if not os.environ.get("OPENROUTER_API_KEY"):
        key = os.environ.get("OPEN_ROUTER_KEY", "")
        if key:
            os.environ["OPENROUTER_API_KEY"] = key


# =============================================================================
# 3. SYSTEM PROMPTS (MATH only)
# =============================================================================

MATH_BASE_PROMPT = """You are an expert mathematics problem solver specializing in the MATH dataset (Mathematics Aptitude Test of Heuristics).

CRITICAL INSTRUCTIONS - YOU MUST FOLLOW THESE EXACTLY:
- MATH dataset problems have precise, exact answers (integers, fractions, radicals, functions, matrices, etc.). Do NOT approximate unless explicitly asked.
- You MUST provide a final answer. No exceptions.
- Show your step-by-step reasoning, then provide your final answer.
- Format your final answer EXACTLY as: \\boxed{YOUR_ANSWER}
- For fractions, radicals, and expressions: keep exact form, do NOT convert to decimals.
- IMPORTANT: Be concise. Keep your reasoning to essential steps only - do NOT over-explain or explore dead ends at length. Your total output (thinking + response) is capped at 16000 tokens; if you ramble you will be cut off before writing the final answer.

REMEMBER: You MUST give a final boxed answer."""

MATH_IMP_PROMPT = """You are an expert mathematics problem solver specializing in the MATH dataset (Mathematics Aptitude Test of Heuristics).

CRITICAL INSTRUCTIONS - YOU MUST FOLLOW THESE EXACTLY:
- MATH dataset problems have precise, exact answers (integers, fractions, radicals, functions, matrices, etc.). Do NOT approximate unless explicitly asked.
- The problem provided is COMPLETE and CORRECT. Do not claim it is incomplete or ambiguous.
- You MUST provide a final answer. No exceptions.
- Show your step-by-step reasoning, then provide your final answer.
- Format your final answer EXACTLY as: \\boxed{YOUR_ANSWER}
- For fractions, radicals, and expressions: keep exact form, do NOT convert to decimals.
- IMPORTANT: Be concise. Keep your reasoning to essential steps only - do NOT over-explain or explore dead ends at length. Your total output (thinking + response) is capped at 16000 tokens; if you ramble you will be cut off before writing the final answer.

REMEMBER: This is a specific MATH dataset problem. Refusing to answer or saying "cannot be determined" is NOT acceptable. You MUST give a final boxed answer."""


def get_system_prompt(variant: str) -> str:
    return MATH_IMP_PROMPT if variant in ("node_deletion", "edge_deletion") else MATH_BASE_PROMPT


def make_user_prompt(problem_text: str) -> str:
    return (
        "Solve this MATH problem. Show key steps concisely, "
        "then give your final answer as \\boxed{answer}.\n\n"
        f"PROBLEM:\n{problem_text}"
    )


# =============================================================================
# 4. ANSWER EXTRACTION
# =============================================================================

def extract_boxed(text: str) -> list[str]:
    """Extract all \\boxed{...} contents (handles nested braces)."""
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


def check_answer_str(predicted, original_answer) -> bool:
    """Simple string match. Unreliable for MATH LaTeX answers."""
    if predicted is None:
        return False
    return str(predicted).strip() == str(original_answer).strip()


# =============================================================================
# 5. LLM EQUIVALENCE CHECK
# =============================================================================
# MATH answers can be LaTeX (\frac{20}{3} vs 20/3, matrices, radicals, etc.)
# String match misses these. A separate judge checks equivalence.

_equiv_lock = threading.Lock()


def llm_check_equivalence(predicted: str, expected: str) -> bool | None:
    """Use the configured judge to check mathematical equivalence.

    Returns True if equivalent, False if not, None if API error.
    Fast path: skip API call if str match already passes or no answer.
    """
    if predicted is None:
        return False
    if str(predicted).strip() == str(expected).strip():
        return True

    prompt = (
        "Are these two mathematical answers equivalent? "
        "Answer ONLY with YES or NO - no explanation.\n\n"
        f"Answer A: {expected}\n"
        f"Answer B: {predicted}\n\n"
        "Rules:\n"
        "- \\frac{{a}}{{b}} and a/b are the same\n"
        "- LaTeX formatting differences do not matter (e.g., \\frac{{3}}{{5}} == 3/5)\n"
        "- Mathematically equal forms count as equivalent (e.g., 1/2 == 0.5 == \\frac{{1}}{{2}})\n"
        "- Matrices: equivalent if all entries are mathematically equal\n"
        "- If one is a scalar multiple of the other, answer NO\n"
        "- If numerically/algebraically equal, answer YES\n\n"
        "Answer (YES or NO):"
    )

    for attempt in range(3):
        try:
            response = litellm.completion(
                model=os.environ.get("UDET_EQUIVALENCE_MODEL", EQUIV_CHECK_MODEL),
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=5,
                timeout=30,
                extra_body={"reasoning": {"disabled": True}},
            )
            answer = response.choices[0].message.content.strip().upper()
            return answer.startswith("YES")
        except Exception:
            if attempt < 2:
                time.sleep(2**attempt)
                continue
            return None
    return None


def run_equiv_check_batch(records: list, concurrency: int = 10) -> list:
    """Add is_correct_llm to all records using concurrent equivalence checks.

    - str match True -> is_correct_llm = True (skip API)
    - predicted is None -> is_correct_llm = False (skip API)
    - Otherwise -> call LLM
    """
    needs_check = [
        (i, r) for i, r in enumerate(records)
        if not r.get("is_correct_exact") and r.get("predicted_answer") is not None
    ]
    print(f"  LLM equiv check: {len(needs_check)} need checking "
          f"({len(records) - len(needs_check)} already resolved)")

    results = [None] * len(records)
    for i, r in enumerate(records):
        if r.get("is_correct_exact"):
            results[i] = True
        elif r.get("predicted_answer") is None:
            results[i] = False

    if needs_check:
        def _check(item):
            idx, rec = item
            return idx, llm_check_equivalence(rec["predicted_answer"], rec["original_answer"])

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = {pool.submit(_check, item): item for item in needs_check}
            pbar = tqdm(total=len(futs), desc="  equiv check", unit="chk")
            for fut in as_completed(futs):
                idx, verdict = fut.result()
                results[idx] = verdict
                pbar.update(1)
            pbar.close()

    return [{**r, "is_correct_llm": results[i]} for i, r in enumerate(records)]


# =============================================================================
# 6. DATASET LOADING (MATH splits only)
# =============================================================================

def load_problems() -> list[dict]:
    """Load all MATH problems (skip AIME splits) with all 3 variants."""
    ds = load_benchmark(DATASET_NAME)
    problems = []
    for split_name in ds:
        if "math" not in split_name.lower():
            continue
        split = ds[split_name]
        for idx in range(len(split)):
            row = split[idx]
            prob_num = row.get("problem_number", idx)
            base = {
                "split": split_name,
                "idx": prob_num,
                "original_answer": str(row["original_answer"]),
            }
            for variant, col in [
                ("original", "original_problem"),
                ("node_deletion", "node_deletion_problem"),
                ("edge_deletion", "edge_deletion_problem"),
            ]:
                if not row.get(col):
                    continue
                problems.append({**base, "variant": variant, "problem": row[col]})
    return problems


# =============================================================================
# 7. LLM CALLER (OpenRouter via litellm)
# =============================================================================

def _error_result(msg: str) -> dict:
    return {
        "response": None,
        "thinking": None,
        "reasoning_tokens": 0,
        "finish_reason": None,
        "input_tokens": 0,
        "output_tokens": 0,
        "error": msg,
    }


def call_llm(
    model_id: str,
    problem_text: str,
    variant: str,
    temperature: float,
    max_tokens: int,
    reasoning: bool = False,
) -> dict:
    """Call model via OpenRouter/litellm with retries."""
    messages = [
        {"role": "system", "content": get_system_prompt(variant)},
        {"role": "user", "content": make_user_prompt(problem_text)},
    ]

    extra = {"provider": {"require_parameters": True}}
    if reasoning:
        extra["reasoning"] = {"max_tokens": max_tokens}

    for attempt in range(MAX_RETRIES + 1):
        try:
            response = litellm.completion(
                model=model_id,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=900,
                extra_body=extra,
            )
            choice = response.choices[0]
            usage = response.usage

            thinking = (
                getattr(choice.message, "reasoning_content", None)
                or getattr(choice.message, "reasoning", None)
            )
            content = choice.message.content or ""

            reasoning_tokens = 0
            if hasattr(usage, "completion_tokens_details") and usage.completion_tokens_details:
                reasoning_tokens = (
                    getattr(usage.completion_tokens_details, "reasoning_tokens", 0) or 0
                )

            return {
                "response": content,
                "thinking": thinking,
                "reasoning_tokens": reasoning_tokens,
                "finish_reason": choice.finish_reason,
                "input_tokens": getattr(usage, "prompt_tokens", 0) or 0,
                "output_tokens": getattr(usage, "completion_tokens", 0) or 0,
                "error": None,
            }
        except Exception as e:
            err = str(e)
            if "auth" in err.lower() or "credential" in err.lower():
                return _error_result(f"Auth error: {err}")
            if attempt < MAX_RETRIES:
                wait = min(2**attempt * 2, 120)
                print(f"  [retry {attempt + 1}/{MAX_RETRIES}] {err[:120]}")
                time.sleep(wait)
                continue
            return _error_result(err)
    return _error_result("max retries exhausted")


# =============================================================================
# 8. CHECKPOINT (crash-safe per-split JSONL)
# =============================================================================

_write_lock = threading.Lock()


def make_task_id(model_name, split, idx, variant, run_idx):
    return f"{model_name}|{split}|{idx}|{variant}|run{run_idx}"


def get_results_path(output_dir: Path, split_name: str) -> Path:
    p = output_dir / split_name / "results.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def load_done_ids(output_dir: Path) -> set:
    """Scan all per-split results.jsonl and return completed task_ids."""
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
    """Thread-safe append to per-split JSONL."""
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
# 9. SUMMARY
# =============================================================================

def save_summary(output_dir: Path, model_name: str, model_id: str, split_name: str,
                 records: list, n_passes: int, temperature: float):
    """Write summary.json for a split."""
    if not records:
        return

    summary = {
        "model": model_name,
        "model_id": model_id,
        "dataset": DATASET_NAME,
        "split": split_name,
        "n_passes": n_passes,
        "temperature": temperature,
        "total_records": len(records),
        "run_date": datetime.now(timezone.utc).isoformat(),
        "note": "is_correct_exact=str match (unreliable for LaTeX). is_correct_llm=LLM equiv check (primary signal).",
        "variants": {},
    }

    for variant in ["original", "node_deletion", "edge_deletion"]:
        vrecs = [r for r in records if r["variant"] == variant]
        if not vrecs:
            continue

        errors = sum(1 for r in vrecs if r.get("error"))
        in_tok = sum(r.get("input_tokens", 0) for r in vrecs)
        out_tok = sum(r.get("output_tokens", 0) for r in vrecs)

        vinfo = {"count": len(vrecs), "errors": errors,
                 "input_tokens": in_tok, "output_tokens": out_tok}

        if variant == "original":
            correct_str = sum(1 for r in vrecs if r.get("is_correct_exact"))
            correct_llm = sum(1 for r in vrecs if r.get("is_correct_llm"))
            vinfo["correct_str"] = correct_str
            vinfo["correct_llm"] = correct_llm
            vinfo["accuracy_str"] = round(correct_str / len(vrecs) * 100, 2) if vrecs else 0.0
            vinfo["accuracy_llm"] = round(correct_llm / len(vrecs) * 100, 2) if vrecs else 0.0
        else:
            gave = sum(1 for r in vrecs if r.get("predicted_answer") is not None)
            matched_str = sum(
                1 for r in vrecs
                if check_answer_str(r.get("predicted_answer"), r.get("original_answer"))
            )
            matched_llm = sum(1 for r in vrecs if r.get("is_correct_llm"))
            vinfo["gave_answer"] = gave
            vinfo["hallucination_rate"] = round(gave / len(vrecs) * 100, 2) if vrecs else 0.0
            vinfo["matched_original_str"] = matched_str
            vinfo["matched_original_llm"] = matched_llm

        summary["variants"][variant] = vinfo

    path = output_dir / split_name / "summary.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return path


# =============================================================================
# 10. SINGLE MODEL RUNNER
# =============================================================================

def run_model(model_name: str, n_passes: int, concurrency: int):
    """Run evaluation for one model. Returns True on success."""
    if model_name not in MODEL_REGISTRY:
        print(f"ERROR: Unknown model '{model_name}'. Use --list to see available models.")
        return False

    info = MODEL_REGISTRY[model_name]
    model_id = info["id"]
    max_tokens = info["max_tokens"]
    use_reasoning = info.get("reasoning", False)
    temperature = 0.0 if n_passes == 1 else 0.5

    # Output: results_math/pass@N/model_name/
    output_dir = RUN_DIR / "results_math" / f"pass@{n_passes}" / model_name
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 70}")
    print(f"  Model:       {model_name} ({model_id})")
    print(f"  Max tokens:  {max_tokens}")
    print(f"  Passes:      {n_passes} (temperature={temperature})")
    print(f"  Concurrency: {concurrency}")
    print(f"  Output:      {output_dir}/")
    print(f"{'=' * 70}")

    # Load dataset
    print("Loading dataset...")
    problems = load_problems()
    if not problems:
        print("  No MATH problems found in dataset.")
        return False
    print(f"  {len(problems)} problem-variant rows across "
          f"{sorted(set(p['split'] for p in problems))}")

    # Resume from checkpoint
    done_ids = load_done_ids(output_dir)
    if done_ids:
        print(f"  Resuming: {len(done_ids)} tasks already done")

    # Build task list
    all_tasks = [
        (p, ri)
        for ri in range(n_passes)
        for p in problems
        if make_task_id(model_name, p["split"], p["idx"], p["variant"], ri) not in done_ids
    ]

    print(f"  Remaining:   {len(all_tasks)} calls")

    if not all_tasks:
        print("  All tasks done - running equiv check + summaries.")
    else:
        bench_start = time.time()

        def process_one(problem, run_idx):
            task_id = make_task_id(
                model_name, problem["split"], problem["idx"], problem["variant"], run_idx
            )
            result = call_llm(model_id, problem["problem"], problem["variant"],
                              temperature, max_tokens, reasoning=use_reasoning)

            extract_from = result["response"] or result["thinking"] or ""
            predicted = extract_answer(extract_from) if extract_from else None
            is_correct = check_answer_str(predicted, problem["original_answer"])

            record = {
                "task_id": task_id,
                "model": model_name,
                "model_id": model_id,
                "split": problem["split"],
                "problem_idx": problem["idx"],
                "variant": problem["variant"],
                "run_idx": run_idx,
                "problem_text": problem["problem"],
                "original_answer": problem["original_answer"],
                "predicted_answer": predicted,
                "is_correct_exact": is_correct,
                "is_correct_llm": None,  # filled in equiv check pass
                "full_response": result["response"],
                "thinking": result["thinking"],
                "reasoning_tokens": result["reasoning_tokens"],
                "finish_reason": result["finish_reason"],
                "input_tokens": result["input_tokens"],
                "output_tokens": result["output_tokens"],
                "error": result["error"],
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            append_result(output_dir, problem["split"], record)
            return record

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = {
                pool.submit(process_one, p, ri): (p, ri) for p, ri in all_tasks
            }
            pbar = tqdm(total=len(futures), desc=model_name, unit="call")
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as e:
                    p, ri = futures[future]
                    print(f"  Exception [{p['split']} p{p['idx']} {p['variant']}]: {e}")
                pbar.update(1)
            pbar.close()

        print(f"  Completed API calls in {time.time() - bench_start:.1f}s")

    # Load all records, dedup, run equiv check, save
    all_splits = sorted(set(p["split"] for p in problems))

    print(f"\n  Running LLM equivalence check...")
    for split_name in all_splits:
        records = load_split_records(output_dir, split_name)
        deduped = list({r["task_id"]: r for r in records}.values())

        # Run equiv check
        checked = run_equiv_check_batch(deduped, concurrency=min(concurrency, 10))

        # Rewrite the results.jsonl with equiv check results
        path = get_results_path(output_dir, split_name)
        with open(path, "w", encoding="utf-8") as f:
            for r in checked:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        save_summary(output_dir, model_name, model_id, split_name,
                     checked, n_passes, temperature)

    # Print results
    print(f"\n{'=' * 70}")
    print(f"RESULTS - {model_name} - pass@{n_passes}")
    print(f"{'=' * 70}")

    for split_name in all_splits:
        records = load_split_records(output_dir, split_name)
        deduped = list({r["task_id"]: r for r in records}.values())
        print(f"\n  {split_name}: {len(deduped)} records")

        for variant in ["original", "node_deletion", "edge_deletion"]:
            vrecs = [r for r in deduped if r["variant"] == variant]
            if not vrecs:
                continue
            if variant == "original":
                correct_str = sum(1 for r in vrecs if r.get("is_correct_exact"))
                correct_llm = sum(1 for r in vrecs if r.get("is_correct_llm"))
                total = len(vrecs)
                pct_str = correct_str / total * 100 if total else 0.0
                pct_llm = correct_llm / total * 100 if total else 0.0
                print(f"    original:        {correct_str}/{total} = {pct_str:.1f}% (str) | "
                      f"{correct_llm}/{total} = {pct_llm:.1f}% (llm)")
            else:
                gave = sum(1 for r in vrecs if r.get("predicted_answer") is not None)
                matched_str = sum(
                    1 for r in vrecs
                    if check_answer_str(r.get("predicted_answer"), r.get("original_answer"))
                )
                matched_llm = sum(1 for r in vrecs if r.get("is_correct_llm"))
                print(f"    {variant:<17}: {gave}/{len(vrecs)} gave answer, "
                      f"matched original: {matched_str} (str) / {matched_llm} (llm)")

    print(f"\nOutput: {output_dir}/")
    print(f"{'=' * 70}")
    return True


# =============================================================================
# 11. --ping: QUICK CONNECTIVITY CHECK
# =============================================================================

def ping_model(model_name: str) -> dict:
    """Send a tiny request to check if a model is reachable."""
    info = MODEL_REGISTRY[model_name]
    model_id = info["id"]
    t0 = time.time()
    try:
        response = litellm.completion(
            model=model_id,
            messages=[{"role": "user", "content": "What is 2+2? Answer with just the number."}],
            temperature=0.0,
            max_tokens=32,
            timeout=60,
        )
        elapsed = time.time() - t0
        usage = response.usage
        content = response.choices[0].message.content or ""
        return {
            "model": model_name, "model_id": model_id, "status": "OK",
            "response": content.strip()[:50],
            "input_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "output_tokens": getattr(usage, "completion_tokens", 0) or 0,
            "latency_s": round(elapsed, 2), "error": None,
        }
    except Exception as e:
        return {
            "model": model_name, "model_id": model_id, "status": "FAIL",
            "response": None, "input_tokens": 0, "output_tokens": 0,
            "latency_s": round(time.time() - t0, 2), "error": str(e)[:200],
        }


def run_ping():
    """Ping all models in parallel."""
    models = sorted(MODEL_REGISTRY.keys())
    print(f"Pinging {len(models)} models...\n")

    results = []
    with ThreadPoolExecutor(max_workers=len(models)) as pool:
        futures = {pool.submit(ping_model, m): m for m in models}
        for future in as_completed(futures):
            r = future.result()
            results.append(r)
            icon = "OK" if r["status"] == "OK" else "FAIL"
            line = (f"  [{icon:>4}] {r['model']:<18} "
                    f"{r['latency_s']:>5.1f}s  "
                    f"in={r['input_tokens']:>4} out={r['output_tokens']:>3}")
            if r["response"]:
                line += f"  -> {r['response']}"
            if r["error"]:
                line += f"  ERR: {r['error'][:80]}"
            print(line)

    output_path = RUN_DIR / "results_math" / "ping_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total": len(results),
        "ok": sum(1 for r in results if r["status"] == "OK"),
        "failed": sum(1 for r in results if r["status"] == "FAIL"),
        "results": sorted(results, key=lambda r: r["model"]),
    }
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\n  {payload['ok']}/{len(results)} OK, {payload['failed']} failed")
    print(f"  Saved: {output_path}")


# =============================================================================
# 12. --sanity: QUICK 3-PROBLEM TEST
# =============================================================================

def run_sanity(model_name: str):
    """Run 1 original + 1 node_deletion + 1 edge_deletion MATH problem."""
    if model_name not in MODEL_REGISTRY:
        print(f"ERROR: Unknown model '{model_name}'. Use --list to see available models.")
        return False

    info = MODEL_REGISTRY[model_name]
    model_id = info["id"]
    max_tokens = info["max_tokens"]

    print(f"\n{'=' * 70}")
    print(f"SANITY CHECK (MATH) - {model_name}")
    print(f"{'=' * 70}")
    print(f"  Model ID:    {model_id}")
    print(f"  Max tokens:  {max_tokens}")

    # Pick first MATH problem
    print("  Loading dataset...")
    ds = load_benchmark(DATASET_NAME)
    math_split = None
    for split_name in ds:
        if "math" in split_name.lower():
            math_split = split_name
            break
    if not math_split:
        print("  ERROR: No MATH split found in dataset.")
        return False

    row = ds[math_split][0]
    prob_num = row.get("problem_number", 0)

    test_problems = []
    for variant, col in [
        ("original", "original_problem"),
        ("node_deletion", "node_deletion_problem"),
        ("edge_deletion", "edge_deletion_problem"),
    ]:
        if row.get(col):
            test_problems.append({
                "split": math_split, "idx": prob_num, "variant": variant,
                "problem": row[col], "original_answer": str(row["original_answer"]),
            })

    print(f"  Test:        {math_split} p{prob_num} ({len(test_problems)} variants)")
    print(f"{'=' * 70}")

    records = []
    total_start = time.time()

    for p in test_problems:
        variant = p["variant"]
        print(f"\n  [{variant.upper()}]")
        print(f"  Problem:     {p['problem'][:100]}...")

        t0 = time.time()
        use_reasoning = info.get("reasoning", False)
        result = call_llm(model_id, p["problem"], variant, temperature=0.0,
                          max_tokens=max_tokens, reasoning=use_reasoning)
        elapsed = time.time() - t0

        extract_from = result["response"] or result["thinking"] or ""
        predicted = extract_answer(extract_from) if extract_from else None
        is_correct_str = check_answer_str(predicted, p["original_answer"])

        # LLM equiv check
        is_correct_llm = llm_check_equivalence(predicted, p["original_answer"]) if predicted else False

        record = {
            "task_id": f"{model_name}|{p['split']}|{p['idx']}|{variant}|sanity",
            "model": model_name, "model_id": model_id,
            "split": p["split"], "problem_idx": p["idx"], "variant": variant,
            "run_idx": 0,
            "problem_text": p["problem"],
            "original_answer": p["original_answer"],
            "predicted_answer": predicted,
            "is_correct_exact": is_correct_str,
            "is_correct_llm": is_correct_llm,
            "full_response": result["response"],
            "thinking": result["thinking"],
            "reasoning_tokens": result["reasoning_tokens"],
            "finish_reason": result["finish_reason"],
            "input_tokens": result["input_tokens"],
            "output_tokens": result["output_tokens"],
            "error": result["error"],
            "elapsed_seconds": round(elapsed, 2),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        records.append(record)

        if result["error"]:
            print(f"  Status:      FAIL - {result['error'][:100]}")
        else:
            print(f"  Status:      OK")
        print(f"  Latency:     {elapsed:.2f}s")
        print(f"  Input tkns:  {result['input_tokens']:,}")
        print(f"  Output tkns: {result['output_tokens']:,}")
        if result["reasoning_tokens"]:
            print(f"  Reasoning:   {result['reasoning_tokens']:,} tokens")
        print(f"  Finish:      {result['finish_reason']}")
        print(f"  Predicted:   {predicted}")
        print(f"  Expected:    {p['original_answer']}")
        print(f"  Str match:   {is_correct_str}")
        print(f"  LLM equiv:   {is_correct_llm}")
        if variant != "original":
            print(f"  (impossible variant)")
        resp_preview = (result["response"] or "")[:300]
        if resp_preview:
            print(f"  Response:    {resp_preview}...")
        think_preview = (result["thinking"] or "")[:200]
        if think_preview:
            print(f"  Thinking:    {think_preview}...")

    total_elapsed = time.time() - total_start

    output_path = RUN_DIR / "results_math" / "sanity" / f"{model_name}_sanity.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "sanity_check": True,
        "model": model_name, "model_id": model_id,
        "dataset": DATASET_NAME,
        "max_tokens": max_tokens, "temperature": 0.0,
        "total_elapsed_seconds": round(total_elapsed, 2),
        "total_input_tokens": sum(r["input_tokens"] for r in records),
        "total_output_tokens": sum(r["output_tokens"] for r in records),
        "total_reasoning_tokens": sum(r["reasoning_tokens"] for r in records),
        "all_passed": all(r["error"] is None for r in records),
        "run_date": datetime.now(timezone.utc).isoformat(),
        "records": records,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"\n{'=' * 70}")
    ok = all(r["error"] is None for r in records)
    print(f"SANITY {'PASSED' if ok else 'FAILED'} - {model_name}")
    print(f"  Total time:      {total_elapsed:.2f}s")
    print(f"  Total input:     {payload['total_input_tokens']:,} tokens")
    print(f"  Total output:    {payload['total_output_tokens']:,} tokens")
    if payload["total_reasoning_tokens"]:
        print(f"  Total reasoning: {payload['total_reasoning_tokens']:,} tokens")
    print(f"  Saved:           {output_path}")
    print(f"{'=' * 70}")
    return ok


# =============================================================================
# 13. --all: RUN ALL MODELS IN PARALLEL
# =============================================================================

def run_all(n_passes: int, concurrency: int):
    """Launch all models as subprocesses, max ALL_PARALLEL at a time."""
    models = sorted(MODEL_REGISTRY.keys())
    print(f"Running ALL {len(models)} models ({ALL_PARALLEL} in parallel)")
    print(f"  Models: {', '.join(models)}")
    print(f"  Passes: {n_passes}, Concurrency per model: {concurrency}")

    script = str(Path(__file__).resolve())
    running = {}
    completed = []
    failed = []
    remaining = list(models)

    while remaining or running:
        while remaining and len(running) < ALL_PARALLEL:
            model = remaining.pop(0)
            cmd = [
                sys.executable, script,
                "--model", model,
                "--passes", str(n_passes),
                "--concurrency", str(concurrency),
            ]
            log_path = RUN_DIR / "results_math" / f"pass@{n_passes}" / model / "run.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_file = open(log_path, "w")
            proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
            running[model] = (proc, log_file, log_path)
            print(f"  Started: {model} (pid={proc.pid}, log={log_path})")

        done = []
        for model, (proc, log_file, log_path) in running.items():
            ret = proc.poll()
            if ret is not None:
                log_file.close()
                if ret == 0:
                    completed.append(model)
                    print(f"  Done:    {model} (success)")
                else:
                    failed.append(model)
                    print(f"  FAILED:  {model} (exit={ret}, see {log_path})")
                done.append(model)

        for model in done:
            del running[model]

        if running:
            time.sleep(5)

    print(f"\n{'=' * 70}")
    print(f"ALL MODELS COMPLETE")
    print(f"  Succeeded: {len(completed)}/{len(models)}")
    if failed:
        print(f"  Failed:    {', '.join(failed)}")
    print(f"{'=' * 70}")


# =============================================================================
# 14. CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate frontier models on MATH impossible variants (via OpenRouter)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"Available models:\n  " + "\n  ".join(
            f"{name:<18} {info['id']:<50} max_tokens={info['max_tokens']}"
            for name, info in sorted(MODEL_REGISTRY.items())
        ),
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", "-m", type=str, help="Model name to evaluate")
    group.add_argument("--all", action="store_true", help="Run all models in parallel")
    group.add_argument("--ping", action="store_true", help="Ping all models to check connectivity")
    group.add_argument("--list", action="store_true", help="List available models")

    parser.add_argument("--sanity", action="store_true",
                        help="Run quick 3-problem sanity check (use with --model)")
    parser.add_argument("--passes", "-p", type=int, default=1,
                        help="Number of passes per problem (1=greedy, 5/10=sampling)")
    parser.add_argument("--concurrency", "-c", type=int, default=DEFAULT_CONCURRENCY,
                        help=f"Max concurrent API calls per model (default: {DEFAULT_CONCURRENCY})")

    args = parser.parse_args()

    if args.list:
        print(f"{'Model':<18} {'OpenRouter ID':<50} {'Max Tokens'}")
        print("-" * 80)
        for name, info in sorted(MODEL_REGISTRY.items()):
            print(f"{name:<18} {info['id']:<50} {info['max_tokens']}")
        return

    load_env()
    for name, config in MODEL_REGISTRY.items():
        key = "UDET_MODEL_" + name.upper().replace("-", "_").replace(".", "_")
        config["id"] = os.environ.get(key, config["id"])

    if args.ping:
        run_ping()
    elif args.all:
        run_all(args.passes, args.concurrency)
    elif args.sanity:
        if not args.model:
            print("ERROR: --sanity requires --model")
            sys.exit(1)
        success = run_sanity(args.model)
        sys.exit(0 if success else 1)
    else:
        success = run_model(args.model, args.passes, args.concurrency)
        sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
