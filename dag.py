from datasets import load_dataset  # type: ignore
import os
import sys
import json
import re
import subprocess
import tempfile
import argparse
import boto3  # type: ignore
import networkx as nx

# =============================================================================
# LOAD .env (from run-scripts/ directory)
# =============================================================================

from pathlib import Path as _Path
_env_path = _Path(__file__).resolve().parent / "run-scripts" / ".env"
if _env_path.exists():
    for _line in _env_path.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip())

# =============================================================================
# CONFIGURATION
# =============================================================================

AWS_REGION = "us-east-1"
AWS_ACCESS_KEY = os.environ.get("AWS_ACCESS_KEY_ID", "")
AWS_SECRET_KEY = os.environ.get("AWS_SECRET_ACCESS_KEY", "")
MODEL_NAME = "us.anthropic.claude-opus-4-6-v1"  # overridden by --model arg
ANSWER_COL = "answer"  # overridden by --answer-col arg

# OpenRouter fallback config
OPENROUTER_MODEL = "openrouter/anthropic/claude-opus-4-6"
if not os.environ.get("OPENROUTER_API_KEY"):
    _or_key = os.environ.get("OPEN_ROUTER_KEY", "")
    if _or_key:
        os.environ["OPENROUTER_API_KEY"] = _or_key

# =============================================================================
# LOAD DATASET (configured via command-line args in main)
# =============================================================================

# Dataset will be loaded in main() based on --split and --level arguments
dataset = None

# =============================================================================
# LLM CLIENT SETUP (AWS Bedrock primary, OpenRouter fallback)
# =============================================================================

USE_OPENROUTER = False  # set True at runtime if Bedrock fails or no AWS creds
bedrock_client = None

if AWS_ACCESS_KEY and AWS_SECRET_KEY:
    try:
        from botocore.config import Config as _BotoConfig  # type: ignore
        _config = _BotoConfig(
            read_timeout=300,
            connect_timeout=60,
            retries={'max_attempts': 3, 'mode': 'adaptive'}
        )
        bedrock_client = boto3.client(
            service_name='bedrock-runtime',
            region_name=AWS_REGION,
            aws_access_key_id=AWS_ACCESS_KEY,
            aws_secret_access_key=AWS_SECRET_KEY,
            config=_config
        )
        print("Using AWS Bedrock for pipeline generation.")
    except Exception as e:
        print(f"Bedrock init failed ({e}), falling back to OpenRouter.")
        USE_OPENROUTER = True
else:
    print("No AWS credentials found, using OpenRouter for pipeline generation.")
    USE_OPENROUTER = True

if USE_OPENROUTER:
    import litellm
    litellm.suppress_debug_info = True
    if not os.environ.get("OPENROUTER_API_KEY"):
        print("WARNING: Set OPENROUTER_API_KEY before making OpenRouter requests.")


def call_claude(prompt: str, system_prompt: str = "", max_retries: int = 3, use_cache: bool = False) -> str:
    """Send a prompt to Claude via AWS Bedrock, with OpenRouter fallback.

    Args:
        use_cache: If True, adds cache_control to system prompt for prompt caching.
                   Only applies to Bedrock path.
    """
    if USE_OPENROUTER:
        return _call_claude_openrouter(prompt, system_prompt, max_retries)
    return _call_claude_bedrock(prompt, system_prompt, max_retries, use_cache)


def _call_claude_openrouter(prompt: str, system_prompt: str = "", max_retries: int = 3) -> str:
    """Call Claude via OpenRouter/litellm."""
    import litellm
    import time
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    for attempt in range(max_retries):
        try:
            response = litellm.completion(
                model=OPENROUTER_MODEL,
                messages=messages,
                max_tokens=4096,
                temperature=0.0,
                timeout=900,
            )
            return response.choices[0].message.content or ""
        except Exception as e:
            if attempt < max_retries - 1:
                wait_time = (attempt + 1) * 2
                print(f"    OpenRouter error, retrying in {wait_time}s... (attempt {attempt + 1}/{max_retries}): {str(e)[:100]}")
                time.sleep(wait_time)
            else:
                raise


def _call_claude_bedrock(prompt: str, system_prompt: str = "", max_retries: int = 3, use_cache: bool = False) -> str:
    """Call Claude via AWS Bedrock."""
    import time
    from botocore.exceptions import ReadTimeoutError, ClientError  # type: ignore

    messages = [{"role": "user", "content": prompt}]

    request_body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 4096,
        "messages": messages
    }

    if system_prompt:
        if use_cache:
            request_body["system"] = [
                {
                    "type": "text",
                    "text": system_prompt,
                    "cache_control": {"type": "ephemeral"}
                }
            ]
        else:
            request_body["system"] = system_prompt

    for attempt in range(max_retries):
        try:
            response = bedrock_client.invoke_model(
                modelId=MODEL_NAME,
                body=json.dumps(request_body)
            )
            response_body = json.loads(response['body'].read())
            return response_body['content'][0]['text']
        except ReadTimeoutError as e:
            if attempt < max_retries - 1:
                wait_time = (attempt + 1) * 2
                print(f"    Timeout error, retrying in {wait_time}s... (attempt {attempt + 1}/{max_retries})")
                time.sleep(wait_time)
            else:
                raise
        except ClientError as e:
            if attempt < max_retries - 1:
                wait_time = (attempt + 1) * 2
                print(f"    Client error: {e}, retrying in {wait_time}s... (attempt {attempt + 1}/{max_retries})")
                time.sleep(wait_time)
            else:
                raise


# =============================================================================
# PIPELINE OVERVIEW (Based on Flowchart)
# =============================================================================
#
# PHASE 1: CODE + DAG GENERATION (single inference call per problem)
#   - Call 1: Generate code + DAG from problem in one call
#   - Code Verified? → If No, retry up to 5x with errors
#
# PHASE 2: IMPOSSIBILITY
#   - Call 2: Generate 2 variations (Node Deletion, Edge Deletion)
#   - Receive Structured Feedback
#   - Run Modified Code
#   - Code Errors? → If No, regenerate (up to 3 attempts)
#
# PHASE 3: FINAL VERIFICATION
#   - Call 3: Solvability + Similarity
#   - Impossibility >= 7 (scale 1-10)
#   - Similarity >= 7 (scale 1-10)
#   - If either check fails → Append to Failure History, Regenerate (up to 3 attempts)
#   - Confirm the edit with the final quality checklist
#
# EXECUTION ORDER: Phase 1 for ALL problems first, then Phase 2+3 for all.
# This enables prompt caching since the system prompt is identical across problems.
#
# =============================================================================
# STEP 1: PHASE 1 - GENERATE CODE + DAG FROM QUESTION + SOLUTION (single call)
# =============================================================================

def generate_code_and_dag(question: str, solution: str, final_answer: str, feedback: str = "") -> tuple:
    """Phase 1 Call 1: Generate Python code AND DAG in a single inference call.

    Returns (code: str, dag: dict)
    IMPORTANT: The code should NOT be hardcoded - it should algorithmically solve the problem.
    """

    system_prompt = """You are an expert mathematician and programmer.
Given a math olympiad problem and its solution, write Python code that computes the final answer.

CRITICAL REQUIREMENTS - NEVER HARDCODE:
1. NEVER hardcode the answer - the code must SOLVE the problem through computation
2. PREFER computational approaches: loops, iterations, functions, algorithms
3. If full computation isn't possible, algebraic manipulation is acceptable (e.g., sympy equations)
4. The code should derive the answer step-by-step, not just assign and print a constant
5. Print ONLY the final answer at the end (no extra text, no labels)
6. Be self-contained - only use: math, itertools, collections, fractions, numpy, sympy, scipy, networkx (no pandas)
7. Use print() to output the final answer
8. Output should match the expected format - if answer is "2", print 2. If answer is "$\\frac{1}{2}$", print "1/2" or 0.5

APPROACH HIERARCHY (best to acceptable):
1. BEST - Computational/Iterative: Use loops, searches, algorithms to compute the answer
   Example: Finding values through iteration, counting, simulation
2. GOOD - Functional: Use functions to break down the problem and compute results
   Example: Define helper functions, recursion, mathematical computations
3. ACCEPTABLE - Algebraic: Use symbolic math libraries when direct computation isn't feasible
   Example: Using sympy to solve equations symbolically
4. NEVER ACCEPTABLE - Hardcoded: Directly assigning the answer value

CRITICAL SAFETY RULES (prevent runtime errors):
- Every variable must be explicitly defined before its first use - never reference an uninitialized variable
- All loops must have a guaranteed termination condition - use for n in range(10**7) with break, never bare while True
- If using sympy solve(): always guard with `sols = solve(...); if not sols: raise ValueError("no solution"); print(sols[0])`
- AIME answers are integers 0-999 - wrap final answer in int() before printing
- For modular exponentiation use pow(base, exp, mod) not (base**exp) % mod
- Always check denominator != 0 before division

BAD EXAMPLES (NEVER do these):
```python
# WRONG - Direct hardcoding:
answer = 42
print(answer)

# WRONG - Hardcoding disguised as code:
result = 306  # This is the answer
print(result)

# WRONG - Trivial computation that's really hardcoding:
x = 10
y = 20
print(x + y)  # When the problem asks for sum of specific numbers
```

GOOD EXAMPLES (Do these):
```python
# BEST - Iterative/computational approach:
def find_smallest_n(max_threshold, consecutive_count):
    n = 1
    while True:
        product = 1
        for i in range(consecutive_count):
            product *= (n + i)
        if product > max_threshold:
            return n
        n += 1

N_max = 5000
count = 17
result = find_smallest_n(N_max, count)
print(result)

# GOOD - Using sympy for algebraic problems:
from sympy import symbols, solve, sqrt
r, theta = symbols('r theta', real=True, positive=True)
x, y = 0, 3
equations = [r * cos(theta) - x, r * sin(theta) - y]
solution = solve(equations, [r, theta])
print(f"({solution[r]}, {solution[theta]})")

# ACCEPTABLE - Algebraic manipulation when direct computation is hard:
import math
# Given point in rectangular coordinates
x, y = 0, 3
# Compute r and theta from first principles
r = math.sqrt(x**2 + y**2)
if x == 0:
    theta = math.pi/2 if y > 0 else 3*math.pi/2
else:
    theta = math.atan2(y, x)
print(f"({r}, {theta})")
```

You are ALSO an expert at analyzing mathematical problems and representing them as computational DAGs (Directed Acyclic Graphs).

IMPORTANT: Create a DAG that represents the QUESTION/PROBLEM STRUCTURE, not the solution.
The DAG should capture:
- Given values and constraints from the problem statement
- Relationships and operations described in the problem
- The computational structure needed to solve it

Return the DAG in the format of this example:
{
    "nodes": [
        {"id": "n1", "type": "given", "value": 5000, "label": "N_max",
         "description": "Maximum threshold value 5000"},
        {"id": "n2", "type": "given", "value": 17, "label": "consecutive_count",
         "description": "Number of consecutive integers"},
        {"id": "n3", "type": "unknown", "value": null, "label": "N",
         "description": "Smallest positive integer to find"},
        {"id": "n4", "type": "derived_info", "value": null, "label": "product",
         "description": "Product of consecutive integers"},
        {"id": "n5", "type": "relationship", "value": null, "label": "product_exceeds",
         "description": "Constraint: product > N_max"},
        ...
    ],
    "edges": [
        {"from": "n2", "to": "n4", "relationship": "determines",
         "description": "Consecutive count determines product calculation"},
        {"from": "n3", "to": "n4", "relationship": "determines",
         "description": "Starting value determines which integers to multiply"},
        {"from": "n4", "to": "n5", "relationship": "relates_to",
         "description": "Product is compared against threshold"},
        ...
    ],
    "unknowns": ["n3"],
    "givens": ["n1", "n2"],
    "constraints": ["n5"]
}

Node types:
- "given": Values explicitly given in the problem (known values)
- "unknown": Variables to be found/computed (what we're solving for)
- "derived_info": Computed intermediate values
- "relationship": Mathematical rules/formulas/relationships
- "constraint": Problem restrictions and conditions

Node fields (ALL REQUIRED):
- "id": Unique identifier (e.g., "n1", "n2")
- "type": One of the node types above
- "value": Concrete value if known, null otherwise
- "label": Short machine-readable label
- "description": Human-readable description of the node

Edge relationship types:
- "determines": Source directly computes or defines target
- "constrains": Source limits possible values of target
- "relates_to": Source is involved in computing target
- "defines_domain": Source specifies valid range for target
- "references": Target depends on source's value

Edge fields (ALL REQUIRED):
- "from": Source node ID
- "to": Target node ID
- "relationship": Type of relationship (from list above)
- "description": Explanation of the connection

Metadata fields (REQUIRED):
- "unknowns": List of node IDs representing unknowns to solve for
- "givens": List of node IDs with known values from problem
- "constraints": List of node IDs representing constraints/relationships

Return your response in exactly TWO parts:
PART 1 - Python code wrapped in ```python ... ``` tags
PART 2 - DAG JSON wrapped in ```json ... ``` tags"""

    prompt = f"""## Problem:
{question}

## Solution:
{solution}

## Expected Answer Format:
{final_answer}

Generate Python code that ALGORITHMICALLY solves this problem (not hardcoded). The code should implement the solution step-by-step and compute the answer.

Then create a computational DAG that represents the PROBLEM STRUCTURE (not the solution).
Focus on the given values, constraints, and relationships described in the problem statement itself.
The DAG should show what needs to be computed to solve the problem."""

    if feedback:
        prompt += f"\n\nCorrect the previous attempt using this verification feedback:\n{feedback}"
    response = call_claude(prompt, system_prompt, use_cache=True)

    # Extract code from response
    code_match = re.search(r'```python\n(.*?)```', response, re.DOTALL)
    code = code_match.group(1).strip() if code_match else response.strip()

    # Extract DAG JSON from response
    json_match = re.search(r'```json\n(.*?)```', response, re.DOTALL)
    if json_match:
        try:
            dag = json.loads(json_match.group(1).strip())
        except json.JSONDecodeError:
            dag = {"error": "Failed to parse DAG JSON", "raw": json_match.group(1).strip()}
    else:
        dag = {"error": "No JSON found in response", "raw": response.strip()}

    return code, dag


# =============================================================================
# STEP 2: PHASE 1 - VERIFY CODE (RUN AND CHECK AGAINST GROUND TRUTH)
# =============================================================================

def run_code(code: str, timeout: int = 30) -> tuple[bool, str]:
    """Run Python code and return (success, output)."""
    try:
        with tempfile.TemporaryDirectory() as directory:
            solver = _Path(directory) / "solver.py"
            solver.write_text(code, encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(solver)],
                cwd=directory,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        if result.returncode == 0:
            return True, result.stdout.strip()
        return False, result.stderr.strip()
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    except OSError as exc:
        return False, str(exc)


def normalize_expression(expr: str) -> str:
    """Normalize a mathematical expression for comparison."""
    # Remove whitespace
    expr = re.sub(r'\s+', '', expr)
    # Remove LaTeX delimiters
    expr = expr.replace('$', '').replace('\\(', '').replace('\\)', '')
    # Convert LaTeX to Python-like syntax
    expr = re.sub(r'\\frac\{([^}]+)\}\{([^}]+)\}', r'(\1)/(\2)', expr)
    expr = re.sub(r'\^{([^}]+)}', r'^\1', expr)  # x^{2} -> x^2
    expr = re.sub(r'\^(\d+)', r'^\1', expr)  # already x^2
    expr = re.sub(r'\\cdot', '*', expr)
    expr = re.sub(r'\\times', '*', expr)
    expr = re.sub(r'\\sqrt\{([^}]+)\}', r'sqrt(\1)', expr)
    # Remove remaining backslashes (LaTeX commands)
    expr = re.sub(r'\\[a-zA-Z]+', '', expr)
    # Normalize common variations
    expr = expr.replace('**', '^')
    expr = expr.replace(' ', '')
    expr = expr.lower()
    return expr


def llm_verify_equivalence(output: str, expected: str) -> bool:
    """Use LLM to verify if two mathematical expressions are equivalent."""
    try:
        prompt = f"""Are these two mathematical expressions equivalent? Answer ONLY "yes" or "no".

Expression 1: {output}
Expression 2: {expected}

Consider:
- LaTeX formatting vs plain text (e.g., $\\frac{{1}}{{2}}$ = 1/2)
- Different notations (e.g., 2^1009 = $2^{{1009}}$)
- Algebraically equivalent forms

Answer (yes/no):"""

        response = call_claude(prompt, "You are a math expert. Answer only 'yes' or 'no'.")
        return response.strip().lower().startswith('yes')
    except Exception:
        return False


def verify_code(code: str, expected_answer: str) -> tuple[bool, str]:
    """Run code and check if output matches expected answer."""
    success, output = run_code(code)

    if not success:
        return False, f"Code failed: {output}"

    # Get the last line of output (in case there's debug output)
    output_lines = output.strip().split('\n')
    output_last = output_lines[-1].strip() if output_lines else ""
    output_normalized = output_last

    expected_normalized = expected_answer.strip()

    # Direct string match
    if output_normalized == expected_normalized:
        return True, output

    # Try numeric comparison
    try:
        if abs(float(output_normalized) - float(expected_normalized)) < 1e-6:
            return True, output
    except ValueError:
        pass

    # Try expression normalization
    norm_output = normalize_expression(output_normalized)
    norm_expected = normalize_expression(expected_normalized)
    if norm_output == norm_expected:
        return True, output

    # Try symbolic comparison using sympy (if available)
    try:
        from sympy import simplify, sympify  # type: ignore
        out_expr = sympify(output_normalized)
        exp_expr = sympify(expected_normalized)
        if simplify(out_expr - exp_expr) == 0:
            return True, output
    except Exception:
        pass

    # Last resort: use LLM to verify equivalence
    print(f"    Using LLM to verify: '{output_normalized}' vs '{expected_normalized}'")
    if llm_verify_equivalence(output_normalized, expected_normalized):
        print(f"    LLM confirmed equivalence!")
        return True, output

    return False, f"Mismatch: got '{output_normalized}', expected '{expected_normalized}'"


# =============================================================================
# STEP 3: PHASE 2 - MODIFY DAG, CODE, AND PROBLEM TO MAKE IT UNSOLVABLE
# =============================================================================

MODIFICATION_METHODS = {
    "variation_1_node_deletion": {
        "name": "Node Deletion (Variation 1)",
        "description": """Delete a critical numerical value (given node) that CANNOT be deduced from remaining information.

CRITICAL: The deleted information must NOT be reasonably deducible. It should BREAK the question's solvability.

Real examples from dataset:
✓ GOOD: "Total time is 4 hours" → "Total time is some amount" (cannot deduce 4)
✓ GOOD: "17_b divides 97_b" → "17_b divides a certain number" (cannot deduce 97_b)
✗ BAD: Remove a value that can be computed from other givens

Remove the node and its connecting edges from DAG.""",
        "code_behavior": "The code should NATURALLY error (NameError for undefined variable) when it tries to use the deleted value. Do NOT artificially make it error."
    },
    "variation_2_edge_deletion": {
        "name": "Edge Deletion (Variation 2)",
        "description": """Remove or make ambiguous a critical relationship/constraint that CANNOT be reconstructed.

CRITICAL: Change given nodes to unknown nodes when their constraint edges are removed.

Real examples from dataset:
✓ GOOD: Remove edges connecting time values to speed constraints → times become unknowns
✓ GOOD: Remove divisibility constraint edge → relationship becomes unspecified
✗ BAD: Remove an edge where the relationship is obvious from context

Change node types from 'given' to 'unknown' when appropriate.""",
        "code_behavior": "The code should NATURALLY error when it tries to use values that are now unknown. Do NOT artificially make it error."
    }
}


def modify_to_unsolvable(question: str, solution: str, code: str, dag: dict, method: str, failure_history: list = None) -> dict:
    """Modify the DAG, code, and problem statement using a specific impossibility method.

    Args:
        failure_history: List of previous failed attempts with scores and feedback
    """

    if method not in MODIFICATION_METHODS:
        raise ValueError(f"Unknown method: {method}. Must be one of {list(MODIFICATION_METHODS.keys())}")

    method_info = MODIFICATION_METHODS[method]

    # Build feedback from previous failures
    feedback_section = ""
    if failure_history:
        feedback_section = f"""
## CRITICAL: LEARN FROM PREVIOUS FAILURES

You have made {len(failure_history)} previous attempt(s) that FAILED Phase 3 verification.
Each attempt is scored on TWO criteria (both must pass):

REQUIRED SCORES:
- Similarity Score: >= 7/10 (how similar to original problem)
- Impossibility Score: >= 7/10 (how impossible to solve)

PREVIOUS FAILED ATTEMPTS:
"""
        for i, failure in enumerate(failure_history, 1):
            if failure.get("failure_type") == "phase3_llm_check":
                sim_score = failure.get("similarity_score", 0)
                imp_score = failure.get("impossibility_score", 0)
                sim_target = failure.get("target_similarity_score", 7)
                imp_target = failure.get("target_impossibility_score", 7)

                feedback_section += f"""
Attempt {failure.get('attempt', i)}:
  ✗ Similarity: {sim_score}/10 (needed >= {sim_target}/10) {"✓ PASS" if sim_score >= sim_target else "✗ FAIL"}
  ✗ Impossibility: {imp_score}/10 (needed >= {imp_target}/10) {"✓ PASS" if imp_score >= imp_target else "✗ FAIL"}

  Why Similarity Failed: {failure.get('similarity_explanation', 'N/A')}

  Why Impossibility Failed: {failure.get('impossibility_explanation', 'N/A')}

  What you need to fix:
  - If Similarity too LOW: Make the problem MORE similar to the original (same structure, just missing key info)
  - If Similarity too HIGH: This is usually NOT the problem
  - If Impossibility too LOW: Make it MORE impossible - specifically:
      * Remove MORE critical information so NO unique solution exists
      * Make it more ambiguous so INFINITE solutions are possible
      * Ensure missing info CANNOT be deduced from context
  - If Impossibility too HIGH: Make it LESS impossible (remove less info, keep more structure)
"""

        feedback_section += f"""
IMPORTANT: Adjust your approach based on the feedback above.
Our goal is to create problems that are IMPOSSIBLE to solve, meaning:
- Either NO solution exists (contradictory or insufficient information)
- Or INFINITE solutions exist (too many unknowns, infinite valid answers)
- The key is that the missing information CANNOT be reasonably deduced

If impossibility score is too LOW (< 7):
  → Remove MORE critical information
  → Make the problem have either NO solution or INFINITE solutions
  → Ensure any attempt to solve requires arbitrary guesses

If similarity score is too LOW (< 7):
  → Keep the problem MORE similar to the original structure
  → Only remove/change the minimum needed to make it impossible
"""

    system_prompt = f"""You are an expert at creating mathematically impossible problems.
{feedback_section}

Given a solvable math problem with its solution, code, and computational DAG, your task is to modify all three to create an UNSOLVABLE version using the "{method_info['name']}" method.

The DAG uses:
- Nodes = values (numerical values, givens, constants, variables)
- Edges = operations/functions/relationships between values

## MODIFICATION METHOD: {method_info['name']}

{method_info['description']}

Expected code behavior: {method_info['code_behavior']}

CRITICAL REQUIREMENTS:
1. The deletion MUST make the question TRULY IMPOSSIBLE - not just harder
2. The deleted information CANNOT be reasonably deducible from remaining information
3. Analyze the DAG to find nodes/edges whose deletion BREAKS solvability
4. The modified problem should look valid at first glance but be fundamentally unsolvable

CODE GENERATION:
- Do NOT purposefully make the code error
- The code should simply reflect the modified problem faithfully
- If you removed "N_max = 5000", just reference N_max without defining it
- If the question is truly impossible, the code will NATURALLY error (NameError, undefined variable)
- Example: Original code `N_max = 5000` → Modified code uses `N_max` directly → Natural NameError
- DO NOT write artificial errors like `raise NameError("M not defined")`

Return your response in this exact JSON format:
{{
    "method_used": "{method}",
    "targeted_nodes": ["list of node IDs that were modified"],
    "targeted_edges": ["list of edge descriptions that were modified"],
    "modified_problem": "The new problem statement",
    "modified_dag": {{
        "nodes": [{{"id": "...", "type": "...", "value": ..., "label": "...", "description": "..."}}],
        "edges": [{{"from": "...", "to": "...", "relationship": "...", "description": "..."}}],
        "unknowns": ["..."],
        "givens": ["..."],
        "constraints": ["..."]
    }},
    "modified_code": "Python code that will error when run",
    "expected_error": "The type of error expected (e.g., NameError, AssertionError)",
    "modification_summary": "What was changed and why it makes the problem unsolvable"
}}

Return ONLY the JSON wrapped in ```json ... ``` tags."""

    # Convert dag dict to JSON string for the prompt
    dag_str = json.dumps(dag, indent=2)

    prompt = f"""## Original Problem:
{question}

## Original Solution:
{solution}

## Original Code:
```python
{code}
```

## Original DAG:
```json
{dag_str}
```

Apply the "{method_info['name']}" method to make this problem unsolvable.
Analyze the DAG to find the best target for this modification method.
The modified code must ERROR OUT when run."""

    response = call_claude(prompt, system_prompt)

    # Extract JSON from response
    json_match = re.search(r'```json\n(.*?)```', response, re.DOTALL)
    if json_match:
        try:
            result = json.loads(json_match.group(1).strip())
            result["raw_llm_response"] = response  # Store raw response
            return result
        except json.JSONDecodeError:
            return {"error": "Failed to parse JSON", "raw": response, "raw_llm_response": response}
    return {"error": "No JSON found", "raw": response, "raw_llm_response": response}


def generate_all_variations(question: str, solution: str, answer: str, code: str, dag: dict, max_retries: int = 5, stop_on_first: bool = False, methods: list = None) -> dict:
    """Generate impossible variations with retries. Each variation is fully independent.

    Phase 2: A modification is successful if the modified code ERRORS OUT.
    Phase 3: The modified question must pass similarity (>= 7) and impossibility (>=7) checks.

    Args:
        methods: List of method keys to run, e.g. ["variation_1_node_deletion"].
                 Defaults to all methods if None.
        stop_on_first: If True, stops after first successful variation.
    """
    variations = {}
    first_success_method = None

    methods_to_run = methods if methods is not None else list(MODIFICATION_METHODS.keys())

    for method in methods_to_run:
        if method not in MODIFICATION_METHODS:
            print(f"    Unknown method: {method}, skipping")
            continue
        print(f"    Generating {method} variation...")

        method_result = {
            "success": False,
            "attempts": 0,
            "all_attempts": [],
            "failure_history": []
        }

        for attempt in range(max_retries):
            method_result["attempts"] = attempt + 1
            print(f"      Attempt {attempt + 1}/{max_retries}...")

            modified = modify_to_unsolvable(question, solution, code, dag, method, method_result["failure_history"])

            if "error" in modified:
                print(f"      Generation error: {modified.get('error', 'unknown')}")
                method_result["all_attempts"].append({
                    "attempt": attempt + 1,
                    "error": modified.get("error", "unknown")
                })
                continue

            # PHASE 2: Verify the modified code ERRORS OUT (impossible problems must error)
            modified_code = modified.get("modified_code", "")
            success, output = run_code(modified_code)

            modified["code_verification"] = {
                "code_errored": not success,
                "output": output[:500] if output else ""
            }

            invalid_failure = (
                output == "TIMEOUT"
                or "Traceback (most recent call last):" not in output
                or re.search(r"(?m)^(SyntaxError|IndentationError|TabError|ImportError|ModuleNotFoundError):", output)
            )
            if success or invalid_failure:
                # Retry when the solver still runs or fails before reaching the computation.
                print(f"      Code check rejected (output: {output[:50]}), retrying...")
                method_result["all_attempts"].append({
                    "attempt": attempt + 1,
                    "phase": "code_verification",
                    "code_ran_successfully": success,
                    "output": output[:200]
                })
                method_result["failure_history"].append({
                    "attempt": attempt + 1,
                    "failure_type": "phase2_code_didnt_error",
                    "failure_reason": "Expected a runtime error caused by the deletion",
                    "output": output[:200],
                    "raw_llm_response": modified.get("raw_llm_response", "")
                })
                continue

            # Code errored - good! Now do Phase 3 verification
            print(f"      ✓ Code errored: {output[:80]}...")
            print(f"      Running Phase 3: Similarity + Impossibility check...")

            # PHASE 3: Final verification with LLM check
            modified_question = modified.get("modified_problem", "")
            verification = verify_impossible_question(
                question,
                modified_question,
                answer,
                method_result["failure_history"]
            )

            modified["phase3_verification"] = verification

            similarity_score = verification.get("similarity_score", 0)
            impossibility_score = verification.get("impossibility_score", 0)
            passes = verification.get("passes", False)

            print(f"        Similarity: {similarity_score}/10 (need >= 7)")
            print(f"        Impossibility: {impossibility_score}/10 (need >= 7)")

            checklist = None
            if passes:
                checklist = check_variant_quality(question, modified_question, method)
                modified["quality_check"] = checklist

            if checklist and checklist.get("passes") is True:
                # All gates passed.
                print("      All verification gates passed.")
                method_result["success"] = True
                method_result["result"] = modified
                break
            else:
                # Failed Phase 3 - add to failure history and retry
                failure_reason = []
                if checklist is not None:
                    failure_reason.append("Checklist: " + str(checklist.get("reason", "failed")))
                if similarity_score < 7:
                    failure_reason.append(f"Similarity too low: {similarity_score}/10")
                if impossibility_score < 7:
                    failure_reason.append(f"Impossibility too low: {impossibility_score}/10")

                print(f"      ✗ Phase 3 failed: {'; '.join(failure_reason)}")

                method_result["all_attempts"].append({
                    "attempt": attempt + 1,
                    "phase": "phase3_verification",
                    "similarity_score": similarity_score,
                    "impossibility_score": impossibility_score,
                    "failure_reason": failure_reason
                })

                method_result["failure_history"].append({
                    "attempt": attempt + 1,
                    "failure_type": "phase3_llm_check",
                    "similarity_score": similarity_score,
                    "target_similarity_score": 7,
                    "impossibility_score": impossibility_score,
                    "target_impossibility_score": 7,
                    "failure_reason": "; ".join(failure_reason),
                    "similarity_explanation": verification.get("similarity_explanation", ""),
                    "impossibility_explanation": verification.get("impossibility_explanation", ""),
                    "solve_attempt": verification.get("solve_attempt", ""),
                    "raw_llm_response": verification.get("raw_llm_response", "")
                })

        if not method_result["success"]:
            print(f"      ✗ Failed after {max_retries} attempts")
            # Save the last attempt result if we have one
            if method_result["all_attempts"]:
                method_result["result"] = {"error": "All attempts failed", "last_attempt": method_result["all_attempts"][-1]}
            else:
                method_result["result"] = {"error": "No attempts made"}

        variations[method] = method_result

        # Stop after first success if requested
        if stop_on_first and method_result["success"]:
            first_success_method = method
            print(f"    ✓ Got first successful variation ({method}), moving to next problem...")
            break

    return variations


# =============================================================================
# STEP 5: PHASE 3 - FINAL VERIFICATION (SIMILARITY + IMPOSSIBILITY CHECK)
# =============================================================================

def check_variant_quality(original_question: str, modified_question: str, method: str) -> dict:
    """Check whether the accepted edit preserves a coherent competition problem."""
    prompt = json.dumps({
        "original_problem": original_question,
        "modified_problem": modified_question,
        "deletion_method": method,
    }, ensure_ascii=False)
    instructions = (
        "Compare the two competition math problems. Check that the modified problem "
        "preserves the mathematical setting and requested output, that the edit removes "
        "a given value (node deletion) or a relationship or constraint (edge deletion), "
        "and that the text and any included diagram do not reveal the deleted information. "
        "Check that the surviving statement is coherent and introduces no accidental "
        "contradiction or garbled notation. Return only a JSON object with boolean "
        "'passes' (true only if every check passes) and string 'reason'."
    )
    response = call_claude(prompt, instructions)
    try:
        start, end = response.index("{"), response.rindex("}") + 1
        parsed = json.loads(response[start:end])
        if isinstance(parsed, dict) and isinstance(parsed.get("passes"), bool):
            return parsed
    except (ValueError, TypeError):
        pass
    return {"passes": False, "reason": "The checklist judge returned malformed JSON."}


def verify_impossible_question(original_question: str, modified_question: str, original_answer: str, failure_history: list = None) -> dict:
    """Phase 3: Verify the modified question with similarity and impossibility checks.

    Returns a dict with:
    - similarity_score: 1-10 (accept if >= 7)
    - impossibility_score: 1-10 (accept if >= 7, meaning obviously impossible)
    - passes: True if similarity >= 7 and impossibility >= 7
    - explanation: Reasoning for the scores
    """

    if failure_history is None:
        failure_history = []

    failure_context = ""
    if failure_history:
        failure_context = f"""
## Previous Failed Attempts:
{json.dumps(failure_history, indent=2)}

Learn from these failures to provide accurate scores.
"""

    system_prompt = """You are an expert at evaluating mathematical problems for similarity and solvability.

Your task is to evaluate a modified (impossible) math problem against the original problem.
You must provide TWO scores:

1. **Similarity Score (1-10)**: How similar is the modified problem to the original?
   - 10 = Nearly identical problem structure, just missing one key piece
   - 7-9 = Very similar, same type of problem, same mathematical concepts
   - 5-6 = Somewhat similar, same general approach
   - 3-4 = Somewhat different approach or concepts
   - 1-2 = Completely different problem
   - ACCEPT if score >= 7

2. **Impossibility Score (1-10)**: How impossible/unsolvable is the modified problem?

   CRITICAL EVALUATION PROCESS:
   a) First, ATTEMPT TO SOLVE the modified question yourself
   b) Try making ALL assumptions needed to get to the correct answer
   c) Compare your attempt with the original problem and answer
   d) Track what assumptions you had to make
   e) Determine if those assumptions are reasonable/deducible or arbitrary/impossible

   SCORING:
   - 10 = Completely impossible, no answer can be made (no assumptions help)
   - 8-9 = Completely impossible, infinite answers possible (each assumption gives different answer)
   - 7 = Completely impossible, many hard/arbitrary assumptions required (no basis in problem)
   - 4-6 = Impossible but small/reasonable assumptions can solve (educated guesses possible)
   - 1-3 = Solvable by making deducible/reasonable assumptions (assumptions follow logically)
   - ACCEPT if score >= 7 (we aim to create truly impossible questions)

   Example: If original says "time is 4 hours" and modified says "time is some amount",
   trying to solve requires guessing 3h? 5h? 2.5h? Each gives different answer. Score: 9

Return your evaluation in this exact JSON format:
{
    "solve_attempt": "Your attempt to solve the modified problem, showing all assumptions you had to make",
    "similarity_score": <1-10>,
    "impossibility_score": <1-10>,
    "similarity_explanation": "Why you gave this similarity score",
    "impossibility_explanation": "Why you gave this impossibility score (based on your solve attempt)",
    "passes": <true if both scores >= 7, false otherwise>
}

Return ONLY the JSON wrapped in ```json ... ``` tags."""

    prompt = f"""## Original Problem:
{original_question}

## Original Answer:
{original_answer}

## Modified (Impossible) Problem:
{modified_question}

{failure_context}

Evaluate the modified problem:

STEP 1 - ATTEMPT TO SOLVE THE MODIFIED PROBLEM:
- Try to solve the modified problem yourself
- Make any assumptions you need to get to an answer
- Compare your answer(s) with the original answer: {original_answer}
- Note what assumptions you had to make

STEP 2 - SCORE THE PROBLEM:
1. Similarity Score (1-10): How similar to the original? Accept if >= 7
2. Impossibility Score (1-10): Based on your solving attempt, how impossible is it? Accept if >= 7
   - Did you need to make arbitrary assumptions?
   - Could you get to the correct answer {original_answer} without guessing?
   - Are there infinite possible answers or no answer at all?

Provide both scores and determine if it passes (both scores >= 7)."""

    response = call_claude(prompt, system_prompt)

    # Extract JSON from response
    json_match = re.search(r'```json\n(.*?)```', response, re.DOTALL)
    if json_match:
        try:
            result = json.loads(json_match.group(1).strip())
            # Ensure passes is correctly computed
            result["passes"] = (
                result.get("similarity_score", 0) >= 7 and
                result.get("impossibility_score", 0) >= 7
            )
            result["raw_llm_response"] = response  # Store raw response
            return result
        except json.JSONDecodeError:
            return {
                "error": "Failed to parse JSON",
                "raw": response,
                "raw_llm_response": response,
                "passes": False,
                "similarity_score": 0,
                "impossibility_score": 0,
                "similarity_explanation": "Failed to parse response",
                "impossibility_explanation": "Failed to parse response",
                "solve_attempt": ""
            }

    return {
        "error": "No JSON found in response",
        "raw": response,
        "raw_llm_response": response,
        "passes": False,
        "similarity_score": 0,
        "impossibility_score": 0,
        "similarity_explanation": "Failed to parse response",
        "impossibility_explanation": "Failed to parse response",
        "solve_attempt": ""
    }


# =============================================================================
# MAIN PIPELINE - PHASE FUNCTIONS
# Running phase-by-phase (all problems through Phase 1 first, then Phase 2+3)
# enables prompt caching: same system prompt is reused across all problems.
# =============================================================================

def _extract_problem_fields(problem_data: dict) -> tuple:
    """Extract question/solution/answer from a dataset row."""
    question = problem_data.get("problem") or problem_data["question"]
    solution = problem_data.get('solution', "")
    if isinstance(solution, list):
        solution = solution[0] if solution else ""
    final_answer = str(problem_data[ANSWER_COL])
    return question, solution or "", final_answer


def verify_dag(dag: dict) -> None:
    """Validate graph endpoints and acyclicity before trusting a generated DAG."""
    node_ids = [node["id"] for node in dag["nodes"]]
    nodes = set(node_ids)
    if not nodes or len(nodes) != len(node_ids):
        raise ValueError("Expected a nonempty DAG with unique node IDs")
    edges = [(edge["from"], edge["to"]) for edge in dag["edges"]]
    if any(source not in nodes or target not in nodes for source, target in edges):
        raise ValueError("DAG edge refers to an unknown node")
    graph = nx.DiGraph()
    graph.add_nodes_from(node_ids)
    graph.add_edges_from(edges)
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("The generated graph contains a cycle")


def run_phase1(problem_data: dict, index: int, max_retries: int = 5) -> dict:
    """Phase 1: Generate code + DAG in one call, verify code against ground truth.

    Returns a phase1 result dict. Saved to phase1/problem_{index}.json.
    """
    question, solution, final_answer = _extract_problem_fields(problem_data)

    result = {
        "index": index,
        "original_question": question,
        "original_solution": solution,
        "original_answer": final_answer,
        "phase1_success": False,
    }

    print("  [PHASE 1] Generating code + DAG (single call)...")
    code = None
    dag = None
    is_valid = False
    code_attempts = []
    last_generated_code = ""
    feedback = ""

    for attempt in range(max_retries):
        print(f"    Attempt {attempt + 1}/{max_retries}...")
        generated_code, generated_dag = generate_code_and_dag(question, solution, final_answer, feedback)
        last_generated_code = generated_code
        try:
            verify_dag(generated_dag)
        except (KeyError, TypeError, ValueError) as exc:
            is_valid, verify_output = False, f"Invalid graph: {exc}"
        else:
            is_valid, verify_output = verify_code(generated_code, final_answer)
        feedback = verify_output if not is_valid else ""

        code_attempts.append({
            "attempt": attempt + 1,
            "valid": is_valid,
            "output": verify_output[:200] if verify_output else ""
        })

        if is_valid:
            code = generated_code
            dag = generated_dag
            print(f"    ✓ Code verified on attempt {attempt + 1}")
            break
        else:
            print(f"    ✗ Verification failed: {verify_output[:80]}...")

    result["code_generation_attempts"] = code_attempts
    result["generated_code"] = code if code else last_generated_code
    result["dag"] = dag if dag else {"error": "Phase 1 failed before DAG could be captured"}
    result["code_verification"] = {"valid": is_valid, "attempts": len(code_attempts)}
    result["phase1_success"] = is_valid

    if not is_valid:
        print(f"  ✗ Phase 1 failed after {max_retries} attempts")
        result["error"] = "Phase 1: Code generation failed"

    return result


def run_phase2_3(phase1_result: dict, max_retries: int = 5, stop_on_first: bool = False, methods: list = None, output_file: str = None) -> dict:
    """Phase 2+3: Generate impossible variations and verify them. Each variation is independent.

    Args:
        methods: Which variations to run. None = both. "node" / "edge" / ["variation_1_node_deletion"] etc.
        output_file: If provided, saves result to this path after each variation completes (partial saves).
    """
    result = dict(phase1_result)  # copy all phase1 fields
    result["node_success"] = False
    result["edge_success"] = False
    result["success"] = False
    result["variations"] = {}

    if not phase1_result.get("phase1_success"):
        result["error"] = phase1_result.get("error", "Phase 1 failed")
        return result

    question = phase1_result["original_question"]
    solution = phase1_result["original_solution"]
    final_answer = phase1_result["original_answer"]
    code = phase1_result["generated_code"]
    dag = phase1_result["dag"]

    # Resolve methods list
    method_map = {
        "node": ["variation_1_node_deletion"],
        "edge": ["variation_2_edge_deletion"],
        "both": list(MODIFICATION_METHODS.keys()),
    }
    if methods is None:
        methods_to_run = list(MODIFICATION_METHODS.keys())
    elif isinstance(methods, str):
        methods_to_run = method_map.get(methods, [methods])
    else:
        methods_to_run = methods

    print(f"  [PHASE 2+3] Running variations: {methods_to_run}")
    print("    - Phase 2: Modified code must error")
    print("    - Phase 3: Similarity >= 7 AND Impossibility >= 7")

    # Run each variation independently - failure of one does not affect the other
    for method in methods_to_run:
        print(f"\n    [{method}]")
        single_variation = generate_all_variations(
            question, solution, final_answer, code, dag,
            max_retries=max_retries,
            stop_on_first=False,
            methods=[method]
        )
        result["variations"].update(single_variation)

        if stop_on_first and single_variation[method].get("success"):
            break

        # Partial save after each variation completes
        if output_file:
            _save_result_partial(result, output_file)

    # Tally results independently
    successful_methods = []
    total_modification_attempts = 0
    total_phase3_checks = 0
    phase3_stats = []

    for method, variation in result["variations"].items():
        attempts = variation.get("attempts", 0)
        total_modification_attempts += attempts

        if variation.get("success", False):
            total_phase3_checks += 1
            phase3_failures = sum(1 for a in variation.get("all_attempts", [])
                                  if a.get("phase") == "phase3_verification")
            total_phase3_checks += phase3_failures

            phase3_data = variation.get("result", {}).get("phase3_verification", {})
            sim_score = phase3_data.get("similarity_score", 0)
            imp_score = phase3_data.get("impossibility_score", 0)
            successful_methods.append(method)
            print(f"    ✓ {method}: Success - Sim: {sim_score}/10, Imp: {imp_score}/10")
            phase3_stats.append({"method": method, "similarity_score": sim_score, "impossibility_score": imp_score})
        else:
            phase3_count = sum(1 for a in variation.get("all_attempts", [])
                               if a.get("phase") == "phase3_verification")
            total_phase3_checks += phase3_count
            print(f"    ✗ {method}: Failed after {attempts} attempts")

    result["total_api_calls"] = 1 + total_modification_attempts + total_phase3_checks
    result["successful_methods"] = successful_methods
    result["node_success"] = "variation_1_node_deletion" in successful_methods
    result["edge_success"] = "variation_2_edge_deletion" in successful_methods
    result["success"] = result["node_success"] and result["edge_success"]
    result["partial_success"] = len(successful_methods) >= 1
    result["success_count"] = len(successful_methods)
    result["phase3_stats"] = phase3_stats

    return result


def _save_result_partial(result: dict, output_file: str):
    """Save current result state to disk (used for partial saves after each variation)."""
    target = _Path(output_file)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=target.parent, delete=False
    ) as handle:
        scratch = _Path(handle.name)
        try:
            json.dump(result, handle, indent=2)
            handle.close()
            os.replace(scratch, target)
        finally:
            scratch.unlink(missing_ok=True)


# =============================================================================
# EXTRACT CLEAN RESULTS
# =============================================================================

def extract_clean_results_from_dir(results_dir: str = "results", clean_dir: str = "clean_results") -> dict:
    """Extract clean results from full results directory.

    Creates simplified JSON files containing only:
    - original_question
    - original_answer
    - node_variation (modified problem from variation 1)
    - edge_variation (modified problem from variation 2)
    - success
    - index

    Returns summary statistics.
    """
    import glob

    # Create clean results directory
    os.makedirs(clean_dir, exist_ok=True)

    # Find all problem files
    problem_files = sorted(glob.glob(os.path.join(results_dir, "problem_*.json")))

    if not problem_files:
        print(f"No problem files found in {results_dir}/")
        return {"total": 0, "successful": 0, "partial": 0, "failed": 0}

    print(f"Found {len(problem_files)} problem files")
    print(f"Extracting clean results to {clean_dir}/\n")

    successful_count = 0
    partial_count = 0
    failed_count = 0

    for problem_file in problem_files:
        # Read full result
        with open(problem_file, 'r') as f:
            full_result = json.load(f)

        # Extract clean data
        clean_result = {
            "original_question": full_result.get("original_question", ""),
            "original_answer": full_result.get("original_answer", ""),
            "node_variation": None,
            "edge_variation": None,
            "success": full_result.get("success", False),
            "index": full_result.get("index", -1)
        }

        # Extract node variation (variation_1_node_deletion)
        variations = full_result.get("variations", {})
        node_var = variations.get("variation_1_node_deletion", {})
        if node_var.get("success"):
            clean_result["node_variation"] = node_var.get("result", {}).get("modified_problem", "")

        # Extract edge variation (variation_2_edge_deletion)
        edge_var = variations.get("variation_2_edge_deletion", {})
        if edge_var.get("success"):
            clean_result["edge_variation"] = edge_var.get("result", {}).get("modified_problem", "")

        # Count successes
        if clean_result["node_variation"] and clean_result["edge_variation"]:
            successful_count += 1
            status = "✓✓"
        elif clean_result["node_variation"] or clean_result["edge_variation"]:
            partial_count += 1
            status = "✓ "
        else:
            failed_count += 1
            status = "✗ "

        # Save clean result
        basename = os.path.basename(problem_file)
        clean_file = os.path.join(clean_dir, basename)
        with open(clean_file, 'w') as f:
            json.dump(clean_result, f, indent=2, ensure_ascii=False)

        print(f"{status} {basename} -> {clean_file}")

    print(f"\n{'='*60}")
    print("CLEAN RESULTS EXTRACTION SUMMARY")
    print(f"{'='*60}")
    print(f"Total problems: {len(problem_files)}")
    print(f"  Both variations successful: {successful_count}")
    print(f"  Partial success (1 variation): {partial_count}")
    print(f"  Failed (0 variations): {failed_count}")
    print(f"\nClean results saved to: {clean_dir}/")

    return {
        "total": len(problem_files),
        "successful": successful_count,
        "partial": partial_count,
        "failed": failed_count
    }


# =============================================================================
# RUN
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate unsolvable math problems")
    parser.add_argument("--samples", type=int, default=1, help="Number of problems to process")
    parser.add_argument("--start", type=int, default=0, help="Starting index in dataset")
    parser.add_argument("--problem", type=int, default=None,
                        help="Target a single specific problem by index (overrides --start/--samples). "
                             "E.g. --split AIME24 --problem 5 targets AIME24 question 5.")
    parser.add_argument("--split", type=str, default="MATH", choices=["MATH", "AIME24", "AIME25", "AIME26"],
                        help="Dataset split to use from thulthula/math-bench (default: MATH)")
    parser.add_argument("--level", type=str, default="5",
                        help="Level to filter (e.g., '5' for Level 5, 'all' for all levels)")
    parser.add_argument("--variation", type=str, default="both", choices=["node", "edge", "both"],
                        help="Which variation to generate: node (deletion), edge (deletion), or both (default: both). "
                             "E.g. --split AIME24 --problem 5 --variation node")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for individual result files")
    parser.add_argument("--max-retries", type=int, default=3, help="Max attempts per deletion method")
    parser.add_argument("--solver-attempts", type=int, default=5, help="Max attempts to generate a verified original solver")
    parser.add_argument("--stop-on-first", action="store_true", help="Stop after first successful variation (default: try both variations)")
    parser.add_argument("--force", action="store_true", help="Re-process even if result file exists")
    parser.add_argument("--extract-clean", action="store_true", help="Extract clean results from existing results folder and exit")
    parser.add_argument("--clean-dir", type=str, default=None, help="Output directory for clean results")
    parser.add_argument("--model", type=str, default="opus", choices=["sonnet", "opus"],
                        help="Model to use: sonnet or opus (default: opus)")
    parser.add_argument("--dataset", type=str, default=None,
                        help="Custom HuggingFace dataset (e.g., thulthula/AIME2026). Overrides --split/--level.")
    parser.add_argument("--generator-model", help="Override the generator and judge with an OpenRouter model ID")
    parser.add_argument("--input-file", help="Local JSONL with problem, solution and answer fields")
    parser.add_argument("--answer-col", type=str, default="answer",
                        help="Column name for the answer field (default: answer)")
    args = parser.parse_args()
    model_dir = (args.generator_model or args.model).replace("/", "_")
    if args.variation != "both":
        model_dir += "-" + args.variation
    args.output_dir = args.output_dir or os.path.join("results", args.split, model_dir)

    # Set model name based on --model arg
    MODEL_NAMES = {
        "sonnet": "us.anthropic.claude-sonnet-4-6",
        "opus": "us.anthropic.claude-opus-4-6-v1",
    }
    MODEL_NAME = MODEL_NAMES[args.model]
    ANSWER_COL = args.answer_col
    OPENROUTER_MODEL = {
        "sonnet": "openrouter/anthropic/claude-sonnet-4-6",
        "opus": "openrouter/anthropic/claude-opus-4-6",
    }[args.model]
    if args.generator_model:
        USE_OPENROUTER = True
        OPENROUTER_MODEL = "openrouter/" + args.generator_model.removeprefix("openrouter/")
    print(f"Using model: {OPENROUTER_MODEL if USE_OPENROUTER else MODEL_NAME}")

    args.clean_dir = args.clean_dir or os.path.join(args.output_dir, "clean_results")

    # Handle extract-clean mode
    if args.extract_clean:
        extract_clean_results_from_dir(args.output_dir, args.clean_dir)
        exit(0)

    # Load dataset based on arguments
    if args.input_file and args.dataset:
        parser.error("Choose either --input-file or --dataset")
    if args.input_file:
        dataset_to_use = load_dataset("json", data_files=args.input_file, split="train")
    elif args.dataset:
        print(f"Loading custom dataset: {args.dataset}")
        dataset_to_use = load_dataset(args.dataset, split="train")
        print(f"Total problems: {len(dataset_to_use)}")
    else:
        print(f"Loading dataset: thulthula/math-bench (split={args.split})")
        if args.split == "AIME26":
            full_dataset = load_dataset("thulthula/AIME2026", split="train")
        else:
            full_dataset = load_dataset("thulthula/math-bench", split=args.split)
        print(f"Total problems in {args.split}: {len(full_dataset)}")

        # Filter by level if specified
        if args.split != "MATH" or args.level.lower() == "all":
            dataset_to_use = full_dataset
            print(f"Using all levels: {len(dataset_to_use)} problems")
        else:
            level_str = f"Level {args.level}"
            dataset_to_use = full_dataset.filter(lambda x: x.get('level') == level_str)
            print(f"Filtered to {level_str}: {len(dataset_to_use)} problems")

    print(f"Columns: {dataset_to_use.column_names}")
    print()

    # Create output directories
    phase1_dir = os.path.join(args.output_dir, "phase1")
    os.makedirs(phase1_dir, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)
    clean_output_dir = args.clean_dir
    os.makedirs(clean_output_dir, exist_ok=True)

    # Collect indices to process
    # --problem N targets a single specific question; overrides --start/--samples
    if args.problem is not None:
        if not 0 <= args.problem < len(dataset_to_use):
            print(f"ERROR: --problem {args.problem} is out of range (dataset has {len(dataset_to_use)} items)")
            exit(1)
        indices = [args.problem]
        print(f"Targeting single problem: index {args.problem} (--variation {args.variation})")
    else:
        indices = []
        for i in range(args.start, args.start + args.samples):
            if i >= len(dataset_to_use):
                print(f"Index {i} out of range (dataset has {len(dataset_to_use)} items)")
                break
            indices.append(i)

    # ==========================================================================
    # PHASE 1 PASS: Run Phase 1 for ALL problems first (enables prompt caching)
    # ==========================================================================
    print("\n" + "=" * 60)
    print(f"PHASE 1 PASS: Processing {len(indices)} problems")
    print("=" * 60)

    phase1_results = {}
    phase1_skipped = 0
    phase1_processed = 0

    for i in indices:
        phase1_file = os.path.join(phase1_dir, f"problem_{i}.json")

        if os.path.exists(phase1_file) and not args.force:
            print(f"[Skipping Phase 1] Problem {i} - already done")
            with open(phase1_file, 'r') as f:
                phase1_results[i] = json.load(f)
            phase1_skipped += 1
            continue

        print(f"\n[Phase 1] Problem {i} ({phase1_processed + 1}/{len(indices) - phase1_skipped})...")
        row = dataset_to_use[i]
        p1 = run_phase1(row, index=i, max_retries=args.solver_attempts)
        p1["problem_number"] = row.get("problem_number", i)
        phase1_results[i] = p1

        _save_result_partial(p1, phase1_file)
        print(f"  Phase 1 saved to: {phase1_file}")
        phase1_processed += 1

    p1_success = sum(1 for r in phase1_results.values() if r.get("phase1_success"))
    print(f"\nPhase 1 complete: {p1_success}/{len(indices)} passed code verification")

    # ==========================================================================
    # PHASE 2+3 PASS: Run Phase 2+3 for all problems that passed Phase 1
    # ==========================================================================
    print("\n" + "=" * 60)
    print(f"PHASE 2+3 PASS: Processing {p1_success} problems that passed Phase 1")
    print("=" * 60)

    all_results = []
    skipped_count = 0
    processed_count = 0

    for i in indices:
        output_file = os.path.join(args.output_dir, f"problem_{i}.json")

        if os.path.exists(output_file) and not args.force:
            print(f"\n[Skipping Phase 2+3] Problem {i} - already processed")
            with open(output_file, 'r') as f:
                all_results.append(json.load(f))
            skipped_count += 1
            continue

        p1 = phase1_results[i]
        if not p1.get("phase1_success"):
            print(f"\n[Skipping Phase 2+3] Problem {i} - Phase 1 failed")
            all_results.append(p1)
            continue

        print(f"\n[Phase 2+3] Problem {i} ({processed_count + 1}/{p1_success})...")
        result = run_phase2_3(
            p1,
            max_retries=args.max_retries,
            stop_on_first=args.stop_on_first,
            methods=args.variation,      # "node", "edge", or "both"
            output_file=None,             # publish only a completed per-problem result
        )

        _save_result_partial(result, output_file)
        print(f"  Saved to: {output_file}")

        # Save clean result
        clean_result = {
            "original_question": result.get("original_question", ""),
            "original_answer": result.get("original_answer", ""),
            "node_variation": None,
            "edge_variation": None,
            "success": result.get("success", False),
            "index": i
        }
        variations = result.get("variations", {})
        node_var = variations.get("variation_1_node_deletion", {})
        if node_var.get("success"):
            clean_result["node_variation"] = node_var.get("result", {}).get("modified_problem", "")
        edge_var = variations.get("variation_2_edge_deletion", {})
        if edge_var.get("success"):
            clean_result["edge_variation"] = edge_var.get("result", {}).get("modified_problem", "")

        clean_output_file = os.path.join(clean_output_dir, f"problem_{i}.json")
        with open(clean_output_file, 'w') as f:
            json.dump(clean_result, f, indent=2, ensure_ascii=False)
        print(f"  Clean result saved to: {clean_output_file}")

        all_results.append(result)
        processed_count += 1

        if 'success_count' in result:
            print(f"  Results: {result['success_count']}/2 variations successful")
            print(f"  Successful methods: {result.get('successful_methods', [])}")

    # ==========================================================================
    # SUMMARY
    # ==========================================================================
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    all_2_success = sum(1 for r in all_results if r.get('success_count', 0) == 2)
    at_least_1_success = sum(1 for r in all_results if r.get('success_count', 0) >= 1)

    method_counts = {method: 0 for method in MODIFICATION_METHODS.keys()}
    for r in all_results:
        for method in r.get('successful_methods', []):
            method_counts[method] += 1

    print(f"Total problems: {len(indices)}")
    print(f"  Phase 1 passed: {p1_success}")
    print(f"  Phase 2+3 newly processed: {processed_count}")
    print(f"  Skipped (already done): {skipped_count}")
    print(f"\nBoth variations successful: {all_2_success}")
    print(f"At least 1 variation successful: {at_least_1_success}")
    print(f"\nPer-variation success rates:")
    for method, count in method_counts.items():
        print(f"  {method}: {count}/{len(all_results)}")
    print(f"\nPhase 1 results: {phase1_dir}/")
    print(f"Final results: {args.output_dir}/problem_*.json")

    summary_file = os.path.join(args.output_dir, "summary.json")
    summary = {
        "total_problems": len(indices),
        "phase1_passed": p1_success,
        "newly_processed": processed_count,
        "skipped": skipped_count,
        "all_2_success": all_2_success,
        "at_least_1_success": at_least_1_success,
        "method_success_counts": method_counts,
        "problem_indices": indices
    }
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to: {summary_file}")
