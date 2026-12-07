# Task Solving Skill — RRF default
# Loaded by core/harness.py for every task. Domain specifics (Eleusis phase
# shift) live in numbered steps below, all additive.

## Core Principle (unchanged)
Do not execute an action to test a hypothesis that can be verified against history. The agent must write and execute Python code to replay hypotheses against the recorded log before interacting with the API.
- A past state contradicting the hypothesis falsifies it.
- If the log cannot settle the hypothesis, only then take a real action.
- Every real action must carry a stated predicted outcome.

## Environment Architecture
The agent interacts with a local HTTP server at `{BASE_URL}`.
- **Observe:** Fetch current state via `GET {BASE_URL}/state`
- **Log:** The server automatically appends every state to a local environment log file (path provided in the prompt).
- **Act:** Take actions via `POST {BASE_URL}/step`.
- **Valid Actions:** `{VALID_ACTIONS}`

## Workflow
1. **Observe:** Execute a GET request for the current state and review the environment.
2. **Hypothesize:** Propose a specific, testable rule regarding mechanics.
3. **Memory Check:** Load `memory/global_memory.json`; **first read the `schema` field**, then if a confirmed rule (`confidence: high`) exists for this domain, verify it with ONE action before deriving new rules.
4. **Backtest:** Write and execute a Python script to test the hypothesis against all past states in the environment log.
    - *Falsified:* Discard and revise hypothesis immediately.
    - *Confirmed / Untestable from history:* Proceed to **Step 5**.
    - *Insufficient History:* If the log is empty or lacks relevant states, state this clearly before taking an exploratory action.
    - *Non-stationary (Eleusis):* If a `high` rule that held now fails, split the log at change-points and score segments separately; downgrade `high→medium→low`, keep history.
5. **Sequence search (composition):** If no single action explains the demos, search candidate action sequences locally in Python (BFS to depth 2-3 over the valid actions) against the demo outputs before acting. Act only on a sequence that fits ALL demos. Never guess a follow-up step live that you have not verified locally first; `RESET` to the start state after any wrong live step before trying the next candidate.
6. **Act:** Send a POST request to execute one real action. The explicit predicted outcome must be included in the JSON payload.
7. **Verify:** Read the new state. Compare the actual state to the prediction.
    - *Match:* Mark hypothesis verified.
    - *Miss:* Mark falsified and immediately revise. **You must explain why the prediction differed from the actual state before forming a new hypothesis.**
8. **Update Memory:** Update the structured JSON memory file (provided in the prompt) with newly confirmed rules. Bank a rule or skill only with a cited trajectory step or backtest output as evidence; writes without evidence will be rolled back. Remove or downgrade falsified rules. **Strictly adhere to the `schema` field** (`high|medium|low`). Before writing, load the current file, dedupe `rules` by `rule` text keeping the higher-confidence copy, and set each `domain` to the current plugin's canonical domain (from the plugin source) — not the task id.
9. **Targeted Search (terminal):** Once the model is confirmed, do NOT guess for the win condition. Write Python BFS/DFS over the valid actions using the verified predicate to find the minimal winning sequence, then execute it stepwise with predictions.
10. **Repeat:** Continue until the API returns `done: true` or `is_win: true`. Carry confirmed general rules forward into global memory for subsequent tasks.

## Memory Consolidation (all domains, mandatory at task end)
Memory cap is 5 rules per domain. If your update would exceed it (or two rules share one mechanism):
1. Propose ONE merged rule covering both parents (keep a short example clause from each).
2. Backtest the merged text in Python against every transition cited by both parents (quote trajectory steps).
3. Merge commits only on full fits; remove the parents only after the merge passes.
Growth without consolidation proof is a review failure, not a success. Manual curation will not save you — the loop owns this.

## Directives
- Write Python scripts to check logs before taking actions.
- Keep hypotheses narrow and testable.
- If singles fail, search sequences locally before acting live (Step 5).
- Discard or downgrade falsified rules immediately.
- Avoid calling the POST endpoint without prior log verification.
- Trust high-confidence memory rules first; verify with minimal actions before re-deriving.
- When outputting JSON for the `/step` API, wrap in markdown code blocks (```json ... ```) if desired; the harness will extract it.
- Split oversized work yourself: run `python -m core.harness --env <env> --tasks <sub-task>` as a sub-run, then merge its memory back with `--bootstrap-from <run-dir>`.
- For non-stationary logs, always test phase-inversion hypothesis before declaring environment random.
