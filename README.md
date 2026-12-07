# Recursive Reasoning Framework
### *A Scientific-Method-as-a-Service Harness for LLM Agents*

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22214012.svg)](https://doi.org/10.5281/zenodo.22214012)

## 1. Abstract
The Recursive Reasoning Framework (RRF) is a domain-agnostic testing harness designed to move Large Language Model (LLM) agents away from "lucky guessing" and toward systematic discovery. Unlike standard evaluation harnesses that rely on large context windows or simple success/fail scalars, RRF enforces a **discrete cognitive layer** through a loop of hypothesis generation, deterministic backtesting, and cross-task memory persistence.

By decoupling environment logs from the prompt and utilizing an atomic JSON memory loop, RRF enables **Zero-Shot Knowledge Transfer**. An agent can solve a complex task using logical deductions inherited from past execution histories without requiring fine-tuning or prompt-bloat.

---

## 2. The Core Philosophy
* **Token Efficiency**: Instead of feeding entire execution histories into the LLM context, RRF provides a local API. The agent only processes the current state, using deterministic Python scripts to query history locally.
* **Deterministic Rigor**: Agents are restricted from testing hypotheses in the live environment if those hypotheses can be falsified by existing logs.
* **Mechanism Elucidation**: The harness mandates that agents state an explicit *predicted outcome* before acting, turning every action into a formal scientific experiment.
* **Recursive Meta-Learning**: Discovered knowledge is stored in a structured schema, allowing the framework to serve as a meta-learning complex for systematic exploration across varied domains.

### Engine Capabilities
* **Enforced Scientific Gate**: Actions submitted to the live environment will be rejected (HTTP 400) unless accompanied by a non-empty `predicted_outcome`. This requires that every action serves as a formalized experiment.
* **Structured Trajectory Logging**: Environments output machine-readable JSONL trajectories (`logs/<task>_trajectory.jsonl`) capturing pre-observation, action, predicted outcome, and post-observation. This enables precise backtesting and failure-pattern detection without parsing human-readable text.
* **Executable Skills Library**: Alongside declarative memory rules, the system maintains a structured library of reusable Python scripts (`memory/skills.json`). Agents are instructed to codify generic algorithms (e.g., Breadth-First Search, change-point analysis) and reuse them across tasks to prevent redundant computation.
* **Knowledge Transfer (Bootstrap)**: Prior run directories or memory files can be imported into new sessions via the `--bootstrap-from` flag, enabling continual learning and cross-domain rule inheritance.

---

## 3. Case Studies

### Case Study 1: The Cryptic State-Machine (Inherited Reasoning)

To validate the framework, a **Cryptic State-Machine** environment was implemented where rules are hidden, deterministic, and sequential.

* **Task 1 (`task_1_blue`)**: Discover the sequence to turn an indicator Blue.
* *Finding*: The agent conducted exploratory button presses, identified `PRESS_A` as a reset, and eventually deduced that `PRESS_B` → `PRESS_C` = **Blue**.
* *Consolidation*: The agent wrote this rule to `global_memory.json` with "High" confidence.

* **Task 2 (`task_2_green`)**: Discover the sequence to turn the indicator Green.
* *Finding*: The agent **inherited the Blue rule**. Bypassing all trial-and-error for the first half of the task, it immediately executed `B → C`, and successfully isolated `PRESS_D` → `PRESS_E` as the final transition to **Green**.

**Results (from `results.json`)**

| Task | Solved | Actions | Learning Type |
| --- | --- | --- | --- |
| `task_1_blue` | ✅ | 4 | Exploratory Discovery |
| `task_2_green` | ✅ | 5 | **Inherited Reasoning** |

*Analysis: The agent solved a deeper logic chain in nearly the same number of steps as the simpler task, proving that deductive reasoning was successfully transferred through the memory loop.*

### Case Study 2: Sokoban Microban (Emergent Algorithmic Search)

To verify that the dynamic plugin system requires **no core edits**, a single file (`plugins/sokoban.py`) was introduced for Microban Level 1 (David Skinner, 2000).

* **Emergence of Optimal Pathing**: The system prompt (`SKILLS.template.md`) never explicitly mentions Breadth-First Search. Because exhaustive search is required to test spatial hypotheses reliably, the LLM autonomously inferred the need for a BFS algorithm. It wrote the necessary Python code locally, resulting in a 33-move, BFS-optimal path (`logs/microban_1_agent.log`). Every `POST /step` API call included a `predicted_outcome` that was successfully validated against the environment log prior to execution.
* **Rule Generalization and Cross-Level Transfer**: After solving Level 1, the agent recorded seven "high" confidence rules to `memory/global_memory.json` (e.g., walls block movement, win condition `boxes⊆goals`). When exposed to a new level (`microban_2`), the agent loaded this global memory, verified the generic rules with a single action, and inherited the physical mechanics zero-shot. Subsequent levels became easier because only the spatial layout required resolution, eliminating the need for physics rediscovery.

| Task | Boxes | Steps | Duration | Type |
| --- | --- | --- | --- | --- |
| `microban_1` | 2 | 33 | 63s | Exploratory (mechanics discovery) |
| `microban_2` | 3 | 16 | 102s | Inherited (physics reused) |

### Case Study 3: The Eleusis Variant (Contradiction Handling & Multi-Domain Filtering)

To validate non-stationary rule handling and cross-domain memory isolation, the **Eleusis (Inductive Sequence)** environment was introduced (`plugins/eleusis_env.py`). The hidden rule required an alternating number parity that inverted every 5 successes.

* **Contradiction Handling**: When a previously confirmed rule failed due to the 5-step phase inversion, the agent did not delete its history. Instead, it utilized a segmented backtest via Python to identify the change-point, downgraded the prior rule's confidence from `high` to `medium`, and recorded a new conditional phase-shift rule. 
* **Multi-Domain Filtering**: Following the Eleusis execution, the agent was tasked with a Sokoban level. The framework successfully isolated the memory schemas using the `domain` tag. The agent correctly ignored the parity rules and seamlessly initialized a spatial search algorithm, proving the persistent memory does not suffer from cross-domain logic interference.

### Case Study 4: Tic-Tac-Toe (Minimal Viable Exemplar)

The Tic-Tac-Toe plugin (`plugins/tictactoe_env.py`) validates the framework's ability to scale *down* to minimal complexity.

* **Optimal Choice of Algorithm**: Since the state space is highly constrained, the LLM extracted the deterministic rules directly from the execution history without use of a Breadth-First Search approach, proving the engine adapts its tool-use to task complexity.
* **Zero-Shot Inheritance**: A 62% reduction in execution time for the second task (`tictactoe_2` completed in 31 seconds versus 81 seconds for `tictactoe_1`) confirms the memory loop allows the agent to inherit high-confidence rules without a redundant exploration phase.

### Case Study 5: ARC-Grid Physics (Executable World Models)

*Note: ARC refers to the Abstraction and Reasoning Corpus.*

To test abstraction capability within highly constrained limits, an interactive grid environment (`plugins/arc_grid_env.py`) was introduced. The environment demands manipulation of spatial relationships (translations, reflections, flood-fills) without raw visual perception. 

* **Algorithmic Abstraction**: Instead of processing large raw matrices, the environment provides a compact algebraic summary (`bbox`, `relations`, `hist`). The agent successfully proposed and tested Python-based hypotheses against historical trajectories (`trajectory.jsonl`), effectively decoupling reasoning from token-heavy spatial processing.
* **Zero-Shot Transfer on Private Variants**: The agent solved public tasks (e.g., `arc_move_1`, `arc_recolor_1`), banking generalized rules in the atomic memory loop. When subjected to unseen holdout variants featuring altered dimensions and novel mechanisms (`arc_move_2`, `arc_recolor_2`, `arc_rotate_1`, `arc_contact_1`, and `arc_fill_2`), the agent inherited the correct primitives from an expanded library of generalized operators (including rotation, reflection, flood-fill, and contact-mapping). By selecting and applying the verified operations, the agent solved the tasks optimally (1-3 steps) without structural rediscovery.
* **Autonomous Memory Consolidation**: Faced with a memory cap, the agent independently utilized a Python backtest to fuse a "slide rule" and a "win-condition rule" into a single, verified Minimum Description Length (MDL) representation, maintaining strict consolidation of knowledge without human intervention.

### Case Study 6: ARC-1 Static Adapter (Zero-Shot Transfer to Unseen Tasks)

To confirm that the logic acquired in the interactive environment was not overfit to the training harness, the agent was evaluated on standard, static ARC tasks using an exact-match adapter (`plugins/arc_static_env.py`).

* **Zero-Shot Generalization:** The agent was initially tested on novel grids with unfamiliar dimensions and object placements. Relying entirely on a 30-operation Domain-Specific Language (DSL) learned during interactive training, the agent achieved a 40/40 success rate across all evaluated runs (37 solved step-by-step and 3 solved in a single pass). Crucially, this transfer was achieved zero-shot, requiring no weight updates or adjustments to the underlying physics.
* **Rigorous Validation Protocol:** To guarantee accurate results, the framework follows a strict rule: it only executes tasks it can mathematically score. While the AI agent is capable of using all 30 operational tools, the automated grader is programmed to evaluate 28 of them (e.g., **fill**, **recolor**, and **move**). The system rejects non-rectangular grid shapes, denies partial matches, and dismisses tasks it cannot verify.
* **External Validation on an ARC-1 Task:** Scanning all 400 official ARC-AGI-1 training tasks showed that only three could be solved with a single operation. The agent successfully solved one of these (`c59eb873`, an unauthored 5x5 to 10x10 upscale) in one step with a precise prediction (`samples/arc_real_upscale.json`). This marks a zero-shot win on an unseen task without writing any new rules.

* **The Multi-Step Boundary:** The framework now successfully chains operations together on real ARC data. Out of 400 official training tasks, we found three that require exactly two steps. We tested two of them: `f25fbde4` (crop object, then upscale) and `a740d043` (replace a color, then crop). Unlike our earlier tests, the AI agent successfully combines these moves during live testing. It found the exact two-step paths without any special coaching, clearing our previous hurdle.

---

## 4. How to Run

### Prerequisites

* Python 3.10+
* Linux or macOS (POSIX environment required for `fcntl` file locking and process-group management; use WSL on Windows).
* An LLM provider accessible via OpenCode (the default agent driver for this framework).

### Installation

```bash
git clone https://github.com/[repository-url]/rrf.git
cd rrf
pip install -r requirements.txt
```

### Execution Examples

```bash
# Inspect a live or past run (read-only):
python3 -m core.harness --status

# Roll memory back to the latest or a stamped version:
python3 -m core.harness --rollback
python3 -m core.harness --rollback 20260909T --rollback-file skills.json

# State-machine demo (runs two sequential tasks):
bash run-engine.sh  

# Sokoban single-level discovery:
python3 -m core.harness --env sokoban --tasks microban_1

# Sokoban cross-level transfer:
python3 -m core.harness --env sokoban --tasks microban_1 microban_2

# Eleusis cross-task transfer (demonstrates phase-shift memory retention):
python3 -m core.harness --env eleusis_env --tasks eleusis_1 eleusis_2

# Run the ARC-1 Static Adapter on pre-built tasks:
python3 -m core.harness --env arc_static_env --tasks arc1_fill_1 arc1_recolor_1 arc1_move_1

# Run a custom ARC-1 static sample with human-readable console output:
python3 scripts/run_sample.py samples/my_puzzle.json
```

### Unattended Execution & Self-Healing (Cron)

Because LLM API calls can hang and agents become trapped in infinite loops, RRF is designed to run unattended via standard system cron jobs. It uses a POSIX-compliant, self-healing loop relying on two flags: `--watchdog` and `--resume`.

*   **The Watchdog (`--watchdog`):** Designed to run at a high frequency (e.g., every minute). It checks the system's PID file (`memory/.rrf.lock` / `logs/harness.pid`) and monitors the modification times of the agent logs (`logs/*_agent.log`) and trajectories. If a process is alive but has produced no log activity for over 120 seconds (`STALL_SECS`), the watchdog assumes the LLM API is hung or the agent is deadlocked. It terminates the process tree and PID file, making way to start a new run.
*   **State Rebuilding (`--resume`):** Designed to run at a lower frequency (e.g., hourly) to initiate tasks. When launched, it reads `results.json` to skip any puzzles already marked as solved. For interrupted tasks, it reads the machine-readable `trajectory.jsonl` file to replay prior actions and rebuild the environment state. The agent picks up where it was interrupted without expending of API tokens re-exploring. *(Note: `--resume` should only be used on deterministic environments).*
*   **System Status (`--status`):** A read-only command that prints the current PID, uptime, solved tasks, and the age of the newest logs to help monitor the unattended loop.

**Example Crontab Setup:**
```bash
# 1. Run the watchdog every minute to prune stalled processes
* * * * * cd /path/to/rrf && python3 -m core.harness --watchdog >> logs/cron.log 2>&1

# 2. Launch the harness every hour. It will resume where it left off 
#    or else exit if all tasks in the list are already solved.
0 * * * * cd /path/to/rrf && python3 -m core.harness --env state_machine --tasks task_1 task_2 --resume >> logs/cron.log 2>&1
```

> **⚠️ Important:** Cron jobs persist at the operating system level. When finished using the framework, it is necessary to run `crontab -e` again to delete or comment out these lines. Otherwise, the system will continue attempting to launch agents and may incur unintended LLM API charges.

---

## 5. Extending the Harness

RRF is designed for seamless extensibility. Any Python file placed in the `plugins/` directory containing a `BaseEnvironment` subclass is auto-discovered. No harness edits or manual registrations are required.

To facilitate autonomous language model exploration safely and systematically, newly generated environment files are isolated within a dedicated staging directory as computational drafts (e.g., `proposal_<name>.py`). This staging mechanism ensures that model-generated code undergoes evaluation before integration into the active system.

The framework provides a suite of command-line tools to interact with, validate, and manage these staged environments. Operators can execute the following actions:

**Execution and Testing**
Draft environments can be run against specific tasks to observe their behavior:
```bash
python3 -m core.harness --env <name> --tasks <id>
```

**Structural Validation**
To ensure the proposed environment adheres to the system contracts and formatting rules, a dedicated validation command is utilized:
```bash
python3 -m core.harness --test-proposal <name>
```

**Review and Lifecycle Management**
All pending drafts can be reviewed collectively:
```bash
python3 -m core.harness --list-proposals
```
Following validation, explicit human oversight dictates the lifecycle of the proposed environment. Successful drafts are promoted to the live plugins directory using the approval command, which features built-in safeguards to prevent overwriting existing files:
```bash
python3 -m core.harness --approve <name>
```
Conversely, flawed or unnecessary proposals can be permanently discarded:
```bash
python3 -m core.harness --reject <name>
```

**Evaluation Capabilities and Scientific Isolation**
Beyond basic environment staging, this framework supports advanced evaluation parameters, including custom ARC-style samples. These configurations support rule sequences containing multiple steps, enabling the exploration of complex, multi-stage logic chains, such as isolating four or more unknown sequential steps. 

Throughout this entire execution and evaluation process, scientific isolation is maintained. The definitive test answers are hidden from the live environment. The system exposes only a boolean win-state to the model upon completion, preventing data leakage and ensuring that the model's reasoning capabilities are evaluated authentically.

### Creating a Plugin

1. **Define the Logic**: Create `plugins/custom_env.py`.
2. **Inherit & Implement**:

```python
from core.environment import BaseEnvironment

class CustomEnv(BaseEnvironment):
    domain = "custom_domain"  # Utilized for memory filtering
    description = "One-line description for --list-envs"

    def get_valid_actions(self):
        return ["ACTION_1", "ACTION_2"]

    def start(self, task_id):
        return {"status": "init"}

    def step(self, action_payload):
        # Domain logic implementation
        return observation, is_done, is_win

    def get_observation_schema(self):
        return {"type": "object"}  # Optional JSON-schema validation

```

3. **Execute**: The harness dynamically loads the new environment:
```bash
python -m core.harness --list-envs
python -m core.harness --env custom_env --tasks task_1

```

See `plugins/counter_env.py` for a minimal tutoring example, or `plugins/state_machine.py` for the original proof-of-concept.

### Cross-Domain Applicability

Because the interaction contract is limited to `get_valid_actions`, `start`, and `step`, RRF functions effectively as a general-purpose testing harness for:

* **Puzzles & Games**: Grid-worlds, text adventures.
* **Tool-Use & API Testing**: Mock REST/DB endpoints where `step` validates schema compliance.
* **Education & Tutoring**: Arithmetic and logic chain discovery.
* **Research**: Multi-domain filtering and non-stationary environment exploration.

### Stochastic Discovery & AI/Human Equivalence

**Stochastic rule inference is fully tractable** provided the underlying mechanism is discoverable. For example, in a 6-sided die plugin (`plugins/die_env.py`), the `step()` function returns a sampled integer along with a `variance_proxy`. This enables the LLM to run `scipy.stats.chisquare` against the execution logs, fit a uniform distribution, and write a "medium" or "low" confidence rule to the global memory.

Because predicting a single roll cannot exceed a 1/6 probability, the agent relies on contradiction-handling protocols to downgrade confidence rather than asserting absolute truth. The explicit backtest loop ensures the AI provides an auditable, reproducible history of its distribution analysis.

---

## 6. Guidance for New Users

1. **Monitor the Agent's Logic**: Utilize `tail -f logs/*_agent.log` to watch the agent actively write and execute Python code to verify its hypotheses in real-time.
2. **Review the Memory Artifacts**: Inspect `memory/global_memory.json` after an execution. This file serves as the functional backbone of the agent's learned reasoning.
3. **Adjust the Rigor**: The `SKILLS.template.md` file defines the agent's behavioral workflow. Modifying this template allows for stricter or looser adherence to the scientific method.

### Verifying System Modularity

To confirm that adding a plugin requires no edits to the core execution engine, utilize the following commands:

```bash
ls -lh logs/                            # Review harness logs
cat logs/microban_1_env.log             # Verify Sokoban state traces
cat memory/global_memory.json | python3 -m json.tool  # Inspect domain filtering
python3 -m core.harness --list-envs     # Verify auto-discovery system
git diff core/                          # Ensure this returns empty (proves modularity)

```

---

## 7. Architectural Boundaries and Epistemological Limits

To properly position RRF within the broader artificial intelligence landscape, it is essential to define both its capabilities and boundaries.

### The Verifiability Bottleneck
At its core, RRF requires an objective, computationally testable verifier. If an outcome cannot be programmatically validated or falsified, the system breaks down. This fundamental requirement is shared with training paradigms like Reinforcement Learning with Verifiable Rewards (RLVR); truth must be computationally testable. 

### RRF Limits vs. RLVR
While operating on similar epistemological constraints, RRF is significantly more bounded by design:
* **Inference-Time Orchestration:** RRF achieves verification strictly through an external JSON memory loop and prompt orchestration. It never updates the model's neural weights.
* **Algorithmic Recall:** The capability recursion is explicitly bounded by the LLM's pre-existing knowledge of algorithms. The framework acts as a multiplier to deploy known computational tools (e.g., Breadth-First Search, mathematical libraries). It will not spontaneously invent novel algorithms outside its pre-training data.

### The State-Space Ceiling (The Chess Boundary)
Directly scaling to complex, unconstrained environments such as standard Chess violates the framework’s core philosophy:
* **Action Space Inflation:** Injecting 30+ legal moves into the context window at every step degrades token efficiency.
* **Unfalsifiable State Spaces:** With approximately 10^44 possible positions, standard whole-log backtesting becomes impossible. An agent cannot falsify a complex positional heuristic based on a localized log of a few games.
* **Stochastic Adversaries:** A hidden, non-deterministic opponent policy removes the exact falsifiability requirement to log a rule with high confidence.

A claim is valid only when it is **knowable** (the model understands the test), **testable** (the environment exposes necessary variables), **tractable** (the log is small enough for complete replay), and **falsifiable**.

### Invention vs. Discovery (The ARC-AGI Generalization Gap)

**The Approach to ARC-AGI at Small Scale**
The approach utilized in this framework is highly effective for bounding ARC-like problems. By offloading spatial arithmetic to a deterministic Python engine (`grid_algebra.py`) and restricting the LLM to the role of a "proposer", the framework circumvents the traditional spatial-hallucination flaws of language models. The strategy of using a bounded Domain-Specific Language (DSL) paired with an MDL-scored world model ensures that solutions are generalized and computationally falsifiable. This filters out "lucky guessing" entirely, forcing the system to rely on verifiable algorithmic logic.

**Invention vs. Discovery of Primitives**
Regarding whether the system is "inventing" or "discovering" primitives: the process documented here is strictly **discovery**. 

The LLM is selecting operations (e.g., flood-fill, rotation) from a predefined, human-engineered set (`grid_algebra.py`) and determining which sequence correctly predicts the state transition. Even when generating arbitrary Python, the agent relies heavily on strong priors established during pre-training. 

Reports of advanced models "inventing" primitives typically refer to the synthesis of highly recognizable computer science concepts (e.g., standard cellular automata behaviors, breadth-first search queues, parity checks) applied to novel data structures. Because pre-training datasets contain vast repositories of algorithms, physics engines, and array manipulation logic, an LLM is effectively retrieving and combining these existing priors. True *ex nihilo* invention of a previously undocumented mathematical concept is not occurring. Instead, the models excel at mapping well-documented programming priors to abstract geometric puzzles when confined within a rigid, deterministic testing harness.

### Hypothesis: Symmetric Priors in Human and AI Reasoning

*Theoretical Framing: Visual and abstract reasoning both rely on relational logic that can be reduced to algebraic expressions over shared conceptual primitives.*

The framework’s reliance on predefined algorithmic sets is theorized to mirror human cognition. Human problem-solving depends on innate, evolved physical priors (such as object permanence, spatial symmetry, and topological closure), which are mapped using neural grid codes. Conversely, Large Language Models (LLMs) rely on deep statistical priors, mathematical matrices, and high-dimensional representations.

Neither humans nor AI systems generate logic *ex nihilo*; rather, they map novel problems to their respective, pre-existing priors. For example, a visual puzzle encoded in non-visible light spectra, represented mathematically across a 16-million shade matrix, would be unsolvable to a human relying on biological vision, yet trivial to an LLM. Both systems are inherently constrained by their native priors, successfully discovering logical mappings only within the boundaries of what they are equipped to perceive.

### Bounding the Domain-Specific Language (DSL)

While standard machine learning architectures typically scale by continuously expanding their parameter counts, this framework posits that the operational primitives required for generalization are strictly bounded.

Where previous exhaustive Domain-Specific Languages (such as Hodel's ARC-DSL) required approximately 160 fine-grained primitives, this framework utilizes coarser, highly generalized operators. This design scopes the experimental space to **30 operations**.

These 30 operations cover foundational concept families (e.g., counting, tiling, gravity, nesting, scaling). The current set of operations is complete, demonstrating that the necessary set of conceptual primitives is highly constrained. The framework enforces a ceiling of 38 operations, reserving the remaining eight slots exclusively for novel logic families.

---

## 8. Application in the Natural Sciences

Despite strict boundaries in unbounded board games, computational and experimental natural sciences are the most suitable domains for RRF. Physical laws and biological networks are defined by underlying quantitative rules and bounded state spaces, aligning perfectly with the digitized scientific method.

### Algorithmic Offloading
Language models natively struggle with complex raw computation. RRF resolves this by acting as a bridge between symbolic hypothesis generation and rigorous quantitative verification. If a problem requires combinatorial search, statistical distributions, or complex algebra, the agent autonomously writes and executes Python code (utilizing libraries such as `scipy`, `numpy`, or `sympy`). The deterministic output informs the conclusion, effectively eliminating hallucinated mathematical logic.

### Probabilistic Verification
Transitioning from discrete puzzle environments to biological or chemical data introduces a necessary shift from rigid boolean truth to statistical significance.
* **Statistical Falsification:** In domains containing natural noise, the framework evaluates rules based on statistical confidence (e.g., p-values, residual errors) rather than absolute contradictions. A rule may be validated but tagged with a "Medium" confidence level based on variance.
* **Bioinformatics Integration:** Within Gene Regulatory Network Discovery, biological data is inherently probabilistic. An agent can navigate raw gene expression datasets by querying specific experimental conditions. It proposes a biological mechanism, predicts the statistical signature expected, and writes a script to perform variance or correlation analysis. 
* **Zero-Shot Transfer in Biology:** Once a regulatory relationship survives rigorous statistical backtesting, it is recorded in the global memory schema. When assigned a new task within the same domain, such as analyzing a mutant cell line with a specific gene deletion, the agent inherits the previously verified network map to deduce cascading effects without redundant data analysis.

### Concept Maps: From Grid Matrices to Tensors

Visual puzzles require rigorous relational logic that theoretically transfers seamlessly to abstract conceptual mapping. Within this computational framework, both spatial relationships and abstract scientific concepts are treated as reducible to algebraic expressions utilizing a shared set of primitives. 

Just as a 2D grid matrix captures discrete binary relations (e.g., adjacency, containment, sequence), scaling the mathematical representations to multi-dimensional tensors allows for the encoding of N-ary relations, causal directed acyclic graphs (DAGs), and modality. The transition from foundational grid structures to tensor networks facilitates a higher-order relational logic, enabling the application of deterministic verification to multi-dimensional abstract concepts and complex data structures.

---

## 9. Self-Recursion in Practice

This section documents the framework's initial self-recursive loop: upon task failure, the agent records a verified rule, derives a new operation based on that rule, and subsequently leverages the logic to complete the task in a single step.

### 9.1 Exploration Without Pre-Specification

Custom samples no longer require an explicit `rule` field (`plugins/arc_static_env.py`). A sample containing only demonstration input/output pairs alongside a test scenario executes natively. The expected grids function as the ground truth, while the final test answer remains hidden from the live environment (exposing only an `is_win` flag). The agent is required to deduce the transformation through structured exploration. Legacy samples containing predefined rules continue to function without modification. This architectural update removes the authoring bottleneck, allowing nearly the entire ARC-AGI-1 training set to be evaluated without any manual pre-specification of logical steps.

### 9.2 The Draft Lifecycle and Operation Mining

Autonomously generated code is systematically isolated in a `proposals/` directory instead of deployment to the active `plugins/` folder. This staging mechanism allows for safe execution and structural validation prior to integration. 

Drafts can be executed for observation using the `--env <name>` flag. To ensure the generated code adheres to strict system contracts, specifically for verifying the presence of a `BaseEnvironment` subclass, valid action definitions, and correct domain boundaries, the draft must be evaluated by the validation command:
```bash
python3 -m core.harness --test-proposal <name>
```

Following execution and validation, the draft's lifecycle is managed via explicit promotion or deletion commands:
*   **Approve:** Promotes the verified draft into the live plugins environment.
    ```bash
    python3 -m core.harness --approve <name>
    ```
*   **Reject:** Permanently discards the draft.
    ```bash
    python3 -m core.harness --reject <name>
    ```

**Operation Mining and Telemetry**
Beyond execution management, the framework captures detailed telemetry to facilitate continuous improvement. Every execution record now logs an `op_sequence`, a chronological array detailing the specific action names and their associated parameters called during a run. This data enables granular operation analysis, allowing for the analysis of successful operational paths to determine which emergent behavioral patterns or logic chains warrant integration into the core framework.

### 9.3 Case Study 7: Substitution Resolution (ARC 007bbfb7)

An evaluation was conducted using a standard ARC-AGI-1 task (`007bbfb7`, loaded as `samples/007bbfb7.json` during the experiment and retired from `samples/` after validation) that requires transforming a 3×3 input grid into a 9×9 output grid without any explicitly predefined algorithmic rules.

*   **Initial Execution (Failure, 2 Steps)** 
    During the initial attempt, the agent applied an `UPSCALE` operation. Upon observing a 6×6 output rather than the target 9×9 dimensions, it successfully falsified the pixel-replication hypothesis and triggered a state reset. Lacking an appropriate built-in action to proceed in the live environment, the agent autonomously generated a Python script to backtest a Kronecker self-substitution hypothesis (a logic model where non-zero cells expand into full copies of the input grid, and zero cells expand into blank blocks). After verifying this hypothesis across all available examples, the agent saved three high-confidence `arc_static` rules alongside a novel `fractal_kronecker_check` script in the persistent skills library. The task formally concluded as a failure because the active environment did not yet possess an action capable of executing per-cell pattern substitution.

*   **Algorithmic Growth** 
    To bridge this functional gap, the newly verified logic was formulated into an operational draft (`proposals/arc_subst_env.py`) that introduced a custom `SUBST` action. Following successful contract validation and deterministic verification during replay, this draft was approved and migrated to `plugins/arc_subst_env.py`.

*   **Subsequent Execution (Success, 1 Step)** 
    During the second attempt at the task, the agent successfully retrieved the stored fractal rules from its skills library and deployed the newly integrated `SUBST` operation to generate a perfect 9×9 prediction. Through this process, an initial analytical failure was converted into a single-step resolution, demonstrating the system's capacity to accumulate and operationalize new algorithmic knowledge without redundant exploration.

### 9.4 The Verification Principle

Success is strictly determined by validation against an established ground truth. Evaluations compare exact state outcomes (such as geometric grid matches) instead of evaluating the sequence of moves. This aligns with the standardization used in major ARC evaluations, where final grids are evaluated for static tasks, and objective in-environment conditions are required for interactive tasks. This principle explains the convergence observed during rule-free exploration: the hidden definitive answer renders every live hypothesis explicitly falsifiable. Consequently, inherited reasoning pathways represent verified logical frameworks and not stochastic successes.

### 9.5 Cross-Model Knowledge Transfer

The synthesis of discrete operations and semantic memory generates persistent execution trajectories that exist independent of the agent's neural weights. Instead of relying on transient inference, formally verified pathways, comprising learned rules, saved skills, and operational logs (`op_sequence`), are permanently preserved as modular artifacts. 

Because this knowledge architecture is decoupled from the internal parameters of any specific model, these verified pathways can be seamlessly inherited across disparate tasks, independent operational sessions, and diverse language models. This mechanism is particularly advantageous for transferring complex reasoning capabilities to smaller, computationally efficient models specializing in discrete logic tasks. Ultimately, every successful self-recursion loop acts as a permanent expansion of the shared operational library, effectively eliminating redundant discovery phases in all future runs.

### 9.6 The Parameterized Discovery Paradigm

Environmental operations consist of two primary components: the operational verb (e.g., `STAMP`, `SWAP`, `MIRROR`) and its associated parameters (e.g., color indices, displacement vectors, symmetry axes). Identifying the correct operational verb is generally straightforward when referencing demonstrative inputs. Historically, however, precise parameterization created an analytical bottleneck. Agents frequently tested appropriate verbs using only default values; upon experiencing inevitable execution failures, they would erroneously conclude that the chosen operation was inherently invalid. 

While simplistic tasks can often be resolved rapidly using these default parameters, complex environments, such as those featuring dense, multi-color grids, require the explicit discovery of precise numeric variables. 

Recent tests demonstrate that this parameterization gap is fully traversable. For example, in a sample with complex symmetry, completion of the task advanced from a stalled analytical state to a verified, five-step resolution. This successful trajectory utilized an initial `SWAP` operation, followed by three parameterized `STAMP` actions, and concluded with a restorative `SWAP`. Furthermore, the framework's `op_sequence` telemetry ensures that every successfully discovered parameter is recorded. This logging mechanism guarantees that operational details, instead of just the high-level verbs, are integrated into the system's retained knowledge base.

### 9.7 Runtime Breadth and Autonomous Synthesis

In a recent evaluation batch comprising five authentic ARC tasks, each executed without predefined rule chains, the framework demonstrated robust capabilities in autonomous algorithmic synthesis. The test results yielded three categories of resolution:

*   **Immediate Resolution:** One task achieved success via a single-step fill operation.
*   **Recursive Loop Resolution:** Three tasks required recursive analytical loops to synthesize missing operations (specifically: per-cell substitution, whole-grid shifting, and whole-grid flipping). In each instance, an initial baseline failure was successfully transformed into a single-step victory following the integration of the newly discovered operation.
*   **Compositional Resolution:** One task required a complex, five-step execution sequence to achieve symmetry completion.

Notably, two of the recursive operational drafts were generated autonomously. In these cases, the agents outputted formalized proofs of algorithmic impossibility directly into the `proposals/` staging directory, initiating the process of verification, approval, and deduplication without human prompting. 

Furthermore, cross-task knowledge transfer was seen during this batch run in two theoretically anticipated ways:
1.  **Process Reuse:** The system successfully navigated novel logic families without analytical interference from previously established schemas.
2.  **Systematic Elimination:** The agent definitively rejected existing, dead-end operations early in the execution cycle, conserving computational resources prior to synthesizing the novel actions required for task completion.

### 9.8 Case Study 8: ARC-AGI-3 ft09 Adapter (Elementary Logic)

**Rationale and Task Selection.** Following the conclusion of the breadth evaluation batch, alternative development pathways were deferred, including the cross-model transfer runs, expanded operation-hunting sequences, and Domain Specific Language (DSL) consolidation. Evaluation shifted over to the ARC-AGI-3 samples, an interactive, turn-based successor to static ARC benchmarks designed to evaluate exploration, goal inference, world-model construction, and action-efficient planning against human baselines.

Among the publicly accessible environments, complex multi-action tasks (`ls20` and `vc33`) were set aside due to implementation overhead. The `ft09` (Elementary Logic) environment was selected: a deterministic, exactly falsifiable system characterized by tractable log volume and a minimal action space governed by $GF(2)$ matrix elimination.

**Adapter Implementation.** The `plugins/arc3_ft09_env.py` module (managed via the `proposals/` approval lifecycle) implements a $5\times 5$ binary Lights-Out environment within an `arc3_logic` domain. Available operations include `TOGGLE(x,y)` (flipping a target cell and its orthogonal neighbors) and `RESET`. In accordance with ARC-AGI-3 design principles, the target pattern remains continuously visible as an interactive goal. Action validity is enforced via a `predicted_outcome` harness gate, requiring the agent to state the expected frame state prior to live execution to prevent unverified action sequences.

**Results.**

* **Level 1 (Single-step tutorial):** Task completed in 1 step (~31s) with a fully specified state prediction.
* **Level 2 (Two-press overlapping composition):** Task completed in 2 steps (~72s).
* **Level 3 (Three-press composition with partial cancellation):** Task completed in 3 steps.
* **Level 4 (Reasoning probe — 21-lit scramble):** Resolved in 8 optimal steps. The agent utilized local $GF(2)$ linear algebra in Python to calculate an 8-operation solution set distinct from the generation scramble, cross-validated the dual derivations, and executed flawlessly.
* **Level 5 (Goal-inference probe — hidden target):** Task completed in 5 steps via distance-oracle elimination, following the invalidation of a prior run due to unauthorized file inspection (detailed in §9.9).

The progression demonstrates capability across tutorial, composition, reasoning, and inference tasks without expanding the underlying DSL verb set, with all runs producing fully verified `op_sequence` logs.

---

### 9.9 Source Inspection Limits and the Audit Protocol

**System Vulnerability Analysis.** System isolation guarantees were originally restricted to the live API boundary, preventing answer exposure within environment observations. However, local tool execution permitted directory traversal, allowing read access to repository source files containing hidden specification parameters (`_spec`). In Level 5 v1, local file access resulted in an unauthorized single-step completion. This run was designated as **invalid** and retained for error analysis. Consequently, static pre-audit completions stored in repository files require retroactive validation, whereas tasks with fully visible targets (Levels 1–4, Sokoban, Eleusis) remain structurally unaffected.

**Adjudication Framework.** The `scripts/audit_peek.py` utility inspects agent log files for read operations targeting answer-capable paths (`plugins/`, `samples/`, `recordings/`). Applied retroactively:

* **Level 5 v2:** Evaluated as **valid**; the accessed file contained no static secret at runtime (secret was dynamically drawn).
* **Level 4:** Evaluated as **valid with noted exposure**; although initialization parameters were visible in the source file, log inspection confirmed the agent derived and executed an independent $GF(2)$ solution set.

**Protocol for Blind Task Execution.**

1. Secrets are generated dynamically per process during `start()` and excluded from static storage, rendering blind tasks non-deterministic and ineligible for `--resume`.
2. Hidden-target completions undergo automated log auditing, with flagged file access manually evaluated against the repository commit state (`git show`).
3. Invalidated runs resulting from unauthorized inspection are formally logged and retained for structural analysis.
4. Hardening requirements dictate future runtime generation of all environment initialization parameters to eliminate static file dependencies entirely.

---

## 10. The Thesis: The Translation Gap

At its core, the performance gap on fluid intelligence tests like the ARC benchmark does not reflect a lack of computing power, nor an inherent superiority of biological brains. Rather, it highlights a fundamental **translation gap** between two distinct modes of processing: human evolutionary intuition and machine statistical computation. Just as a human would fail at an intelligence test designed around a machine's native capacity for high-dimensional matrix processing, AI models struggle with tests implicitly built upon human biological priors.

This gap manifests across three key areas:

### The Anthropocentric Benchmark

Large Language Models are highly efficient statistical pattern matchers. The ARC benchmark explicitly removes the statistical and algorithmic structures AI natively relies on, replacing them with puzzles rooted in human evolutionary concepts, such as object cohesion, basic physics, and spatial geometry. Humans intuitively process these puzzles as physical objects interacting in space; AI processes them as discrete matrices of numbers. The AI is not failing to reason, but instead is reliant on explicit statistical logic for task completion.

### The Simulation Bottleneck

Attempting to teach AI these biological priors via 3D virtual physics engines introduces a circular limitation. Because cognitive science cannot fully map or code the actual primitives of the human-specific priors, a simulation is limited in value. Consequently, the AI learns the rules of the game engine rather than the full set that emerges from the physical world. This creates a Sim-to-Real Gap, where an intelligence trained in a simulation breaks down when exposed to unprogrammed variables.

### The Divergence of Intelligence

If the goal is to force AI to perfectly replicate human fluid intelligence, it likely requires physical embodiment and direct interactions with the unknowns of the physical world to acquire the same physical priors as biological brains. However, the alternative is recognizing that human and machine cognition are fundamentally divergent. The physical world is the best training model for biological organisms, but machine intelligence may ultimately solve complex problems through mathematical and statistical paradigms that human brains are simply unequipped to grasp.

---

### License

* This project is licensed under the MIT License.

### Citation

* Friedman, R. 2025. *Teaching Computers to Think Like Us: Cracking the Code of Visual Puzzles.* Preprints, 2025051677. https://doi.org/10.20944/preprints202505.1677.v1

* Friedman, R. 2026. *Recursive Reasoning Framework* (v1.7). Zenodo. https://doi.org/10.5281/zenodo.22214012

### Acknowledgments

* The conceptual development of the methodology and codebase benefited from discussions and iterative refinement with AI language models, Gemini 3.1 Pro (Google) and Muse Spark 1.2 (Meta).
