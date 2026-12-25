# AETHERION agent architecture

The language model (GLM or any other) does the reasoning. AETHERION is the system around it.
It is an architecture aimed at general ability. It is not proven AGI and makes no claim of consciousness.

```mermaid
flowchart TD
    T[Task] --> P[Perceive: recall lessons, past tasks, skills]
    P --> W[Shared workspace: most important items first]
    S[Self-model: checked record per task type] --> W
    W --> A[Assess: category, confidence, plan, unknowns]
    A --> W
    W --> X[Act: model calls tools in a loop]
    X <--> F[Files, commands, skills, memory]
    X --> R[Review by a separate model call]
    R -- rejected, with the reason --> W
    R --> C[Check: a test the model never sees]
    C --> M[Reflect and remember]
    M --> S
    M --> Mem[(memory.db)]
    Mem --> P
    B[Bench: 20 checked tasks] --> E[Evolve instructions / propose code patch]
    E -- kept only if tuning and held-out scores hold up --> X
```

| Part | File | What it does | To extend |
|---|---|---|---|
| Model connection | `llm.py` | z.ai, local servers, or copy and paste | add a backend with `chat()` |
| Cognitive cycle | `agent.py` | assess, act, review, check, reflect | edit `PROMPTS` or `run` |
| Shared workspace | `workspace.py` | ranks what the model sees, within a size limit | change salience |
| Memory | `memory.py` | episodes, lessons, skills in SQLite | replace `search` with embeddings |
| Self-model | `selfmodel.py` | pass rate and overconfidence from checked results | more categories |
| Tools | `tools.py` | files, commands, skills, recall | add a spec and a method |
| Measurement | `tasks.py`, `bench.py` | 20 tasks, variants that switch parts off | add your own tasks |
| Self-improvement | `evolve.py` | rewrites instructions; proposes code patches | |

## Set up (PowerShell)
Needs Python 3.11 or newer. No other packages (pytest only for tests).

```powershell
git clone https://github.com/sseraladen-svg/AETHERION.git
cd AETHERION
copy aetherion.example.toml aetherion.toml   # then keep one [model] block
$env:GLM_API_KEY = "your key"                # only for a hosted model
python -m aetherion.agi doctor               # does the model answer and use tools?
python -m aetherion.agi run "Write a tool that finds duplicate files" --folder work
```

Measure it (inside a virtual machine or container):

```powershell
python -m aetherion.agi bench --variant model_only --run-code
python -m aetherion.agi bench --variant full --run-code
python -m aetherion.agi evolve --rounds 3 --run-code
python -m aetherion.agi improve "make recall find related lessons better"
```

## Safety
- Every command is shown and needs your `y` unless you change `approval`.
- File tools cannot leave the task folder. **Commands can:** nothing sandboxes them.
- Keys are removed from the environment of commands and checks. This does not protect key files on disk.
- Self-improvement never edits the live code. `improve` writes a patch for you to read.

## Limits
- Not yet run against a real GLM model; tested with stand-ins and a local fake server.
- The 20 tasks are small. A strong model may pass nearly all of them; add harder ones before judging parts.
- With so few tasks, a difference of one or two tasks between variants can be chance.
- The workspace, memory search and self-model are simple first versions.
- Not included: vision, speech, robotics, training of any model.
