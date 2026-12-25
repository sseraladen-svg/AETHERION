# AETHERION agent architecture

The language model (GLM or any other) does the reasoning. AETHERION is the system around it.
It is an architecture aimed at general ability. It is not proven AGI and makes no claim of consciousness.

```mermaid
flowchart TD
    G[Goals: yours first, else practice it invents] --> P[Recall lessons, skills, world facts]
    P --> A[Assess: category, confidence, plan]
    A --> X[Act: predict, run, compare]
    X --> R[Review by a separate model call]
    R -- rejected --> Y[Try another approach] --> X
    R -- accepted --> M[Remember: lesson, record, tested skill, training data]
    M --> P
    M --> E[Exam: fixed tasks, learns nothing]
    E --> C[Code patch: scored on a copy, you promote it]
```

| Capability | How it is done | File | Its limit |
|---|---|---|---|
| Learns skills and keeps them | code from solved tasks, saved only if its test passes | `skills.py` | the model changes only if you fine-tune it |
| Unfamiliar problems | up to 3 other approaches when the reviewer rejects one | `solver.py` | only as good as the model |
| Sets its own goals | splits your mission; invents practice tasks at the edge of its record | `goals.py`, `live.py` | it writes its own practice checks |
| Predicts results | states success or failure before each command and is scored | `world.py` | commands only, not the wider world |
| Improves itself | rewrites instructions; writes code patches scored on a copy | `evolve.py`, `generations.py` | code changes wait for `promote` |

Other parts: `llm.py` (model connection), `agent.py` (cycle), `workspace.py`, `memory.py`, `selfmodel.py`,
`tools.py`, `bench.py` and `tasks.py` (measurement), `training.py`, `web.py` and `web.html` (dashboard).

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

## Run it on a server (Docker, recommended)
```bash
cp aetherion.example.toml aetherion.toml      # model on the same machine: http://host.docker.internal:8000/v1
mkdir -p agent_data work
sudo chown -R 1000:1000 agent_data work       # Linux only; the container runs as user 1000
export GLM_API_KEY=your-key                   # leave out for a local model without a key
docker compose build
docker compose run --rm agent doctor
docker compose run --rm agent goal "your mission"
docker compose up -d                          # works on goals, then practises; exam every 20 cycles
docker compose logs web                       # dashboard address and token (http://localhost:8080)
docker compose logs -f
docker compose run --rm agent status
```
It runs until you stop it (`docker compose down`) and uses your model the whole time, so set a spending limit.

Code changes: `docker compose run --rm agent evolve-code "goal" --run-code`. Read the patch in
`agent_data/generations/`, apply it **on the server, not in the container** with
`git apply agent_data/generations/001.patch`, then `docker compose up -d --build`.

A local model on Linux must listen on an address the container can reach, not only 127.0.0.1.

`agent_data/training.jsonl` collects successful runs. To change the model itself, fine-tune it on that file
with your own tools, then point the config at the new model and compare with `exam --run-code`.

## Safety
- Outside Docker, every command needs your `y` unless you set `approval = "auto"` or pass `--run-code`.
- File tools cannot leave the task folder. **Commands can.** Docker limits the damage to the mounted folders.
- Model-written code has network access, and you should assume it could reach your API key. Use a
  limited key. During `evolve-code` scoring, the unreviewed candidate receives the key.
- Checks can be tricked by deliberately hostile code. Read results that matter.
- A patch is only applied by you. Read it: a higher score can come from gaming the tasks.

## Limits
- Not proven AGI. Its ability comes mostly from the model you connect.
- Not yet run against a real model; tested with stand-ins and a local fake server. GitHub builds and starts the container, but no model has run inside it.
- The 20 exam tasks are small. Add harder ones in `tasks.py`.
