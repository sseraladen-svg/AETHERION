# AETHERION

A research project that set out to build artificial general intelligence (AGI) and artificial consciousness.

**Final state: neither was reached.** What exists is an agent architecture that any language model can be
plugged into, plus a set of experiments on smaller systems built along the way. The project is closed.

## What is here
| Part | What it is | State |
|---|---|---|
| Agent (`aetherion/agi`) | wraps your model: memory, tested skills, own goals, command prediction, review, self-patching, dashboard | tested with stand-ins only, **never with a real model** |
| Puzzle mind (`aetherion/ace`) | learns programs from examples; workspace, self-model, confidence, memory, self-change | 30 experiments |
| Small brains (`aetherion/brain.py`) | neural networks trained on grid worlds | tested on unused worlds |
| Early research (`aetherion/*.py`) | 37 toy method tests, code writer, rule evolution, safety study | small scale |
| Console (`interface/`) | browser page: overview, try the puzzle mind, experiment results | runs locally |

## Run the agent on a server
You supply a server with Docker and a model with an OpenAI-compatible address.
```bash
git clone https://github.com/sseraladen-svg/AETHERION.git && cd AETHERION
cp aetherion.example.toml aetherion.toml    # your model's address and name
mkdir -p agent_data work
sudo chown -R 1000:1000 agent_data work     # Linux only
export GLM_API_KEY=your-key                 # skip if your server needs none
docker compose build
docker compose run --rm agent doctor        # does the model answer and use tools?
docker compose up -d                        # agent and dashboard
docker compose logs web                     # shows the dashboard address with its token
docker compose down                         # stop; the agent calls your model until you do
```
On a remote server, reach the dashboard with `ssh -L 8080:localhost:8080 you@server`.

Without Docker (Python 3.11+, PowerShell shown):
```powershell
pip install -e .
copy aetherion.example.toml aetherion.toml
aetherion doctor
aetherion run "your task" --folder work
aetherion web
```
Design, commands and safety: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Experiments and findings
Summary and numbers: [docs/FINDINGS.md](docs/FINDINGS.md).

## Limitations
- **Not AGI, not shown to be conscious.** No accepted test exists for either.
- The agent's ability comes mostly from the connected model. No model was trained.
- The agent has not been run with a real model. Expect first-run fixes.
- Its 20 exam tasks are small; a strong model may pass nearly all, so they may not separate variants.
- It writes its own practice tasks and checks, which can be weak.
- The reviewer is the same model as the worker.
- "World model" means predicting whether a command succeeds, nothing wider.
- Model-written code runs on your machine. Docker limits it; it can still use the network and could reach the API key.
- All experiments use small tasks made inside the project. Results may not transfer elsewhere.

## Not finished
- A real-model evaluation of the agent, and harder exam tasks.
- A self-model that beats a plain average, a second thinking pass that resumes instead of repeating,
  and self-change that searches on unfamiliar tasks.
- A second task domain for the puzzle mind.

## Tests and console
```powershell
pip install -e ".[dev,brain]"
python -m pytest -q
python -m http.server 8000 -d interface     # console, at http://localhost:8000
node interface/check_ace.js                 # browser copy of the mind matches Python
```

## Documents
- [docs/FINDINGS.md](docs/FINDINGS.md): experiments and what they showed
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): the agent
- [docs/ace.md](docs/ace.md), [docs/ace_experiments.md](docs/ace_experiments.md): the puzzle mind
- [docs/experiment_log.md](docs/experiment_log.md): the 37 early tests
- Other files in `docs/` are working notes from earlier stages.
