# Directive coverage

Done = built and tested at small scale; it does not mean the method won (see experiment_log.md). Substitute = a stand-in for something not available.
Not done = missing.

| Directive item | State | What exists or why not |
|---|---|---|
| Task processing, planning, tools, reasoning | Done | core.py, system.py; only a calculator tool |
| Episodic and semantic memory | Done | core.Memory |
| Working and procedural memory | Substitute | in core.Memory, not yet used by any run |
| Associative memory | Done | Hopfield experiment |
| Spatial memory | Substitute | maze map stored in memory |
| Temporal, research, experience memory, consolidation | Substitute | research results stored; consolidation experiment |
| Perception, representation, metacognition, goal management | Substitute | toy experiments in rest.py |
| World model | Done | maze experiments (tabular, not latent) |
| Continual, transfer, meta learning | Done | experiments |
| Online, self-supervised, reinforcement, curriculum learning | Done | experiments in rest.py |
| Quantum kernel, variational circuit | Substitute | exact simulation, no hardware |
| Quantum error correction | Substitute | bit-flip repetition code, classical simulation |
| Quantum generative, optimisation, reinforcement learning | Substitute | exact simulation, no hardware |
| Neuromorphic | Substitute | one simulated spiking neuron, Hopfield |
| Evolution, neuroevolution, genetic programming | Done | experiments |
| Causal intervention, counterfactual | Done | textbook linear models |
| Causal discovery | Substitute | links only, no directions; textbook linear data |
| Theorem proving | Substitute | small propositional prover, not Lean or Z3 |
| Robotics | Substitute | simulated 2-joint arm, not ROS or Isaac |
| Specialist research agents | Substitute | proposer and validator roles in researcher.py; fixed rules. An optional local model only sets the order |
| Literature research | Substitute | read by Claude during sessions, not by the program |
| Self-improvement | Substitute | tunes settings; never edits code |
| Continuous running | Substitute | researcher.py resumes on your PC; the GitHub Action starts fresh on each push |
| Dashboard | Done | local page |
| Distributed computing | Substitute | seeds run on all CPU cores |
| Databases | Substitute | SQLite |
| AGI | Impossible to claim | no accepted test or known method; not achieved here |
