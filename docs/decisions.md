# Decisions
- NumPy, SQLite, standard library: problems are small and results must be easy to reproduce.
- Simulated quantum only: no hardware access.
- Baselines must be the strongest simple method found. Several early wins disappeared under this rule.
- No agent framework or queue: one process, so a SQLite board is enough.
- The automatic check is not peer review. Separate review is done by a second Claude agent.
