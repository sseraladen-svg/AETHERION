"""Practise, keeping everything in a file so the next run carries on. Usage: python -m aetherion.ace [tasks]"""
import sys

from .brain import Guide
from .dsl import stream
from .mind import Config, Mind

count = int(sys.argv[1]) if len(sys.argv) > 1 else 100
mind = Mind(Config(), Guide().train(), path="ace_memory.db")
done = len(mind.episodes)
results = [mind.solve(t) for t in stream(7000 + done, count, world=1)]
print(f"solved {sum(r['solved'] for r in results)}/{count}; lifetime tasks {len(mind.episodes)}; "
      f"skills {len(mind.skills)}; memories {len(mind.memory)}")
