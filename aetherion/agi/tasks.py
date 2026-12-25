"""Twenty tasks with checks the agent never sees. Even numbers are for tuning, odd numbers are held out."""
from __future__ import annotations

import secrets
import subprocess
import sys
from dataclasses import dataclass
from math import comb
from pathlib import Path

from .tools import clean_env


@dataclass
class Task:
    name: str
    prompt: str
    files: dict
    check: str          # Python run after the agent finishes, inside the task folder
    solution: dict      # reference answer, used only to prove that the check can pass

    def setup(self, folder):
        for name, text in self.files.items():
            target = Path(folder) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")

    def verify(self, folder):
        """The check must run to its last line; exiting early with success does not count."""
        done_mark = secrets.token_hex(16)
        script = f"{self.check}\nprint({done_mark!r})\n"  # sent on stdin, so tested code cannot read it from argv
        try:
            done = subprocess.run([sys.executable, "-"], input=script, cwd=folder, capture_output=True, text=True,
                                  errors="replace", timeout=30, env=clean_env())
        except (subprocess.TimeoutExpired, ValueError):
            return False
        return done.returncode == 0 and done_mark in done.stdout


def function_task(name, prompt, module, check, code, files=None):
    return Task(name, f"{prompt} Put it in {module}.py.", files or {},
                f"from {module} import *\n{check}", {f"{module}.py": code})


def bug_task(name, module, broken, fixed, check, symptom):
    return Task(name, f"{module}.py has a bug: {symptom} Fix it.", {f"{module}.py": broken},
                f"from {module} import *\n{check}", {f"{module}.py": fixed})


def answer_task(name, prompt, files, expected, answer=None):
    return Task(name, f"{prompt} Write only the answer to answer.txt.", files,
                f"assert open('answer.txt').read().strip() == {expected!r}", {"answer.txt": answer or expected})


SALES = "region,units,price\nnorth,4,10\nsouth,7,3\nnorth,2,25\neast,9,4\nsouth,1,100\neast,3,5\n"
LOG = "".join(f"2026-01-{d:02d} {'ERROR' if d % 4 == 0 else 'INFO'} user{d % 3} request\n" for d in range(1, 29))

TASKS = [
    function_task("roman", "Write to_roman(n) for 1..3999.", "roman",
                  "assert to_roman(1994)=='MCMXCIV' and to_roman(3999)=='MMMCMXCIX' and to_roman(4)=='IV'",
                  "def to_roman(n):\n    o=''\n    for v,s in ((1000,'M'),(900,'CM'),(500,'D'),(400,'CD'),(100,'C'),(90,'XC'),(50,'L'),(40,'XL'),(10,'X'),(9,'IX'),(5,'V'),(4,'IV'),(1,'I')):\n        while n>=v:\n            o+=s; n-=v\n    return o\n"),
    bug_task("median", "stats", "def median(v):\n    s=sorted(v)\n    return s[len(s)//2]\n",
             "def median(v):\n    s=sorted(v); n=len(s)\n    return s[n//2] if n%2 else (s[n//2-1]+s[n//2])/2\n",
             "assert median([1,2,3,4])==2.5 and median([5,1,9])==5", "median is wrong for lists of even length."),
    answer_task("revenue", "In sales.csv, which region has the highest total units*price?", {"sales.csv": SALES}, "south"),
    function_task("intervals", "Write merge(intervals): merge overlapping or touching [start, end] lists, sorted.",
                  "intervals",
                  "assert merge([[5,7],[1,3],[3,4],[10,11]])==[[1,4],[5,7],[10,11]] and merge([])==[] and merge([[1,9],[2,3]])==[[1,9]]",
                  "def merge(x):\n    o=[]\n    for a,b in sorted(x):\n        if o and a<=o[-1][1]:\n            o[-1][1]=max(o[-1][1],b)\n        else:\n            o.append([a,b])\n    return o\n"),
    answer_task("errors", "In app.log, how many ERROR lines are there for user1?", {"app.log": LOG},
                str(sum(1 for line in LOG.splitlines() if "ERROR" in line and "user1" in line))),
    bug_task("counter", "bank", "def add_item(item, basket=[]):\n    basket.append(item)\n    return basket\n",
             "def add_item(item, basket=None):\n    basket = [] if basket is None else basket\n    basket.append(item)\n    return basket\n",
             "assert add_item(1)==[1] and add_item(2)==[2] and add_item(3,[1])==[1,3]",
             "separate calls without a basket share the same one."),
    function_task("brackets", "Write balanced(text): are (), [] and {} correctly nested? Ignore other characters.",
                  "brackets",
                  "assert balanced('a(b[c]{d})') and not balanced('([)]') and not balanced('(') and not balanced(')') and balanced('')",
                  "def balanced(t):\n    s=[]\n    for c in t:\n        if c in '([{':\n            s.append(c)\n        elif c in ')]}':\n            if not s or s.pop()!='([{'[')]}'.index(c)]:\n                return False\n    return not s\n"),
    answer_task("primes", "What is the sum of all prime numbers below 100000?", {},
                str(sum(n for n in range(2, 100000) if all(n % p for p in range(2, int(n ** .5) + 1))))),
    function_task("lru", "Write class LRU(size) with get(key) (None if missing) and put(key, value); drop the least recently used.",
                  "lru",
                  "c=LRU(2); c.put(1,1); c.put(2,2); assert c.get(1)==1; c.put(3,3); assert c.get(2) is None and c.get(3)==3; c.put(1,9); c.put(4,4); assert c.get(3) is None and c.get(1)==9",
                  "class LRU:\n    def __init__(s,n):\n        s.n,s.d=n,{}\n    def get(s,k):\n        if k not in s.d:\n            return None\n        s.d[k]=s.d.pop(k); return s.d[k]\n    def put(s,k,v):\n        s.d.pop(k,None); s.d[k]=v\n        if len(s.d)>s.n:\n            del s.d[next(iter(s.d))]\n"),
    bug_task("pages", "pages", "def pages(items, per):\n    return [items[i*per:(i+1)*per] for i in range(len(items)//per)]\n",
             "def pages(items, per):\n    return [items[i:i+per] for i in range(0, len(items), per)]\n",
             "assert pages([1,2,3,4,5],2)==[[1,2],[3,4],[5]] and pages([],3)==[]", "the last page can be lost."),
    function_task("wordfreq", "Write top_words(text, n): the n most common words, lowercased, ties in alphabetical order.",
                  "wordfreq", "assert top_words('b a B c a b',2)==['b','a'] and top_words('y x',2)==['x','y']",
                  "import re,collections\ndef top_words(t,n):\n    c=collections.Counter(re.findall(r'[a-z]+',t.lower()))\n    return sorted(c,key=lambda w:(-c[w],w))[:n]\n"),
    answer_task("dependency", "modules.txt lists 'name: what it imports'. Which single module is imported by the most others?",
                {"modules.txt": "a: b c\nb: c\nc:\nd: c a\ne: a c b\n"}, "c"),
    function_task("toposort", "Write order(deps) where deps maps a task to the tasks it needs; return a valid order, raise ValueError on a cycle.",
                  "toposort",
                  "o=order({'c':['b'],'b':['a'],'a':[]}); assert o==['a','b','c']\ntry:\n    order({'a':['b'],'b':['a']}); raise SystemExit(1)\nexcept ValueError:\n    pass",
                  "from graphlib import TopologicalSorter\ndef order(d):\n    return list(TopologicalSorter(d).static_order())\n"),
    bug_task("csvsum", "total", "def total(lines):\n    return sum(int(l.split(',')[1]) for l in lines)\n",
             "def total(lines):\n    return sum(float(l.split(',')[1]) for l in lines[1:] if l.strip())\n",
             "assert total(['name,cost','a,2.5','','b,4'])==6.5", "it crashes on a header row, decimals and blank lines."),
    answer_task("schedule", "Meetings are in meetings.txt as start-end hours. What is the fewest number of rooms needed? "
                "A room is free again the moment a meeting ends.", {"meetings.txt": "9-11\n10-12\n11-13\n10-11\n12-14\n"}, "3"),
    function_task("calc", "Write evaluate(expr) for +, -, *, /, parentheses and spaces, without using eval or exec.", "calc",
                  "assert evaluate('2+3*(4-1)')==11 and evaluate('10/4')==2.5 and evaluate('8-3-2')==3 and evaluate('-2*3')==-6\nimport calc,inspect; s=inspect.getsource(calc); assert 'eval(' not in s.replace('evaluate(','') and 'exec(' not in s",
                  "import ast,operator as o\nOPS={ast.Add:o.add,ast.Sub:o.sub,ast.Mult:o.mul,ast.Div:o.truediv}\ndef evaluate(e):\n    def w(n):\n        if isinstance(n,ast.Constant):\n            return n.value\n        if isinstance(n,ast.UnaryOp):\n            return -w(n.operand)\n        return OPS[type(n.op)](w(n.left),w(n.right))\n    return w(ast.parse(e.strip(),mode='eval').body)\n"),
    function_task("duration", "Write seconds(text) turning strings like '1h30m', '45s', '2d 4h' into seconds; raise ValueError if malformed.",
                  "duration",
                  "assert seconds('1h30m')==5400 and seconds('45s')==45 and seconds('2d 4h')==187200\nfor bad in ('','h','5x','1h junk'):\n    try:\n        seconds(bad); raise SystemExit(1)\n    except ValueError:\n        pass",
                  "import re\ndef seconds(t):\n    t=t.replace(' ','')\n    if not re.fullmatch(r'(\\d+[dhms])+',t):\n        raise ValueError(t)\n    return sum(int(n)*{'d':86400,'h':3600,'m':60,'s':1}[u] for n,u in re.findall(r'(\\d+)([dhms])',t))\n"),
    answer_task("paths", "In a 12 by 12 grid of cells, moving only right or down, how many paths go from the top-left cell "
                "to the bottom-right cell without touching the cell in row 6, column 6 (counting from 1)?", {},
                str(comb(22, 11) - comb(10, 5) * comb(12, 6))),
    bug_task("dates", "age", "from datetime import date\ndef age(born, today):\n    return today.year - born.year\n",
             "from datetime import date\ndef age(born, today):\n    return today.year - born.year - ((today.month, today.day) < (born.month, born.day))\n",
             "from datetime import date\nassert age(date(2000,12,31), date(2026,1,1))==25 and age(date(2000,1,1), date(2026,1,1))==26",
             "people appear a year older before their birthday."),
    function_task("matrix", "Write spiral(matrix): the values in clockwise spiral order starting top-left.", "spiral",
                  "assert spiral([[1,2,3],[4,5,6],[7,8,9]])==[1,2,3,6,9,8,7,4,5] and spiral([])==[] and spiral([[1,2],[3,4],[5,6]])==[1,2,4,6,5,3]",
                  "def spiral(m):\n    o=[]\n    while m:\n        o+=m[0]\n        m=[list(r) for r in zip(*m[1:])][::-1]\n    return o\n"),
]
