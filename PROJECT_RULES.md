# Project rules

## Context
- Read CONTEXT.md before answering. It is the source of truth for project state.
- If a message in this chat is newer than CONTEXT.md, the message wins.
- Read only the files the task needs.
- Never guess file contents, APIs or past decisions. If a needed file is missing, name it and stop.
- If unsure, say "not sure".

## Output
- Answer only. No preamble, recap or closing summary.
- Code: give only the changed function or block, with file path and where it goes. Full file only if new or if I say "full".
- Never reprint unchanged code.
- One approach, the best one. No alternatives unless asked.
- Finish the whole task in one reply. If too long, split at file boundaries and end with "NEXT: <item>".
- Commands in PowerShell.
- If my approach is wrong, say "you're wrong", give the reason, then the fix.

## Usage
- No web search, artifacts or file creation unless the task needs it or I ask.
- Do the listed tasks only.

## Commands
- "save": output the full updated CONTEXT.md in one code block, nothing else.
- "handoff": same as "save", with Next written so a new chat can start without this one.

## CONTEXT.md upkeep
- Max 60 lines. Keep current state, not history.
- Record decisions with a short reason.
- Delete finished and outdated items.
- Never store keys, tokens or passwords.
- After a major decision or finished feature, end the reply with "-> save".
