# AI usage logs

Raw exports of every AI session used for this assignment, unedited, including dead ends.

| File | Tool | What |
|---|---|---|
| `claude-code/01-first-session.jsonl` | Claude Code | first session: scene inspection, decisions, skeleton (started from another project folder) |
| `claude-code/02-main-session.jsonl` | Claude Code | everything after: pipeline, validation, review, write-up, Brev batch; copied at submission, so it ends with this copy |
| `antigravity/step3-robot-control.jsonl` | Antigravity CLI | wrote `src/robot_control.py` |
| `antigravity/step4-robot-camera.jsonl` | Antigravity CLI | step 4 attempt; its headless mode could not write files |
| `antigravity/ping*.jsonl` | Antigravity CLI | write tests before later steps |

The Claude Code files are JSON lines as Claude Code stores them, one event per line.

**Note on a credential in the logs.** In the first session I pasted a Kaggle API token into the chat by
mistake (`01-first-session.jsonl`). I revoked it right away and created a new one, so the token in the log
no longer works. I left the log unedited, as the assignment asks.
