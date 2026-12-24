# Terminal-Bench 2.1 — Loom vs reference harnesses (2026-12-24)


## Local only: every harness on meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K (Splash)

One local model on this Mac behind every harness, the same 256K context each, run at the same time against the same server (so under the same load). Tasks: `--tasks local` — all easy tasks plus a seeded sample of medium ones a local model can finish inside the official timeout. Each row is one trial per task, so a single task's result is noisy: read the totals, and the pooled table when a harness has run more than once. A `-retry` job reruns only the trials that went ungraded (a setup timeout, a Docker daemon that died), later and usually under a lighter load.

| Config | Graded | Passed | Pass rate | Hit timeout | Ungraded (infra) | Cloud cost | Median agent time | Median time, passed |
|---|---|---|---|---|---|---|---|---|
| claude-local | 16 | 13 | 81% | 3 | 0 | $0.00 | 3.0 min | 2.3 min |
| claude-local-r2 | 16 | 13 | 81% | 3 | 0 | $0.00 | 4.3 min | 2.0 min |
| claude-local-r3 | 16 | 14 | 88% | 2 | 0 | $0.00 | 4.4 min | 2.5 min |
| claude-local-r4 | 16 | 15 | 94% | 3 | 0 | $0.00 | 3.8 min | 3.0 min |
| claude-local-r5 | 13 | 12 | 92% | 1 | 0 | $0.00 | 2.1 min | 2.1 min |
| loom-local | 16 | 14 | 88% | 5 | 0 | $0.00 | 4.8 min | 3.8 min |
| loom-local-r2 | 16 | 13 | 81% | 3 | 0 | $0.00 | 5.7 min | 2.7 min |
| loom-local-r3 | 16 | 14 | 88% | 4 | 0 | $0.00 | 4.4 min | 4.3 min |
| loom-local-r4 | 16 | 13 | 81% | 3 | 0 | $0.00 | 4.8 min | 3.0 min |
| loom-local-r5 | 16 | 14 | 88% | 2 | 0 | $0.00 | 6.7 min | 3.3 min |

Nothing here is billed: every call ran on the local model. The harnesses' own cost lines — claude-local ($4.90), claude-local-r2 ($4.29), claude-local-r3 ($5.76), claude-local-r4 ($4.44), claude-local-r5 ($4.89) — price those calls as cloud calls from the model name.

`loom-local-before` is Loom before direct orchestration, stopped after its first tasks: a local orchestrator that only delegated.


### Per task

| Task | Difficulty | claude-local | claude-local-r2 | claude-local-r3 | claude-local-r4 | claude-local-r5 | loom-local | loom-local-r2 | loom-local-r3 | loom-local-r4 | loom-local-r5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| chess-best-move | medium | ❌ 15m AgentTimeoutError | ✅ 5m | ✅ 4m | ✅ 4m | ✅ 4m | ✅ 5m | ❌ 14m | ✅ 4m | ✅ 6m | ✅ 3m |
| cobol-modernization | easy | ✅ 9m | ❌ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError | ✅ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError | ✅ 15m AgentTimeoutError | ✅ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError |
| fix-git | easy | ✅ 2m | ✅ 1m | ✅ 2m | ✅ 2m | ✅ 1m | ✅ 2m | ✅ 2m | ✅ 2m | ✅ 2m | ✅ 2m |
| gcode-to-text | medium | ❌ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError | ✅ 14m | ❌ 15m AgentTimeoutError | ✅ 9m | ❌ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError | ✅ 9m | ❌ 15m AgentTimeoutError | ✅ 7m |
| headless-terminal | medium | ✅ 13m | ✅ 6m | ✅ 7m | ✅ 9m | ✅ 12m | ✅ 11m | ✅ 6m | ✅ 15m AgentTimeoutError | ✅ 9m | ✅ 7m |
| largest-eigenval | medium | ❌ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError | ✅ 15m AgentTimeoutError | ✅ 12m | ✅ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError |
| modernize-scientific-stack | medium | ✅ 1m | ✅ 1m | ✅ 1m | ✅ 1m | ✅ 1m | ✅ 1m | ✅ 1m | ✅ 1m | ✅ 2m | ✅ 1m |
| multi-source-data-merger | medium | ✅ 2m | ✅ 2m | ✅ 1m | ✅ 2m | ✅ 2m | ✅ 1m | ✅ 2m | ✅ 2m | ✅ 2m | ✅ 1m |
| nginx-request-logging | medium | ✅ 2m | ✅ 2m | ✅ 1m | ✅ 2m | ✅ 1m | ✅ 2m | ✅ 3m | ✅ 3m | ✅ 3m | ✅ 2m |
| openssl-selfsigned-cert | medium | ✅ 1m | ✅ 1m | ✅ 1m | ✅ 1m | ✅ 1m | ✅ 2m | ✅ 1m | ✅ 2m | ✅ 2m | ✅ 2m |
| overfull-hbox | easy | ✅ 7m | ✅ 7m | ✅ 5m | ✅ 6m | ✅ 6m | ✅ 13m AgentTimeoutError | ✅ 6m | ❌ 13m AgentTimeoutError | ✅ 3m | ✅ 8m |
| polyglot-c-py | medium | ✅ 3m | ✅ 4m | ✅ 6m | ✅ 3m | ✅ 2m | ✅ 7m | ✅ 6m | ✅ 4m | ✅ 5m | ✅ 7m |
| prove-plus-comm | easy | ✅ 1m | ✅ 1m | ✅ 1m | ✅ 1m | ✅ 1m | ✅ 1m | ✅ 1m | ✅ 1m | ✅ 1m | ✅ 1m |
| query-optimize | medium | ✅ 6m | ✅ 9m | ✅ 12m | ✅ 7m | — | ✅ 15m AgentTimeoutError | ✅ 14m | ✅ 14m | ✅ 13m | ✅ 14m |
| sqlite-with-gcov | medium | ✅ 3m | ✅ 3m | ✅ 2m | ✅ 4m | — | ✅ 4m | ✅ 6m | ✅ 5m | ✅ 5m | ✅ 8m |
| vulnerable-secret | medium | ✅ 1m | ✅ 2m | ✅ 1m | ✅ 2m | — | ✅ 3m | ✅ 1m | ✅ 2m | ✅ 2m | ✅ 3m |

### All trials pooled

| Harness | Trials | Passed | Pass rate | Tasks passed every time | Tasks never passed | Median time, passed |
|---|---|---|---|---|---|---|
| claude | 77 | 67 | 87% | 9 / 16 | 0 / 16 | 2.4 min |
| loom | 80 | 68 | 85% | 11 / 16 | 0 / 16 | 3.0 min |

## Published numbers, same models

| Harness | Model | Benchmark | Score | Source type |
|---|---|---|---|---|
| Vals AI harness | Gemini 4 Argon | TB 2.1, 89 tasks | 57.7% | independent |
| Vals AI harness | Qwen3.8-27B | TB 2.1, 89 tasks | 58.4% | independent |
| Terminus | Qwen3.8-27B | TB 2.1, 89 tasks | 73.0% | self-reported by Qwen |
| Antigravity CLI | Gemini 4 Argon (high) | TB 4.1, 66 tasks | 55.5% | official leaderboard |
