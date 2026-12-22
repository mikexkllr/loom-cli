# Terminal-Bench 2.1 — Loom vs reference harnesses (2026-12-22)

| Config | Graded | Passed | Pass rate | Hit timeout | Ungraded (infra) | Cloud cost | Median agent time | Median time, passed |
|---|---|---|---|---|---|---|---|---|
| loom-cloud-fixed | 10 | 8 | 80% | 3 | 1 | $10.53 | 15.0 min | 5.4 min |
| loom-cloud | 11 | 7 | 64% | 3 | 0 | $8.91 | 8.1 min | 6.6 min |
| loom-hybrid | 11 | 3 | 27% | 8 | 0 | $0.83 | 15.0 min | 6.7 min |
| terminus-argon | 11 | 3 | 27% | 7 | 0 | $0.55 | 15.0 min | 11.4 min |

Loom cost: every cloud call in the trial's usage log, priced with Loom's table (Gemini 4 Argon at list $4/$20 per MTok, cached input 95% off) — includes trials the timeout killed. Terminus cost: LiteLLM's own estimate, which omits Gemini's thinking tokens.

- Excluded `qemu-alpine-ssh`: tests/test.sh apt-installs curl; the Debian security mirror 404s those package versions (2026-11-19), so the grader dies before testing anything
- Excluded `qemu-startup`: QEMU cannot run in this host's x86 containers: every launch dies with "rosetta error: Unimplemented syscall number 282" (Apple-silicon Docker emulates x86 through Rosetta); OpenCode's and Claude Code's installers also 404 on the Debian security mirror for nodejs (2026-12-21)

### Per task

| Task | Difficulty | loom-cloud-fixed | loom-cloud | loom-hybrid | terminus-argon |
|---|---|---|---|---|---|
| chess-best-move | medium | ✅ 4m | ✅ 4m | ✅ 6m | ❌ 15m AgentTimeoutError |
| cobol-modernization | easy | ✅ 15m AgentTimeoutError | ✅ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError |
| distribution-search | medium | ✅ 4m | ✅ 5m | ✅ 60m AgentTimeoutError | ✅ 14m |
| git-leak-recovery | medium | ✅ 3m | ✅ 8m | ✅ 7m | ✅ 11m |
| make-doom-for-mips | hard | ❌ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError |
| mteb-retrieve | medium | ✅ 26m | ❌ 9m | ❌ 30m AgentTimeoutError | ❌ 30m AgentTimeoutError |
| password-recovery | hard | ✅ 5m | ✅ 7m | ❌ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError |
| path-tracing-reverse | hard | ✅ 28m | ✅ 11m | ❌ 30m AgentTimeoutError | ❌ 8m |
| pypi-server | medium | ✅ 4m | ✅ 7m | ❌ 15m AgentTimeoutError | ✅ 3m |
| qemu-alpine-ssh | medium | ⚠️ NonZeroAgentExitCodeError | ❌ 2m | ⚠️ NonZeroAgentExitCodeError | ❌ 15m AgentTimeoutError |
| torch-pipeline-parallelism | hard | ❌ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError | ❌ 178m AgentTimeoutError | ❌ 15m AgentTimeoutError |
| vulnerable-secret | medium | ⚠️ NetworkConnectionError | ❌ 0m | ❌ 0m | ❌ 15m AgentTimeoutError |

## Local only: every harness on unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M (Splash)

One local model on this Mac behind every harness, the same 256K context each, run at the same time against the same server (so under the same load). Tasks: `--tasks local` — all easy tasks plus a seeded sample of medium ones a local model can finish inside the official timeout. Each row is one trial per task, so a single task's result is noisy: read the totals, and the pooled table when a harness has run more than once. A `-retry` job reruns only the trials that went ungraded (a setup timeout, a Docker daemon that died), later and usually under a lighter load.

| Config | Graded | Passed | Pass rate | Hit timeout | Ungraded (infra) | Cloud cost | Median agent time | Median time, passed |
|---|---|---|---|---|---|---|---|---|
| claude-local | 15 | 10 | 67% | 5 | 0 | $0.00 | 7.0 min | 4.6 min |
| claude-local-r2 | 16 | 13 | 81% | 5 | 0 | $0.00 | 10.9 min | 3.4 min |
| claude-local-r3 | 16 | 10 | 62% | 5 | 0 | $0.00 | 7.3 min | 4.7 min |
| loom-local-before | 3 | 1 | 33% | 2 | 0 | $0.00 | 15.0 min | 15.0 min |
| loom-local-direct | 15 | 10 | 67% | 3 | 0 | $0.00 | 4.6 min | 2.6 min |
| loom-local-head | 16 | 10 | 62% | 4 | 0 | $0.00 | 4.8 min | 2.9 min |
| loom-local-head2 | 16 | 11 | 69% | 6 | 0 | $0.00 | 5.1 min | 4.3 min |
| opencode-local | 15 | 9 | 60% | 5 | 0 | $0.00 | 4.5 min | 2.7 min |
| opencode-local-r2 | 16 | 11 | 69% | 5 | 0 | $0.00 | 6.1 min | 5.4 min |
| opencode-local-r3 | 16 | 11 | 69% | 6 | 0 | $0.00 | 4.2 min | 2.5 min |

Nothing here is billed: every call ran on the local model. The harnesses' own cost lines — claude-local ($5.30), claude-local-r2 ($9.47), claude-local-r3 ($7.90) — price those calls as cloud calls from the model name.

`loom-local-before` is Loom before direct orchestration, stopped after its first tasks: a local orchestrator that only delegated.

- Excluded `qemu-startup`: QEMU cannot run in this host's x86 containers: every launch dies with "rosetta error: Unimplemented syscall number 282" (Apple-silicon Docker emulates x86 through Rosetta); OpenCode's and Claude Code's installers also 404 on the Debian security mirror for nodejs (2026-12-21)

### Per task

| Task | Difficulty | claude-local | claude-local-r2 | claude-local-r3 | loom-local-before | loom-local-direct | loom-local-head | loom-local-head2 | opencode-local | opencode-local-r2 | opencode-local-r3 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| chess-best-move | medium | ✅ 9m | ✅ 12m | ❌ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError | ✅ 14m | ✅ 6m | ❌ 15m AgentTimeoutError | ✅ 4m | ✅ 6m | ❌ 15m AgentTimeoutError |
| cobol-modernization | easy | ❌ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError | ✅ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError | ✅ 4m | ✅ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError |
| fix-git | easy | ✅ 3m | ✅ 3m | ✅ 2m | ❌ 5m | ✅ 1m | ✅ 3m | ✅ 4m | ✅ 3m | ✅ 5m | ✅ 2m |
| gcode-to-text | medium | ❌ 15m AgentTimeoutError | ✅ 12m | ❌ 15m AgentTimeoutError | — | ❌ 15m AgentTimeoutError | ❌ 9m | ❌ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError | ✅ 10m | ❌ 15m AgentTimeoutError |
| headless-terminal | medium | — | ✅ 15m AgentTimeoutError | ❌ 10m | — | — | ❌ 4m | ✅ 4m | — | ❌ 15m AgentTimeoutError | ✅ 15m AgentTimeoutError |
| largest-eigenval | medium | ❌ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError | — | ❌ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError |
| modernize-scientific-stack | medium | ✅ 1m | ✅ 3m | ✅ 6m | — | ✅ 1m | ✅ 2m | ✅ 9m | ✅ 4m | ✅ 2m | ✅ 4m |
| multi-source-data-merger | medium | ✅ 6m | ✅ 3m | ✅ 5m | — | ✅ 1m | ✅ 2m | ✅ 3m | ✅ 2m | ✅ 2m | ✅ 4m |
| nginx-request-logging | medium | — | ✅ 2m | ✅ 1m | — | — | ✅ 1m | ✅ 2m | — | ✅ 2m | ✅ 1m |
| openssl-selfsigned-cert | medium | ✅ 4m | ✅ 1m | ✅ 1m | — | ❌ 1m | ✅ 1m | ✅ 4m | ❌ 2m | ❌ 1m | ✅ 0m |
| overfull-hbox | easy | ❌ 12m AgentTimeoutError | ❌ 13m AgentTimeoutError | ❌ 12m AgentTimeoutError | — | ❌ 5m | ❌ 13m AgentTimeoutError | ❌ 13m AgentTimeoutError | ❌ 13m AgentTimeoutError | ❌ 13m AgentTimeoutError | ❌ 12m AgentTimeoutError |
| polyglot-c-py | medium | ✅ 7m | ✅ 11m | ✅ 7m | — | ✅ 5m | ❌ 15m AgentTimeoutError | ✅ 5m | ✅ 7m | ✅ 9m | ✅ 4m |
| prove-plus-comm | easy | ✅ 1m | ✅ 1m | ✅ 0m | — | ✅ 1m | ✅ 6m | ✅ 4m | ✅ 2m | ✅ 0m | ✅ 1m |
| qemu-startup | medium | ⚠️ NonZeroAgentExitCodeError | — | — | — | ❌ 6m | — | — | ⚠️ NonZeroAgentExitCodeError | — | — |
| query-optimize | medium | — | ✅ 15m AgentTimeoutError | ✅ 10m | — | — | ❌ 15m AgentTimeoutError | ❌ 15m AgentTimeoutError | — | ✅ 15m AgentTimeoutError | ✅ 6m |
| regex-log | medium | ✅ 5m | — | — | — | ✅ 3m | — | — | ✅ 4m | — | — |
| sqlite-with-gcov | medium | ✅ 7m | ✅ 3m | ✅ 5m | — | ✅ 6m | ✅ 5m | ✅ 2m | ✅ 2m | ✅ 6m | ✅ 3m |
| tune-mjcf | medium | ❌ 15m AgentTimeoutError | — | — | — | ✅ 13m | — | — | ❌ 15m AgentTimeoutError | — | — |
| vulnerable-secret | medium | ✅ 4m | ✅ 7m | ✅ 1m | — | ✅ 1m | ✅ 1m | ✅ 1m | ✅ 3m | ✅ 2m | ✅ 2m |

### All trials pooled

| Harness | Trials | Passed | Pass rate | Tasks passed every time | Tasks never passed | Median time, passed |
|---|---|---|---|---|---|---|
| claude | 47 | 33 | 70% | 8 / 18 | 4 / 18 | 4.3 min |
| loom | 47 | 31 | 66% | 6 / 18 | 4 / 18 | 2.9 min |
| opencode | 47 | 31 | 66% | 7 / 18 | 4 / 18 | 2.7 min |

## Published numbers, same models

| Harness | Model | Benchmark | Score | Source type |
|---|---|---|---|---|
| Vals AI harness | Gemini 4 Argon | TB 2.1, 89 tasks | 57.7% | independent |
| Vals AI harness | Qwen3.8-27B | TB 2.1, 89 tasks | 58.4% | independent |
| Terminus | Qwen3.8-27B | TB 2.1, 89 tasks | 73.0% | self-reported by Qwen |
| Antigravity CLI | Gemini 4 Argon (high) | TB 4.1, 66 tasks | 55.5% | official leaderboard |
