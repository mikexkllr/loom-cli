# Loom and Claude Code on the same local model

Terminal-Bench 2.1, 16 tasks, two rounds, 23 December 2026. Both agents ran on
one open-weights model, Muse Glimmer 1.5 30B, on one MacBook. No cloud model
was called and nothing was billed.

## Result

**Loom solved 27 of 32, Claude Code 26 of 32. That is a tie, and Claude Code
was faster.**

| | Loom, round 1 | Claude Code, round 1 | Loom, round 2 | Claude Code, round 2 |
|---|---|---|---|---|
| Solved | **14 / 16** | **13 / 16** | **13 / 16** | **13 / 16** |
| Stopped by the 15-minute limit | 5 | 3 | 3 | 3 |
| … of those, solved anyway | 3 | 0 | 1 | 0 |
| Agent time, all 16 tasks | 111.6 min | 96.0 min | 107.2 min | 88.0 min |
| Agent time, the 12 tasks both solved | 61.8 min | 41.7 min | 48.3 min | 37.5 min |
| Median time per task | 4.3 min | 2.8 min | 5.6 min | 3.5 min |
| Output tokens, all 16 tasks | 210,279 | 158,417 | 191,446 | 164,501 |
| Output tokens, the 12 tasks both solved | 114,672 | 77,898 | 100,921 | 75,206 |

- **Solving tasks: no measurable difference.** Compared task by task in the same
  round, Loom solved 3 that Claude Code failed and Claude Code solved 2 that
  Loom failed (sign test p = 1.0).
- **Speed: Claude Code leads.** On the tasks both solved, Loom needed 1.48 times
  as long in round 1 and 1.29 times in round 2. It was the faster one on 7 of
  those 24 task runs. It also wrote more: 1.47 and 1.34 times the output tokens.
- **The time limit helped Loom.** Four of Loom's 27 solutions came from runs that
  hit the 15-minute limit; none of Claude Code's did. The benchmark grades
  whatever is there at the limit, and that is the official score. Counting every
  such run as a failure instead gives **Loom 23, Claude Code 26**.

## Setup

| | |
|---|---|
| Machine | Apple M4 Max, 64 GB, macOS 26.7.4 |
| Model | `meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K` (30B, 4-bit) |
| Model server | Splash 1.9.1, one instance for both agents |
| Context window | 256K tokens for each agent |
| Benchmark | Terminal-Bench 2.1, run with Harbor 0.26.0, official time limits and graders |
| Containers | Docker 29.10.2, 16 CPUs, 8.3 GB |
| Loom | 0.3.0, `--local-only`: every role on the local model |
| Claude Code | 2.1.357, pointed at Splash's Anthropic-compatible API |
| Trials | 1 per task, agent and round; no retries, none ungraded |

Both agents worked at the same time, one task each, against the same server, so
they competed for the same GPU.

**This compares the two programs, not the models they are usually sold with.**
Claude Code is built for Anthropic's Claude models. This says nothing about
Claude Code with a Claude model.

### The two rounds

| | Round 1 | Round 2 |
|---|---|---|
| Time (UTC) | 12:10–14:39 | 14:43–17:05 |
| Loom commit | `d43ec27` | `5150973` |
| Loom wheel, sha256 | `f2ee96d0…` | `3df4c7b3…` |
| Loom's reasoning effort | `xhigh` (the server's default) | `high` |
| Claude Code's reasoning effort | `high` | `high` |

Reading the server's log after round 1 showed that Claude Code asks for `high`
effort, while Loom sent nothing and so got the server's maximum. Loom now asks
for `high` as well. **Round 2 is therefore the equal comparison.** One round each
is too little to say how much of the change came from that setting.

### Which tasks

`evals/tbench.py` picks them by rule: all 4 easy tasks, plus 12 drawn with a
fixed seed (2026) from the medium tasks with a limit of 15 minutes or less.
There are no hard tasks and no long ones.

## Every task

Minutes of agent time. ⏱ = stopped by the 15-minute limit.

| Task | Difficulty | Loom, round 1 | Claude Code, round 1 | Loom, round 2 | Claude Code, round 2 |
|---|---|---|---|---|---|
| chess-best-move | medium | ✅ 4.8 | ❌ 15.0 ⏱ | ❌ 13.9 | ✅ 5.4 |
| cobol-modernization | easy | ❌ 15.0 ⏱ | ✅ 9.3 | ✅ 15.0 ⏱ | ❌ 15.0 ⏱ |
| fix-git | easy | ✅ 1.7 | ✅ 2.3 | ✅ 2.0 | ✅ 0.9 |
| gcode-to-text | medium | ❌ 15.0 ⏱ | ❌ 15.0 ⏱ | ❌ 15.0 ⏱ | ❌ 15.0 ⏱ |
| headless-terminal | medium | ✅ 11.5 | ✅ 13.1 | ✅ 6.0 | ✅ 6.2 |
| largest-eigenval | medium | ✅ 15.0 ⏱ | ❌ 15.0 ⏱ | ❌ 15.0 ⏱ | ❌ 15.0 ⏱ |
| modernize-scientific-stack | medium | ✅ 1.4 | ✅ 0.8 | ✅ 1.4 | ✅ 1.0 |
| multi-source-data-merger | medium | ✅ 1.3 | ✅ 1.7 | ✅ 1.7 | ✅ 1.6 |
| nginx-request-logging | medium | ✅ 2.1 | ✅ 1.9 | ✅ 2.7 | ✅ 2.0 |
| openssl-selfsigned-cert | medium | ✅ 1.7 | ✅ 1.0 | ✅ 1.4 | ✅ 1.2 |
| overfull-hbox | easy | ✅ 12.5 ⏱ | ✅ 7.2 | ✅ 6.1 | ✅ 6.8 |
| polyglot-c-py | medium | ✅ 7.2 | ✅ 3.0 | ✅ 5.7 | ✅ 4.3 |
| prove-plus-comm | easy | ✅ 0.9 | ✅ 0.9 | ✅ 0.7 | ✅ 0.7 |
| query-optimize | medium | ✅ 15.0 ⏱ | ✅ 6.1 | ✅ 13.8 | ✅ 8.6 |
| sqlite-with-gcov | medium | ✅ 3.8 | ✅ 2.6 | ✅ 5.5 | ✅ 2.7 |
| vulnerable-secret | medium | ✅ 2.7 | ✅ 1.2 | ✅ 1.3 | ✅ 1.6 |

<details>
<summary>Output tokens per task</summary>

| Task | Loom, round 1 | Claude Code, round 1 | Loom, round 2 | Claude Code, round 2 |
|---|---|---|---|---|
| chess-best-move | 10,679 | 8,145 | 10,499 | 8,426 |
| cobol-modernization | 32,887 | 16,663 | 30,911 | 28,704 |
| fix-git | 3,068 | 2,620 | 4,226 | 1,423 |
| gcode-to-text | 25,757 | 25,104 | 17,606 | 19,845 |
| headless-terminal | 19,302 | 26,219 | 13,709 | 13,492 |
| largest-eigenval | 26,284 | 30,607 | 31,509 | 32,320 |
| modernize-scientific-stack | 2,865 | 2,223 | 2,496 | 2,261 |
| multi-source-data-merger | 4,820 | 3,830 | 3,784 | 3,977 |
| nginx-request-logging | 4,974 | 4,164 | 6,730 | 3,887 |
| openssl-selfsigned-cert | 3,863 | 2,466 | 5,037 | 2,848 |
| overfull-hbox | 17,161 | 11,281 | 11,824 | 13,722 |
| polyglot-c-py | 17,092 | 8,607 | 15,172 | 8,244 |
| prove-plus-comm | 2,234 | 1,916 | 1,757 | 2,140 |
| query-optimize | 30,874 | 7,013 | 26,602 | 15,673 |
| sqlite-with-gcov | 5,357 | 4,950 | 6,726 | 4,891 |
| vulnerable-secret | 3,062 | 2,609 | 2,858 | 2,648 |

Loom's figures come from its own usage log, Claude Code's from Harbor's record of
its session. For runs the limit cut off, a last unfinished answer may be missing.

</details>

## What went wrong

| Task | Who failed | What the grader found |
|---|---|---|
| gcode-to-text | both, both rounds | No answer file; both were still working at the limit |
| largest-eigenval | Claude Code, round 1 | Correct, but 71 µs per call where 70 µs was allowed |
| | Claude Code, round 2 | Wrong eigenvalues at the limit |
| | Loom, round 2 | Correct, but 80 µs per call where 71 µs was allowed |
| cobol-modernization | Loom, round 1; Claude Code, round 2 | `program.py` was never written |
| chess-best-move | Claude Code, round 1 | No answer file at the limit |
| | Loom, round 2 | One of the two winning moves; it had argued there was only one |

In round 1 Loom spent 13 minutes of the COBOL task on edge cases with invalid
bytes and never wrote the program.

## How far this carries

- **Small sample.** 16 tasks and two rounds cannot separate two agents this close.
  chess-best-move and cobol-modernization swapped winners between the rounds.
- **Loom was developed on these tasks.** Earlier versions were measured on nearly
  the same set with another model
  ([those results](../tb21/REPORT.md)), and its failures there led to changes.
  Claude Code had no such advantage.
- **Loom's author ran it.** The harness, the adapter and all commands are in this
  repository, so it can be repeated.
- **The limit is soft.** At 15 minutes the grader starts, but the agent inside the
  container is not stopped first.
- **The load was not constant.** When one agent finished, the other had the GPU to
  itself: Claude Code for the last 18 minutes of round 1 and the last 15 of
  round 2. During round 2 the Mac was also running Loom's test suite. Other
  containers were running in both rounds. largest-eigenval measures speed, so
  that load can decide it.
- **One model, one machine.** Another model may order the agents differently. With
  Qwen4-35B-A3B, Loom solved 31 of 47 and Claude Code 33 of 47, also a tie.
- **Not a leaderboard score.** The full benchmark has 89 tasks and expects several
  trials of each.

## Repeat it

You need Docker, [Harbor](https://github.com/laude-institute/harbor), Splash and
the model. Check out the commit you want to measure first.

```bash
export LOOM_EVAL_SPLASH_MODEL="meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K"
splash serve --model "$LOOM_EVAL_SPLASH_MODEL" --port 18000 &
python3 evals/splash_proxy.py 18001 18000 &   # lets the containers reach Splash

python3 evals/tbench.py build
python3 evals/tbench.py run loom-local   --tasks local -n 1 --tag r2 &
python3 evals/tbench.py run claude-local --tasks local -n 1 --tag r2 &
wait %3 %4
python3 evals/tbench.py report
```

At commit `d43ec27`, `evals/tbench.py` could not yet select the model; round 1
used the version committed in `5150973`.

Raw data: [results.json](results.json) has every trial, [REPORT.md](REPORT.md) is
the generated table. The full session logs are too large for the repository.
