# Loom and Claude Code on the same local model

Terminal-Bench 2.1, 16 tasks, four rounds, 23 and 24 December 2026. Both agents
ran on one open-weights model, Muse Glimmer 1.5 30B, on one MacBook. No cloud
model was called and nothing was billed.

## Result

**Claude Code solved 55 of 64, Loom 54 of 64. That is a tie. Claude Code was
faster in every round.**

| Round | Loom, 1 | Claude Code, 1 | Loom, 2 | Claude Code, 2 | Loom, 3 | Claude Code, 3 | Loom, 4 | Claude Code, 4 |
|---|---|---|---|---|---|---|---|---|
| Solved | **14 / 16** | **13 / 16** | **13 / 16** | **13 / 16** | **14 / 16** | **14 / 16** | **13 / 16** | **15 / 16** |
| Stopped by the 15-minute limit | 5 | 3 | 3 | 3 | 4 | 2 | 3 | 3 |
| … of those, solved anyway | 3 | 0 | 1 | 0 | 2 | 0 | 0 | 2 |
| Agent time, all 16 tasks | 111.6 min | 96.0 min | 107.2 min | 88.0 min | 106.8 min | 89.0 min | 98.5 min | 87.8 min |
| Agent time, tasks both solved | 61.8 min | 41.7 min | 48.3 min | 37.5 min | 64.3 min | 54.4 min | 53.5 min | 42.8 min |
| Median time per task | 4.3 min | 2.8 min | 5.6 min | 3.5 min | 4.4 min | 3.4 min | 4.1 min | 3.4 min |
| Output tokens, all 16 tasks | 210,279 | 158,417 | 191,446 | 164,501 | 189,177 | 146,204 | 182,693 | 162,241 |
| Output tokens, tasks both solved | 114,672 | 77,898 | 100,921 | 75,206 | 115,234 | 99,393 | 106,296 | 81,471 |

- **Solving tasks: no measurable difference.** Compared task by task in the same
  round, Loom solved 4 that Claude Code failed and Claude Code solved 5 that
  Loom failed (sign test p = 1.0).
- **Speed: Claude Code leads.** On the tasks both solved, Loom needed 1.48, 1.29,
  1.18 and 1.25 times as long in rounds 1 to 4. It was the faster one on 14 of
  those 50 task runs. It wrote 1.47, 1.34, 1.16 and 1.30 times the output tokens.
- **The time limit helped Loom more.** Six of Loom's 54 solutions came from runs
  that hit the time limit, and two of Claude Code's 55. The benchmark grades
  whatever is there at the limit, and that is the official score. Counting every
  such run as a failure instead gives **Loom 48, Claude Code 53**.

Two more rounds were planned. The fifth was stopped early and the sixth never
started, so neither is counted here; see [the unfinished round](#the-unfinished-fifth-round).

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

### The four rounds

| | Round 1 | Round 2 | Round 3 | Round 4 |
|---|---|---|---|---|
| Date | 23 December | 23 December | 23 December | 24 December |
| Time (UTC) | 12:10–14:39 | 14:43–17:05 | 18:02–20:27 | 09:31–11:55 |
| Loom commit | `d43ec27` | `5150973` | `6b4054a` | `646b521` |
| Loom wheel, sha256 | `f2ee96d0…` | `3df4c7b3…` | `4d561289…` | `bee8a764…` |
| Loom's reasoning effort | `xhigh` (the server's default) | `high` | `high` | `high` |
| Claude Code's reasoning effort | `high` | `high` | `high` | `high` |

Reading the server's log after round 1 showed that Claude Code asks for `high`
effort, while Loom sent nothing and so got the server's maximum. Loom now asks
for `high` as well, so **rounds 2 to 4 are the equal comparison**.

After round 2 the logs showed 13% of Loom's output tokens going into rewriting a
todo list, in calls of their own. From round 3 on, a local model no longer gets
that tool, and commands run in `bash` instead of `sh`. All of Loom's dependencies
were updated as well. The changes between rounds 3 and 4 concern how Loom's binary
is packaged, updated and removed, not how the agent works.

### Which tasks

`evals/tbench.py` picks them by rule: all 4 easy tasks, plus 12 drawn with a
fixed seed (2026) from the medium tasks with a limit of 15 minutes or less.
There are no hard tasks and no long ones.

## Every task

Minutes of agent time. ⏱ = stopped by the 15-minute limit.

| Task | Difficulty | Loom, 1 | Claude Code, 1 | Loom, 2 | Claude Code, 2 | Loom, 3 | Claude Code, 3 | Loom, 4 | Claude Code, 4 |
|---|---|---|---|---|---|---|---|---|---|
| chess-best-move | medium | ✅ 4.8 | ❌ 15.0 ⏱ | ❌ 13.9 | ✅ 5.4 | ✅ 4.4 | ✅ 4.4 | ✅ 5.6 | ✅ 4.1 |
| cobol-modernization | easy | ❌ 15.0 ⏱ | ✅ 9.3 | ✅ 15.0 ⏱ | ❌ 15.0 ⏱ | ✅ 15.0 ⏱ | ❌ 15.0 ⏱ | ❌ 15.0 ⏱ | ✅ 15.0 ⏱ |
| fix-git | easy | ✅ 1.7 | ✅ 2.3 | ✅ 2.0 | ✅ 0.9 | ✅ 2.0 | ✅ 2.4 | ✅ 1.9 | ✅ 2.5 |
| gcode-to-text | medium | ❌ 15.0 ⏱ | ❌ 15.0 ⏱ | ❌ 15.0 ⏱ | ❌ 15.0 ⏱ | ✅ 9.2 | ✅ 13.9 | ❌ 15.0 ⏱ | ❌ 15.0 ⏱ |
| headless-terminal | medium | ✅ 11.5 | ✅ 13.1 | ✅ 6.0 | ✅ 6.2 | ✅ 15.0 ⏱ | ✅ 6.7 | ✅ 8.7 | ✅ 8.6 |
| largest-eigenval | medium | ✅ 15.0 ⏱ | ❌ 15.0 ⏱ | ❌ 15.0 ⏱ | ❌ 15.0 ⏱ | ❌ 15.0 ⏱ | ❌ 15.0 ⏱ | ❌ 15.0 ⏱ | ✅ 15.0 ⏱ |
| modernize-scientific-stack | medium | ✅ 1.4 | ✅ 0.8 | ✅ 1.4 | ✅ 1.0 | ✅ 1.5 | ✅ 1.0 | ✅ 1.6 | ✅ 1.2 |
| multi-source-data-merger | medium | ✅ 1.3 | ✅ 1.7 | ✅ 1.7 | ✅ 1.6 | ✅ 1.6 | ✅ 0.8 | ✅ 1.8 | ✅ 1.7 |
| nginx-request-logging | medium | ✅ 2.1 | ✅ 1.9 | ✅ 2.7 | ✅ 2.0 | ✅ 2.8 | ✅ 1.2 | ✅ 3.0 | ✅ 1.7 |
| openssl-selfsigned-cert | medium | ✅ 1.7 | ✅ 1.0 | ✅ 1.4 | ✅ 1.2 | ✅ 2.2 | ✅ 1.3 | ✅ 2.2 | ✅ 0.7 |
| overfull-hbox | easy | ✅ 12.5 ⏱ | ✅ 7.2 | ✅ 6.1 | ✅ 6.8 | ❌ 12.5 ⏱ | ✅ 4.6 | ✅ 3.4 | ✅ 5.7 |
| polyglot-c-py | medium | ✅ 7.2 | ✅ 3.0 | ✅ 5.7 | ✅ 4.3 | ✅ 4.3 | ✅ 5.9 | ✅ 4.8 | ✅ 3.0 |
| prove-plus-comm | easy | ✅ 0.9 | ✅ 0.9 | ✅ 0.7 | ✅ 0.7 | ✅ 1.1 | ✅ 1.2 | ✅ 0.5 | ✅ 1.2 |
| query-optimize | medium | ✅ 15.0 ⏱ | ✅ 6.1 | ✅ 13.8 | ✅ 8.6 | ✅ 13.7 | ✅ 11.8 | ✅ 13.3 | ✅ 6.8 |
| sqlite-with-gcov | medium | ✅ 3.8 | ✅ 2.6 | ✅ 5.5 | ✅ 2.7 | ✅ 4.7 | ✅ 2.5 | ✅ 4.8 | ✅ 3.8 |
| vulnerable-secret | medium | ✅ 2.7 | ✅ 1.2 | ✅ 1.3 | ✅ 1.6 | ✅ 1.9 | ✅ 1.4 | ✅ 1.8 | ✅ 1.6 |

<details>
<summary>Output tokens per task</summary>

| Task | Loom, 1 | Claude Code, 1 | Loom, 2 | Claude Code, 2 | Loom, 3 | Claude Code, 3 | Loom, 4 | Claude Code, 4 |
|---|---|---|---|---|---|---|---|---|
| chess-best-move | 10,679 | 8,145 | 10,499 | 8,426 | 9,404 | 7,731 | 13,598 | 4,827 |
| cobol-modernization | 32,887 | 16,663 | 30,911 | 28,704 | 29,617 | 20,689 | 26,120 | 29,176 |
| fix-git | 3,068 | 2,620 | 4,226 | 1,423 | 3,211 | 2,129 | 2,854 | 2,449 |
| gcode-to-text | 25,757 | 25,104 | 17,606 | 19,845 | 12,029 | 22,896 | 17,463 | 19,329 |
| headless-terminal | 19,302 | 26,219 | 13,709 | 13,492 | 22,825 | 12,953 | 16,334 | 18,517 |
| largest-eigenval | 26,284 | 30,607 | 31,509 | 32,320 | 36,042 | 20,545 | 32,814 | 32,265 |
| modernize-scientific-stack | 2,865 | 2,223 | 2,496 | 2,261 | 3,283 | 2,024 | 3,492 | 3,279 |
| multi-source-data-merger | 4,820 | 3,830 | 3,784 | 3,977 | 4,279 | 2,857 | 4,212 | 3,299 |
| nginx-request-logging | 4,974 | 4,164 | 6,730 | 3,887 | 5,612 | 2,764 | 5,547 | 3,553 |
| openssl-selfsigned-cert | 3,863 | 2,466 | 5,037 | 2,848 | 6,482 | 3,096 | 4,998 | 2,703 |
| overfull-hbox | 17,161 | 11,281 | 11,824 | 13,722 | 8,284 | 5,577 | 6,165 | 9,539 |
| polyglot-c-py | 17,092 | 8,607 | 15,172 | 8,244 | 9,374 | 10,641 | 13,393 | 9,447 |
| prove-plus-comm | 2,234 | 1,916 | 1,757 | 2,140 | 2,712 | 2,775 | 1,857 | 2,035 |
| query-optimize | 30,874 | 7,013 | 26,602 | 15,673 | 28,105 | 22,148 | 23,914 | 13,052 |
| sqlite-with-gcov | 5,357 | 4,950 | 6,726 | 4,891 | 5,410 | 5,056 | 6,417 | 5,419 |
| vulnerable-secret | 3,062 | 2,609 | 2,858 | 2,648 | 2,508 | 2,323 | 3,515 | 3,352 |

Loom's figures come from its own usage log, Claude Code's from Harbor's record of
its session. For runs the limit cut off, a last unfinished answer may be missing.

</details>

## The unfinished fifth round

Round 5 ran on 24 December from 11:55 UTC, with the same builds and settings as
round 4, and was stopped by hand at about 13:54 UTC. Loom had finished all 16
tasks, Claude Code 13. It is left out of every total above.

Loom solved 14 of 16, Claude Code 12 of 13. On the 13 tasks both finished it was
11 to 12. On the 11 both solved, each needed 41.0 minutes, and Loom was faster on
5. One of the three tasks Claude Code did not get to is query-optimize, where Loom
was slower in all four complete rounds, so a full round might well have looked
different.

| Task | Loom | Claude Code |
|---|---|---|
| chess-best-move | ✅ 3.3 | ✅ 4.4 |
| cobol-modernization | ❌ 15.0 ⏱ | ❌ 15.0 ⏱ |
| fix-git | ✅ 1.7 | ✅ 1.5 |
| gcode-to-text | ✅ 6.7 | ✅ 9.1 |
| headless-terminal | ✅ 7.5 | ✅ 11.9 |
| largest-eigenval | ❌ 15.0 ⏱ | ✅ 11.5 |
| modernize-scientific-stack | ✅ 1.3 | ✅ 1.0 |
| multi-source-data-merger | ✅ 1.3 | ✅ 1.6 |
| nginx-request-logging | ✅ 1.9 | ✅ 1.2 |
| openssl-selfsigned-cert | ✅ 1.5 | ✅ 1.1 |
| overfull-hbox | ✅ 8.2 | ✅ 5.8 |
| polyglot-c-py | ✅ 6.9 | ✅ 2.1 |
| prove-plus-comm | ✅ 0.6 | ✅ 1.2 |
| query-optimize | ✅ 13.5 | not finished |
| sqlite-with-gcov | ✅ 7.6 | not finished |
| vulnerable-secret | ✅ 2.8 | not finished |

## What went wrong

| Task | Who failed | What the grader found |
|---|---|---|
| gcode-to-text | both, rounds 1, 2 and 4 | No answer file; both were still working at the limit |
| largest-eigenval | Claude Code, round 1 | Correct, but 71 µs per call where 70 µs was allowed |
| | Claude Code, round 2 | Wrong eigenvalues at the limit |
| | Loom, round 2 | Correct, but 80 µs per call where 71 µs was allowed |
| | both, round 3 | Correct, but a few percent too slow |
| | Loom, round 4 | Correct, but 0.7% too slow at one matrix size |
| cobol-modernization | Loom, rounds 1 and 4; Claude Code, rounds 2 and 3 | `program.py` was never written |
| chess-best-move | Claude Code, round 1 | No answer file at the limit |
| | Loom, round 2 | One of the two winning moves; it had argued there was only one |
| overfull-hbox | Loom, round 3 | Its own search script ran for the last 9 minutes and had saved nothing |

In round 1 Loom spent 13 minutes of the COBOL task on edge cases with invalid
bytes and never wrote the program. In round 3 it spent 6 minutes writing 749 lines
for headless-terminal, which asks for a class with one method.

## Everyday tasks, outside the benchmark

Three small tasks written for this comparison, run on the Mac itself, one agent at
a time, same model, Loom at `6b4054a`. Both solved all of them. Mean of 3 runs:

| Task | Folder | Loom | Claude Code |
|---|---|---|---|
| Fix a module until its 6 tests pass | new | 26 s | 52 s |
| The same, then add a command-line tool | new | 31 s | 65 s |
| Set up a small project: fix, 2 modules, script, README, commit | new | 92 s | 103 s |
| Fix a module until its 6 tests pass | seen before | 24 s | 26 s |
| The same, then add a command-line tool | seen before | 29 s | 36 s |

In a folder the model server has not seen, Claude Code takes about 25 s longer than
in one it has. Loom's system prompt is the same in every project, so a running
server has already read it. Terminal-Bench hides this, since most tasks run in
`/app`. In a known folder the difference is small, and with 3 runs it may be chance,
as it may for the project task (Loom 74–113 s, Claude Code 92–115 s). The two agents'
runs were not interleaved, and the scripts are not in the repository.

## How far this carries

- **Small sample.** 16 tasks and four rounds cannot separate two agents this close.
  chess-best-move and cobol-modernization changed winners between rounds.
- **Loom was developed on these tasks.** Earlier versions were measured on nearly
  the same set with another model
  ([those results](../tb21/REPORT.md)), and its failures there led to changes.
  Between these rounds it was changed again. Claude Code had no such advantage.
- **Loom's author ran it.** The harness, the adapter and all commands are in this
  repository, so it can be repeated.
- **The limit is soft.** At 15 minutes the grader starts, but the agent inside the
  container is not stopped first.
- **The load was not constant.** When one agent finished, the other had the GPU to
  itself: Claude Code for the last 18 minutes of round 1, 15 of round 2, 18 of
  round 3 and 24 of round 4. During round 2 the Mac was also running Loom's test suite. Other
  containers were running in every round. largest-eigenval measures speed, so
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
python3 evals/tbench.py run loom-local   --tasks local -n 1 --tag r3 &
python3 evals/tbench.py run claude-local --tasks local -n 1 --tag r3 &
wait %3 %4
python3 evals/tbench.py report
```

At commit `d43ec27`, `evals/tbench.py` could not yet select the model; round 1
used the version committed in `5150973`.

Raw data: [results.json](results.json) has every trial, [REPORT.md](REPORT.md) is
the generated table. Both include the unfinished fifth round, also in the pooled
totals of REPORT.md. The full session logs are too large for the repository.
