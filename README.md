# Loom

[![CI](https://github.com/mikexkllr/loom-cli/actions/workflows/ci.yml/badge.svg)](https://github.com/mikexkllr/loom-cli/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%E2%80%933.14-blue)](#python)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A hybrid local/cloud multi-agent CLI coding assistant. A strong **cloud
orchestrator** plans and routes; specialized **subagents** — mostly local models, on
[Ollama](https://ollama.com) or, on Apple silicon,
[Splash](https://github.com/incoai/splash) — handle isolated, bounded subtasks
in their own context windows and return only summaries.

> The thesis (validated by both Anthropic's Claude Code and OpenAI's Codex CLI):
> subagents don't make the model smarter — they **preserve the orchestrator's
> context quality** by quarantining noisy tool output, logs, and file content
> into isolated windows that hand back only a summary.

### 🎥 Watch the video: https://www.youtube.com/watch?v=aKQ7N87R9hg

## Contents

- [Why Ollama for local models](#why-ollama-for-local-models)
- [Splash on Apple silicon](#splash-on-apple-silicon)
- [Install](#install)
- [Setup wizard](#setup-wizard)
- [Usage](#usage)
- [Loom AI Desktop](#loom-ai-desktop)
- [Configuration](#configuration)
- [Settings (`settings.json`)](#settings-settingsjson)
- [Privacy and telemetry](TELEMETRY.md) — what Loom sends, and why nothing does by default
- [The fleet](#the-fleet)
- [How it stays clean](#how-it-stays-clean)
- [Architecture](#architecture)
- [Tests](#tests)
- [deepagents compatibility](#deepagents-compatibility)
- [Python](#python)
- [Notes on model names](#notes-on-model-names)

## Why Ollama for local models

Ollama is the cross-platform backend, so Loom needs **no per-platform model
code**:

| Platform | Acceleration | How |
|---|---|---|
| macOS (Apple Silicon) | Metal / MLX-class | Ollama uses the Metal backend automatically |
| Linux / Windows (NVIDIA) | CUDA | Ollama uses the CUDA backend automatically |
| Linux / Windows (AMD) | ROCm | Ollama uses the ROCm backend automatically on supported GPUs |
| Any | CPU fallback | automatic |

Loom sets Ollama up for you. `loom models install` — or just answering yes in
the setup wizard — installs it with your platform's package manager
(Homebrew on macOS, winget on Windows, the vendor's script on Linux), starts
the daemon, and pulls the models your config names. It always shows the exact
command before running it, and never runs `sudo` itself: where root is needed
the vendor's own installer asks, in your terminal.

| Command | What it does |
|---|---|
| `loom models install` | install Ollama + start the daemon + pull your models |
| `loom models serve` | start the daemon in the background and wait for it |
| `loom models pull` | fetch any configured model that isn't downloaded |
| `/ollama install` | the same setup, from inside the REPL |

If you'd
rather run models *natively* through MLX on a Mac, install the optional `mlx`
extra — but Ollama already gives you Metal acceleration out of the box, so this
is rarely needed.

## Splash on Apple silicon

On an M3 or newer Mac (macOS 26.4+), [Splash](https://github.com/incoai/splash)
is the faster local backend: it pairs each model it supports with a trained
draft model and its own Metal kernels, decodes several times faster than
Ollama on the same Mac in Inco AI's benchmarks, and reuses cached prompt
prefixes across requests — which is exactly what a subagent re-sending its
growing conversation needs. It serves one model per server, from the families
it ships drafts for (Qwen 3.5 to 4, Muse Glimmer, Flint, Inkling).

```bash
brew install incoai/tap/splash
splash serve --model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M   # downloads on first start
```

Then point roles at it with the `splash/` prefix and the exact `--model` id:

```yaml
subagents:
  explorer: splash/unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M
  editor:   splash/unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M
splash_endpoint: http://127.0.0.1:8000   # the default
```

The setup wizard does this for you. On a Mac Splash can run on (it checks the
chip and macOS version, and never offers it elsewhere) it offers to install it
with Homebrew — showing the exact `brew install incoai/tap/splash` before it
runs — or, if Splash is already installed, asks "splash or ollama?" with
Splash first. It then takes the running server's model, or offers to start
one.

Loom keeps Splash current too. Once a day at most it checks Splash's latest
release; a fleet that runs on Splash gets a one-line notice when there is a
newer one, `loom update` offers it before updating Loom itself, and `/doctor`
lists it. The update is `brew update && brew upgrade incoai/tap/splash`, shown
and confirmed first; downloaded models are kept. While a Splash server is
running out of Homebrew's Cellar, the upgrade skips Homebrew's cleanup — which
would delete the files that server is executing — and tells you to restart it
and run `brew cleanup splash` afterwards. A desktop-app install updates itself
and is only told.

| Command | What it does |
|---|---|
| `/splash` | what the server serves, whether it covers your roles, and whether an update is out |
| `/splash install` | install Splash with Homebrew (asks first) |
| `/splash update` | update Splash with Homebrew (asks first) |
| `/splash serve [model]` | start a server in the background and wait for it |

A Splash model is local in every sense Loom cares about: free in the cost
receipt, allowed in `--local-only` and `--airgap`, its context window read from
the server (an explicit `max_local_context` still caps it), and covered by the
same fallback as Ollama — when the server is down or serving another model,
the role moves to another served local model first and only then to
`cloud_fallback`. A server started with `--api-key` reads `SPLASH_API_KEY`;
Loom sends the same variable.

## Install

**Quickest — standalone binary, no Python required.** Every push to `main`
freezes a `loom` binary for macOS (arm64/x64), Linux (x64/arm64), and
Windows (x64) and publishes it as a [GitHub release](https://github.com/mikexkllr/loom-cli/releases/latest):

```bash
curl -LsSf https://raw.githubusercontent.com/mikexkllr/loom-cli/main/scripts/install.sh | sh
```

Windows (PowerShell):

```powershell
irm https://raw.githubusercontent.com/mikexkllr/loom-cli/main/scripts/install.ps1 | iex
```

Both scripts verify a SHA-256 checksum before installing and print a PATH
hint if needed. Once installed, `loom update` checks the latest release and
swaps itself in place — re-run the install script any time to force a
reinstall. Binary installs also self-check on every `loom` launch (REPL or
one-shot task, not subcommands like `doctor`/`config`): a throttled
background check (≤once/6h, 3s timeout, never blocks if you're offline)
flags a stale build and, on a real terminal, asks **update now or continue
with the current version** — accepting downloads, verifies, and resumes
your session on the new build in place; declining just continues. Piped/
non-interactive runs (scripts, CI) only ever print a notice, never prompt.

On macOS the binary unpacks itself once per build, to
`~/Library/Application Support/loom-cli/builds`, so the first start after an
install or update takes a few seconds longer than the ones after it.

Prefer to grab a specific binary yourself instead of running a script? Every
asset lives at a fixed URL under the
[latest release](https://github.com/mikexkllr/loom-cli/releases/latest), so
`curl -LO` works directly:

| Platform | Command |
|---|---|
| macOS (Apple Silicon) | `curl -LO https://github.com/mikexkllr/loom-cli/releases/latest/download/loom-macos-arm64` |
| macOS (Intel) | `curl -LO https://github.com/mikexkllr/loom-cli/releases/latest/download/loom-macos-x64` |
| Linux (x86_64) | `curl -LO https://github.com/mikexkllr/loom-cli/releases/latest/download/loom-linux-x64` |
| Linux (arm64) | `curl -LO https://github.com/mikexkllr/loom-cli/releases/latest/download/loom-linux-arm64` |
| Windows (x64) | `curl -LO https://github.com/mikexkllr/loom-cli/releases/latest/download/loom-windows-x64.exe` |

Then `chmod +x loom-*` (macOS/Linux) and move it onto your `PATH`. Verify
against [`checksums.txt`](https://github.com/mikexkllr/loom-cli/releases/latest/download/checksums.txt)
first if you want the same integrity check the install scripts do:

```bash
curl -LsSf https://github.com/mikexkllr/loom-cli/releases/latest/download/checksums.txt | grep loom-macos-arm64
shasum -a 256 loom-macos-arm64   # compare against the line above
```

**From source, with [uv](https://docs.astral.sh/uv/)** — env, lockfile,
tools, all in one:

```bash
# no uv yet?  brew install uv   ·   or: curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync                     # creates .venv from uv.lock (dev tools included)
uv run loom                 # or: source .venv/bin/activate && loom
```

Optional extras: `uv sync --extra bedrock` (AWS Bedrock), `--extra vertexai`
(Google Vertex AI), `--extra mlx` (native MLX on Apple Silicon). These are
available to source installs only — the standalone binary is a frozen bundle
and cannot add packages, so `loom setup` marks those providers `not installed`
rather than offering a route that would fail at first use.
(`pip install -e .` still works if you must.) Source installs update with
`git pull && uv sync` — `loom update` detects this and tells you so instead
of trying to replace a binary that doesn't exist.

Then run `loom` — on a true first run (no `settings.json` anywhere yet) it
launches the **setup wizard** automatically; run it again any time with
`/setup` (REPL) or `loom setup` (shell). See [Setup wizard](#setup-wizard)
below for what it configures and which providers it supports.

### Uninstall

`loom uninstall` is the counterpart to `loom update`. It prints exactly what
it found before it touches anything, and asks about the binary and your data
separately:

```bash
loom uninstall              # show the plan, then ask about each part
loom uninstall --dry-run    # show the plan and stop
loom uninstall --purge      # also delete ~/.loom
loom uninstall -y --purge   # unattended, full removal
```

| It removes | It never removes |
|---|---|
| the standalone binary — the running one plus any other on `PATH` or in the install dir | a **project's `.loom/`** (sessions, undo snapshots, artifacts, a committed `settings.json`) — that belongs to the repo, so it is reported and left |
| with `--purge`, `$LOOM_HOME` (default `~/.loom`): settings, provider keys, privacy choice, input history, user skills | **Ollama and its models** — a separate program other tools use; the plan reports the disk it holds and points at `loom models rm` |
| | a **source install's `loom`** — a `#!` console script belongs to a venv `uv sync` owns, so it is skipped; remove the checkout and its `.venv` yourself |

Without `--purge`, your keys and privacy choice survive, and `-y` alone never
purges — an unattended run does not delete data nobody was asked about. On
Windows the running `.exe` is locked, so a detached helper removes it a moment
after the process exits, exactly as `loom update` does for the swap.

Prefer to configure by hand? Set provider keys for whichever cloud models you
use:

```bash
export ANTHROPIC_API_KEY=...      # claude-* (orchestrator / advisor / reviewer)
export OPENAI_API_KEY=...         # gpt-* / o3 (optional)
export GOOGLE_API_KEY=...         # gemini-* (optional)
export LOOM_SEARCH_API_KEY=...    # optional web_search (Tavily)
```

Install Ollama and pull the local models named in your config:

```bash
loom models status     # check daemon + what's missing
loom models pull       # pull everything missing in one shot
```

Pulls go through the daemon's HTTP API at your configured `ollama_endpoint`,
so they work the same against a remote Ollama host (no local `ollama` binary
needed). In the REPL, `/model <role>` lists installed models plus
hardware-fitting recommendations and offers to download a not-yet-pulled
model the moment you pick it.

## Setup wizard

Before it finishes, the wizard **calls every model you configured** — one tiny
prompt each — and reports what came back. A key being valid and a model being
callable are different things: wrong region, not opted in, not on your plan,
retired, or simply misspelt all pass a credentials check and then fail on your
first real task. Anything that doesn't answer, you can re-pick on the spot;
local models that just aren't downloaded yet, it offers to pull.

Re-check any time without redoing setup:

```bash
loom doctor --probe
```

or `/doctor probe` in the REPL. Probes are real (billed) calls, so roles
sharing a model are probed once, not once each.

`loom setup` (or `/setup` in the REPL) walks through every model role —
`orchestrator`, `advisor`, `escalation`, and each subagent — and writes the
result straight to `settings.json`, reloading it live. No manual YAML/JSON
editing required.

- **Quick setup** (default): pick one local Ollama model for the
  local-leaning roles (explorer/editor/bash/searcher/general-purpose/tester) and one
  cloud provider for the cloud-leaning roles (orchestrator/advisor/escalation/
  reviewer) — the provider's strongest model goes to `advisor`, its
  lightest/cheapest to `reviewer`.
- **Advanced**: configure every role individually — local or cloud, any
  provider, any model id.
- **Local models**: lists what's already installed via Ollama, plus
  hardware-aware recommendations (detects OS, RAM, and Apple Silicon/NVIDIA/
  AMD GPU + VRAM — see [`loom/core/recommendations.py`](loom/core/recommendations.py))
  with an offer to `ollama pull` on the spot. The recommendation table is a
  hand-curated, best-effort snapshot — there's no live "best coding model"
  API — so treat it as a sane starting point, not gospel.
- **Credentials**: prompted per provider and written to `settings.json`'s
  `env` block (`loom settings show env` to inspect, `/setup` to redo).
- **Scope**: save to your user settings (`~/.loom/settings.json`) or this
  project's (`.loom/settings.json`) — pass `--scope user|project` to `loom
  setup` to skip that prompt.
- **Playwright browser**: once roles are assigned, if the bundled
  [Playwright MCP](https://github.com/microsoft/playwright-mcp) server is
  enabled but its browser binaries aren't installed yet, the wizard offers to
  download them on the spot — the one step `npx @playwright/mcp` doesn't do
  for you, and the reason a fresh install's `tester` subagent otherwise fails
  on its first `browser_*` call. Skip or redo any time with `loom playwright
  install` (`loom playwright status` / `/playwright` in the REPL to check
  first; `/playwright install` to fix from the REPL).

### Supported providers

| Provider | Notes |
|---|---|
| **Local (Ollama)** | Free, private. Metal (macOS), CUDA (NVIDIA), or ROCm (AMD) — Ollama picks the right backend automatically. |
| **Local (Splash)** | Free, private, Apple M3+ on macOS 26.4+ — several times Ollama's decode speed on the models it supports. See [Splash on Apple silicon](#splash-on-apple-silicon). Optional `SPLASH_API_KEY`. |
| **Anthropic** | Direct API — `ANTHROPIC_API_KEY`. |
| **Anthropic via AWS Bedrock** | `AWS_BEARER_TOKEN_BEDROCK` (or real AWS credentials) + optional `ANTHROPIC_BEDROCK_BASE_URL` for a corporate proxy. Needs `uv sync --extra bedrock` for source installs; the standalone binary bundles it already. The setup wizard lists the models your account can actually call. |
| **OpenAI** | `OPENAI_API_KEY`. |
| **OpenAI-compatible (custom endpoint)** | Any server speaking the OpenAI Chat Completions API — vLLM, LM Studio, Together, Groq, etc. `LOOM_CUSTOM_BASE_URL` + `LOOM_CUSTOM_API_KEY`. |
| **OpenCode Zen** | Curated pay-per-use model gateway. Models suffixed `-free` are billed as zero in receipts, but since October 2026 Zen serves its free tier only to OpenCode itself and answers other clients, Loom included, with `403 FreeTierError`. `OPENCODE_ZEN_API_KEY`. |
| **OpenCode Go** | $5 first month / $10-mo subscription to curated open models (GLM, Kimi, DeepSeek, MiMo, MiniMax, Qwen). `OPENCODE_GO_API_KEY`. Being a subscription, per-token cost doesn't apply — receipts mark these `~`. |
| **Google AI Studio** (Gemini API) | Personal API key, no GCP project — `GOOGLE_API_KEY`. |
| **Google Vertex AI** | GCP project + Application Default Credentials (`gcloud auth application-default login`). Needs `uv sync --extra vertexai` — **source installs only**, the standalone binary does not bundle it. |

Both OpenCode gateways also accept a single `OPENCODE_API_KEY` covering Zen and
Go together, so a mixed fleet needs one credential rather than two.

Each provider maps to a config model-string prefix — see
[`loom/core/providers.py`](loom/core/providers.py) for the full catalog (also
used to power the wizard). A few examples, settable directly with `/model
<role> <model>` without the wizard:

```
ollama/qwen2.5-coder:32b     # local, Ollama
splash/unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M  # local, Splash (Apple silicon)
anthropic:claude-sonnet-4-6  # Anthropic direct or Bedrock (env-flag controlled)
openai:gpt-5.2               # OpenAI
zen:glm-5.2                  # OpenCode Zen
go:deepseek-v4-flash         # OpenCode Go
vertexai:gemini-3-pro        # Google Vertex AI
custom:my-self-hosted-model  # any OpenAI-compatible endpoint
```

## Usage

### Interactive UI (the REPL)

Run `loom` with no task to drop into the in-terminal chat UI:

```
$ loom
╭─ loom ─────────────────────────────────────────────────────────╮
│ █    ▄▀▀▄ ▄▀▀▄ █▄  ▄█                                          │
│ █    █▚▞█ █▚▞█ █ ▀▀ █                                          │
│ ▀▀▀▀  ▀▀   ▀▀  ▀    ▀                                          │
│                                                                │
│   v0.2.0 · hybrid local/cloud agent fleet                      │
│                                                                │
│ orchestrator   ☁   claude-sonnet-5                             │
│ advisor        ☁   claude-opus-4-8                             │
│ fleet          ⌂   qwen3.5:9b · qwen3.6:27b   7 roles          │
│                                                                │
│ ❯ ~/projects/api                                               │
╰────────────────────────────────────────────────────────────────╯
  /help · /status · shift+tab modes · ctrl+c interrupt

❯ add a health-check endpoint to the API
```

Two colours carry meaning everywhere in the UI, so you never have to ask what
a run is costing you:

- **warm `⌂`** — runs on this machine, free
- **cool `☁`** — runs in the cloud, billed

Under the input line sits a status bar with the driving model, the local
fleet, any armed mode, and the running spend. **Shift+Tab** cycles modes;
it goes loud and inverse-video the moment a mode can act without asking.

#### The weave

Loom is a *fleet*, so its transcript is drawn as one. The orchestrator holds a
rail down the left gutter; every subagent it delegates to opens its own
indented rail beside it, in its own colour, and the rail is warm or cool
depending on where that work is running. The shape of a turn — who did what,
where, and what came back — is legible before you read a word of it:

```
◆ orchestrator  ☁ claude-sonnet-5
│ I'll add the endpoint, then have a local model verify it.
├─ read_file  src/api/routes.py
│  ⤷ 214 lines … +30 lines
├─ task  editor  → ⌂ qwen3.6:27b
╎ ◆ editor  ⌂ qwen3.6:27b
╎ │ Added a GET /health route returning {"status":"ok"}.
╎ ╰─ context dropped, summary returned
│  ⤷ added GET /health to src/api/routes.py
├─ task  tester  → ⌂ qwen3.5:9b
╎ ◆ tester  ⌂ qwen3.5:9b
╎ ╰─ context dropped, summary returned
│  ⤷ PASS — page shows {"status":"ok"}
│ Done. The endpoint is live and verified.
╰─ ✔ turn complete · 4.2k in / 812 out · $0.012 · 71% local
```

That `╰─ context dropped, summary returned` is the whole thesis on screen: the
subagent's file reads and logs died with its context window, and only the
summary crossed back to the orchestrator.

Set `"weave": false` under `ui` for flat output when piping a session to a
file, or `LOOM_ASCII=1` on a terminal that can't render box-drawing glyphs.
Themes: `loom`, `loom-light`, `phosphor`, `mono` — `/theme` to switch.

Slash commands (Claude Code-compatible where it makes sense):

| Command | What it does |
|---|---|
| `/help` | list all commands |
| `/about` | what Loom is and which build you're on — weaves itself on screen first (`/about still` skips the animation) |
| `/status` | version, models, modes, MCP, persistence, session cost |
| `/model` | show every role's model + installed Ollama models |
| `/model <role>` | interactive picker (installed local models + cloud) |
| `/model <role> <model>` | assign any model to any role |
| `/setup [roles…]` | full setup wizard: providers, credentials, hardware-aware local picks |
| `/agents` | subagents and their models |
| `/ollama` | local Ollama daemon + model status (`/models` is an alias for `/model`) |
| `/splash` | Splash status on Apple silicon; `/splash install`, `/splash update`, `/splash serve [model]` |
| `/mcp` | MCP servers, connection state, tools |
| `/permissions` | active allow/ask/deny rules |
| `/config`, `/settings` | show or set settings (`/settings ui.theme light`) |
| `/hooks` | configured tool hooks |
| `/compact` | summarize the conversation, free up context |
| `/cost` | per-model cost receipt: cloud spend vs free local tokens |
| `/resume` | list past sessions and continue one (SQLite-backed) |
| `/undo` | roll back the last turn's file writes |
| `/airgap` | toggle airgap mode — raw code never reaches the cloud |
| `/clear` | reset the conversation |
| `/init` | analyze the codebase, write a `LOOM.md` memory file |
| `/memory` | show the project memory file |
| `/export [path]` | save the transcript to markdown |
| `/doctor` | health-check your setup (ollama, keys, npx, MCP) |
| `/doctor probe` | call every configured model once and report what answered |
| `/theme` | show or set the theme: `loom` · `loom-light` · `phosphor` · `mono` |
| `/vim` | vim editing mode for the input line |
| `/mode [m]` | mode: default / accept-edits / plan / yolo (Shift+Tab cycles) |
| `/loop [N] <task>` | iterate until done — optional `--until "pytest -q"` gate |
| `/plan`, `/local`, `/yolo` | toggle plan / local-only / full auto-approve |
| `/cwd`, `/exit` | sandbox root · quit |

The project memory file (`LOOM.md`, or `CLAUDE.md`/`AGENTS.md` if present) and
a compact repo map are sent with your first message each session, and `@path`
mentions in your prompt inline that file's contents. Assistant text streams
token-by-token. When a tool needs approval (per your permission rules), Loom
asks inline with a unified diff preview for file writes — unless `/yolo` is
on — and every write is snapshotted so `/undo` can roll a turn back.

### Modes

Like Claude Code, **Shift+Tab** cycles the mode (also `/mode`):

| Mode | Behavior |
|---|---|
| `default` | every ask-rule tool prompts you (with a diff preview for writes) |
| `accept-edits` | file writes auto-approve; shell and everything else still ask |
| `plan` | read-only planning — approve the plan to execute it (`/plan`, `--plan`) |
| `yolo` | everything auto-approves (`/yolo`, `--yolo`) |

`deny` rules always win — even in yolo, `execute(sudo *)` stays blocked.

### Plan mode

Like Claude Code's plan mode / opencode's plan agent: in plan mode the agent
is compiled read-only — only the read-only subagents run, and write/execute
tools are stripped from every subagent (enforced by middleware, not just the
prompt). The orchestrator investigates, then ends its turn with a concrete,
ordered implementation plan. Loom then asks:

```
plan ready — execute it?
  1  yes, and auto-accept edits
  2  yes, and approve edits manually
  3  no, keep planning
```

Approving flips plan mode off, rebuilds the full write-capable agent, and
executes the plan in the same thread — the agent implements exactly what it
just proposed. Answering `3` keeps you in plan mode to refine the plan with
follow-up messages.

### Loop mode

Iterate on a task autonomously until it's actually done:

```
/loop 8 fix the failing test suite --until "pytest -q"
loom --loop 8 --until "pytest -q" "fix the failing test suite"
```

Each iteration runs a full agent turn. With `--until`, the check command
decides completion and its failure output is fed into the next iteration;
without it, the loop stops when the agent reports the task complete
(`LOOP_COMPLETE`). Ctrl-C stops the loop; `/undo` rolls back the last turn.
Pair with `accept-edits` or `yolo` so approvals don't pause the loop.

### Cost receipts

After every turn Loom prints a receipt — the measurable version of the hybrid
pitch:

```
✔ turn complete · $0.100 cloud (41.1k in · 31.0k cached / 3.0k out) + 132.6k local tokens (free) · orchestrator 23% of tokens, 4 delegated roles · 75% local, saved ~$0.465 vs all-cloud on claude-sonnet-5 · session $0.100
```

Three numbers to read:

- **cached** — cloud input is billed at three different rates (uncached, cache
  write at a premium, cache read at a tenth), and `input_tokens` from the
  provider is the sum of all three. Loom prices them separately; charging the
  whole prompt at the uncached rate overstates a long cached conversation by
  most of an order of magnitude.
- **orchestrator N% of tokens** — how much of the turn the orchestrator held in
  its own context instead of delegating. This is the health metric for the whole
  design: if it climbs, the orchestrator is doing the work rather than routing
  it. Attribution comes from the callback run tree (every model call under a
  `task` belongs to that subagent), so two roles sharing one model stay
  distinguishable.
- **saved ~$X vs all-cloud on `<model>`** — the free local tokens priced at a
  named cloud model's rates. The baseline is always a *billed* model; in
  `--local-only` runs, where nothing is billed at all, it falls back to a stated
  default rather than pricing local tokens against a local orchestrator.

What a call is priced *as* matters as much as the arithmetic. Loom prices the
model the provider reported serving the call, because that is what actually ran —
including a cloud fallback your config never named. When it doesn't recognise that
name, the role's configured model answers instead: a gateway can serve a free tier
under the upstream model's name (OpenCode Zen answers `deepseek-v4-flash-free` as
`deepseek-v4-flash`), and pricing the upstream name invoices a session that was
free. A `-free` tier costs zero, and a model Loom has no published price for is
charged at the Sonnet-tier default but marked `~`, so an estimate never reads as a
bill.

For the raw numbers, set `LOOM_USAGE_LOG=usage.jsonl`: every model call (role,
context window, model, input / cached / output tokens), every tool call, and the
size of every summary a subagent or the advisor handed back is appended as one
JSON line. That is enough to recompute any receipt, or to see which role read
what and how much of it came back to the orchestrator.

`/cost` breaks the session down per role — model, where it ran, calls, cached
share, and cost — plus how often the orchestrator read files itself. `/status` shows the same
delegation ratio alongside the session totals.

### Knowledge graph — GraphRAG (`/graphify`)

Loom integrates [Graphify](https://github.com/safishamsi/graphify) as an
optional third context source next to glob/grep: a tree-sitter-built knowledge
graph of the codebase (`graphify-out/graph.json`) served over MCP. Structure
questions — "where is X defined", "what connects A to B", "what depends on Y"
— are answered by traversing the pre-built graph with file:line citations,
costing a subgraph's worth of tokens instead of a glob+grep+read sweep.

```
/graphify                    # first run: offers to install (uv tool install graphifyy) + build
/graphify build              # index the repo → graphify-out/, enables the MCP server
/graphify update             # re-index only changed files
/graphify query "what connects auth to the database?"   # one-off human query
```

Once built, the orchestrator and the explorer/searcher subagents get the
read-only graph tools (`query_graph` / `get_node` / `shortest_path`) and are
prompted to prefer them for structure questions. Everything runs locally;
`/graphify off` disconnects the server. In airgap mode the graph tools stay
subagent-only (graph nodes carry code identifiers).

### Skills (`/skills`)

Loom loads [Anthropic-style agent skills](https://docs.langchain.com/oss/python/deepagents)
(SKILL.md folders) through deepagents, layered so later sources override
earlier ones on name collisions:

```
loom/skills/              # packaged with Loom (e.g. graphify-graph-rag)
~/.loom/skills/           # yours, every project
<project>/.loom/skills/   # commit these for your team
```

A skill is a directory with a `SKILL.md` — YAML frontmatter (`name`,
`description`) plus markdown instructions. Progressive disclosure keeps them
cheap: only name + description enter the system prompt; the agent reads the
full file when a task matches. `/skills` lists everything discovered.

### Custom slash commands

A markdown file is a command. Loom reads the directories Claude Code and
opencode use, so a team's existing commands work as they are (later wins on a
name clash, and a built-in always beats a custom one):

```
~/.claude/commands/            ~/.config/opencode/command/      ~/.loom/commands/
<project>/.claude/commands/    <project>/.opencode/command/     <project>/.loom/commands/
```

`review.md` becomes `/review`; `git/pr.md` becomes `/git:pr`. The body is the
prompt: `$ARGUMENTS` is everything after the name, `$1`…`$9` its words, and
`` !`git diff --stat` `` is replaced by that command's output before the model
sees it — run in the project root, gated by your `execute` permission rules,
with arguments shell-quoted so they can't inject. Optional YAML frontmatter
sets `description` (shown in `/help` and completion) and `argument-hint`.

```markdown
---
description: Review the staged change
---
Review this change for bugs. Focus on $ARGUMENTS.

!`git diff --cached`
```

### Shell passthrough (`!command`)

A line starting with `!` runs in the project root as a shell command: output
streams to the terminal and goes to the agent with your next message, so
`!pytest -x` followed by "fix that" works as in Claude Code. In airgap mode
the output stays on screen and is not sent to any model.

### Files outside the project

The file tools see the project root as `/`. A path the task names elsewhere on
the machine — `/etc/nginx/nginx.conf`, a screenshot in `/tmp` — asks before
Loom reads or writes it; approving a directory covers what is under it for the
session. `accept-edits` does not cover an outside write, since `/undo` can't
restore it. Rules with absolute paths decide it up front:
`"allow": ["read_file(/etc/**)"]`, `"deny": ["write_file(~/.ssh/**)"]` (deny
beats yolo). A real absolute path inside the project, as a shell prints it,
is just the project file.

### Airgap mode (`--airgap` / `/airgap`)

For code that must not leave the machine: local subagents do ALL file
reading, the cloud orchestrator loses its `read_file` tool and plans from
distilled summaries only, cloud-backed subagents and the advisor are dropped,
and the prompt-size escalation to cloud is disabled. `@file` mentions are not
attached either — the path stays in your message and a local subagent reads
it. You keep the strong cloud planner without ever uploading source code.
(`--local-only` is the stricter variant: no cloud calls at all.)

### Privacy modes (`/privacy`)

Airgap governs what the *models* see; privacy modes govern what Loom itself
sends home. Setup asks once, explicitly, with three choices:

1. **none** — the default. No telemetry SDK is imported, no socket opened.
2. **bug reports** — crashes only, to *your* Sentry project: exception type,
   message and stack trace, scrubbed of paths, locals, argv and hostname.
   Never a prompt, never your code. If the `sentry` CLI is installed and
   logged in, the wizard fetches (or creates) the project and DSN for you.
3. **full tracing** — crashes plus complete LLM traces to *your* Langfuse
   project: prompts, completions, tool calls, delegations, tokens, timings.
   This is the training corpus for a future distilled local orchestrator —
   and it necessarily contains your source code, which the wizard says out
   loud and asks you to confirm separately.

Two gates, both required: the global mode, and a per-project answer asked
the first time Loom starts in a new directory or git repo ("share bug
reports" is not the same statement at work as at home). Consent lives in
`~/.loom/telemetry.json` — never in a project's committable `settings.json`.
When sharing is on, Loom says so once per session. Change any of it with
`/privacy`, `/privacy set none|errors|full`, `/privacy here`, or
`loom privacy`. CI can force the private mode with `LOOM_TELEMETRY=none`.

### Evals

Loom is benchmarked on [Terminal-Bench 2.1](https://www.tbench.ai/) (89
hidden-test tasks in Docker), the benchmark the coding-agent leaderboards use
for Claude Code, Codex CLI, Gemini CLI and friends. `evals/loom_agent.py` is a
[Harbor](https://github.com/laude-institute/harbor) adapter that installs this
checkout into each task container; `evals/tbench.py` runs Loom and reference
harnesses on the same models and writes `evals/results/<bench>/REPORT.md`. See
[evals/README.md](evals/README.md).

Fully local on Muse Glimmer 1.5 30B, Loom and Claude Code on the same Mac and
model at the same time, four rounds of 16 tasks: Claude Code solved 55 of 64,
Loom 54 of 64. That is a tie. Claude Code was faster in every round; on the tasks
both solved, Loom took 25% longer in the last one. Six of Loom's solutions came
from runs that hit the time limit, two of Claude Code's. Setup, every task and the
caveats: [BENCHMARK.md](evals/results/tb21-muse-glimmer-1.5-30b/BENCHMARK.md).

Fully local: every harness on one Qwen4-35B-A3B served by Splash on a Mac,
the three of them at the same time against the same server. Three rounds of
15–16 tasks; the second and third rounds share 13 tasks with the first:

| Harness | Round 1 | Round 2 | Round 3 | All rounds | Median time on a pass | Billed |
|---|---|---|---|---|---|---|
| Loom (direct orchestration) | 10 / 15 | 10 / 16 | 11 / 16 | 31 / 47 (66%) | 2.9 min | $0 |
| OpenCode | 9 / 15 | 11 / 16 | 11 / 16 | 31 / 47 (66%) | 2.7 min | $0 |
| Claude Code | 10 / 15 | 13 / 16 | 10 / 16 | 33 / 47 (70%) | 4.3 min | $0 |

Read it as a tie. Compared task by task in the same round, Loom passed 4
tasks Claude Code failed and Claude Code passed 6 that Loom failed (sign test
p = 0.75); against OpenCode it was 4 each way. On the 26 task-rounds all three
passed, Loom was fastest 13 times, OpenCode 8 and Claude Code 5. Loom's build
moved between rounds as its failures were read: round 1 predates the 50 KB
read cap and the rule against shipping a dependency nobody asked for; round 3
ran the first wording of the rule to put a deliverable in place early, which
a speed-up task then showed was too loose (now reworded). The delegating design Loom used before scored 1 of its first 3 tasks, timing
out where OpenCode finished in minutes; that is why a local orchestrator now
works directly. Per-task results and the caveats (a time limit that starts the
grader without stopping the agent, retries of trials a dead Docker daemon left
ungraded) are in [evals/results/tb21/REPORT.md](evals/results/tb21/REPORT.md)
and [evals/README.md](evals/README.md).

### One-shot

```bash
loom "refactor the auth module to use JWT"            # main entry
loom --plan "add pagination to all list endpoints"    # read-only plan first
loom --local-only "explain this function"             # no cloud calls at all
loom --yolo "run the test suite and fix failures"     # don't ask before tools
loom --advisor-threshold high "redesign the DB schema"# only consult advisor on high risk
loom -c "now update the docs"                         # continue this project's latest session
loom -r 2                                             # reopen a past session (numbers as in /resume)
loom --output-format json "fix the tests" | jq .cost_usd  # answer + session + cost receipt as JSON
loom config set orchestrator gpt-4o                   # reconfigure model routing
loom settings set ui.theme light                      # reconfigure UI/permissions/…
loom agents list                                      # subagents + assigned models
loom doctor                                           # health-check: ollama, keys, npx, MCP
loom update                                           # binary installs: fetch + swap in the latest build
loom uninstall                                        # remove the binary (and, with --purge, ~/.loom)
```

With `--output-format json` the run renders to stderr and stdout carries one
JSON object, whatever the outcome: `result` (the answer), `is_error` and
`exit_code`, `thread_id` (to `-r` back into), `duration_s`, and the receipt —
`cost_usd` (with `cost_is_estimate`), `saved_usd` against `saved_vs`,
`local_share`, and `usage` split local/cloud and by role. A CI job can gate on
the spend the same way it gates on the tests.

**Missing a model? Loom stays local if it can.** If a role's model isn't
pulled but the daemon is serving another local model, that role runs on the
closest local stand-in for the session — free, private, and reported as a
quiet note. Only when *nothing* local can cover it (daemon down, nothing
pulled) do local roles fall back to a cheap cloud model (`cloud_fallback`,
default `claude-haiku-4-5`) — and then Loom tells you loudly and the cost
receipts show the spend. `--local-only` and `--airgap` never reach for the
cloud: they substitute locally, and fail fast with instructions if the daemon
is down.

### How hard it thinks (`/effort`)

`/effort none|low|medium|high|xhigh|default`, or `--effort low` for one run, sets how
long a Splash or OpenAI model reasons before it answers (Ollama models only
take `none`). `loom settings set models.effort low` keeps it. A local thinking
model spends most of an easy question thinking: on Muse Glimmer 1.5 30B a small
function took 6.7 s at its maximum (`xhigh`) and 1.4 s at `low`.

## Loom AI Desktop

```bash
loom desktop              # chats and code sessions in a window
loom desktop --install    # add it to your applications (macOS, Linux)
loom desktop --browser    # in the default browser instead
```

From source, `uv sync --extra desktop` adds the native window; without it, and
from the standalone binary, the same page opens in your browser. On Apple
silicon the releases also carry `Loom-Desktop-macos-arm64.zip`. It is not
notarized, so macOS asks you to allow it in System Settings the first time.

- **Chat**: one model, no project. Asked for a page, chart or small tool, it
  answers with HTML or SVG that opens live beside the chat, sandboxed and with
  no network access.
- **Code session**: the CLI's agent in a folder you pick. Approvals with the
  diff, plan mode, subagents, `@file`, images, undo, and a Changes panel with
  the uncommitted diff. Several run at once. A finished run of tools folds into
  one line, the plan stays above the message box, and each turn ends with the
  files it changed, to review or undo.
- **By keyboard**: `⌘K` finds any chat, project or action, `/` lists commands,
  `@` files, `Shift+Tab` changes the mode, `Esc` stops.
- **Hybrid per chat**: pick a local or cloud model in each chat. Amber ran here
  for free, blue was billed, and every turn ends in a receipt. "Local only"
  keeps a chat off every cloud model.
- **Same sessions as the terminal**: a session begun with `loom` opens in the
  window, and "Copy terminal command" takes one back.

It uses the same `~/.loom/settings.json`. The page is served on the loopback
interface only and needs a per-launch token; a saved API key is never sent to
it. Chats are kept in `~/.loom/desktop`.

## Configuration

Lives at `~/.loom/config.yaml` (seeded from
[`loom/config/default_config.yaml`](loom/config/default_config.yaml) on first
run). Model strings accept both `provider/model` (LiteLLM-style) and
`provider:model` (LangChain-style); the `ollama/` and `splash/` prefixes mark
local models.

```yaml
orchestrator: claude-sonnet-4-6
subagents:
  explorer: ollama/qwen3:4b
  editor:   ollama/deepseek-coder:14b
  bash:     ollama/qwen3:14b
  searcher: ollama/qwen3:4b
  reviewer: claude-haiku-4-5
  general-purpose: ollama/qwen3:14b
  tester:   ollama/qwen3:14b
advisor: claude-opus-4-8       # consulted on-demand only
ollama_endpoint: http://localhost:11434
splash_endpoint: http://127.0.0.1:8000   # only used by splash/ models

# Fraction of each model's own context window at which it auto-compacts.
compaction_threshold: 0.70
```

## Settings (`settings.json`)

Beyond model routing, Loom is fully configurable through a layered
`settings.json` — the same idea as Claude Code. Layers are deep-merged, later
wins:

| Layer | Path | Commit? |
|---|---|---|
| packaged defaults | `loom/config/default_settings.json` | — |
| legacy models | `~/.loom/config.yaml` | — |
| user | `~/.loom/settings.json` | no |
| project | `.loom/settings.json` | yes |
| local | `.loom/settings.local.json` | no (gitignore) |

`loom settings init` drops a starter file in your project. Sections:

```jsonc
{
  "permissions": {
    "default_mode": "ask",                    // allow | ask | deny
    "allow": ["read_file", "ls", "grep_tool"],
    "ask":   ["write_file", "edit_file", "execute"],
    "deny":  ["execute(rm -rf /*)", "execute(sudo *)"]
  },
  "hooks": {
    "pre_tool_use":  [{ "matcher": "write_file|edit_file", "command": "…" }],
    "post_tool_use": [{ "matcher": "write_file", "command": "black -q ." }]
  },
  "env": { "ANTHROPIC_API_KEY": "…" },
  "ui": { "theme": "loom", "streaming": true, "weave": true },
  "mcp_servers": {
    "playwright": { "command": "npx", "args": ["@playwright/mcp@latest"] }
  }
}
```

- **Permissions** — rule syntax `tool` or `tool(glob)`; e.g. `execute(git *)`,
  `write_file(src/**)`, `*`. Evaluated **deny > allow > ask > default_mode**.
  An `ask` decision prompts you inline in the REPL (or auto-denies headless,
  unless `--yolo`). Enforced by `PolicyMiddleware` around every tool call.
  Shell rules are matched **per command**, not per line: `git status && curl … | sh`
  is three commands, so `allow: ["execute(git *)"]` does not cover it (every
  command on the line has to be allowed, and a line with `$(…)` or backticks
  never is), while `deny`/`ask` rules fire if *any* command on the line
  matches — `cd build && sudo rm -rf x` is caught by `execute(sudo *)`. This is
  a guard rail for a model, not a sandbox.
- **Hooks** — shell commands run around tool calls and turns. A `pre_tool_use`
  hook that exits non-zero **blocks** the tool; a `user_prompt_submit` hook
  that exits non-zero **refuses the prompt** before anything is billed;
  `post_tool_use` and `stop` (after each turn, with its `status`) are
  informational. Commands get the event as JSON on stdin — the tool events
  also get `LOOM_TOOL_NAME` / `LOOM_TOOL_INPUT` in env. Great for auto-format,
  lint-gates, or audit logging.
- **env** — injected before any model call. Your real shell env always wins;
  a value Loom injected itself is replaced when you change it here, so a key
  rotated in `/setup` takes effect without a restart.
- **models** — same shape as `config.yaml` (`orchestrator`, `advisor`,
  `escalation_model`, `subagents: {...}`); deep-merges on top of it regardless
  of layer. This is what [`/setup`](#setup-wizard) writes — role assignments
  work identically whether they land in the user or project layer.
- **ui** — how Loom looks. `theme` is `loom` (default), `loom-light`,
  `phosphor`, or `mono` (no colour — for pipes, CI logs, `NO_COLOR`, and
  `TERM=dumb`, all of which select it automatically). `weave` draws the
  transcript as rails (see [The weave](#the-weave)); turn it off for flat
  output. `compact` drops the welcome card's fleet roster. Plus `streaming`,
  `show_tool_calls`, `show_thinking`, `show_fleet_panel`, `prompt_symbol`
  (empty = the theme's own `❯`), `banner`, and `splash_screen` — the loom
  weaving itself for a second before the welcome card, on a terminal only;
  any key skips it, and `false` (or `LOOM_NO_ANIM=1`) drops it. Set `LOOM_ASCII=1` to replace
  every box-drawing and block glyph with an ASCII equivalent.
- **mcp_servers** — MCP servers to connect (stdio subprocess or
  `streamable_http`/`sse` via `url`). Sessions are held open for the whole
  process on a background event loop, so stateful servers — the bundled
  [Playwright MCP](https://github.com/microsoft/playwright-mcp) browser above
  all — keep their state across tool calls. Playwright ships enabled by
  default (needs `npx`, plus its browser binaries — see
  [Setup wizard](#setup-wizard) and `loom playwright install`); disable with
  `{"mcp_servers": {"playwright": {"enabled": false}}}`. Its `browser_*`
  tools power the `tester` subagent and are allowed by default; other
  servers' tools go to `general-purpose` and follow normal permission rules.

Edit from the CLI (`loom settings set permissions.default_mode allow`), from the
REPL (`/settings ui.theme light`), or by hand.

## The fleet

Each role's toolset is an **allowlist**, not a suggestion: the tools outside it
are never constructed, so they never appear in the model's tool schema at all
(`FilesystemMiddleware(tools=[...])`, backed by a last-mile exclusion pass).

| Agent | Default model | Tools | Mode |
|---|---|---|---|
| `explorer` | local small | `ls`, `read_file`, `glob`, `grep` | read-only |
| `editor`   | local mid   | `ls`, `read_file`, `glob`, `grep`, `write_file`, `edit_file` | write |
| `bash`     | local mid   | `ls`, `read_file`, `glob`, `grep`, `execute` (sandboxed shell) | write |
| `searcher` | local small | `ls`, `read_file`, `glob`, `grep`, `web_fetch`, `web_search` (optional) | read-only |
| `reviewer` | inherits `advisor` | `ls`, `read_file`, `glob`, `grep` | read-only |
| `general-purpose` | local mid | everything except `delete` | fallback |
| `tester`   | local mid   | `browser_*` (Playwright MCP), `ls`, `read_file`, `glob`, `grep`, `write_file` | write |

The `editor` cannot run commands and `bash` cannot edit files — the split is the
point, and it is what makes a delegation legible. No role gets `delete`:
deepagents hands out a *recursive* delete whenever the backend supports one and
classifies it as an ordinary write, and nothing Loom delegates needs it (`bash`
can `rm` through `execute`, which the policy gate prompts for by name).

Parallel write agents share the working tree — there is no per-agent isolation.
The orchestrator is told to give parallel `editor` tasks disjoint files and to
run them one after another otherwise.

**Delegate or direct.** Everything above is the *delegate* design, and it is
what a cloud orchestrator gets: it plans and routes, the local fleet does the
reading, editing and running at no cost. A **local** orchestrator works
*directly* instead — it holds `ls`, `read_file`, `glob`, `grep`, `write_file`,
`edit_file`, `execute` and `web_fetch` itself, and keeps `task` for what
isolation is genuinely for: a broad survey whose file dumps shouldn't fill its
context, the reviewer's independent read, the tester's browser check. When the
orchestrator is the same model as its subagents, a delegation buys no judgment —
only a lossy brief and another full round of reasoning; on Terminal-Bench, the
delegating local orchestrator spent 4–16K reasoning tokens on each brief and
timed out on tasks a single agent finished in minutes. `orchestration` in
settings picks it: `auto` (default: direct exactly when the orchestrator is
local), `delegate` or `direct`. Plan mode keeps a direct orchestrator to the
read-only tools; airgap always delegates, since its point is that the
orchestrator never sees code.

**Advisor** (`consult` tool): the strongest cloud model, called on-demand at
decision gates. It only advises — it never acts. How readily the orchestrator
reaches for it is set by `advisor_threshold` / `--advisor-threshold`: `medium`
(the default) is the built-in judgment gates, `high` keeps it for genuinely
high-risk or irreversible work, `low` consults freely.

**Reviewer**: dispatched after significant writes; returns a structured
`ReviewVerdict` (risk low/medium/high, approve/flag, issue list). High risk or no
approval → Loom stops and surfaces it for human sign-off. It runs on the
**Advisor's model** by default — the gate that decides whether a change needs
human sign-off should be as sharp as the model you'd consult about that same
change. Pin `subagents.reviewer` to something cheaper (or local) if you'd
rather trade review quality for cost; an explicit assignment always wins.

**Tester**: whenever a change touches anything a user can see or interact with
from the frontend, the orchestrator is required to verify it end-to-end from
the user's perspective before declaring done — bash starts the dev server,
then the tester drives a real browser through the exact user journey
(navigate, click, type) and judges each step only by what the page visibly
shows, returning PASS/FAIL with evidence. A FAIL means the task is not done.
The tester only appears in the fleet when the Playwright MCP server connects;
without it the orchestrator must say E2E testing was skipped and how to verify
manually.

## How it stays clean

- **A delegating orchestrator cannot browse** — it has no `ls`, `glob`, `grep`,
  `write_file`, `edit_file`, `delete` or shell tool at all. Recon, edits, and
  commands exist only inside subagents. This used to be prompt guidance
  ("delegate, don't investigate yourself"), which strong cloud models read,
  agreed with, and then ignored — mapping the tree themselves at cloud prices.
- **Delegation reminder** — `read_file` survives, because confirming the one
  path a subagent just named is genuinely the orchestrator's job, and it is never
  withdrawn. Instead every result it returns ends with a one-line reminder: for
  anything larger than a targeted check (mapping how something works, tracing a
  flow, reading several files), spawn `explorer` and work from its summary. The
  nudge arrives exactly when the model is reading, which is when "confirm this
  line" drifts into "let me look around". It rides on the tool result rather than
  the system prompt, so it never touches the cached prompt prefix, and the system
  prompt announces it, so the model reads it as the harness working rather than
  as news. `/cost` and `/status` count the orchestrator's direct reads — a number
  that climbs turn after turn means the reminder is not landing. See
  [`middleware/delegation_reminder.py`](loom/middleware/delegation_reminder.py).
- **Prompt-size guard** — if a local subagent's prompt nears its context window,
  that single call escalates instead of failing, up a two-rung ladder: first to
  the roomiest **local** model your daemon is already serving, and only if none
  has the headroom to `escalation_model` (cloud). Overflowing a 4B window is a
  capacity problem, not a difficulty one, so a 27B model sitting served and idle
  should get the call before your credit card does. `/stats` splits the two
  counts. See [`middleware/prompt_size_guard.py`](loom/middleware/prompt_size_guard.py).
- **Real context windows** — any local model without a `context_windows` entry
  has its true context length read from Ollama at startup rather than assumed
  to be 32K, so local models aren't escalated off work they could have held.
  The cap is sized from *this machine's* GPU memory — NVIDIA/AMD VRAM, or
  unified memory on Apple Silicon and NVIDIA Grace/Jetson parts (8GB → 16K,
  24GB → 64K, 128GB → 256K). Set `max_local_context` to override.
- **Artifact store** — oversized tool output is written to `.loom/artifacts/`
  and replaced in-context with a preview and a path. Each role's cut-off and
  `grep` match cap are scaled to *its* window, so a 1000-match grep can't flood
  a 4B model the way it wouldn't a 200K cloud one; `artifact_offload_tokens`
  is the floor that cut-off never drops below.
- **Summarization** — every agent auto-compacts at `compaction_threshold`
  (default 70%) of **its own** window, and evicted history lands in
  `.loom/sessions/conversation_history/` where it stays re-readable. deepagents
  derives its own trigger from the model's published profile, which Ollama models
  don't have — leaving them on a flat 170K-token trigger a 32K model can never
  reach before overflowing.

## Architecture

```
loom/
├── core/
│   ├── orchestrator.py     # create_deep_agent() wiring subagents + middleware
│   ├── advisor.py          # consult() tool + ReviewVerdict risk model
│   ├── model_router.py     # provider resolution + escalation logic
│   ├── artifact_store.py   # large-output offload + summarization middleware
│   ├── ollama.py           # local model status / pull / context length
│   ├── local_pool.py       # what the daemon serves: local-first routing + escalation ladder
│   ├── config.py           # config.yaml (model routing) loader + validation
│   ├── settings.py         # layered settings.json loader
│   ├── permissions.py      # allow/ask/deny rule engine
│   ├── hooks.py            # pre/post tool-use hook runner
│   ├── mcp.py              # persistent MCP sessions (Playwright browser)
│   ├── usage.py            # token tracking + cost receipts
│   ├── sessions.py         # SQLite persistence + /resume index
│   ├── undo.py             # per-turn file snapshots for /undo
│   └── repomap.py          # repo map + @file mention expansion
├── subagents/              # explorer, editor, bash, searcher, reviewer, general-purpose, tester
├── middleware/
│   ├── prompt_size_guard.py
│   ├── delegation_reminder.py # nudge the orchestrator toward explorer on every read
│   ├── tool_exclusion.py   # last-mile tool removal (what an allowlist can't express)
│   └── policy.py           # enforce permissions + run hooks per tool call
├── tools/                  # sandboxed fs / shell / search tools
├── ui/
│   ├── repl.py             # interactive terminal chat loop
│   ├── slash.py            # /command registry
│   ├── render.py           # drawing primitives + the weave (transcript rails)
│   ├── theme.py            # palettes; warm = local/free, cool = cloud/billed
│   ├── glyphs.py           # unicode set + ASCII fallback
│   ├── banner.py           # wordmark + welcome card
│   └── prompt.py           # input line + status bar (prompt_toolkit)
├── desktop/                # the window: engine per chat, loopback host, page
├── cli/main.py             # Typer app + Rich streaming + loom doctor
├── config/
│   ├── default_config.yaml   # model routing defaults
│   └── default_settings.json # permissions / hooks / env / ui / mcp defaults
evals/                      # Terminal-Bench adapter + runner + results
```

Built on [`deepagents`](https://docs.langchain.com/oss/python/deepagents) /
LangChain. deepagents supplies the `task` (delegation) tool and the filesystem
layer; Loom supplies every system prompt, the `write_todos` middleware, the
`consult` tool, the tool allowlists, the delegation reminder, the prompt-size guard, and
window-aware summarization.

## Tests

```bash
uv run pytest                    # unit tests
uv run scripts/smoke.py          # wiring smoke test — no API calls, no Ollama
```

Tests that don't need the heavy LLM stack (config, model routing) run
standalone; those that exercise tools/subagents `importorskip` the optional deps
so the suite degrades gracefully.

`scripts/smoke.py` exercises the runtime-integration surfaces against a **stub
agent** — permission gating in `PolicyMiddleware.wrap_tool_call`, the
prompt-size escalation decision, hook blocking, and the REPL turn/stream loop —
so you can confirm the deepagents wiring is sound right after
`uv sync`, without spending tokens or standing up local models.

## deepagents compatibility

Loom targets **deepagents 0.7** (`>=0.7,<0.8`) on LangChain 1.3.

0.7 deliberately stopped shipping prompts, which moved real responsibility to
the harness. Loom now owns all of it:

- **Every prompt is Loom's.** The authored base prompt is empty and the
  tool-usage prose that used to describe the filesystem, `task`, and todo tools
  is gone, so nothing tells a model how to behave except
  `ORCHESTRATOR_SYSTEM` and the per-subagent prompts. A test suite
  ([`tests/test_prompt_contract.py`](tests/test_prompt_contract.py)) binds each
  prompt to its role's actual allowlist, because a prompt naming a tool the role
  doesn't have is a silent dead end.
- **`write_todos` is opt-in.** `TodoListMiddleware` left the defaults; Loom adds
  it back with its own planning prose — todos are written as *work plus the
  subagent that will do it*, so the plan and the routing are one artifact.
- **Tool allowlists, not post-hoc filtering.** A caller-supplied middleware
  instance replaces the default with the same `.name`, so each agent gets a
  `FilesystemMiddleware(tools=[...])` holding exactly its role's tools. The
  orchestrator's holds one: `read_file`. `ToolExclusionMiddleware` remains as the
  last mile for what an allowlist can't express — the constructor requires
  `read_file`, and `--airgap` needs an orchestrator with none.
- **One shared backend.** The `CompositeBackend` is built before the subagents
  and threaded into each of them; a subagent that constructed its own filesystem
  middleware without it would silently fall back to in-memory storage and see an
  empty repository.
- **`write_file` now overwrites** an existing file instead of erroring, and
  `delete` is recursive. Every write-capable prompt says so, and no role gets
  `delete`.
- **Middleware** subclass `AgentMiddleware` and implement the `wrap_tool_call` /
  `wrap_model_call` hooks (plus their `awrap_*` async variants), returning a
  `ToolMessage` to short-circuit a gated tool. Tool identity is read from
  `request.call` (`{name, args, id}`), matching the real `ToolCallRequest`.
- **Subagents** are dicts with `name` / `description` / `system_prompt` /
  `tools` / `model` / `middleware`; the reviewer uses `response_format` for a
  structured verdict.
- **Persistence** uses a LangGraph checkpointer + `thread_id`: the REPL attaches
  an `InMemorySaver` and sends only the new turn each round (the graph keeps the
  transcript), so conversations survive and can resume. Falls back to resending
  the full transcript if no checkpointer is available.

## Python

Requires **Python ≥ 3.11**; tested against 3.11–3.14. Local models run through
Ollama, so there's no per-platform build step.

## Notes on model names

Model ids in the default config (`claude-sonnet-4-6`, `claude-haiku-4-5`,
`claude-opus-4-8`, etc.) are placeholders you can change at any time with
`loom config set`. Use whatever your provider account has access to.
