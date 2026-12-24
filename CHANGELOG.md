# Changelog

## Unreleased

### Added

- **Loom AI Desktop** (`loom desktop`): chats and code sessions in a window.
  Each conversation is its own process running the CLI's `Session`, so
  approvals, plan mode, subagents, undo and receipts are the same code; the
  model, mode and "local only" are chosen per chat. HTML and SVG answers open
  in a sandboxed preview with no network. Terminal sessions open in the window
  and the other way round. The host listens on the loopback interface behind a
  per-launch token.

- **The desktop app has a new interface.** The message box is in the middle of
  the start page with the project picked inside it; steps fold into one line
  ("Read 2 files, ran a command"); the current plan is pinned; every turn ends
  with its changed files, Undo and Review. `⌘K` finds chats, projects and
  actions, `/` lists commands. The Changes panel has line numbers and colours,
  settings are in sections, and on macOS the page reaches under the title bar.
  A diff in an approval is cut after 400 lines instead of 80.

- **The first turn is warmed up while you type.** The REPL used to import the
  agent stack, start the MCP servers and build the fleet after Enter (about
  1.5 s), and only then could a local model start on its 7K-token prompt. All
  of it now happens in the background; a local model reads the fixed prefix
  ahead, a cloud model is never called early. With Muse Glimmer 1.5 30B on
  Splash the first token came after 0.2 s instead of 2.5 s.

- **A local model working directly no longer keeps a todo list.** It rewrote
  the whole list in calls of their own: 13% of all the tokens it wrote on
  Terminal-Bench, for no more tasks solved. Commands now run in `bash` where the
  machine has it; `sh` refused syntax models use all the time.

- Answers about work without a frontend no longer explain that browser testing
  was skipped.

- **The macOS binary starts in 1.4 s instead of 8.4 s** (until the first request
  to the model, M4 Max). It unpacked itself on every start, and macOS checked each
  of its 90 libraries again. It now unpacks once per build, to
  `~/Library/Application Support/loom-cli/builds`; the first start after an install
  or update still takes as long as before. It is still one file, and
  `loom uninstall` removes the folder too.

- **All standalone binaries are smaller**, on Apple silicon 56 instead of 83 MB:
  they carried 8,500 Python sources they already contained compiled, and
  descriptions of AWS services Loom never calls.

- **All dependencies updated**, among them deepagents 0.7.56, LangChain 1.7 and
  the OpenAI SDK 3. `sentry-sdk` stays below 3, which replaced the options that
  keep code and local variables out of crash reports.

- **`/effort` and `--effort`** (`models.effort`): how long Splash and OpenAI
  models think. **`loom --version`**.

- **A local orchestrator does the work itself.** New `orchestration` setting:
  `delegate` (the orchestrator plans and routes, subagents hold the tools),
  `direct` (it holds `ls`, `read_file`, `glob`, `grep`, `write_file`,
  `edit_file`, `execute` and `web_fetch` itself, and keeps `task` for the
  isolation cases: a broad survey, a reviewer's fresh eyes, a browser E2E
  check), and `auto`, the default, which goes direct exactly when the
  orchestrator is a local model. A local orchestrator is the same model as its
  subagents, so a delegation bought no judgment, only a lossy brief and
  another full round of reasoning: on Terminal-Bench 2.1 with every role on one
  local Splash model the delegating orchestrator wrote 4–16K reasoning tokens
  per brief, its subagents re-discovered the environment, and it ran out the
  15-minute clock on tasks opencode solved in 4½. Measured again with direct
  orchestration, every harness on the same local model at the same time,
  three rounds of 15–16 tasks: Loom passed 31 of 47, OpenCode 31 and Claude
  Code 33 — a tie (paired sign test against Claude Code p = 0.75). On the 26
  task-rounds all three passed, Loom was fastest 13 times, OpenCode 8 and
  Claude Code 5.
  Plan mode keeps a direct orchestrator read-only; airgap never goes direct (its point is the
  orchestrator never seeing code); a cloud orchestrator still delegates.

- **Custom slash commands, Claude Code- and opencode-compatible.** Markdown
  files in `~/.claude/commands/`, `~/.config/opencode/command/`,
  `~/.loom/commands/` and the project's `.claude/commands/`,
  `.opencode/command/` and `.loom/commands/` become `/name` commands
  (subdirectories namespace them: `git/pr.md` → `/git:pr`), so a team's
  existing commands work unchanged. `$ARGUMENTS`, `$1`…`$9`, frontmatter
  `description` and `argument-hint`, and `` !`cmd` `` shell expansion — gated
  by the same permission rules as `execute`, arguments shell-quoted, so a
  `/review "x; rm -rf ~"` cannot inject. Built-ins always win a name clash.
  They show in `/help` and tab completion.

- **`loom -c` / `loom -r`** continue a past session from the command line,
  as `claude -c` and `opencode -c` do: `-c` is this project's most recently
  updated session, `-r` takes its number in `/resume` or its thread id. With a
  task the one-shot run continues the conversation; without one the REPL opens
  inside it. Naming a session that doesn't exist is an error rather than a
  fresh start the agent would then not remember. Checked with the local model:
  `-c` recalled a codeword from the run before, and a run without it didn't.

- **`--output-format json`** for one-shot runs, Claude Code's flag: the
  transcript goes to stderr and stdout carries one JSON object — the answer,
  `is_error`/`exit_code`, the `thread_id` to `-r` back into, and the cost
  receipt (`cost_usd`, `saved_usd`, `local_share`, tokens local/cloud and by
  role). Printed on failure too, with the exit code a text run would give.

- **`!command` in the REPL** runs a shell command in the project root, streams
  its output, and hands it to the agent with your next message, as in Claude
  Code. In airgap mode the output is shown but not sent to any model.

- **`web_fetch`**: read one URL as text — the doc page an error links to, an
  issue, a changelog — with no API key and no new dependency (HTML is reduced
  with the standard library's parser; headings, lists, `<pre>` and link
  targets survive). On the `searcher`, `general-purpose` and a direct
  orchestrator; it asks first unless a rule allows it
  (`web_fetch(https://docs.python.org/*)`).

- **Files outside the project, with approval.** The file tools used to see only
  the project: `read_file('/etc/nginx/nginx.conf')` or a screenshot in `/tmp`
  failed, and the agent fell back to `cat` or copied files into the repo. Now a
  path the task names elsewhere on the machine is reachable once the user
  approves it — every outside path asks, `accept-edits` does not cover an
  outside write (`/undo` can't restore it), and absolute-path rules
  (`read_file(/etc/**)`, `deny: write_file(~/.ssh/**)`) apply as you'd expect,
  deny beating yolo. A real absolute path inside the project
  (`/home/me/proj/src/app.py`, as a shell prints it) now maps to the project
  file instead of a phantom copy at `<project>/home/me/proj/src/app.py` — on
  Terminal-Bench an editor wrote `/app/program.py` into `/app/app/`.

- **Splash as a second local backend, on Apple silicon.** A role set to
  `splash/<model id>` (e.g. `splash/unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M`) runs
  on a [Splash](https://github.com/incoai/splash) server — Inco AI's engine for
  M3+ Macs, several times Ollama's decode speed on the models it supports —
  through its OpenAI-compatible API at `splash_endpoint`
  (`http://127.0.0.1:8000`). It is local everywhere Loom decides that: free in
  receipts (its calls report `ls_provider: splash`, so a server answering with
  the real id for an alias still isn't billed), allowed in `--local-only` and
  `--airgap`, its context window read from the server's `/v1/models` (capped
  only by an explicit `max_local_context`), and covered by the local-first
  fallback when the server is down or serving another model. The setup wizard
  asks "splash or ollama?" on a Mac with Splash installed and can start the
  server; `/splash` reports what it serves, `/splash serve [model]` starts it,
  `/doctor` and `loom doctor --probe` check it, and `loom models pull` explains
  that Splash downloads on `splash serve` instead of sending the id to Ollama.
  Verified end to end against a live Splash server: a `--local-only` fix-and-test
  task ran 14 model calls, all local, all counted.

- **Loom installs and updates Splash.** On a Mac Splash can run on (Apple M3
  or newer, macOS 26.4+ — read from `sysctl` and the OS, never guessed from
  "arm64"), the setup wizard offers `brew install incoai/tap/splash` before it
  asks about Ollama, with the command in the question; elsewhere it doesn't
  mention Splash at all, and without Homebrew it points at the desktop app.
  Updates come from Splash's GitHub releases, checked at most once a day: a
  Splash fleet gets a one-line notice at startup, `loom update` offers the
  upgrade (before replacing its own binary, which is the last thing that
  process does), `/doctor` lists it from the cached check without going to the
  network, and `/splash install` / `/splash update` do either on demand. The
  upgrade runs `brew update` first — without it Homebrew calls a stale tap
  "already installed" — and, while a Splash server is running out of the
  Cellar, holds back Homebrew's cleanup, which would delete the files that
  server executes from; Loom then says to restart it and `brew cleanup splash`.
  A tap that lags the release is reported as such, not as success.

- **A splash screen.** Every interactive session opens with the loom weaving
  itself — the `/about` animation at half length, about a second. Any key skips
  it (and is swallowed, not typed into the prompt); it only plays on a
  terminal; `ui.splash_screen: false` or `LOOM_NO_ANIM=1` turns it off, and
  `ui.banner: false` drops it with the card. `/about`'s weave can now be
  skipped with any key too.

- **Terminal-Bench 2.1 evals replace the toy suite.** `evals/loom_agent.py` is a
  Harbor adapter that installs this checkout into each task container (the way
  the leaderboards run Claude Code, Codex CLI and Gemini CLI); `evals/tbench.py`
  runs Loom and reference harnesses on the same models and writes
  `evals/results/<bench>/REPORT.md` (Terminal-Bench 2.1 and SWE-bench Pro). `scripts/eval.py` and its three fixture tasks are
  gone — nothing published could be compared against them.

- **Local-only evals: Loom, Claude Code and OpenCode on one local model.**
  `tbench.py run loom-local|claude-local|opencode-local --tasks local` points
  every harness at the same Splash server through `evals/splash_proxy.py`
  (Splash refuses the `host.docker.internal` Host header). Runs tagged
  `--tag r2`, `r3`… are pooled per harness in the report. A trial whose agent
  hit its time limit and whose grader then hit its own counts as a fail: Harbor
  records no reward for it, but the grader started on what the agent left.

- **`LOOM_USAGE_LOG=<file>`: the per-call record behind every receipt.** Each
  model call (role, context window, model, input, cached and output tokens),
  each tool call (who made it), and the size of each summary a subagent or the
  advisor handed back are appended as JSON lines. A receipt can now be checked
  against the numbers it was summed from, and a whole session analysed after
  the fact: which role read what, how big each context window grew, and how
  much of each subagent's work came back to the orchestrator. Tool calls now
  carry their input (first 400 characters), so a call that never returned —
  a hung shell command — can be named.

### Changed

- **A Splash model no longer thinks at its maximum unasked.** Without an effort
  in the request, Splash applies the model's own default, `xhigh` on Muse
  Glimmer. Loom now asks for `high` there, as Claude Code does. `/effort xhigh`
  brings the old behaviour back.

- **A new project starts from a warm cache.** The system prompt named the
  project's real path in two places, so a local server read prompt and tools
  again in every project. Both moved out of it: on Muse Glimmer 1.5 30B, with
  the server already warm, the first token in a new project came after 0.7 s
  instead of 13.4 s.

- **A Splash model's reasoning is shown, and sent back.** LangChain's OpenAI
  client drops `reasoning_content` both ways: a thinking model looked hung, and
  between two tool calls it forgot why it made the first.

- **Ctrl-C stops work at once.** LangGraph waits for its workers while the
  interrupt passes through it, so Loom sat out the running shell command, the
  generation, or an approval prompt that no longer took an answer. The signal
  itself now cancels the turn, kills the command and closes the prompt.

- **`read_file` with no `limit` reads up to 2000 lines or 50 KB**, whichever
  comes first (fewer lines for a small context window), instead of
  deepagents' 100 lines: the window opencode uses. Each extra page was
  another full model call. A read cut at 50 KB stops at a line boundary and
  gives the offset to read on from, and a read that fills the window says the
  file may go on, which deepagents' output never did. The byte cap matters:
  2000 lines of G-code came to 53K tokens in one read.

- **`.loom/` no longer shows up in `git status`.** Loom writes a
  `.loom/.gitignore` that ignores its runtime state — the sessions database
  (the whole conversation), `/undo` snapshots, offloaded tool output — and
  keeps `settings.json`, `skills/` and `commands/` visible for committing. A
  `.gitignore` you already put there is left alone.

- **One-shot runs (`loom "task"`) are told nobody will answer a
  question**, so the agent states its assumption and carries on instead of
  ending the turn with "should I…?".

- `artifact_offload_tokens` is now read: it is the floor of every role's
  tool-result offload threshold (the default, 2000, is what the code hardcoded).
- `max_nesting_depth` is documented as reserved — nothing reads it.
- The unused worktree module (`loom/core/worktree.py`) and the
  `worktree_isolation` config key are removed: nothing ever called them, and
  parallel write agents share the working tree. Existing configs that still
  carry the key keep loading. The orchestrator is now told to give parallel
  write tasks disjoint files or run them one after another.

### Fixed

- **`--local-only` could run in the cloud.** With a cloud model in the
  `general-purpose` role, a local-only session ran on it and was billed. It now
  refuses to start and says which setting to change.
- **`--output-format json` prints its object on every failure**, including a
  broken settings file, no session to continue, and Ctrl-C while starting.
- **Consent:** Ctrl-C at the "send full traces?" warning turned crash reports
  on where a build has a default address; it now changes nothing. An
  unanswered project question is asked again.
- `/clear` and `/resume` after `/compact` no longer carry the old summary into
  the other conversation. `/loop --until` keeps the command's own quotes. A
  `LOOM.md` that isn't UTF-8 no longer fails every turn. A command that times
  out reports its stderr too. Listing a project's files no longer runs a
  `core.fsmonitor` program named in its `.git/config`.
- Plan mode no longer asks you to approve a write it refuses anyway.
- **Release builds** had been cancelled since 21 December because GitHub
  retired the `macos-14` runner; Apple Silicon now builds on `macos-15`.

- **`@image.png` no longer pastes the image as text.** A mention was always
  read as UTF-8, so a screenshot arrived as a page of replacement characters.
  An image mention now tells the model to open it with `read_file`, which
  hands it the real image, and other binary files are named and left out. The
  transcript names an image result (`[image/png, 3 KB]`) instead of printing
  its base64. Checked with the local model: `@shapes.png` was opened and
  described as a red square and a blue circle.

Found running Terminal-Bench 2.1:

- **A backgrounded process no longer holds `execute` hostage.** Output was
  captured through pipes, so `python3 -m http.server &` kept the pipe open: the
  call blocked for the full timeout, reported "timed out", and the server was
  killed with it — every "leave a service running" task failed. Output now goes
  to a temporary file, the call returns when the shell exits, background
  children keep running, and a timeout stops the whole process group.
- **Shell roles are told where the project really is.** File tools call the
  project root `/`; the shell does not. A run read `/src/program.cbl`, then ran
  `cp /src/program.cbl` and lost minutes finding the project at `/app`. Roles
  that hold `execute` now get the real root and the mapping between the two.
- **A turn that says nothing is a failed turn.** Gemini blocking a prompt
  (`block_reason=OTHER`, on security CTF tasks) returns an empty message and no
  usage; Loom closed it "✔ turn complete" and `loom "task"` exited 0. It now
  says the provider may have blocked the prompt, closes as failed, and exits 1.
- **A direct orchestrator builds on what the environment already has.** On
  `openssl-selfsigned-cert` it `pip install`ed `cryptography` to write the
  checker the task asked for, and the grader's clean environment had no such
  package. The prompt now says a package installed to make a deliverable work
  is a dependency nobody asked for: install freely to inspect or verify, and
  say so plainly if the result itself needs something new. Both runs since
  passed, the first writing the checker with the standard library's `ssl`.
- **The deliverable goes where the task wants it before it is polished.** On
  `query-optimize` Loom drafted the answer in `/tmp`, kept refining it there,
  and ran out of time with nothing at `/app/sol.sql`; a second run had a
  correct query at minute 7, then spent the rest benchmarking. A Ctrl-C leaves
  a user with the same nothing. A version that passes the agent's own check
  (right output, tests green) now goes in place before any benchmarking,
  polishing or further checking. Checked on that task: the file was in place
  three minutes in, and the run finished on its own at 9.7 minutes.
- **Gemini 4 Argon is priced.** It billed at the unknown-model fallback
  ($3/$15, marked estimated); it is now its list price, $4/$20 per MTok with
  cached input 95% off.

A full review of the app; each item below was a defect in shipped behaviour.

- **`/settings`, `/theme` and `loom settings set` no longer copy a project's
  settings into your user file.** Setting one key dumped the fully *merged*
  settings into `~/.loom/settings.json` — the current project's permissions,
  hooks, MCP servers and `env` block (its git-ignored `settings.local.json`
  included) — where they applied to every other project from then on, with the
  packaged defaults of the day frozen in beside them. Only the key you set is
  written now, and a key that names no setting (`ui.them`) is refused instead
  of "set" and ignored.
- **`/undo` rolls back the turn that just ran, in sessions longer than nine
  turns too.** Snapshot turns were ordered by name, where `…-t10` sorts before
  `…-t2`, so from the tenth turn on `/undo` restored turn nine. Turns are
  ordered by when they started; ids are unique per turn (a resumed thread used
  to reuse ids that already held snapshots); snapshots taken by parallel
  subagents can no longer hand two files the same backup; and `.loom/undo`
  keeps the newest 50 turns instead of growing forever.
- **A turn that fails partway is resumed, not re-sent.** When a model call
  failed mid-turn, the retry submitted your prompt a second time. On the
  persistent thread that appended a duplicate *after* the work already done, so
  the model was asked the same thing twice — and often did it twice. The retry
  now resumes from the checkpoint: only the failed step runs again.
- **`/doctor` gives the same answer as `loom doctor`.** The REPL command kept
  its own copy of the old check: a red "anthropic_api_key not set" and a red
  Ollama for setups that route nowhere near either. Both now print one shared
  check-up, and `--probe` also calls the cloud fallback — the model a no-Ollama
  machine actually runs on.
- **`loom agents list` and `loom models list|status|pull|install` read the
  settings that are in force.** They read `config.yaml` alone, the layer that
  `/setup`, `/model` and `loom config set` all write *over* — so after any of
  those they listed, checked and pulled the packaged defaults. All take
  `--root` now.
- **Every surface shows what a role is actually running on.** The headless
  fleet table, the welcome card, `/model`, `/status` and the status line read
  `models.subagents` directly: a role that inherits its model (the reviewer,
  on the advisor's) showed as `(inherit)` or not at all, a role about to be
  billed to the cloud fallback showed its configured local model, and
  local-only showed the cloud orchestrator it was not using. `/model` also
  lists — and can set — `cloud_fallback`.
- **Shell permission rules are matched per command.** `allow: ["execute(git *)"]`
  approved `git status && curl … | sh`, because the line starts with `git `;
  `deny: ["execute(sudo *)"]` never saw a `sudo` that came after a `cd`. See
  the README's Permissions entry for the rule.
- **Airgap no longer uploads `@file` mentions.** The mode removes `read_file`
  from the cloud orchestrator, and `@file` then pasted the same raw source into
  the message it reads. The path now stays in the message for a local subagent.
  An excluded tool is also refused at the call, not only hidden from the tool
  list, and airgap's prompt says the advisor is gone.
- **Airgap can no longer report a cloud escalation.** With the escalation model
  blanked the prompt-size guard kept the call local but still counted it, so
  `/status` showed "1 local→cloud" in the one mode where that must be zero.
- **`/export` and `/compact` work after `/model`, `/settings` or a mode
  switch.** Those drop the agent until the next turn, and the transcript was
  only read through the live one — "nothing to export yet", one command after
  a finished turn. `/compact` also no longer replaces the conversation with an
  empty summary.
- **Claude replies render as text with streaming off.** A reply that also
  calls a tool is a list of content blocks; the non-streaming path, the
  synchronous fallback, `/export`, `/compact` and the advisor's answer printed
  or forwarded its Python repr.
- **`/clear` really starts a new thread.** Thread ids had one-second
  resolution, so `/clear` or `/compact` inside the second a session started got
  the same id back — history intact — and two `loom "task"` runs started
  together in one project shared a conversation.
- **A rotated API key takes effect without a restart.** Settings `env` values
  were applied with `setdefault`, so a key changed in `/setup` was saved and
  then ignored: the wizard verified, and the session kept calling, with the old
  one. Values Loom injected itself are now replaced (your shell still wins) and
  built models are rebuilt.
- **`user_prompt_submit` and `stop` hooks run.** Both were configurable, listed
  by `/hooks` and executed by nothing.
- **`--advisor-threshold` and `advisor_threshold` do something**, and an
  unknown value is refused. `--accept-edits` reaches the REPL (`loom
  --accept-edits` opened it in default mode); `--loop`/`--until` without a task
  say so instead of being dropped; an interrupted `loom "task"` exits 130.
- **A keyless OpenAI-compatible endpoint works.** The wizard marks the custom
  provider's API key optional (LM Studio, vLLM); the router refused to build
  without one.
- **Receipts add up under parallel subagents**, an inherited role is priced as
  the model it inherits, and a model assigned to Ollama mid-session is free
  from then on rather than from the next restart.
- **The model picker offers MiniMax and Qwen on OpenCode again** (both work;
  the filter predated that) and hides Go's Claude models, which only speak the
  Anthropic protocol.
- **Tool-crash reports carry no exception message.** TELEMETRY.md promised
  "never the message body"; a crash went through `capture_exception` with the
  message attached. The Langfuse key check no longer passes the secret key on
  a command line.
- Smaller: setup probes distinct models concurrently instead of one minute
  after another; a 402 points at billing, not at the model; `/ollama` counts
  configured models, not installed ones; a broken `settings.json` is named
  instead of reported as a crash; approval prompts keep their diff under
  `--root`; a non-Ollama service on the daemon's port no longer crashes
  `doctor`; exception text containing `[brackets]` no longer breaks the line
  that reports it.

- **Ctrl-C now stops subagents too.** Interrupting a turn ended the stream, but
  a subagent kept running on its worker thread: in a live run a general-purpose
  subagent made 23 more model calls, about a million tokens, in the five minutes
  after the interrupt, and an editor could have kept writing files. Each turn
  now carries a cancel handler in its callbacks; once the turn is interrupted
  or over, any model or tool call that tries to start under it, in any
  subagent, is refused. The call already in flight finishes; nothing after it
  starts.
- **A provider refusal is no longer retried as a full synchronous turn.** When
  the stream failed with HTTP 401, 402 or 403 (bad key, account out of credit
  or over its plan limit, no access to the model), Loom fell back to running
  the whole turn again without streaming, which the provider refused again.
  Seen live when an OpenCode Go plan hit its usage limit mid-build. The turn
  now ends at once with the reason and what to check. Rate limits (429) and
  other errors still fall back as before.
- **`loom "task"` exits 1 when the turn failed.** A refused or failed run
  printed "turn failed" and exited 0, so a script or CI job could not tell it
  from a finished one. `--loop` also stops at a failed turn instead of starting
  the next iteration.
- **The README no longer promises OpenCode Zen's free models.** Zen now serves
  `-free` models only to OpenCode itself (`403 FreeTierError: OpenCode's free
  tier can only be used from within OpenCode`).
- **OpenCode Go works again.** Since Oct 8, 2026 the Go gateway rejects requests
  without a stable `x-opencode-session` id (`400 MissingSessionID`) and asks clients
  to name themselves instead of sending the OpenAI SDK's generic User-Agent. Every
  Go call failed. Both OpenCode gateways (Go and Zen) now get one session id per
  Loom process and `User-Agent: loom/<version>`; a one-shot run is one
  conversation, and a REPL session keeping the id is what keeps the gateway's
  prompt cache warm.
- **OpenCode Go defaults no longer point at a retired model.** Go retired `glm-5`
  ("Model is unavailable"), so the setup wizard handed new Go users a fleet whose
  orchestrator could not answer. Defaults are now `glm-5.2` / `glm-5.3` /
  `kimi-k2.7-code`, all verified callable. An existing config that names
  `go:glm-5` needs `/model orchestrator go:glm-5.3` (and the same for advisor and
  escalation).
- **A failed turn no longer closes as "✔ turn complete".** When both the stream
  and the synchronous fallback failed, the provider error was followed by a green
  check mark, which read as success. It now ends with "turn failed".
- **Shell commands no longer `cd /` into the machine's root.** For the file tools
  the project root is `/`; in a real shell `/` is the filesystem root. A live run
  had the orchestrator brief bash to "run `bash ./ci.sh` from `/`", which left the
  project and missed the project's allow rule for `./ci.sh`. The orchestrator now
  briefs commands relative to the project root, and the two roles that hold
  `execute` (bash, general-purpose) are told their shell already starts there.

### Changed

- **The orchestrator's read budget is gone; every direct read now carries a
  reminder instead.** `read_file` used to be metered — four direct reads per user
  turn, then the tool was withdrawn and an extra call refused. It is now never
  withdrawn: each result the orchestrator gets back ends with one line saying that
  anything larger than a targeted check (mapping how something works, tracing a
  flow, reading several files) belongs to `explorer`, spawned with `task`. The
  nudge lands exactly when the model is reading, a legitimate run of
  confirmations is no longer cut off mid-review, and because it rides on the tool
  result it never touches the cached prompt prefix. The structural split is
  unchanged: the orchestrator still has no `ls`, `glob`, `grep`, edit or shell
  tool, and `--airgap` still has no `read_file` at all.
  `orchestrator_read_budget` is no longer read — an existing setting is ignored;
  use `--airgap` if you want no direct reads. `/cost` and `/status` now report how
  many direct reads the orchestrator made instead of what the budget withheld.
  ([`middleware/delegation_reminder.py`](loom/middleware/delegation_reminder.py))

### Added

- **`loom uninstall` — the counterpart to `loom update`.** Loom could install
  itself with one `curl | sh` and update itself in place, and then had no way
  to leave. It now resolves a plan first and prints it before touching
  anything: which binaries it found (the running one, plus any other on `PATH`
  or in the install dir), what is in `$LOOM_HOME`, and what it is deliberately
  leaving behind. The binary and your data are asked about separately —
  `--purge` deletes `~/.loom`, `--keep-data` keeps it, `--dry-run` stops after
  the plan, and `-y` alone never purges, because an unattended run should not
  delete provider keys and a privacy choice that nobody was asked about. Two
  things are never removed: a **project's `.loom/`**, which holds sessions,
  undo snapshots and a `settings.json` meant to be committed, and **Ollama's
  models**, which belong to a separate program — both are reported instead,
  the latter with the disk it is holding. A source install's `loom` is skipped
  too: a `#!` console script belongs to a venv `uv sync` owns, and deleting
  half an install is worse than leaving it alone. On POSIX the running binary
  is unlinked as the very last thing the process does, for the same reason the
  update swap is (a onefile build reads its module archive out of
  `sys.executable`); on Windows, where the `.exe` is locked, a detached helper
  removes it once the process exits.
- **`/about`, with the loom actually running.** Bare warp threads hang the
  full height of the terminal, a shuttle runs back and forth laying weft, and
  the cloth grows down the screen behind it — then the wordmark is revealed
  row by row *in* the cloth as the weave reaches it, since the twill glyphs the
  logo is drawn with (`▚▞`) are the same ones the cloth is made of. It runs on
  the warm→cool axis the rest of the UI uses, so even the splash screen says
  local-to-cloud. The card that follows names the build (frozen binary vs
  source), where it is installed, `$LOOM_HOME`, the repo and the licence.
  Degradable throughout: no terminal means no animation at all, no UTF-8 means
  ASCII threads, `mono`/`NO_COLOR` means structure alone, `LOOM_NO_ANIM=1` or
  `/about still` skips it, and Ctrl+C jumps straight to the card. It draws in
  the alternate screen buffer, so the transcript underneath is exactly where
  you left it.

### Fixed

- **The UI stopped dead mid-turn, and an approval prompt you couldn't see was
  why.** LangGraph does not run tool calls on the thread that drives the
  stream: `ToolNode` fans them out through an executor, and its inline fast
  path is only taken when there is no stream waiter — which never holds once
  token streaming is on. So the approval card was drawn from a *different*
  thread than the one printing tokens, with nothing between them. A sibling
  subagent would stream straight over the `❯ [1/2/3]` prompt, leaving a screen
  that looks alive while stdin is blocked; answering it worked, so the keypress
  landed mid-sentence in the transcript and the turn carried on, which is why
  this read as a crash that a stray `2` somehow fixed. Two more failures came
  out of the same seam. The prompt opens by ending the current block, which
  nulled the gutter the render loop was still writing to — and because that
  loop trusted its own cache of what was open rather than asking, every
  remaining token of the message was **dropped in silence**, so the transcript
  simply stopped mid-word. Separately, `agent.stream(...)` is a generator, so
  unsupported kwargs raise on the first `next()` and not at the call; wrapping
  the whole drain in one `try` meant *any* mid-run `TypeError`/`ValueError`
  from a provider or tool was read as "this stream mode is unsupported" and the
  entire turn was silently re-run from the top, approval prompts included.
  There is now one writer on the terminal: while a question is up nothing else
  draws, the render loop asks the weave what is open instead of guessing, and
  only a failure before the first item is allowed to mean anything about the
  stream's shape. The lock is released before each `next(stream)` — the tool
  asking for approval is exactly what the stream is waiting on.
- **"Yes, update me" ended in a traceback.** Accepting the update downloaded
  and installed the new build correctly, then crashed on its way out with
  `zlib.error: Error -3 while decompressing data: incorrect header check`. A
  PyInstaller onefile binary reads its module archive out of `sys.executable`
  on demand, so once `os.replace` had put a *different* build at that path,
  the very next lazy import — `console.print` reaching for
  `rich._unicode_data` — decompressed another build's bytes at this build's
  offsets. The swap is now the last thing the process does: everything is
  printed and computed before it, and nothing but the `exec`/`exit` syscall
  runs after. Because the update had already landed, the next launch worked,
  which made a broken teardown look like a broken install.
- **The relaunch then failed to start the new build.** With the crash above
  out of the way, `exec` handed the new binary the `_PYI_*` variables that
  tell a onefile child where its bundle lives. The new bootloader trusted
  them, skipped unpacking, and died on `Failed to load Python shared library
  '…/_MEIxxxxxx/Python'`. Those variables are now stripped before the exec.
- **Neither crash was reported, and neither was anything else.** Telemetry was
  activated only in the REPL, so headless runs (`loom "task"`, `--loop`, CI)
  reported nothing; and `capture_exception` had a single call site, so every
  error Loom catches and prints — tool failures, stream failures, MCP servers
  that never came up, `/compact` — was invisible. All of those now report,
  tool errors report through the policy middleware (the one chokepoint every
  tool call passes), and `/privacy test` sends a real event end to end so the
  pipe can be checked rather than assumed. Because the update crash happened
  before the REPL started, it also meant the privacy question was never
  reached — so consent was never recorded and nothing *could* be sent.
- **The crash net now covers every build, not just configured ones.** It lived
  inside `PolicyMiddleware`, which is only installed when `Settings` are wired
  — so on the bare-`LoomConfig` back-compat path the orchestrator and every
  subagent ran with no net at all. It is now its own `ToolErrorGuard`,
  installed unconditionally and outermost, so it also catches a crash inside
  the policy gate itself (a hook that blows up, a confirm callback that
  raises). Crash safety is not a permissions feature.
- **A bug in one tool ended the whole turn.** LangGraph's default
  `handle_tool_errors` converts only `ToolInvocationError` — the "model passed
  a string where an int belongs" case — and re-raises everything else, so a
  defect inside any tool propagated out of the tool node and killed the run.
  Nothing in Loom or deepagents overrode that. The policy wrapper now returns
  an error `ToolMessage` naming the exception type, so a broken tool costs one
  step instead of the session, while the crash still reports with its stack.
  `GraphBubbleUp` is re-raised untouched — interrupts travel as exceptions but
  are control flow, and converting one would break human-in-the-loop.
- **Failing tool calls are now classified.** `params` (the model called it
  wrongly — routine from smaller local models), `failed` (the tool ran and
  reported failure), `crash` (the tool raised), and policy denials, which stay
  unreported because a refusal is the system working. They were previously one
  undifferentiated `tool.result` with `error_type: unknown`, deduped per tool —
  which meant a session's first benign "file not found" claimed the only slot
  and silently hid every later, different failure in that tool.
- **Every command outside the REPL had no crash handler at all.** Click only
  handles its own exceptions, so anything unexpected escaping `loom doctor`,
  `loom setup`, `loom models pull` or any other subcommand printed a raw
  traceback, exited 0-ish, and reached no reporter — telemetry was never even
  activated for those commands. `loom.cli.main:run` is now the process entry
  point: one net, every command, tagged `cli:doctor` / `cli:models:pull` from
  the app's own registered names so a prompt can never become a tag. Ctrl-C
  exits 130 and `typer.Exit` passes through untouched; neither is a crash.
- **Silent swallows that hid a lost guarantee now report.** `except Exception:
  pass` makes "nothing went wrong" indistinguishable from "the thing you rely
  on is gone". `telemetry.swallowing(where)` keeps those blocks best-effort
  and reports anyway, and is now used where the failure quietly withdraws a
  promise: `/undo` snapshots, the SQLite checkpointer behind `/resume`, the
  session index, the repo map, and the tool-allowlisted `FilesystemMiddleware`
  whose absence silently hands the agent deepagents' unrestricted default.
  Probes and coercions that fail as ordinary control flow stay silent.
- **Full tracing sent every trace to a host that rejects it.** The bundled
  `pk-lf-loom-ingest` + `lct_…` pair only authenticates against Loom's ingest
  proxy, but `Consent.langfuse_host` defaulted to `https://cloud.langfuse.com`
  and was written into every consent record — including for users who supplied
  no Langfuse keys at all — so it shadowed the proxy host while the keys still
  fell through to the bundle. The public API answered `401 Invalid
  credentials`, and because the Langfuse SDK uploads on a background thread and
  logs nothing when it is rejected, the traces vanished with no error anywhere.
  Keys and host are now resolved together as one credential, never field by
  field; a stored cloud host with no keys beside it reads as unset, so existing
  records heal on load. `/privacy test` now authenticates against the trace
  endpoint as well as sending a crash report, because that 401 is otherwise
  invisible.
- **`ls`, `glob` and `grep` no longer ask for approval.** They mutate nothing
  and cannot leave the sandbox root. The packaged defaults already allowed
  them, but any `settings.json` setting `permissions.allow` replaces that list
  wholesale, which silently re-gated them; they are now unconditionally
  allowed, and an explicit `deny` still wins.

## 0.3.0 — 2026-08-03

### Added

- **Privacy modes, asked — never assumed.** Setup (quick *and* advanced) now
  ends with one explicit question: what, if anything, may Loom send off this
  machine? Three modes. `none` — the default: no SDK is imported, no socket
  opened. `errors`: crashes only, reported to Sentry — exception type,
  message and stack trace, scrubbed of paths, locals, argv and hostname;
  never a prompt, never a line of your code. `full`: crashes plus complete
  LLM traces to Langfuse — prompts, completions, tool calls, delegations,
  tokens and timings — the training corpus for a future distilled local
  orchestrator, and a deliberate, separately-confirmed opt-in because traces
  necessarily contain source code.
- **Zero-setup for every user.** A Loom-owned Sentry project and a Loom-owned
  Langfuse project are both bundled as defaults, so picking "bug reports" or
  "full tracing" just works — no account, no keys to paste. `/privacy setup`
  still lets anyone route crashes/traces to their *own* Sentry/Langfuse project
  (the `sentry` CLI fetches or creates it; Langfuse keys are verified on entry).
  The Sentry DSN ships in source — a DSN ingests events and cannot read them,
  so it is safe to publish. Langfuse has no such credential: its API has one
  auth scheme and a project key pair grants reads as well as writes, so a key
  baked into a public binary would let anyone who downloaded Loom read every
  full-tracing user's prompts and source. Traces therefore go through an ingest
  proxy (`telemetry-proxy/`, a Cloudflare Worker) that holds the real Langfuse
  credentials server-side and forwards; binaries carry only a write-only
  `lct_…` token, injected at release time from the `LOOM_CLIENT_TOKEN` Actions
  secret. That token is extractable and is meant to be — it authorises writes
  and nothing else, and rotating the worker's secret retires it. Source/dev
  builds with no injected token fall back to the user's own Langfuse keys via
  `/privacy setup`.
- **Two consent gates, both required.** The global mode is chosen once;
  separately, the first time Loom starts in a new directory or git repo it
  asks whether that project may share — agreeing to send crash reports from a
  hobby project is not agreeing to send them from work. Declining is the
  default answer; an unanswered project shares nothing. Consent lives in
  `~/.loom/telemetry.json` (mode 0600), never in a project's committable
  `settings.json`.
- **First start after install asks every time it's skipped.** Loom offers the
  setup wizard on a true first run ("run setup now?") and, for installs that
  predate privacy modes, asks the privacy question on the next start instead
  of silently defaulting anyone into a choice they never made. Skipping
  records nothing; the offer returns.
- **`/privacy` and `loom privacy`.** Show the mode, this project's answer and
  what's actually wired up; `set none|errors|full` changes the mode, `here`
  re-answers for the current project, `setup` re-runs the interactive step.
  `/doctor` and `loom doctor` report the mode and warn when a chosen mode
  can't work (e.g. `full` with no Langfuse keys available anywhere).
- **The `sentry` and `langfuse` CLIs do the tedious part.** When the `sentry`
  CLI is installed and authenticated, the override prompt lists your orgs and
  projects, creates a project, and fetches the (public) DSN itself; Langfuse
  key pairs are verified against the server on entry, over the CLI or plain
  HTTP. Every path degrades to "paste it yourself".
- **Telemetry that can never break the tool it reports on.** SDKs are
  imported lazily and only after both gates pass; every reporter call is
  wrapped so a telemetry bug cannot crash a session. When sharing is active,
  Loom says so once per session, in plain terms — a tool that uploads your
  prompts should say it uploads your prompts. `LOOM_TELEMETRY=none` forces
  the private mode in CI or anywhere else; the override can only ever
  tighten, never loosen.

## 0.2.10 — 2026-08-03

### Fixed

- **A subcommand written after a global option was silently billed as a task.**
  `loom --root /x doctor` ran "doctor" as a prompt against the orchestrator
  instead of running the health check — the callback's positional `prompt`
  argument is filled before Click looks for a subcommand. It only happened
  with a separated option value (`--root .`); `--root=.` and flags like
  `--yolo` were unaffected, which is why it hid for so long. The cost was real:
  a model call, and in `--yolo` a model call with tools enabled. Loom now
  recognises a command name in that position and says so instead of running
  anything. `loom doctor` already declined to treat the word as a prompt, so
  this makes the two forms agree rather than adding a restriction — a task
  that merely mentions a command ("fix the doctor module") is still a task.
  The command list is read off the live Click group, so commands added later
  are covered automatically.

## 0.2.9 — 2026-08-03

### Fixed

- **Loom stopped telling you about updates.** The startup check cached its
  *answer* — the latest release's checksum — for six hours and compared
  against that. But "you are up to date" is a claim about what GitHub has
  published, and it expires the moment the next release lands. Since this repo
  publishes a release on every push to `main`, someone who started Loom once
  was told nothing for the next six hours while several builds shipped. Now
  only *failures* are cached (30-minute backoff), so an offline start still
  doesn't pay the timeout on every launch, but an online one always gets the
  truth. The check costs roughly 0.15s: a small CDN-served text file plus a
  local hash.
- **`loom chat` never checked for updates at all.** It is a subcommand, and the
  callback returns before the check for anything with a subcommand — so the
  one command whose help text says "same as running `loom` with no task"
  behaved differently from it. It checks now.

## 0.2.8 — 2026-08-03

### Added

- **Bedrock is now inside the standalone binary.** `langchain-aws` (with boto3
  and botocore) ships in the frozen build, so a config that worked from a
  source checkout keeps working after installing globally via `install.sh`.
  Costs about 20 MB — the binary goes from 45 MB to 65 MB. The `vertexai`
  extra is deliberately still excluded: `google-cloud-aiplatform` and pyarrow
  are 331 MB of site-packages, several times the whole binary, so Vertex AI
  stays marked `▲ not installed` in the picker.
- **The setup wizard lists real Bedrock models.** Picking Bedrock used to
  offer two hardcoded names. Loom now enumerates what the AWS account can
  actually call, via boto3 against the Bedrock control plane: cross-region
  `ListInferenceProfiles` ids (which most current Claude models require —
  passing the bare foundation-model id instead fails at invoke time with
  "on-demand throughput isn't supported") merged with `ListFoundationModels`
  filtered to Anthropic text models offering `ON_DEMAND`. The two calls are
  separate IAM actions, so being denied one still returns the other. A
  corporate proxy (`ANTHROPIC_BEDROCK_BASE_URL`) is not queried — its catalog
  shape is not Loom's to assume — and any failure falls back to the example
  models as before.
- **The binary build fails loudly if a required package is missing.**
  `collect_all()` skips absent packages silently, so building without
  `--group build` would have quietly shipped a binary with no Bedrock,
  failing only on a user's machine. The spec now raises instead.

## 0.2.7 — 2026-08-03

### Fixed

- **The standalone binary crashed with a raw traceback on optional providers.**
  `langchain-aws` (Bedrock) and `langchain-google-vertexai` are optional extras
  and are not bundled into the frozen binary — botocore alone would add ~25 MB
  to a 45 MB download for a route most users never take. That is defensible;
  the failure mode was not. Selecting Bedrock ended in a Python traceback and
  `Failed to execute script 'entry_point'`, because `_build_cached` raises a
  bare `ImportError` while the task runner caught only its subclass
  `ModuleNotFoundError`. It now catches the parent and prints one clean line.
- **…and the advice it printed was impossible to follow.** Both the router and
  the setup wizard told the user to run `uv sync --extra bedrock`, which a
  frozen bundle cannot do: no project, no uv, no site-packages. Guidance is now
  install-aware — source installs get the `uv sync` line, binary installs are
  told plainly that this route needs the source install.
- **The wizard offered providers this install cannot run.** Bedrock and Vertex
  AI were listed like any other, and pressing Enter could select one, with the
  failure deferred to first use. The picker now marks them `▲ not installed`
  and never defaults to one.

## 0.2.6 — 2026-08-03

### Fixed

- **The REPL told a working setup its tasks would fail.** The startup banner
  checked a hardcoded three-provider list (`ANTHROPIC_API_KEY`,
  `OPENAI_API_KEY`, `GOOGLE_API_KEY`) against `os.environ` alone — so it missed
  OpenCode entirely, and missed *every* key the setup wizard had written, since
  the wizard stores them in `settings.json`'s `env` block rather than the
  shell. Anyone who configured Loom through `/setup` was greeted with
  "no cloud API key … tasks will fail" and told to export an Anthropic key they
  do not use. The check now derives the credentials it wants from the providers
  the config actually routes to, and looks in both places. `doctor` and the
  banner share one implementation (`providers.routed_providers` /
  `providers.credential_keys`) so the two cannot drift apart again.

- **The release pipeline could not install itself.** `uv.lock` pins the
  project's own version, so bumping `pyproject.toml` to 0.2.5 without relocking
  left `uv sync --locked` — the first step of every CI and release job —
  refusing to run. All seven jobs failed before a single test or binary build
  started. Relocked, and both workflows are green again.
- **Streamed code lost its indentation.** The transcript's word-wrapper dropped
  the space that caused a wrap, but it could not tell that space apart from the
  leading whitespace of a genuine new line — so every code block the model
  streamed arrived flattened to the left margin and un-copyable. Real newlines
  now keep their indent; soft wraps still drop the space they broke on.
- **`doctor` reported on infrastructure the config never touches.** An all-cloud
  setup was told its Anthropic key was missing and its Ollama daemon was down,
  both as red failures, when no role routed to either. Doctor now derives the
  providers it checks from the actual routing, and a stopped daemon is a
  non-event when nothing runs locally.
- **OpenCode Go defaulted to a model that cannot answer.** `deepseek-v4-flash`
  is hosted in China and returns 403 `RegionError` until the account opts in,
  yet it was the wizard's suggestion for both the main and light tiers — so
  picking OpenCode Go handed a new user a setup that 403s on first use. The
  defaults are now `glm-5` / `glm-5.2` / `kimi-k2.7-code`, all verified
  callable with a plain key.
- **Preflight called healthy models dead.** The 25s probe timeout left no
  headroom for reasoning models, which think for 10–20s before their first
  token even on a one-word prompt — GLM-5 was reported as "no answer within
  25s · the provider may be degraded" while working fine. The bound is now 60s,
  and a timeout no longer asserts the provider is at fault.

## 0.2.5 — 2026-08-03

### Added

- **A rebuilt UI, organised around what Loom actually is.** Two colours now carry
  meaning on every surface: warm `⌂` for work running here at no cost, cool `☁`
  for work that is billed. The transcript is drawn as a **weave** — the
  orchestrator holds a rail down the gutter, each delegated subagent opens its
  own indented rail beside it, and the rail is tied off with
  `context dropped, summary returned` when the subagent finishes. The shape of a
  turn is legible before you read a word of it. New `loom/ui/`: `render.py`
  (primitives + the weave), `theme.py` (palettes), `glyphs.py` (Unicode plus a
  total ASCII fallback), `banner.py`, `prompt.py` (input line + status bar).
  Themes: `loom`, `loom-light`, `phosphor`, `mono`; `NO_COLOR` and `TERM=dumb`
  select `mono` automatically, and `LOOM_ASCII=1` drops every box-drawing glyph.
  `ui.weave: false` renders flat for piping to a file.
- **Model preflight (`loom/core/preflight.py`).** Configuring a model and being
  able to *call* it are different things. The wizard now sends one tiny prompt
  per distinct model before it finishes, and `loom doctor --probe` / `/doctor
  probe` re-checks on demand. A 401 means the key was rejected; a 403 means the
  key works and *that model* is refused — a distinction that previously surfaced
  as a failed turn hours later. Roles sharing a model are probed once, since
  probes are real billed calls.
- **Ollama installs itself (`loom/core/ollama_setup.py`).** `loom models install`
  installs Ollama with the platform's package manager (Homebrew, winget, or the
  vendor's script on Linux), starts the daemon, and pulls the configured models.
  Also `loom models serve`, `loom models rm <tag>`, and `/ollama install`. The
  exact command is always shown and confirmed; Loom never runs `sudo` itself.
- **Pulls retry.** A dropped transfer part-way through a multi-gigabyte download
  is ordinary, and giving up threw away every finished layer from the user's
  point of view. Only transient failures retry — an unreachable daemon or a
  missing manifest still fails immediately rather than making you wait to hear
  the same thing four times.

### Fixed

- **A save could be silently ignored.** Saving to the user layer while the
  project has its own `.loom/settings.json` wrote a file that was then completely
  overridden — and the wizard reported "saved — reload complete" while the next
  turn ran on the old models. Writes are now reloaded and compared against what
  actually resolves, with an offer to save to the winning layer; verification
  probes the *effective* config rather than what was chosen. `/model <role>` got
  the same check.
- **`cloud_fallback` belonged to nobody.** The wizard configured a provider but
  never touched the fallback every local role uses when Ollama is down, so a dead
  daemon produced a credential error for a service the user had never set up.
  Quick setup now points it at the chosen provider's cheap tier.
- **A 9.6 GB model was recommended for an 8 GB machine.** `gemma4:e4b` was listed
  at `min_gb=8` on the strength of its "effective-4B" name; the weights are
  9.6 GB. And `fits_hardware` compared `min_gb <= budget` with no headroom, so an
  8 GB entry passed on an 8 GB machine with nothing left for the OS or the KV
  cache. There is now a `usable_budget` (65% of a unified pool, 90% of a discrete
  card), download sizes are shown before the pull, and `_LOCAL_TIERS` has a test
  asserting it stays sorted.
- **Quick setup put `reviewer` on the cloud.** `_DEFAULT_CLOUD_ROLES` was derived
  from the tier table, so every role with a tier defined was swept into the cloud
  set. Only the three roles that reason across the whole task go there now;
  anything touching raw file content stays local.
- **The provider picker defaulted to Anthropic.** Pressing Enter selected the top
  of the list and then demanded an Anthropic key from people who had never used
  Anthropic. It now defaults to the provider already configured, and marks which
  providers have a key present.
- **Borders were invisible.** `loom.line` measured 1.06:1 against a common
  terminal background — card titles floated with no frame. Every palette colour
  now has a contrast floor tested against the dark and light backgrounds people
  actually run.
- **Every yes/no prompt could crash a headless run.** None handled EOF, so piped
  input or CI raised instead of declining. They go through `render.confirm`,
  which assumes *no* — each one guards a side effect, and doing that because
  nobody answered is the wrong way to be wrong.
- **The test suite read the developer's own project config.** `load_settings()`
  with no root reads `<cwd>/.loom/settings.json`, which is this repo — so running
  Loom on Loom made tests fail on that machine and nowhere else.

### Fixed — delegation, budgets and pricing

Found by driving the whole app end to end — the real CLI, the real graph, real
tools on a real project, and live runs against a real provider. Every one of these
was invisible to the unit tests that passed over it.

- **The read budget was advice, not enforcement.** Withdrawing `read_file` from
  the model's schema does not stop the call: `ToolNode` still holds every tool the
  agent was built with, so an over-budget read emitted anyway — which is what a
  model does after watching four such calls succeed in its visible history —
  executed and returned the file. The budget is now enforced twice, withdrawn at
  the model call and refused at the tool call, with the refusal naming the
  subagent to delegate to. Counting stops at the call being judged, so a batch of
  parallel reads degrades in order instead of being rejected wholesale.
  `/cost` and `/status` report withheld and refused separately: a refusal means the
  model reached for a tool it could no longer see, which is the signal that
  withdrawing it was never going to be enough.
- **The advisor's tokens were billed to the orchestrator.** Role attribution walks
  the callback run tree, which works only for calls that nest under the `task`
  run. A model invoked by hand from inside a tool does not: the config a tool is
  handed belongs to the tool *node*, so `consult`'s call to the advisor landed
  beside the `consult` run rather than under it and the walk sailed straight past
  the role. Both hand-invoked callers — the advisor and `/compact`'s summariser —
  now state their role outright via run metadata, which is read before the walk
  because an explicit claim beats an inference.
- **`/compact` made the orchestrator look greedy.** Its summarisation is
  housekeeping on the transcript, not work on the task, so it is now a third
  bucket: charged for and shown as its own `/cost` row, but kept out of the
  delegation ratio and the delegated-role count. Compacting a session no longer
  moves the number the receipt leads with.
- **`--local-only` and `--airgap` refused to start without a cloud key.** The
  cloud-backed roles in a hybrid fleet — the shipped config's `reviewer` trails a
  cloud advisor — were filtered out of the fleet *after* their models were built,
  and building a model validates its credentials. So the two modes whose entire
  promise is that nothing leaves the machine died on a missing
  `OPENCODE_ZEN_API_KEY`, on exactly the machine most likely to be asking for
  them. Cloud roles are now skipped before construction.
- **A free model was billed as if it were Sonnet.** Prices were looked up on the
  name the provider reported, and a gateway can answer a free-tier request under
  the *upstream* model's name — OpenCode Zen serves `deepseek-v4-flash-free` and
  reports `deepseek-v4-flash`. Unknown name, so it fell to the Sonnet-tier
  default: a live session on nothing but free models invoiced $0.032. The reported
  name still wins whenever Loom recognises it, because that is what actually ran
  and includes a cloud fallback the config never named; when it doesn't, the
  role's configured model answers instead. A `-free`/`:free` suffix now prices at
  zero, and provider prefixes no longer hide a known price
  (`zen/claude-haiku-4-5` was priced as an unknown model).
- **An estimated price looked exactly like a real one.** An unknown model is still
  charged at the Sonnet-tier default — a receipt with a hole in it is worse — but
  it now reads `~$0.008` with a footnote naming the assumption, instead of
  presenting a fabricated figure with the same confidence as a billed one.
- **`loom "fix the tests" --yolo` failed** with `No such command '--yolo'`. Click
  disables interspersed arguments for groups so a subcommand keeps its own flags;
  in prompt form there is no subcommand to shield, and the most obvious way to
  type the command was the one that didn't work. Flags before the prompt still
  work, and a subcommand's own flags are still left for it.
- **Nothing told the agents where the filesystem root was.** The backend mounts
  the project at `/`, undocumented in any prompt: a live run had the explorer
  waste a call grepping an invented `/home/user`, then close its report by
  "correcting" the user — "the file is at `/src/billing.py`, *not*
  `src/billing.py`". Both spellings are the same file. The subagent preamble, the
  reviewer's prompt, and the orchestrator's reading rule now say so.
- **`/cost` folded role and model names mid-word** in an 80-column terminal
  (`orchestra`/`tor`, `claude-so`/`nnet-5`). Local/cloud moved onto the model as a
  badge, the way every other Loom surface shows it, which frees the column the
  names needed. `/status` gained thousands separators, stopped saying "read
  budget" twice in one line, and now carries the `~` estimate marker too — the
  same figure read as billed there and estimated in the receipt.
- **The OpenCode provider notes were wrong**, in the wizard and the README. Both
  claimed MiniMax/Qwen-style models "are Anthropic-shaped and aren't wired up
  yet"; every one of them answers over the gateways' OpenAI-compatible API, tool
  calls included (checked live on `minimax-m3`, `qwen3.7-plus`, `kimi-k3`,
  `glm-5.2`, `mimo-v2.5`, `hy3`). The notes were steering users away from models
  that work. Also documented: one `OPENCODE_API_KEY` covers Zen and Go together,
  and Go being a flat subscription means its per-token figures are estimates.

### Changed

- **Migrated to deepagents 0.7** (`>=0.7,<0.8`, LangChain `>=1.3.14`,
  `langchain-anthropic >=1.5.3`). 0.7 stops shipping prompts and stops assuming
  a toolset, which moves both to the harness. Four of its breaking changes were
  silent failures for Loom:
  - *`write_todos` disappeared.* `TodoListMiddleware` left the default stack, so
    the orchestrator prompt was instructing the model to call a tool that no
    longer existed. It's added back explicitly, with Loom's own planning prose
    instead of LangChain's ~600 generic words: a todo is written as the work
    *plus the subagent that will do it*, so the plan and the routing are one
    artifact. Subagents deliberately don't get it — their work is already bounded
    by the task they were handed.
  - *The built-in prompts went empty.* `BASE_AGENT_PROMPT` is blank and the prose
    describing the filesystem / `task` / summarization tools is gone. Every
    system prompt in Loom was rewritten to carry its own tool inventory, method,
    and output contract. New `tests/test_prompt_contract.py` binds each prompt to
    its role's real allowlist, since a prompt naming a tool the role can't call
    is a dead end no smoke test catches.
  - *`delete` is now handed out recursively* whenever the backend supports it,
    and classified as an ordinary write — so any rule permitting writes to a
    directory also permitted erasing that subtree. No Loom role gets it (`bash`
    can `rm` through `execute`, which the policy gate prompts for by name).
  - *`write_file` silently replaces an existing file* instead of erroring. Every
    write-capable prompt now says so and steers to `edit_file`.
- **Per-role tool allowlists replace post-hoc filtering.** 0.7 lets a
  caller-supplied middleware instance replace the default with the same `.name`,
  so each agent now gets a `FilesystemMiddleware(tools=[...])` holding exactly
  its role's tools — they are never constructed and their schemas never reach the
  model, rather than being injected and stripped. The orchestrator's holds one
  tool: `read_file`. `editor` lost `execute` and `bash` lost `write_file` /
  `edit_file`; that split is what makes a delegation legible. Specs declare
  `fs_tools` once and both the allowlist and the last-mile
  `ToolExclusionMiddleware` derive from it — the exclusion layer stays because
  the allowlist cannot express "no `read_file`", which is what `--airgap` needs.
- **The orchestrator's own reads are now metered.** Its search and write tools
  were already gone, but a strong cloud model handed `read_file` still swept a
  dozen files "just to be sure" — the exact context pollution subagents exist to
  prevent, at cloud prices. Prompt wording doesn't hold that line, so
  `orchestrator_read_budget` (default 4) direct reads per user turn are enforced
  by *removing the tool* for the rest of the turn
  ([`middleware/delegation_guard.py`](loom/middleware/delegation_guard.py)). The
  system prompt states the budget, so the tool vanishing reads as the rule
  working rather than a broken harness — and because the note lives in the stable
  prompt prefix, it never invalidates the provider's prompt cache. `0` forbids
  direct reads (what `--airgap` does); `-1` removes the cap.
- **Cost receipts were wrong in three ways, all fixed.**
  - *Cached input was billed at the uncached rate.* Providers charge three
    different rates for input (uncached, cache write at a premium, cache read at
    a tenth) and `usage_metadata["input_tokens"]` is the sum of all three. With
    prompt caching on — which deepagents enables for Anthropic by default — the
    receipt overstated a long conversation by most of an order of magnitude.
    Tokens are now split and priced per rate, and the cached share is shown.
  - *There was no way to see whether the orchestrator was doing too much.* Usage
    was keyed by model name, which cannot separate the orchestrator from a
    subagent sharing its model. Attribution now comes from the callback run tree:
    every model call beneath a `task` belongs to that subagent, and `consult`
    calls to the advisor. The receipt reports `orchestrator N% of tokens, M
    delegated roles`, and `/cost` breaks the session down per role — calls,
    cached share, and cost each.
  - *"Saved vs all-cloud" priced local tokens against `config.orchestrator`*,
    even when that was itself a local model, inventing a saving in `--local-only`
    runs where nothing was billed. The baseline is now always a billed model,
    named in the receipt, falling back to a stated default when every configured
    role is local.
  Local/cloud classification also prefers the run's `ls_provider` over the
  model-name heuristic, so an Ollama tag without a colon (`gpt-oss`,
  `llama3.2`) stops being charged as cloud.
- **`compaction_threshold` finally reaches the agents.** The builder in
  `artifact_store.py` was never wired into `create_deep_agent`, so the documented
  knob did nothing and every agent used deepagents' default — which derives its
  trigger from the model's published profile and, for a profile-less ChatOllama,
  falls back to a flat 170K tokens a 32K local model can never reach before
  overflowing. Each agent now compacts at `compaction_threshold` of *its own*
  detected window, and evicted history is offloaded through the shared backend
  into `.loom/sessions/conversation_history/` where it stays re-readable. Local
  roles also get their `grep` match cap and large-result eviction threshold
  scaled to their window.
- **The `consult` tool forwards its run config**, so the advisor's billed cloud
  tokens actually appear in the receipt and are attributed to the advisor rather
  than vanishing.
- **The prompt-size guard now counts tool schemas.** deepagents' filesystem and
  `task` tools run to a few thousand tokens of JSON — a tenth of a small local
  model's window before a single message — so leaving them out under-counted
  exactly the calls most likely to overflow.

- **The reviewer now runs on the Advisor's model.** It was pinned to a cheap
  cloud model (`claude-haiku-4-5`), which made the one gate that decides
  whether a change needs human sign-off the weakest model in the fleet. Roles
  can now *inherit*: `subagents.reviewer` is unset in the packaged config and
  falls through to `advisor`, while every other unassigned role still trails
  `general-purpose`. An explicit `subagents.<role>` entry always wins, so
  pinning the reviewer to something cheaper or local is a one-line override —
  and existing `~/.loom/config.yaml` files, which were seeded with an explicit
  `reviewer:`, keep exactly the model they have until that line is removed.
  New `LoomConfig.model_for()` / `loom.subagents.model_for()` resolve a role to
  its effective model; `agents list`, the local-only/airgap subagent filter,
  and the role planner all use them instead of reading `config.subagents`
  directly (an unassigned role has a real model, it just isn't in the file).
  A local `advisor` is now covered by the local-first role planner too, since
  the reviewer depends on it.
- **`max_local_context` is sized from the machine instead of a fixed 64K.**
  Left unset (the new default) it comes from GPU-addressable memory — 8GB →
  16K, 16GB → 32K, 24GB → 64K, 48GB → 128K, 80GB+ → 256K — so a small laptop
  stops being handed a KV cache it can't allocate and a big box stops being
  capped below what it can carry. `detect_hardware()` now recognizes NVIDIA
  parts with **unified memory** rather than discrete VRAM (Jetson/Tegra —
  Orin, Thor — and the Grace superchips GH200 / GB10 / DGX Spark), which
  `nvidia-smi` either can't see or under-reports; those boxes previously
  looked GPU-less and got the smallest possible budget. Apple Silicon, NVIDIA
  and AMD discrete VRAM, and NVIDIA unified parts now all size identically.
  Setting `max_local_context` explicitly still overrides everything.

- **Cloud is now the last resort, not the first, whenever a local model can do
  the job.** Three paths used to hand work to a billed model on a machine with
  a perfectly healthy Ollama, and all three now stay local:
  - *A role whose model isn't pulled.* `apply_cloud_fallback` sent that role
    straight to `cloud_fallback` — so a user who had pulled the 4B and 9B but
    not the 27B editor model silently paid for every edit while two local
    models sat idle. Roles now fall to the closest **local** stand-in first
    (nearest context window, cheapest-adequate), and reach `cloud_fallback`
    only when the daemon is down or serving nothing usable. `--local-only` and
    `--airgap` get the substitution too, so a missing tag no longer breaks a
    role outright in the modes that can't fall back.
  - *An oversized prompt.* The prompt-size guard escalated straight to
    `escalation_model` (cloud). Overflowing a 4B model's window is a capacity
    problem, not a difficulty one, so it now climbs a two-rung ladder — the
    roomiest served **local** model first, cloud only when none has the
    headroom. `/stats` reports the two counts separately
    (`N local→local (free) · M local→cloud`).
  - *An unknown context window.* Any local model without a `context_windows`
    entry was assumed to hold 32K, which both shrank the `num_ctx` handed to
    Ollama and escalated calls the model could have held. Loom now reads the
    real context length from the daemon's `/api/show` at startup, capped by the
    new `max_local_context` (default 64K) so the KV cache still fits in memory.
    An explicit `context_windows` entry always wins.

  New [`loom/core/local_pool.py`](loom/core/local_pool.py) holds the local-first
  logic behind one daemon probe per session. `OrchestratorBundle` gained
  `substitutions` and `active_config`; the REPL badges, `/stats`, and both
  `doctor` implementations now distinguish "covered locally (free)" from
  "running on the cloud fallback (billed)" instead of reporting every missing
  model as a billed fallback.

### Added
- **Playwright browser setup, one command.** New
  [`loom/core/playwright_setup.py`](loom/core/playwright_setup.py) detects
  whether Playwright's browser binaries are downloaded (the step
  `npx @playwright/mcp` doesn't do for you — without it the `tester` subagent
  connects fine but fails at the first `browser_*` call) and installs them
  with `loom playwright install` / `loom playwright status`, mirroring
  `loom models pull`'s streamed-output pattern. `doctor` (CLI and `/doctor`)
  now reports browser-install state alongside the existing `npx` check, and
  the setup wizard (`loom setup`, `/setup`, and the true-first-run
  auto-launch) offers to install the browser right after model roles are
  assigned. New `/playwright` REPL command (`/playwright install` to fix).
- **Model picker now shows every model it can, live.** New
  [`loom/core/model_catalog.py`](loom/core/model_catalog.py) queries each
  cloud provider's own "list models" endpoint (Anthropic's Models API,
  OpenAI's, Google AI Studio's ListModels, and OpenCode Zen/Go's — the last
  two need no API key, so they're always queried) and feeds the numbered
  picker in `/setup` and `/model <role>` from the live result, falling back
  to the provider's hardcoded example models when there's no listing
  endpoint (Bedrock, Vertex AI — both need SDK-level credential machinery),
  no credentials yet, or the request fails. Zen/Go model families that are
  Anthropic-shaped rather than OpenAI-shaped on those gateways (MiniMax,
  Qwen — see the existing provider notes) are filtered out so the picker
  never offers a model id that would silently break. The local side of the
  picker (`/setup`'s local-model prompt and `/model <role>`) now lists
  Loom's *entire* curated Ollama catalog — not just the top hardware-fit
  picks — each annotated installed / fits-your-hardware / may-not-fit
  (there's still no stable public API for "every model in the Ollama
  library", so this stays a hand-maintained snapshot, not a live query).
  Quick setup can now optionally pick a specific model per tier
  (main/flagship/light) from the same live-or-example catalog instead of
  always taking the provider's built-in defaults. Every pick — quick,
  advanced, or `/model` — still lands in the same layered `settings.json`
  (`~/.loom` or `<project>/.loom`) it already did, so it's remembered across
  restarts and new sessions with no separate storage to add.
- **Standalone binaries + curl installer + self-update.** Every push to
  `main` now freezes a `loom` binary (PyInstaller, see
  [`packaging/loom.spec`](packaging/loom.spec)) for macOS (arm64/x64), Linux
  (x64/arm64), and Windows (x64) via
  [`.github/workflows/release.yml`](.github/workflows/release.yml), and
  publishes them as the repo's latest GitHub release with a
  `checksums.txt`. [`scripts/install.sh`](scripts/install.sh) (curl | sh)
  and [`scripts/install.ps1`](scripts/install.ps1) (irm | iex) detect
  OS/arch, verify the checksum, and install to `~/.local/bin` (or
  `%LOCALAPPDATA%\loom\bin` on Windows). The new `loom update` command
  compares the running binary's checksum against the latest release and
  swaps itself in place if it's stale (Windows swap happens via a detached
  helper since it can't replace its own locked `.exe`); source installs get
  a `git pull && uv sync` hint instead. Binary installs also self-check on
  every REPL/one-shot launch (throttled to ≤once/6h, 3s network timeout,
  cached in `~/.loom/update_check.json`, never blocks startup on failure)
  and, on a real terminal, ask **update now or continue with the current
  version** — accepting resumes the same session on the new build
  (`os.execv` on Unix; a child-process relaunch + deferred swap on
  Windows). Piped/non-interactive stdin only ever prints a notice.

### Changed
- **The project is uv-native now.** `uv.lock` is committed; `uv sync`
  replaces `pip install -e .` (dev tools moved to a `[dependency-groups]`
  dev group installed by default); CI runs `uv sync --locked` + `uv run`;
  all in-app hints (missing extras, wizard notes, error messages) point at
  `uv sync --extra …`. `pip install -e .` still works.
- **Setup wizard now starts from your existing config.** Re-running
  `/setup` (or `loom setup`) shows the current role → model table and which
  credentials are already on file (masked), and every pre-existing API
  key/endpoint gets an explicit "already set (…abcd) — keep it?" prompt
  instead of being silently reused, so keys can finally be rotated from the
  wizard. Values entered earlier in the same run are still reused without
  re-prompting.
- **Bedrock routing flag renamed `CLAUDE_CODE_USE_BEDROCK` →
  `LOOM_USE_BEDROCK`.** Loom's env block is applied to the process
  environment (and inherited by `execute` subshells), so reusing Claude
  Code's own variable could silently reconfigure a Claude Code running
  inside a Loom session — and vice versa. Legacy settings.json env blocks
  are translated on the fly and the Claude Code name is never exported.
  `ANTHROPIC_BEDROCK_BASE_URL` (an Anthropic SDK variable) still opts in.
- **`task`, `write_todos`, and `consult` can no longer be re-gated by
  accident.** These coordination tools are now always allowed (deny rules
  still win): a user `permissions.allow` list replaces the packaged one
  wholesale, which used to put "approve task?" prompts in front of every
  subagent spawn and todo update.
- **Refreshed default models to the July 2026 lineup**, verified against
  provider docs and the Ollama library:
  - *Anthropic:* orchestrator/escalation `claude-sonnet-4-6` →
    `claude-sonnet-5` (current Sonnet; same $3/$15, intro pricing through
    Aug 2026). Advisor (`claude-opus-4-8`) and cloud fallback
    (`claude-haiku-4-5`) were already current.
  - *OpenAI:* `gpt-5.2` / `gpt-5.2-codex` / `gpt-5-nano` → the GPT-5.6
    family (`gpt-5.6-terra` main, `gpt-5.6-sol` flagship, `gpt-5.6-luna`
    light), with pricing added to the cost receipts.
  - *Google:* `gemini-3-pro` / `gemini-3-flash` → `gemini-3.5-flash`
    (stable agentic mainline) + `gemini-3.1-pro-preview` (flagship).
  - *Local:* editor `deepseek-coder:14b` → `qwen3.6:27b` (best current
    dense local coder, 256K ctx); small roles `qwen3:4b`/`qwen3:14b` →
    `qwen3.5:4b`/`qwen3.5:9b`. The hardware-recommendation table now spans
    `qwen3.5:2b` → `qwen3-coder-next` (80B-A3B) and adds
    `devstral-small-2:24b` (68% SWE-bench Verified); stale `qwen2.5-coder`,
    `devstral:24b`, and `llama3.3:70b` tiers dropped. Non-Qwen alternatives
    `gemma4:e4b`, `gemma4:12b`, and `glm-4.7-flash` (strongest 30B-class
    MoE) are listed alongside the Qwen picks in `/model` and onboarding,
    with the recommendation list widened from 3 to 4 entries.

  Existing `~/.loom/config.yaml` files are untouched — run `/setup`,
  `/model`, or `loom config set` to adopt the new defaults.

### Fixed
- **`/model` changes didn't stick — reverted to the standard model on
  restart.** `set_value("models.*")` wrote model routing to `config.yaml`,
  but `settings.json` deep-merges *over* `config.yaml` (see
  [`load_settings`](loom/core/settings.py)), so once `/setup` had written a
  `models` block there, every later `/model` pick persisted to `config.yaml`
  yet was silently shadowed on load — it never took effect in-session and was
  gone on reopen. `/model` (and any `models.*` set) now writes to the same
  winning `settings.json` layer the setup wizard uses
  ([`_set_user_model_value`](loom/core/settings.py)), validated before write,
  so a pick takes effect immediately and survives restarts — matching what the
  picker already claimed to do. `loom config set <key> <value>` now writes the
  same winning `settings.json` layer (it used to write the shadowed
  `config.yaml`), `loom config show` prints the effective merged routing, and
  `loom config path` names both files (defaults + overrides).
- **`/model` vs `/models` was confusing — the plural did something
  unrelated.** `/model` configures routing while `/models` checked the Ollama
  daemon, so the config command's apparent plural reported daemon health
  instead. The status check is now [`/ollama`](loom/ui/slash.py) (which is what
  it inspects), and `/models` is an alias of `/model`, so the plural just opens
  the picker.
- **Subagent output was attributed to the wrong role.** Streamed subagent
  text and tool calls were labelled by reverse-matching the running model name
  against config, which is ambiguous once two roles share a model — most often
  when a local role falls back to the cloud `cloud_fallback`/`reviewer` model:
  an `explorer` on the fallback would render as `[reviewer]`, and its tool
  calls as a bare `[subagent]`. Attribution now binds the nested delegation
  namespace (`tools:<id>`) to the `subagent_type` from the originating `task`
  call, in delegation order (`_attribute_ns` in
  [`loom/ui/repl.py`](loom/ui/repl.py)), so a subagent is labelled by the role
  it actually is — `[explorer · … ]` — even when its model collides with
  another role's. Model-name matching stays as the fallback.
- **The orchestrator did its own recon instead of delegating.** `ls` is now
  stripped from the orchestrator alongside `glob`/`grep` in
  [`_orchestrator_excluded_tools`](loom/core/orchestrator.py). A strong cloud
  orchestrator (e.g. `gpt-5.5`) would map the tree with `ls` and sweep files
  itself for "what is this codebase about"–style questions, never routing to
  the local `explorer` and defeating the context-quarantine design — the
  "delegate, don't investigate yourself" rule was prompt-only and got ignored.
  Removing the tool makes it structural. `read_file` deliberately stays: the
  orchestrator still needs targeted single-file reads to confirm a path a
  subagent named or review a reported change (browsing/searching need a
  directory walk; a confirmation needs a path).
- **Approval prompts sometimes never appeared — tools were silently
  auto-denied.** The confirm callback (and the /yolo, accept-edits, and
  /undo turn-id state) lived in ``contextvars``, but LangGraph executes
  tool calls in worker threads where a fresh context reverts to the
  default: headless deny. The model saw "User declined" without any prompt
  ever being shown. These are now process-global slots visible from every
  thread, and concurrent prompts are serialized behind a lock so parallel
  tool calls can't interleave on the terminal.

### Added
- **Agent skills (SKILL.md folders) via deepagents (`/skills`).** Three
  layered sources — packaged `loom/skills/`, user `~/.loom/skills/`,
  project `.loom/skills/` (later wins on name collisions) — mount into the
  agent's virtual filesystem and load with progressive disclosure: only
  name + description enter the prompt; the full SKILL.md is read when a
  task matches. Ships a `graphify-graph-rag` skill teaching agents to
  prefer graph queries and how to refresh a stale graph. `/skills` lists
  everything discovered.
- **`/graphify` installs its own tooling.** First run offers to install
  the CLI on the spot (`uv tool install graphifyy`, pipx fallback) and
  build the graph in one flow; the MCP server entry gets pinned to the
  resolved binary path so fresh `~/.local/bin` installs work even when
  that directory isn't on PATH.

- **Graphify knowledge graph / GraphRAG integration (`/graphify`).**
  [Graphify](https://github.com/safishamsi/graphify) (`uv tool install
  graphifyy`) builds a tree-sitter knowledge graph of the repo
  (`graphify-out/graph.json`); Loom mounts it as a stdio MCP server
  (`graphify . --mcp`, packaged entry disabled until a graph exists).
  `/graphify build|update` indexes the repo and auto-enables the server;
  `/graphify` shows cli/graph/server status; `/graphify query|path|explain`
  runs one-off CLI queries. Once connected, the orchestrator and the
  explorer/searcher subagents get the read-only `query_graph` / `get_node` /
  `shortest_path` tools (always-allowed, never prompt) plus a system-prompt
  nudge to answer structure questions from the graph instead of
  glob/grep/read sweeps — a subgraph's worth of tokens with file:line
  citations. In airgap mode the tools stay subagent-only.
- **Every tool call names its caller.** Tool-call lines now always end
  with who issued them — `[orchestrator]` or
  `[editor · qwen3.6:27b (⌂ local)]` (from the message's model metadata,
  falling back to `[subagent]` for nested-graph messages that don't say) —
  so orchestrator and subagent activity are no longer indistinguishable.
- **Explicit end-of-turn marker.** Every turn now closes with a
  `✔ turn complete · <receipt>` (or `⏹ turn interrupted`) line — while
  it's absent, Loom is still streaming, so an intermediate message can't
  be mistaken for the final answer.
- **Receipts show % local and money saved.** The per-turn/session receipt
  now reads e.g. `$0.060 cloud + 89.0k local tokens (free) · 88% local,
  saved ~$0.375 vs all-cloud · session $0.060 (saved ~$0.38)`, and
  `/status` gains a "savings" row with the session's local-token share and
  the dollars avoided versus running everything on the cloud orchestrator.
- **Claude Code-style approval selector.** Tool approvals are no longer a
  bare yes/no: pick `1` yes, `2` yes — don't ask again for this tool this
  session, or `3` no — and tell Loom what to do differently. Decline
  feedback is routed back to the model in the blocking tool message
  ("The user says to do this instead: …") so the next attempt adjusts
  course instead of retrying blind.
- **Reasoning/thinking is streamed.** Models that emit reasoning
  (Anthropic thinking blocks, Ollama/OpenAI-compat `reasoning_content`)
  now stream it live in dim `✻ thinking…` blocks, from every model in the
  run — orchestrator, subagents, and advisor alike. `ui.show_thinking` now
  defaults to `true`; set it to `false` to hide reasoning again.
- **Every streamed block is attributed to its model.** Token streams from
  any model other than the orchestrator open with a
  `[role · model (⌂ local / ☁ cloud)]` header, so subagent and advisor
  output — and whether it's billed cloud or free local — is visible while
  it streams, not just after. Nested-graph steps surface via
  `subgraphs=True` streaming where the installed langgraph supports it.
- **Inline diffs for file edits.** `write_file`/`edit_file` tool calls
  render their unified diff under the call line whenever the approval
  prompt isn't about to show the same diff itself (yolo, accept-edits,
  allow-listed, or session-approved tools).
- **Selected local models show in the welcome banner, toolbar, and
  `/status`.** They power the subagent roles, so they were invisible next
  to the cloud orchestrator/advisor: the banner now reads
  `model: ☁ claude-sonnet-5 · local: ⌂ qwen3.6:27b, … · advisor: ☁ …`, the
  bottom toolbar lists the same `⌂` tags, and `/status` gains a
  "local models" row. Fallback-aware: tags whose role is live-fallen-back
  to the cloud drop out instead of claiming to run locally.
- **Cloud vs local is visible everywhere a model acts.** The banner,
  bottom toolbar, and `/status` badge models with `⌂ local` / `☁ cloud`;
  `task`/`consult` tool-call lines show which model the work is delegated
  to (`task(…) → ollama/qwen3.6:27b (⌂ local)`), and subagent output labels
  carry the same badge. Badges are fallback-aware: when Ollama is down and
  a role runs on the billed cloud fallback, it shows as `☁ cloud`.
- **Claude Code-style plan mode.** Plan mode is now a first-class mode in the
  Shift+Tab cycle (`default → accept-edits → plan → yolo`) and `/mode plan`.
  After a planning turn, Loom presents the plan with an approve-&-execute
  gate ("yes + auto-accept edits" / "yes + manual approval" / "keep
  planning"); approving flips plan mode off, rebuilds the write-capable
  agent, and implements the plan in the same thread. `/plan` also accepts
  explicit `on`/`off`, and entering plan/yolo now clears the other modes
  instead of stacking.

### Security
- **Permissions, hooks, and `/undo` now enforce inside subagents.** deepagents
  builds a fresh middleware stack per subagent, so the orchestrator-level
  policy gate never saw the `write_file`/`edit_file`/`execute` calls that
  actually happen inside editor/bash/general-purpose. Every subagent now
  carries its own `PolicyMiddleware`; delegation (`task`) is allowed by
  default and approval happens at the real write/execute instead.
- **Closed the hidden `general-purpose` subagent hole.** deepagents auto-adds
  an unrestricted general-purpose subagent (orchestrator model, full
  filesystem + shell, no policy middleware) whenever no subagent carries that
  exact name — silently bypassing plan mode's read-only guarantee and
  airgap's "raw code never reaches the cloud" guarantee. Loom's fallback
  subagent now claims the reserved name (`general` → `general-purpose`,
  legacy config keys still work), survives every run mode, and is rebuilt
  read-only in plan mode / pinned local in local-only and airgap.
- **Read-only subagents are enforced, not just prompted.** explorer, searcher,
  and reviewer lose `write_file`/`edit_file`/`delete`/`execute` via
  middleware; the editor and tester lose `execute`.
- **The `delete` filesystem tool is now covered** by the orchestrator's tool
  exclusions, airgap's deny list, the default ask-list, `delete(path/**)`
  permission specifiers, and pre-delete `/undo` snapshots.

### Changed
- `deepagents` is now pinned `>=0.6,<0.7` (the code relies on 0.6-era APIs:
  `deepagents.backends`, per-subagent middleware, the general-purpose
  override).
- **Model pulls go through the daemon's HTTP API** (`POST /api/pull`, streamed
  per-layer progress bars) at the configured `ollama_endpoint` — remote
  daemons now work end-to-end, and the `ollama` CLI binary is no longer
  required for `loom models pull`, the wizard, or `/model`.
- **Daemon reachability, not binary presence, gates the Ollama UX** —
  `loom models status`, `loom doctor`, `/models`, and the wizard treat a
  reachable remote daemon as healthy, and only show install instructions when
  neither a binary nor a daemon exists.

### Fixed
- **`/model <role> <local-model>` offers to pull a missing tag on the spot**
  (and the interactive picker now lists hardware-fitting recommendations
  alongside installed models). Previously a missing tag was saved silently and
  the role quietly ran on the billed cloud fallback.
- The setup wizard checks the pull's result instead of ignoring it, and warns
  that the role runs on the cloud fallback until the pull succeeds.
- `loom models status` and `missing_models` now apply the same `:latest` tag
  normalization the runtime uses — a config `ollama/qwen3` no longer reports
  missing when the daemon serves `qwen3:latest`.

### Added
- **Setup wizard** (`loom setup` / `/setup`) — configure every model role
  (orchestrator/advisor/escalation/subagents) from the UI: pick a provider,
  enter credentials, pick a model, all written straight to `settings.json`
  and reloaded live. Auto-launches on a true first run.
- **Hardware-aware local model recommendations** — detects OS, RAM, and
  Apple Silicon/NVIDIA/AMD GPU + VRAM, and suggests an Ollama coding model
  that actually fits, with an offer to `ollama pull` on the spot
  (`loom/core/recommendations.py`).
- **New providers**: AWS Bedrock (Anthropic), OpenAI-compatible custom
  endpoints, OpenCode Zen, OpenCode Go, and Google Vertex AI — alongside the
  existing Anthropic, OpenAI, and Google AI Studio. Full catalog in
  `loom/core/providers.py`.
- `settings.json` can now carry a top-level `models` key (deep-merged on top
  of `config.yaml`, at either the user or project layer) — what `/setup`
  writes, but also settable by hand.

## 0.2.0 — 2026-07-13

### Added
- **Playwright MCP + tester subagent** — persistent MCP sessions on a
  background event loop; the tester drives a real browser through user
  journeys and the orchestrator must verify frontend-visible changes
  end-to-end before declaring done. Evidence reports land in
  `.loom/verifications/`.
- **Claude Code-style REPL** — `⏺`/`⎿` rendering, token-level streaming,
  `>` prompt, compact banner, and the standard slash-command set
  (`/status /mcp /compact /cost /doctor /init /memory /export /hooks
  /vim /theme /resume /undo /airgap` + `/config` alias).
- **Cost receipts** — per-model token tracking (local vs cloud) with an
  all-cloud comparison after every turn; `/cost` per-model breakdown.
- **Model picker** — `/model` shows every role; `/model <role>` picks
  interactively from installed Ollama models; `/model <role> <model>` sets.
- **Resume** — SQLite-backed session persistence (`.loom/sessions.db`)
  with `/resume`.
- **Git safety** — unified-diff previews on write approvals; per-turn
  snapshots with `/undo`.
- **Context ergonomics** — `@file` mentions, compact repo map, and the
  project memory file (`LOOM.md`/`CLAUDE.md`/`AGENTS.md`) sent on the
  first turn.
- **Airgap mode** (`--airgap` / `/airgap`) — raw code never reaches the
  cloud: local subagents read files, the cloud orchestrator plans from
  summaries, escalation disabled.
- **Cloud fallback** — when Ollama is unavailable, local roles run on
  `cloud_fallback` (default `claude-haiku-4-5`) with a loud warning;
  `--local-only`/`--airgap` fail fast instead.
- **`loom doctor`** and an eval harness (`scripts/eval.py` + `evals/`).

### Fixed
- Root `[PROMPT]` argument no longer swallows subcommands
  (`loom models status` previously ran as a free-form task).
- Bare permission rules are now tool-name globs (`browser_*`).

## 0.1.0

Initial release: hybrid local/cloud orchestrator + six subagents,
layered settings.json, permissions, hooks, interactive REPL.
