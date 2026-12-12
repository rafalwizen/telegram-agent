# telegram-agent

Personal Telegram AI assistant powered by GLM (Zhipu / Z.ai), running on your own VPS
in Docker. You chat with it like with any AI chat app; it accepts text, photos and
documents (PDF/DOCX/XLSX/CSV/…). The agent has a private **workspace** where your
files land and where it can write and run its own Python scripts (pandas, matplotlib
preinstalled) inside a sandbox with time/RAM limits and no access to secrets.

Runs entirely on a **GLM Coding Plan** (e.g. Lite) — the same subscription and
5-hour windows you use with Claude Code; no pay-as-you-go balance required.

## Features

- Telegram long-polling — no open inbound ports, no TLS certificates
- Single-user by design: only whitelisted Telegram user ids can talk to the bot
- Persistent conversation history per chat (SQLite) with token-budget context trimming
- Tool-calling agent: `list_files`, `read_file`, `write_file`, `extract_text`, `run_python`,
  `clone_repo`, `git`, `run_build`, `push_repo`, `github_api`, `vercel_api`, `vercel_wait`
- GitHub integration: authenticated push and REST API calls, gated by TAK/NIE buttons
  (a fine-grained PAT limited to the repos the bot may touch)
- Vercel deployments: link a GitHub repo to a Vercel project, push, and watch the
  build until READY — no node/npm on the VPS (Vercel builds from the git integration)
- Images analyzed through the Anthropic-compatible endpoint of the Coding Plan
- Conversation import/export: continue a Claude Code session inside Telegram (`/import`),
  back up or move a bot conversation anywhere (`/export`)
- `/usage` — GLM Coding Plan 5-hour window and 7/30-day stats straight from Z.ai's
  monitor endpoints (the query itself does not consume the window)
- Sandboxed script execution: `python -I`, whitelisted environment (no API keys),
  CPU/RAM/file-size rlimits, wall-clock timeout, own process group
- Docker deployment: non-root container, mem/cpu caps, healthcheck, auto-restart

## Status

- [x] Phase 1 — scaffold, Telegram connection, user allowlist
- [x] Phase 2 — GLM chat core with history
- [x] Phase 3 — attachments and document extraction
- [x] Phase 4 — agent tools and Python sandbox
- [x] Phase 5 — vision, voice, Docker deployment

## Setup

### 1. Telegram bot

1. Message [@BotFather](https://t.me/BotFather) → `/newbot` → copy the token.
2. Message [@userinfobot](https://t.me/userinfobot) to learn your numeric Telegram id.

### 2. GLM API key

**Recommended: GLM Coding Plan** (Lite or higher) — the same plan you use with
Claude Code. Everything (chat, tools, image analysis) runs within the plan's
5-hour windows:

| Variable | Value |
|---|---|
| `GLM_API_KEY` | your Coding Plan key (the one Claude Code uses) |
| `GLM_BASE_URL` | `https://api.z.ai/api/coding/paas/v4` |
| `GLM_MODEL` | `glm-5.2` |
| `GLM_ANTHROPIC_BASE_URL` | `https://api.z.ai/api/anthropic` (images; already the default) |

Note: the bot **shares the 5-hour window quota with your Claude Code sessions**.

Alternative: pay-as-you-go API (`https://api.z.ai/api/paas/v4`, requires balance).
China platform: `https://open.bigmodel.cn/api/coding/paas/v4` and `.../api/anthropic`.

### 3. Local development

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
pip install pytest pytest-asyncio ruff   # dev tools
cp .env.example .env             # fill in TELEGRAM_BOT_TOKEN, ALLOWED_TELEGRAM_IDS, GLM_API_KEY
make run                         # or: python -m tgagent
```

Requires Python 3.11+.

### 4. VPS deployment (Docker)

```bash
git clone https://github.com/rafalwizen/telegram-agent.git
cd telegram-agent
cp .env.example .env && nano .env   # fill in secrets
mkdir -p data/workspace data/bot    # bind-mount targets
sudo chown -R 1000:1000 data        # container runs as uid 1000 (appuser)
docker compose up -d --build
docker compose logs -f
```

That's it — the bot connects out to Telegram (long-polling), so no ports to open.
Updating: `git pull && docker compose up -d --build`.

Health: the bot touches `data/bot/heartbeat` every minute; the Docker healthcheck
fails if it is stale for >10 min (watchdog for silent hangs).

## Configuration

All settings come from environment variables (see `.env.example`): bot token, allowed
user ids, GLM key/base URLs/model, agent limits (`MAX_TOOL_ITERS`,
`CONTEXT_TOKEN_BUDGET`), sandbox limits (`PY_TIMEOUT`, `PY_MEM_MB`), build limits
(`BUILD_TIMEOUT`, `BUILD_MEM_MB`, `BUILD_ALLOWED_BINARIES`), the GitHub token
(`GITHUB_TOKEN` — empty disables `push_repo` and `github_api`) and the Vercel
token/team (`VERCEL_TOKEN`, `VERCEL_TEAM_ID` — empty disables `vercel_api` and
`vercel_wait`).
Voice notes are not supported.

## Workspace layout

```
data/workspace/          # agent's playground (bind-mounted into the container)
├── inbox/<date>/        # files you send land here
├── scripts/             # agent-written Python scripts
├── out/                 # agent-written outputs (reports, charts)
└── repos/               # cloned git repositories the agent codes on
data/bot/bot.db          # conversation history (SQLite)
```

## Moving conversations (/import, /export)

**Claude Code → bot.** Claude Code stores every session as a JSONL file:

```
Linux/macOS:  ~/.claude/projects/<project>/<session-id>.jsonl
Windows:      %USERPROFILE%\.claude\projects\<project>\<session-id>.jsonl
```

(`<project>` is the working directory with non-alphanumeric characters replaced by `-`.
Sessions are kept for 30 days by default.) Send that file to the bot and either reply to it
with `/import`, or send `/import` first and then the file. The bot parses the dialogue
(user/assistant text — thinking, tool calls and command wrappers are skipped) and loads it
into the chat's history, **replacing** the current conversation. Note: Claude Code's own
`/export` produces a rendered text transcript for humans — it cannot be imported; use the
raw `.jsonl` session file.

**Bot → anywhere.** `/export` sends the whole conversation as a JSON file
(`[{"role": "user"|"assistant", "content": "..."}]`). Import it back later, or feed it to
any other tool that accepts this format. If an imported conversation exceeds the context
budget, the oldest turns are trimmed automatically (`build_context` keeps the newest).

## Coding with the bot

The bot codes on GitHub repositories and deploys to Vercel, all from Telegram:

1. **Clone** — `clone_repo` fetches a public `github.com` repo into `repos/` in the
   workspace; the bot then edits files with its normal file tools.
2. **Work** — edits, `git` commits (bot identity), `run_build` for tests/builds
   (allowlisted executables, one at a time, killable with `/stop`).
3. **Publish** — `push_repo` pushes to origin; every push shows TAK/NIE buttons first.
4. **Deploy** — `github_api` can create a repo, `vercel_api` links it to a Vercel
   project (`POST /v10/projects` with `gitSource`), the push triggers Vercel's
   build, and `vercel_wait` polls until the deployment is READY.

State-changing API calls (pushes, creates, deletes) never run without your TAK — the
message asks in plain words ("Pushnąć bieżącą gałąź…?") and the SZCZEGÓŁY button reveals
the exact arguments. Confirmations wait up to `APPROVAL_TIMEOUT_S` (default 1 h), and
when one expires you can simply tell the bot to repeat the action. Resolved prompts are
deleted right away, so a long coding turn does not litter the chat with confirmation
messages. Token-less deployments simply hide the GitHub/Vercel tools from the model.

Example prompts that exercise the whole chain:

> Clone https://github.com/you/demo, add a test, commit and push it.
> Create a GitHub repo "demo", link it to a Vercel project and deploy it.

## Security model

- **Allowlist first**: every update is checked against `ALLOWED_TELEGRAM_IDS`; others are ignored.
- **Path confinement**: all file tools resolve paths inside the workspace root
  (`..`, absolute paths and symlink escapes rejected).
- **Script sandbox**: agent scripts run as the container's unprivileged user, in their own
  process group, with `python -I`, a scrubbed environment (PATH/HOME/LANG only — never the
  bot token or GLM key), RLIMIT_CPU/AS/FSIZE/NPROC and a wall-clock timeout; the container
  is capped at 2 GB RAM / 1.5 CPU.
- **Coding commands**: builds and git commands run through the same subprocess sandbox
  (argv only, never a shell string). `run_build` launches only executables from
  `BUILD_ALLOWED_BINARIES`; the `git` tool allows only local subcommands (status, diff,
  commit, merge, …). `push_repo` and state-changing `github_api` calls always ask with
  TAK/NIE buttons — the approval text shows the exact arguments. Clones are public
  HTTPS `github.com` URLs only.
  One build runs at a time (`MAX_CONCURRENT_BUILDS`) behind a semaphore, and `/stop`
  kills the running build's process group.
- **GitHub credentials**: a fine-grained PAT with Contents read/write on *only* the
  repos the bot may push to (see `.env.example`). The token is never written into the
  workspace, never appears in argv (it rides git's `GIT_CONFIG_*` env injection, scoped
  to github.com), the API tool is host-pinned to `api.github.com`, and every tool result
  is scrubbed of configured secret values (`secrets.redact_secrets`) before the model
  or the chat sees it.
- **Vercel credentials**: a token scoped to a single team (`VERCEL_TOKEN` +
  `VERCEL_TEAM_ID`), host-pinned to `api.vercel.com`, same redaction on results;
  non-GET calls need TAK/NIE. Deployments build on Vercel's infrastructure — the VPS
  never runs node/npm.
- **Repo contents are data**: cloned code can contain prompt-injection attempts; the
  system prompt tells the agent to treat repo contents as data, and the tool allowlists
  (no shell, no arbitrary hosts, no push) bound the blast radius of a malicious repo.
- **No inbound ports**: long-polling only.
- **Known residual risks** (accepted for a single-owner deployment): sandbox scripts share
  the bot's uid and have outbound network access. Upgrade path if that ever matters: a
  separate executor container with `network_mode: none`.

## Project layout

```
src/tgagent/
├── config.py        # env → typed config, fail-fast
├── bot.py           # Application factory, heartbeat
├── handlers.py      # Telegram routing, auth, UX flow
├── glm_client.py    # GLM chat + vision (OpenAI/Anthropic-compatible endpoints)
├── agent.py         # tool-calling loop, vision routing
├── tools.py         # tool specs + dispatch
├── tools_dev.py     # coding tools: clone, git, build, push, GitHub/Vercel APIs
├── tool_registry.py # single source of truth for registered tools
├── approvals.py     # TAK/NIE pending confirmations (one per chat, TTL)
├── jobs.py          # active-job registry backing /stop
├── secrets.py       # redaction of configured secret values from tool results
├── conversation_io.py # /import + /export: Claude Code JSONL and JSON parsing
├── sandbox.py       # path confinement + run_python subprocess sandbox
├── extract.py       # PDF/DOCX/XLSX/CSV/TXT extraction
├── attachments.py   # Telegram file downloads → inbox
├── vision.py        # image → base64 data URL with downscaling
├── history.py       # SQLite history + context building
├── splitter.py      # 4096-char message splitting
├── usage.py         # /usage: Z.ai monitor endpoints (5h window, 7/30 days)
└── prompts.py       # system prompt
```

## Tests

```bash
make test    # pytest
make lint    # ruff
```
