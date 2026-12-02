# ai-router

I didn't want to burn Opus quota on "what's the git command for X". So `sela` looks at each
prompt, guesses how hard it is, and sends it to the cheapest model that can handle it:
Haiku or a small Codex model for small stuff, Opus or a big Codex model for real work.

```text
> sela "apa itu decorator di python?"
→ light · claude haiku (low) · light: apa itu

> sela "kenapa frame ISO hilang tiap 10 detik? ini lognya ..."
→ heavy · codex gpt-6.2-astra (high) · heavy: kenapa
```

Built and used on Windows 11.

## Install

You need Python 3.11+ and at least one of these CLIs, logged in:

- Claude Code: `npm i -g @anthropic-ai/claude-code`
- Codex: `npm i -g @openai/codex`

```powershell
git clone https://github.com/CakBaskara/ai-router
cd ai-router
py -m pip install -e .
```

## Use

| Command | What it does |
|---|---|
| `sela` | Open the chat |
| `sela "..."` | Ask once, get one answer |
| `sela -t heavy "..."` | Force a tier: `light`, `medium`, `heavy` |
| `sela -p codex "..."` | Force a provider |
| `sela -n "..."` | Show the route only, don't run it |
| `sela --ml` | See how the router's model is doing |
| `sela --style` | How long and padded the chat answers are, per provider |
| `sela --quota` | Claude and Codex usage left in the 5-hour and weekly windows |
| `sela --eval-routing FILE.jsonl` | Evaluate routing against an independent holdout |
| `sela --migrate-data` | Preview copying runtime data from the old installation |

In the chat, Enter sends, Shift+Enter adds a line, Esc or ■ stops an answer, and Ctrl+O picks a
model and effort in one panel: ↑/↓ and Enter pick the model, ←/→ or a click on the slider set the effort,
and the panel stays open until Esc. Ctrl+E and clicking the model chip open the same panel; `/effort high` and
`/effort auto` work too. A pinned effort is fitted to the levels each model supports. Alt+V pastes a screenshot, and 📎 attaches a file. Over SSH, 📎 shows a link instead; open it in the phone's browser to pick files there (port
`chat.upload_port`, default 8765; anyone with the link on that network can upload until sela closes). A pasted or dragged file path stays
plain text. The ⟲ button, Ctrl+H, or `/history` opens the last 100 saved conversations; provider sessions and routing choices
are restored when a conversation is continued. `/history hapus 2 3` deletes saved conversations by number and
`/history hapus semua` deletes all of them. Type `/help` for the rest.

While a model works, its reply shows only a loading line with the elapsed time; when it is done, only its
final answer appears, the text after its last tool call. Set `show_work = true` under `[chat]` to stream tool
calls and text as they happen instead.

The ◎ button opens the token quota in the top bar; its details are re-read every 3 seconds. Claude and Codex usage is also polled every minute and whenever a
reply starts or ends, so both providers stay current whichever one answers, and use from other apps shows up. Claude usage comes from the same endpoint Claude Code's `/usage`
reads, with the login in `~/.claude/.credentials.json`.

Links to local files in chat open with their associated application; web links open in the default browser.

## Keep a phone session alive

Started over SSH (for example from Termius), `sela` runs the chat in a background session on the PC, so closing
or minimizing the SSH app does not stop it. Type `sela` again over SSH to get the same screen back. Typing `sela`
on the PC while that session is alive opens the same session there, and the phone is told it moved. `/exit`
ends the background session. Without a live session, `sela` on the PC runs as a normal window.
If the session was started before the code changed, `sela` says so before attaching; `/exit` and start
it again to load the new code.

Only one screen is attached at a time. The session needs Windows 10 1809 or later (ConPTY) and is lost when the
PC restarts; saved conversations remain in `/history`. Problems starting it are written to `session.log` in the
runtime logs directory.

## Continue a chat with another provider

Type `/claude` or `/codex` in the same chat. The receiving provider gets the recent conversation
it hasn't seen. Enable a local progress checkpoint in the user configuration for longer tasks:

```toml
[handoff]
enabled = true
```

The checkpoint is saved with chat history for the current workspace. It includes the last completed
request and a bounded excerpt of its reply, the latest failed or cancelled request when applicable,
and Git branch, commit, and status. Use `/handoff` to inspect it or `/handoff <note>` to save
decisions, evidence paths, and next steps. The router refreshes Git metadata and includes the
checkpoint in the next prompt when the receiving provider differs from the previous attempt.

Checkpoint content is sent to the receiving provider along with the existing recap. Notes are stored with chat history and follow its retention and deletion rules. New chats start with an empty checkpoint. The checkpoint
is removed as soon as a receiving provider reads it; the receiving turn records a fresh checkpoint
when it ends. It flags failed or cancelled work for verification before retrying. It is not a copy of
provider-owned sessions, tool output, or file contents.

## How it decides

1. Keywords first. "kenapa", "refactor" mean heavy; "bug", "fix" mean medium; "apa itu"
   means light.
2. No keyword? A small local model ([Granite Embedding 97M](https://huggingface.co/ibm-granite/granite-embedding-97m-multilingual-r2))
   guesses. If it's not sure, it asks Haiku.
3. Each tier goes to an eligible provider with enough fresh 5-hour and weekly quota. When enough matching history
   exists, reliability and p95 latency break ties; otherwise it falls back to recent success counts.
4. If one fails, the next one takes over.
The local model learns as you go. It learns from Haiku's answers, from random spot checks,
and from you: switching the model after an answer counts as a correction.
In chat, 10% of confident ML predictions are checked by Haiku in the background, including
follow-up messages. The check uses the ML prediction before the chat's minimum or retained
tier is applied; pinned tiers, keyword decisions, and `--no-llm` skip these checks.
Every 25 new prompts, Sonnet labels them in the background. `sela --learn` does it right away.

## How answers stay short

Every chat message carries a short style note: answer first, no padding, plain words. Each answer is
scored for padding (praise openers, "semoga membantu" closers, restating the question, long answers to
short questions) and for how you react next ("singkat aja", "maksudnya?", or stopping it with Esc).
After 30 answers, Sonnet rewrites the note from the worst ones. The new note is tried on the next 30
answers and kept only if it scores better; otherwise the old one comes back. The note lives in
`style.md` in the runtime logs directory, and you can edit it yourself. `sela --style` shows the scores.

Every substantive chat discussion also ends with concrete action items: what to do next, why it is needed,
its current status, and the first priority. If nothing remains, the answer says so briefly; greetings and
simple acknowledgements skip this ending. This rule is fixed outside the learned style and is sent to both
Claude and Codex on every turn, including resumed sessions and new chats. Listing a proposed action does
not authorize running it.

Both providers also receive a fixed engineering mindset: understand mechanisms, check cause and effect
against evidence, seek disconfirming evidence, use calculations when useful, and consider side effects
and existing baselines. This stays outside learned style updates and does not impose a checklist.

## Good to know

- The default `full-access` mode never asks for permission: Claude runs with `bypassPermissions` and Codex with
  `danger-full-access` and approval `never`, like the IDE extensions in full-access mode. Choose a stricter mode
  below when a project needs a sandbox or prompts.
- In chat `approval-required` runs changes in an isolated temporary workspace with network disabled. One diff is
  shown after the turn and applied to the active project only when accepted. Concurrent target edits become conflicts;
  console-only clients reject changes they cannot show. One-shot commands fall back to read-only.
- Automatic failover happens only when a provider could not start. Once a turn was dispatched, AI Router
  stops instead of risking duplicate edits or external actions.
- Messages sent while Claude or Codex is replying join the active work. A message arriving
  after the turn has ended starts a follow-up reply. Model-switch commands take effect between turns.
- Claude and Codex chat sessions start in the current project. In the sandboxed modes, the installation and
  attachment directories are not writable roots. Restart sessions after changing security settings.
- Settings use the bundled `airouter/config.toml` as defaults, with user settings overlaid as described below.

## Headroom proxy

With `[headroom] enabled = true`, sela sends Claude and Codex through a local Headroom proxy that shortens tool
output before it reaches the provider. It runs in Headroom's default lossy mode, which can drop characters from
tool output. The proxy sees every request in plain text; telemetry and Headroom's own update check are off.

Each device installs its own copy under the data folder: `sela --headroom-update` installs it now, otherwise the
first `sela` with Headroom enabled installs it in the background and calls the providers directly until it is ready.
Once a day sela checks GitHub for a new release, installs it beside the current one and starts a test proxy. The new
version is used from the next `sela` start only when a short Claude and Codex request both answer through it; a
release that fails stays unused, is not retried automatically, and the next `sela` start says why. `update.log` in
the Headroom folder records each check. If the proxy stops during a chat, sela restarts it before the next message
and calls the providers directly when that fails. Set `binary` to an existing `headroom.exe` to skip installing and
updating.

## Security modes

```toml
[security]
mode = "full-access" # full-access, workspace-write, approval-required, or read-only
allow_network = false
extra_write_roots = []

[chat]
dirs = [] # folders Claude may read without a prompt in the stricter modes
```

| Mode | Claude Code | Codex | Prompts |
|---|---|---|---|
| `full-access` (default) | `--permission-mode bypassPermissions` | `danger-full-access`, approval `never` | none |
| `workspace-write` | `--permission-mode auto` | `workspace-write`, `on-request` unless `confirm_destructive = false` | some |
| `approval-required` | isolated restricted workspace | isolated `workspace-write` | final diff |
| `read-only` | `--permission-mode plan`, Read/Grep/Glob only | `read-only` | none |

`full-access` has no sandbox: the model can read, write, delete and run commands in any folder and reach the
network, so `allow_network` and the roots do not limit it. `workspace-write` keeps the current project plus
`extra_write_roots` as writable roots. In the stricter modes, `chat.dirs` become Claude `Read(...)` allow rules.
`approval-required` does not expose the active project or extra write roots for writes: it produces a temporary
isolated diff and checks target hashes again before applying. One-shot commands have no approval UI, so this mode
becomes read-only there. In the sandboxed modes, Codex enforces `allow_network`; Claude runs restricted and its web
tools are disabled when it is false.
Path validation is defense in depth, not a replacement for the provider sandbox.

Routing can downgrade after a self-contained topic change while short dependent follow-ups retain the previous
task tier. Fresh quota readings below the configured reserve deprioritize that provider; missing or stale readings
fall back to the existing usage-count ordering. A manually pinned provider below the reserve hands the message to a
provider that still has quota, with a note; a pinned model is replaced by the other provider's model of the same tier.
The pinned provider is used again once its quota recovers, and stays first only when every provider is low. The model
chip shows `auto` when routing is automatic and the pinned model or provider with `(dikunci)` otherwise. `/new`
releases pinned providers, models and tiers; a pinned effort stays. `--eval-routing` accepts a JSONL holdout, rejects training leakage,
and writes a hashed JSON report beside the runtime logs. A holdout is considered valid only when every label is
explicitly verified.

## Runtime data and configuration

Runtime data is stored outside the installed package. On Windows the defaults are:

| Files | Location |
|---|---|
| User configuration | `%APPDATA%\AI-Router\config.toml` |
| Routes, chat history, labels, quota, reply style and learning state | `%LOCALAPPDATA%\AI-Router\logs\` |
| Attachments | `%LOCALAPPDATA%\AI-Router\attachments\` |
| Headroom install, proxy data and update state | `%LOCALAPPDATA%\AI-Router\headroom\` |
| Downloaded embedding models | `%LOCALAPPDATA%\AI-Router\models\` |

Linux and macOS use the corresponding per-user configuration and data directories from `platformdirs`.
Paths are only created when writing. Bundled configuration and seed labels remain package assets.

Routes, quota, and optimizer telemetry do not contain raw prompts by default. They store a SHA-256 digest and
character count. Prompts waiting for the local teacher are kept temporarily in `pending_prompts.jsonl` beside the
route log and removed after they are learned. Set `[privacy].log_prompts = true` only when raw route logging is wanted.

Configuration selection is `AI_ROUTER_CONFIG`, if set, then the user configuration, if present, then the
bundled defaults. Missing keys in the selected configuration inherit bundled defaults; arrays replace the
default array. An explicit missing or invalid configuration reports an error instead of silently falling back.
The TUI watches both the defaults and user configuration for changes.

| Environment variable | Overrides |
|---|---|
| `AI_ROUTER_CONFIG` | Selected configuration file |
| `AI_ROUTER_DATA_DIR` | Runtime data root, including logs, attachments and models |
| `AI_ROUTER_LOG` | Routes file; quota, replies and style remain beside this file |
| `AI_ROUTER_LABELS` | Labels file; learning settings, vectors, thresholds and audit remain beside this file |
| `AI_ROUTER_ATTACH` | Attachment directory |
| `AI_ROUTER_MODELS` | Models directory; each model retains its own subdirectory |

Set `AI_ROUTER_DATA_DIR` before migration or starting `sela` to keep large runtime files on another drive.
Individual path overrides take priority over this root. The selected overrides must also be present in future
sessions. This change does not move provider-owned Claude or Codex session storage.

Stop running `sela` sessions before migrating. Preview first:

```powershell
sela --migrate-data
```

For a different old checkout, pass its logs directory with `--migrate-from "path\to\old\ai-router\logs"`.
The preview lists every source and destination without creating directories or writing data. It includes the
old sibling `airouter/config.toml` as user configuration unless `AI_ROUTER_CONFIG` already selects a file.
After reviewing the destinations, use the same options plus `--apply`:

```powershell
sela --migrate-data --apply
```

Migration copies files and preserves originals as a backup. It never overwrites a destination: identical
files are left alone, and differing files are reported as conflicts. Conflicts or inspection errors prevent
copying from starting. If copying fails partway through, completed files remain; resolve the error and rerun
the command. Repeating a completed migration does not change files. Locks, partial downloads, symlinks and
Windows reparse points are skipped. Resolve conflicts manually; source files are never deleted automatically.

## License

MIT
