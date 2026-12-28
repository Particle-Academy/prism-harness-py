# Prism Harness for Python

Durable agent sessions — threads, session state and store drivers. The Python
port of [`particle-academy/prism-harness`](https://github.com/Particle-Academy/prism-harness).

Zero runtime dependencies. Python 3.10+.

```
pip install prism-ai-harness
```

```python
from prism_harness import FileSessionStore, MemorySessionStore, Participant, PrismHarness

harness = PrismHarness(
    drivers={
        "memory": MemorySessionStore,
        "files": lambda: FileSessionStore("./storage/harness"),
    },
    stores={"ephemeral": "memory", "durable": "files"},
)

session = harness.for_(Participant("User", 7)).session("support")
session.using_mode("plan").using_model("claude-sonnet-5-5")


def advance(live):
    live.begin_run("run-1", "plan", "anthropic", "claude-sonnet-5-5")


session.lock(advance)  # whatever must not happen twice
```

`for` is a Python keyword, so the method is `for_` — forced rather than chosen,
like `Media.as_` in `prism-ai-core`.

## Named agents

Choose a stable id in trusted application code, using [a-z][a-z0-9_-]{0,63}.
Calls without an agent keep their existing addresses. Named agents have separate
tools, providers, modes, session state, threads and default task lists.

```python
from prism_harness import AgentRuntime, LlmResponse, ModeRegistry, ToolRegistry


class Lookup:
    name = "lookup"

    def handle(self, args: dict[str, object]) -> str:
        return "found"


tools, modes = ToolRegistry(), ModeRegistry()
tools.for_agent("support").register(Lookup(), "app.support")
modes.for_agent("support").register("reply", {"tools": ["lookup"]}, "app.support").set_default(
    "reply"
)
runtime = AgentRuntime(
    client=lambda _: LlmResponse(text="done", finish_reason="stop"),
    tools=tools,
    modes=modes,
)  # Replace the synthetic client when connecting a model.
session = harness.for_agent("support").for_(Participant("User", 7)).session("case:42")
descriptors = runtime.effective_tools(session, "reply")
```

A harness constructed with runtime also
offers for_agent(...).effective_tools(mode, participant, scope). The descriptors
contain name, owner and source from the model offer resolver. Inspection creates
no session, thread or index entry, invokes no handler and makes no model/provider
request or logical state change. Reads may physically purge expired entries,
exactly as an ordinary store read does. Explicit state writes during resolution
refuse.

A named agent keeps its own copy of its modes, made when the agent is first
used. A later change to the configuration or to the application's other modes
does not reach it. A tool that now needs approval keeps running without it
there. Change such a mode with `modes.for_agent("support").replace(name, mode,
owner, owner)`, where `owner` is the label the mode has now; that change counts
from the next call.

The mode list is the ceiling for named and legacy sessions. Caller-supplied
names narrow it; omitting names uses the mode's full list, and an explicit empty
list offers no tools. A requested `*` selects the mode's ceiling. Other names
outside it fail before the model is called.

Legacy callers that intentionally need the previous replacement behavior can
set `AgentRuntime(..., allow_legacy_tool_list_widening=True)`. This permits
widening only in the legacy namespace; the configured authorizer still filters
the offer and tool calls. This opt-out also preserves the old empty-list
fallback. Named agents always retain their ceiling. Remove an old explicit
`narrow_requested_tools=False`: it now raises a migration error. Explicit `True`
remains supported, and conflicts with the widening opt-out.
Named agents inherit no legacy authority. Builtins require explicit registration
and mode selection. A named-agent repeated registration fails even for the same owner;
replace(replacement, predecessor_owner, owner) makes intended replacement
explicit. Mode replacement likewise names its predecessor.

Legacy registries retain duplicate overwrite and existing cross-kind precedence.
Use `ToolRegistry(refuse_duplicates=True)` and
`ModeRegistry(..., refuse_duplicates=True)` to refuse legacy duplicates.
Named session addresses are immutable and validated; legacy participant/scope
values retain their existing mutable behavior.

AgentRuntime's agents map supports provider/model, max_steps_ceiling,
max_output_tokens_per_call and lock_ttl/lock_wait. Unset scalars use config's
fallback; explicit None clears nullable defaults. Caps narrow the existing
RunContext ledger and output budget. ToolAuthorizer's agents map supplies
enabled/offer/call overrides with invocation-time rechecks. PrismHarness's agents
map separately controls ttl_seconds, default_scope and default_task_list.
ParticipantRef requires a registered ParticipantAdapters actor resolver; child
construction retains its parent's bound actor. Plain Participant values continue
to work.

The offer policy is asked when a run begins and again right before each call,
whether the call needed an approval or not. If it then says no, the call does not
run and the model reads `Not run: {tool} is not available to this run`. The call
policy is asked right before each call too. Both see the session as it is at that
moment, its mode included. If a policy raises, the run ends with that error, the
call does not run, and an approval it had stays recorded. A tool that a provider
or factory handed out for the run is not looked up again.

A tool of yours that calls another guarded tool inside its own `handle()` is only
partly covered: the inner call asks that tool's call policy, but neither its
offer policy nor the mode, and no person. If that policy raises an error, the
model reads `The tool failed: ` and that error's message for your tool.

A cap belongs to one `RunLedger`: a run you start with a new ledger starts the
count again, also in the same session. The limits you declare for a subagent
hold for the run its parent starts.

A subagent takes the provider and the model set on its parent's session with
`using_provider()` and `using_model()`. A default from `AgentRuntime`'s `config`
is not passed on: the subagent's request then says `unknown`. Set both on the
session before a run that may call a subagent. Under a named agent, a subagent
that has run before keeps the provider and model it was given last, also when the
parent's session no longer names them. When a session's short-lived state is
lost, its next run uses the configured default provider and model.

When a subagent fails, the model that called it does not read the error's
message. The child's own run record (`session.run()`) and its `RunFailed` event
keep it.

## Resolved, never held

A server handles a request and moves on, so a session cannot be an object kept
in memory the way a single-process agent's is. Every call rebuilds one from a
store, which is what makes a fresh worker see the same mode, model and
conversation as the request that set them. All workers of a session must use the
same durable store: without it, a worker can miss a mode that another worker
switched.

## The two halves

| Slot | Holds | Losing it means |
|---|---|---|
| `ephemeral` | selected model and provider, run bookkeeping, active mode | the mode is kept, the rest falls back to a default |
| `durable` | threads, stored capabilities, a copy of the active mode | work is gone |

The mode is written to both. A run that finds the `ephemeral` state gone goes on
in the mode that was set, also for an approval that is still open. If that mode is
no longer configured, the run fails with `mode_not_configured`, and if the durable
store cannot be read, it fails before anything runs. A chat from an earlier
version is covered once it has had one run with this version. A looser mode lasts
too: switch back with `using_mode()` when you meant it for one turn. `forget()` removes
the mode from both; the next run then uses the default mode. It also drops the model,
the provider and the run record. One entry stays in
the `durable` store and says that the mode was forgotten. The entry holds the
session's key as the store writes it, and nothing of the conversation. Without a
named agent, that key contains the participant's id and the scope in readable
form.

`using_mode()` raises an error when a store cannot write the change. The new
mode can already be in use then: set the mode you want again before the next
run.

**A store that reports itself volatile is REFUSED for the durable slot**, at the
moment a session is opened. That is the guard the package exists for: a cache is
disposable by definition, and the durable slot holds approvals a human has not
answered yet.

Construct a `PrismHarness` with no drivers and it works — and then refuses
durable state, loudly, with a message that names the fix. A package that
silently accepted an in-memory durable store would pass every test in one
process and lose a half-executed action the first time it ran on two.

## The same address as PHP

`Session.key()` is byte for byte what the reference builds: `session:` plus the
sha1 of the participant type truncated to 12, the participant id, and the scope.
Matching exactly is what lets a PHP app and a Python agent **share one store and
resolve the same session**.

## Threads

`record()` assigns positions inside the store lock, reading the current length
and writing the new messages as one operation. Two turns landing concurrently
would otherwise both read position 4 and both write position 5, silently losing
a message — the race the reference tracks as prism-harness#2.

Whoever can write an assistant message with tool calls and approval requests
decides what a later approval runs. Never build such a message from client input
or from an imported transcript.

## Attachments

A turn can carry media alongside its prompt:

```python
from prism import Image

runtime.send(
    session,
    "What is wrong with this layout?",
    additional_content=[Image.from_base64(screenshot, "image/png")],
)
```

Pass `prism-ai-core` media objects or media already serialized. Attachments are stored
with the turn in the shape `UserMessage.from_dict()` rebuilds. Each one must be an
image, document, audio or video that carries its bytes, a provider file id or
document chunks. The same rules as the PHP reference and the TypeScript port
apply, pinned across all three by prism-parity's `harness-turn-attachments`
corpus.

**Refused, with a `HarnessError` whose `code` names the problem:**

| Code | When |
|---|---|
| `attachment_by_reference` | built from a URL or read from a file |
| `attachment_not_media` | anything other than those four media types |
| `attachment_empty` | no bytes, no file id and no chunks |
| `attachment_without_prompt` | attachments with an empty prompt |

A refusal happens before a run starts: no run, no events, nothing in the thread.

## Provider options per mode

A mode can declare `provider_options`. They reach your model client unchanged, as
`request.provider_options`, on every step of every run in that mode:

```python
from prism_harness import ModeRegistry

ModeRegistry({"modes": {"overseer": {"provider_options": {"thinking": {"type": "adaptive"}}}}})
```

A value that is not a map is refused when the mode is resolved, with
`mode_malformed`.

## What your model client receives

`request.messages` is the thread, oldest first, in the shape the PHP reference
stores Prism's messages:

| `type` | Carries |
|---|---|
| `user` | `content`, and `additional_content` when the turn has attachments |
| `assistant` | `content`, `tool_calls` (`id`, `name`, `arguments`, `result_id`, `reasoning_id`, `reasoning_summary`), `additional_content`, `tool_approval_requests` |
| `tool_result` | `tool_results` (`tool_call_id`, `tool_name`, `args`, `result`, `tool_call_result_id`, `artifacts`), `tool_approval_responses` |

Consecutive tool result rows reach the client as one, so each call's result is
sent to the provider once. Return a call's provider ids on `LlmToolCall`
(`result_id`, `reasoning_id`, `reasoning_summary`), and provider state for the
turn as `LlmResponse.additional_content`: they are recorded and come back in
`messages`.

## Structured turns

When the answer is a document rather than prose, hand the turn a schema:

```python
schema = {
    "name": "plan",
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "steps": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["title", "steps"],
}

response = runtime.send_structured(session, "Plan the release", schema)

response.structured  # {"title": "Ship it", "steps": ["write", "test"]}
response.text  # the document as the model wrote it
```

**Check `finish_reason` before reading `structured`.** A structured turn that
stops before the model answers, because it is waiting for a person
(`"awaiting_approval"`, with `pending_approvals`) or because it is out of steps
(`"budget_exhausted"`, with `stopped_because`), returns a
`StructuredAgentResponse` whose `structured` is `None`. That is not an answer of
"nothing": record the decisions and resume with `send_structured` again.

```python
response = runtime.send_structured(session, brief, schema)

if response.finish_reason == "awaiting_approval":
    ...  # decide response.pending_approvals, then resume
elif response.structured is None:
    ...  # stopped early: response.stopped_because says why
else:
    plan = response.structured
```

It is the same run as `send()` — the mode's system prompt, its tools, the step
budget, the events — asking the provider for structured output. Your client
receives the schema as `request.schema` and returns what it parsed as
`LlmResponse.structured`; with `prism-ai-core` that is
`Prism.structured().with_schema()` and the response's `structured`.

**The thread keeps the text, with the parsed object beside it.** The assistant
message is the raw document, and `structured` rides along in the row's
`additional_content`. A later turn replays the conversation as messages and reads
the text, so a thread that contains a structured answer reads like any other.

**A document that misses the schema is refused, not repaired.**

```python
from prism_harness import HarnessError

try:
    plan = runtime.send_structured(session, brief, schema).structured
except HarnessError as error:
    error.code  # structured_schema_violation, or structured_unreadable
    error.problems  # every way it missed, not the first
    error.document  # what the model actually said
```

Nothing is coerced, nothing is trimmed to the fields that fit, and an answer is
never an empty document. An empty plan settles a batch as `done`, which reads
exactly like a considered answer of "nothing to propose" — the failure this
refusal exists to prevent. The exchange is still recorded, and the run is marked
failed: a thread that omits the answer it did not like cannot explain the retry
sitting next to it. The run row and the `RunFailed` event name the CODE, not the
message — the message quotes the values that missed, and an event carrying those
would ship model output to every listener, which is the same reason tool
arguments are names-only here.

The check reads the schema's own JSON Schema, so a hand-written schema is held to
the same terms. `schema_problems()` is exported if you want it directly. It
checks declared types, required keys, enum members, array items, and — where a
schema closes itself — keys nobody declared. It does not read `$ref`, `allOf`,
`oneOf` or the numeric and string facets; what it cannot read, it passes, rather
than reporting a constraint it did not actually check. The same rules as the PHP
reference, message for message, so a document refused in one language is refused
in the other for the same stated reason. `True` is not a number here, and a whole
float reads as the integer JSON writes: both are ways Python alone would have
answered differently.

## Failed model steps

A client response with `finish_reason="error"` or `"unknown"` ends the run with
`HarnessError.code == "model_step_failed"`. Its `finish_reason` identifies which
of those two finishes occurred; the error message contains no model output.
The step, cost, and assistant response are recorded before the error is raised.
Tools requested by that response are refused, with no pending approval authority,
so approving or resuming later cannot execute them. A new turn can still be sent.

When an error ends a turn after tool calls were started,
`getattr(error, "harness_started_calls", "")` names them. From Python 3.11 it is
also a note, so a traceback shows it.

## Approvals

A mode names the tools a person must approve:

```python
ModeRegistry(
    {
        "modes": {
            "guarded": {
                "system_prompt": "...",
                "tools": ["read", "delete"],
                "requires_approval": ["delete"],
            }
        }
    }
)
```

A step that calls one stops with `finish_reason == "awaiting_approval"`. The
calls that need nobody have already run. Record a decision for every pending
approval, then resume with an empty prompt:

```python
from prism_harness import record_approval

response = runtime.send(session, "Clean up the failed run")

if response.finish_reason == "awaiting_approval":
    for pending in response.pending_approvals:
        record_approval(session, pending.id, True)  # or False, "not on production"

    runtime.send(session, "")
```

On resume the harness runs the approved calls that have no stored result and no
stored start. A denied call returns its reason, or `User denied tool execution`
when it has none, and then the model continues. A result your application stores
for it after that is kept in the thread but not sent for that call. The model is
not asked to make the calls again. A pending call with no decision is refused with
`No approval response provided`. A question your application adds in a row of its
own to a step that harness 0.5.4 or later stored is different: no approval runs
that call, the model usually reads that it may have run, and `record_approval()`
usually refuses the approval. Who may approve is your application's decision:
authorize before calling `record_approval()`.

Only `True` approves; any other value is a denial. A denial is final.
`record_approval()` raises a `HarnessError` with the code `approval_not_pending`
and records nothing for an approval that was denied before, for a first approval
that comes after the call already has a result, and for a denial that comes too
late: the call was approved and has already started, or has a result. When two
approval ids ask about the same call, such a late decision can be recorded
without an error; it runs nothing. A decision for an approval id that was never
asked is refused with the same error. Record the step with its question before
the decision. A denial whose id differs from the asked one only by spaces or
invisible characters at its ends, or is written as another form of the same
number, counts for that question.

Each call is decided by its own approval:

- **A call whose answer is not clear does not run.** If the paused step holds
  two tool calls with the same call id, none of its approval-gated calls runs,
  whatever was decided. Each gets `Tool call was not run because another call in
  this step has the same id`. A call also does not run when it is not clear
  which answer belongs to it, or when an answer stored for its step cannot be
  read. A stored question that names no call of its step stops it too, unless an
  earlier step asked first under the same approval id. One about a call of an
  earlier step does so only until it is answered; an answer stored after a later
  user or assistant message comes too late for that. The model reads the reason.
- **Several calls without an id ask nobody.** If a reply holds more than one call
  without an id, those that need approval do not run, and the model reads that
  it can call the tool again in a reply of its own.
- **A replaced step runs nothing.** A paused step is replaced when a later step
  with tool calls is recorded after it, or when your application records a user
  or assistant message on the thread (through `Thread.record`). The harness
  checks this again right before each call starts. Each approval-gated call
  without a result then gets `Tool call was not run because a later step
  replaced it`, once; a decision recorded for it is kept and runs nothing. If a
  person refused the call, the model reads the refusal instead of that text.
  Messages the runtime itself records in the run, such as the model's answer
  after a resume, never replace a step. Neither does the text you send with the
  next turn: an approved call runs first, then that text is stored.
- **To stop a call for certain, record a denial under the call's own approval
  id.** A message recorded after a call has started does not stop that call.
  `record_approval(session, approval_id, False)` also works while another worker
  is resuming the step: either the call does not start after that, or it raises
  an error: `approval_not_pending` when it comes too late. One exception: when the
  call has already run and the text of its tool starts like a text the harness
  stores for a call without a result, such as `Not run: `, the denial is recorded
  without an error. After any other error,
  record the denial again. A denial that stands in a `tool_result` row on the row itself,
  together with the id of the call, stops the call, but when the row holds no
  `result` and no list, the model reads an empty result instead of the reason.
  Give the denial with `record_approval()`.
- **Record decisions before messages.** If your application records user or
  assistant messages while an approval is pending, record every decision first
  and resume, then record the message.
- **Results answer their own step.** Every result row the harness writes names
  the step it answers (`harness_answers_step`). A result counts only for that
  step, even when another step was recorded while a call ran, and a mark a host
  writes on its own row is ignored. Neither mark is sent to the model. Give the
  result the id of the call it is for. A result under an id that no call has does
  not count, and an approved call then still runs. A result without a call id
  in a row of a type the harness does not know stops nothing, and neither does a
  result in a `system`, `tool_approval_request` or `tool_approval_response` row:
  store results in a `tool_result` row. Store a result only under the id of a
  call in the conversation. With one that names no call, prism-ai-core 0.13.0 or
  later refuses each later OpenAI Responses or Anthropic request with
  `unresolved_tool_result`. Start a new session then.
- **A started call reads that it may have run.** Just before an approved call
  runs, the harness records that it started (`harness_started`). A started call
  with no result, because the store failed after the tool ran, the process
  stopped or the call is still running, is answered `Tool call has no stored
  result, it may have run` in the history sent to the model. That answer is
  never stored as the result of a started call: the call's own result, when it
  lands, is its one stored outcome.
- **The mode is read again before each call.** If the mode was switched since the
  run began and no longer has the tool, the call does not run and the model is
  told. If it now asks for approval, the call does not run without one. (In a
  session without a named agent, with `allow_legacy_tool_list_widening`, a tool you
  name in `send()` does not have to be in the mode. If the mode asks for approval,
  the call still needs it.) This holds in both directions. If the new mode asks
  nobody about a tool, the next call of it in the running run starts without asking
  a person, also when a person refused an earlier call like it. A call that was
  already asked about still needs its answer.
- **The decision is read again when the call starts.** If a denial was recorded
  since, the call does not run, and the model reads its reason.
- **Steps your application records itself.** The harness cannot know whether your
  application ran a call of such a step, so the model reads that it may have
  run where the harness did not run it and no person decided, unless a person
  was asked and the tool still needs approval, or the step repeats a call
  unchanged that was still waiting for a person.
- **Approvals stored before an update to 0.5.5.** Some of them no longer run
  their call; see the changelog. Record every decision with `record_approval()`:
  a step and its approval that are both written with `thread().record()` do not
  run the call. In a step that your application stored with 0.5.5 or later, an
  approval given with `record_approval()` after such an approval counts and runs
  the call, unless the call has a result or the conversation has gone on: then it
  raises no error, but it is not recorded and runs nothing. In a step that your
  application stored with an older version, an approval given after such an
  approval is not recorded and runs nothing, and `record_approval()` usually
  refuses it with `approval_not_pending`. An approval stored that way for a step
  that 0.5.4 or later stored with its question still runs the call. Never build
  such a row from client input: check who may approve first.
- **An empty send continues the turn's step count.** A resume counts the steps
  the turn has taken since its user message, so a run that ended
  `budget_exhausted` stays out of steps however many empty sends follow.

If your own store writes inside a database transaction of your app, do not call
the session inside that transaction: if it is rolled back, the stored start of an
approved call is lost, and the call can run again. Call it after the commit. The
stores in this package are not affected.

## Task lists

An agent given a goal keeps working across many requests. `session.tasks()` is
the list of what remains, in the durable half:

```python
from prism_harness import TaskOutcome

tasks = session.tasks()
tasks.add_many(["Read the brief", "Draft the reply", "Check the numbers"])

while (task := tasks.claim("worker-1")) is not None:
    # The APPLICATION releases, from evidence -- not the agent.
    worked = do_the_work(task.instruction)
    tasks.release(task, "worker-1", TaskOutcome.DONE if worked else TaskOutcome.FAILED)
```

Four states — `todo`, `claimed`, `done`, `failed` — and no others, behind four
methods: `claim`, `release`, `pending` and `find`. `find` is on the contract
because `release` takes a task while every caller outside the loop — a tool, an
HTTP route, a worker resuming after a restart — holds only an id.

A lease must be a whole number of seconds greater than zero. Anything else is
refused rather than clamped or rounded. A zero or negative lease would expire
the instant it was granted, so the claim it should protect would be stealable by
the next caller.

`claim()` is **one call**, not a read followed by a mark: the read that picks the
task and the write that takes it happen inside one store lock, so two workers get
different tasks or one gets `None`. Never the same task twice.

A claim carries an owner **and an expiry**, five minutes by default. When a lease
lapses the task returns to `todo` — **never to `failed`**, because a worker dying
is not the task failing, and marking it failed burns a retry that never ran. A
worker may push its own lease out while it still holds it, bounded by what the
run's `RunBudget` has left on the wall clock; there is deliberately no second
timeout here to set in the place that is not enforced.

`done` and `failed` are terminal, and re-releasing one raises rather than quietly
doing nothing.

**An agent cannot mark its own task complete.** If the model can set its own task
to `done`, "run until the goal is met" becomes "run until it decides it is met",
and a stalled run ends by declaring victory. `TaskCompletionTool` exists for
consumers who want that, and nothing registers it: you register it on your own
`ToolRegistry` and gate it through the `ToolAuthorizer` you already have. It is
bound to one worker and closes only the task that worker is holding.

That rule is enforced on the source, not just in the tool: `release()` takes the
worker, and only the worker currently holding the lease may release. Without it,
a worker whose lease lapsed mid-task overwrites the claim of whoever legitimately
picked the task up — the task reads `done` while the second worker is still
working, its work is discarded, and its own release then fails as "already
terminal", blaming it for the first worker's mistake. The tool checks too, because
a third party's `AgentTaskSource` cannot be made to.

The agent must state an outcome, and it is either exactly `done` or exactly
`failed` or refused with `task_outcome_invalid`. No case folding, no trimming,
no truthiness — and an ABSENT outcome is refused too, not read as `done`. An
implementation that resolves what it cannot read always resolves it toward the
privileged answer, whether it is coercing `complete` into `done` or inferring
completion from a field the agent never sent.

**The list is durable state, so a task source refuses to start on a volatile
store** — a half-finished list that vanishes on a deploy is indistinguishable
from a finished one.

No task model, no schema, no migration. `AgentTask` is a Protocol, so a record
you already have — an ORM model, a dataclass, a row wrapper — becomes one the
moment it exposes `id`, `instruction` and `state`. If your columns are named
something else, `AgentTaskMixin` maps them; that is what the PHP reference
spells as a trait on an Eloquent model.

## Synchronous, deliberately

The store contract is **sync**, unlike `prism-harness-ts`. That port is async
because Node's filesystem API is, not because the work is slow. Python's is not,
the PHP reference is synchronous too, and a caller who needs this off the event
loop can wrap it in `asyncio.to_thread` — which is what `prism-workspace-py`
does for the same reason. Forcing async here would make every consumer of a
plain WSGI application write `asyncio.run` around a dictionary lookup.

## Drivers

- **`MemorySessionStore`** — volatile, and says so. Its lock is a real
  `threading.Lock` but process-local.
- **`FileSessionStore`** — durable. Payload writes remain atomic. Cross-process
  local locks follow [decision 0022](https://github.com/Particle-Academy/prism-parity/blob/main/docs/decisions/0022-local-file-lock-ownership.md):
  a complete nonce-bound owner directory is published atomically; TTL expiry
  never proves that a live holder died. A lock is taken over only when its owner
  is explicitly released or proven dead: its PID is gone in the same system
  start and PID namespace, or the machine's own records show that the owner
  belonged to an earlier start of this machine. On Linux its PID must then be
  gone as well. Those records are the Windows
  System event log and the systemd journal (`journalctl --list-boots`). Local
  filesystems on one host only; SMB/NFS are unsupported.

  The records are read only when a lock names another start. That first lookup
  usually takes a second or two and is given up after 10 seconds, so one save can
  take that much longer than the wait it asked for. Other saves in the same
  process keep to their own wait meanwhile. A lookup that fails leaves the lock
  held and is repeated after a minute at the earliest.

  A restart is recognized only on the machine itself. A lock from before a
  restart stays held on macOS, in every container and WSL2 distribution, in a
  systemd service with `ProtectKernelTunables=yes`, and for a Linux user who
  cannot read the system journal. On any Linux machine it also stays held while
  another process uses the owner's old PID, which is most likely for services
  started at boot. This check protects a live owner in a container that shares the
  host's PID namespace but has a `boot_id` of its own, as LXC can set up.

  Not supported, because a live owner can then be taken for one from an earlier
  start: sharing the folder between a machine and a copy of it made while it ran or
  was hibernated (a clone, a snapshot or a restored backup).

  Recovery after a real restart was tested on one Linux system, a Debian 12
  virtual machine. Not tested: a real Windows restart, hibernation, Fast Startup,
  LXC and macOS.

  `FileSessionStore` asks the system to force the record that an approved call has
  started to disk before the tool runs. Windows does not promise this for the last
  step, the rename of the file, so after a power cut or a system crash the call can
  still run again. The same can happen on any system when flushing the folder fails,
  or when data is reported as written before it is, as macOS can do. A power cut was
  not tested on any system.

  A `session_locked` error from this store says what is known of the owner in
  `lock_owner`, which is `None` when no owner was established:

  - `running`: a process with the owner's PID runs on this machine. Usually it is
    the owner; retry later. After a crash it can be an unrelated process that got
    the same PID.
  - `unproven`: the owner may be alive where this process cannot see it, or its
    record is unreadable.

  If either does not go away, stop every process that uses the store's folder, on
  every machine and in every container, then move the one `.json.lock` directory
  out of the folder. The data files beside it are not part of the lock.

  State readers close their handles before decoding the document. On Windows,
  replacement of a state file can fail while another process holds it open,
  even with delete sharing. Permission failures retry for up to 750 ms. If the
  reader stays open or access is permanently denied, the original native error
  is raised and the temporary file is removed; the previous state stays intact.
  Other errors and POSIX replacement do not retry. Callbacks are never replayed.

  On Windows, the first file-lock operation makes one fixed, read-only metadata
  query using the system Windows PowerShell and CIM module, with a fifteen-second
  timeout. Established identities and detected container conditions are cached
  for the process lifetime. Transient query failures are cached for sixty seconds,
  then permit a serialized new sample. With unknown identity a worker can acquire
  a free lock and release its own owner record, but unknown owners and unknown
  probers never authorize PID probes or recovery. A crashed unknown owner's lock
  stays held for explicit operator inspection. `FileSessionStore.identity_status()`
  is an in-memory snapshot and performs no query or filesystem work. No runtime
  compilation or extra dependency is used.

  **BREAKING CHANGE: Stop all old workers before upgrading the file-lock
  protocol.** Inspect and archive stale legacy timestamp lockfiles explicitly.
  The library refuses them with `session_locked` and
  `legacy_lock_requires_maintenance`, naming the canonical path and action
  `stop_old_workers_then_inspect_and_archive`. On Windows, Node can replace a
  legacy file created between preflight and rename; leaving old workers running
  can break exclusion. No rolling upgrade is supported. The hard stop is a
  correctness requirement in both ports.

  A blocked Windows reader can delay release. The callback may already have
  completed when release raises an error; the library does not replay it.
  Pending cleanup is retried at the owning process's next file-lock operation.
  The `file_lock_release_pending` warning includes only the key digest and nonce.
  Read `store.pending_releases()` for this directory's pending digest/nonce entries;
  the snapshot's length is the count. Querying does not retry or write anything.


Implement `SessionStore` for anything else, and declare your own `durability()`:
only you know whether your Redis is persistent or a disposable cache, and that
declaration is an assertion about your infrastructure, not a preference.

Its `with_lock()` must keep out every other process that opens the same store for
as long as the callback runs. `ttl_seconds` is only for a holder that has died:
the lock must not end while the callback runs, however long that takes.

Give each key its own lock: the harness takes a second lock inside the first.
