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

`::sub::` in a session scope is reserved for subagent children: the runner
builds a child's scope as `<parent scope>::sub::<name>`. A scope you choose
that contains it is treated as a child's, so without a ceiling the runner saved
it takes no model step and a new message to it is refused. Do not put `::sub::`
in a host scope (or in user input you build a scope from).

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

## Provider and model per mode and subagent

A mode, and a subagent declaration, can name a `provider` and a `model`. Each is
resolved on its own, so a mode can change the model and keep the agent's provider:

```python
ModeRegistry(
    {
        "agents": {
            "planner": {
                "owner": "app",
                "modes": {
                    "plan": {
                        "model": "big-model",
                        "agents": ["researcher"],
                        "subagents": {
                            "summarise": {"mode": "summarise", "model": "small-model"},
                            "research": {"mode": "research", "agent": "researcher"},
                        },
                    },
                    "summarise": {},
                },
            },
            "researcher": {"owner": "app", "modes": {"research": {}}},
        },
    }
)
```

A run takes the first of: the session override (`using_provider()` /
`using_model()`), the mode, the agent default (`agents=` on `AgentRuntime`),
the global default.

A subagent's child run takes the first of:

1. the parent's session override, only when the subagent sets
   `inherit_session_model: True`;
2. the subagent's own `provider` / `model`;
3. the mode the child runs in;
4. the parent's mode, only when the child stays in the parent's agent;
5. the child agent's default, then the global default.

The child's own session override slot is not consulted, and the runner never
writes one.

A subagent can run as another named agent with `agent: <id>`, but only when the
parent mode lists that id in `agents`. Its mode is looked up in that agent. An
agent id is never trimmed or case-folded: `" researcher"` and `"Researcher"` are
refused, like an agent the mode does not list. All of these fail with
`mode_malformed` when the mode resolves, before any model call.

### Spend ceilings per agent

`agents={"researcher": {"spend_ceiling": 0.50}}` caps what that agent may spend
in one run tree, in USD. It is counted in the tree's own ledger, beside every
other agent's spend; it is not a second account. Before each model call:

- a call by that agent that reported no cost fails the run with
  `budget_unpriced`, because a ceiling with no numbers cannot hold;
- spend at or past the ceiling fails it with `agent_spend_ceiling_exceeded`.

A subagent refused this way comes back to its parent as a framed result, and the
parent carries on. Ceilings are per run tree; there is no per-day window.

What one run tree is:

- A run that pauses for an approval and is resumed with `send(session, "")` is
  the same run. The approval row it paused on records what its agent had spent
  (`harness_agent_spend`) and the model steps it had used, its subagent
  children's included (`harness_steps_used`), and the resume counts both
  against its limits. A subagent child resumed this way also
  keeps the provider and model its runner bound it to (`harness_binding`), and
  continues the run tree it was started in (`harness_tree`): the first time a
  root run starts a child, the tree's allowance is kept in the durable store
  with the root run holding all of it, and the root run settles what the whole
  tree spent when it ends. The resumed child holds what the tree has left
  before it calls a model and settles what it spent when it ends. Once the
  allowance is spent (steps or cost) it takes no further model step; a
  decision on its approval is still accepted and acted on, because acting on a
  decision makes no provider call. A new message to it with nothing left is
  refused (`run_not_permitted`) before anything is recorded. The tree and the
  shared
  plan budget a child belongs to are also saved with the child session when
  the runner starts it, so EVERY turn on the child the runner did not start
  continues them: a new message instead of an answer as much as the answer,
  and a `RunContext` the host hands `send()`, which is narrowed to what the
  tree and the plan budget have left and can never widen them. A child started
  under a run context the host built outside a turn has no tree record and
  resumes as before.
- A subagent child's step ceiling is the runner's grant (the least of its
  declared `max_steps`, what its parent had left and `max_steps_ceiling`),
  saved with the child when the runner starts it. It is a lifetime budget for
  that delegation: the child's steps are counted durably from the runner's
  start, and every later turn on it the runner did not start (answers, new
  messages, host `RunContext`s, at once or in a row) claims from what is
  left, in one locked write. A host `RunContext` can lower it, never raise it.
  A new runner start begins a new count; a start is refused while a turn on
  the child still holds steps. A subagent child (its scope is
  `...::sub::<name>`, or the runner saved something with it) with no saved
  ceiling or count, or one that is not a whole number, takes no model step:
  that includes a child parked by v0.5.x.
- A host `RunContext` belongs to ONE session's turn. Its ledger is shared by
  reference, so a context handed to turns on several sessions charges every
  one of them (and their children) the steps all of them took on it. Build a
  context per turn.
- A root under a host `RunContext` runs on the host's budget (what that context
  has left), not its mode's `max_steps`; `max_steps_ceiling` still bounds it,
  absolute on the run's whole count.
- An approved subagent call on a run with no steps left is acted on: its
  result is the runner's "did not run: ... exhausted" refusal, and the child
  takes no model step.
- A runner start is decided once, by one start gate (`RunStarts.gate`), before
  anything is written: a task that is not a string or is blank (only the
  codepoints listed in the changelog), nesting too deep, a cancel, spent time,
  steps or cost (of the runner's context and of the context a subagent tool
  was wired with), a busy child, a child whose pending approval a person
  could still answer (so a model cannot dismiss a person's pending decision
  by delegating again), and a run tree that cannot fund it. A refused start
  writes nothing at all and comes back as a framed result. A start the gate
  lets through commits the tree hold, then the child's records and its mode
  (one locked write that re-checks the child is not busy and has no approval
  a person could answer), then the run. Everything the start writes is
  provisional until its task row is in the child's thread: every reader treats
  it as absent until then (read from the thread, never confirmed by another
  write), so a start that fails first leaves the child unbound, whether or not
  its housekeeping undo lands; its session mode reads as the one before it.
  The start's own run reads its own records: from the commit to the end of
  that run, the Session object it uses (handed to tool providers, factories,
  the authorizer and the plan service) reads the committed mode, binding,
  references, depth, ceiling and run, while every other reader keeps the
  provisional rule. Only the Session object that committed the start enters
  that view; any other object, whatever run id it is handed, reads by the
  provisional rule. Absent never widens anything: until then the child still reads as in the
  run tree and shared plan budget it was last confirmed in. The task row ends
  every call still pending on the child as not run (read as ended, never as
  approved, and recognised only by the `harness_ended_by_start` field the
  harness writes on that row, `{approval_ids: [...]}`, the same shape in every
  language, for the approvals of that turn, on any result row of that step:
  never by a result's text or a reused tool call id); a runner start never
  acts on a recorded decision, and a decision
  a person recorded that a resume could still act on refuses the start like
  a pending approval does, so the host resumes it first.
  After that a stop only stops model steps. The
  start is narrowed from the ledger as the gate read it, so steps spent on a
  shared context after the read count against the child. Anything that raises
  around a child comes back as a framed `failed` result naming the exception's
  class (an identifier-shaped name only, never a path), never its message, and a child that stopped early is described by a
  fixed sentence per stop (`AgentResponse.stopped_code`), never by the host's
  cancel reason.
- A decision is refused before anything is recorded only when its resume could
  not act on it at all: a linked child with no saved binding
  (`child_binding_missing`) or one too deep (`run_not_permitted`). Recording
  a denial runs nothing. A resume whose context's ledger is cancelled, or
  whose context's time limit is spent, acts on NO recorded decision, approval
  or denial: no decision is acted on and the thread is unchanged, and the
  decisions stay recorded for a later resume that can act on them.
- Every other `send()` starts a new run tree, with nothing spent.
- So does every `runtime.plan(session).advance()` that is not handed a
  `RunContext`: each step of a plan gets the full ceiling. To hold a whole plan
  to one ceiling, build one context and pass it to every advance:
  `context = RunContext.root(plan_run_id, RunBudget(max_steps))`, then
  `handle.advance(context)`. The ceiling is checked before each model call, so
  the call that crosses it is paid for.

Every event of a named agent's run carries `harness_agent`. A legacy run's events
leave it out of `HarnessEvents.to_dict()`, so their shape is unchanged.

## What your model client receives

`request.messages` is the thread, oldest first, in the shape the PHP reference
stores Prism's messages:

| `type` | Carries |
|---|---|
| `user` | `content`, and `additional_content` when the turn has attachments |
| `assistant` | `content`, `tool_calls` (`id`, `name`, `arguments`, `result_id`, `reasoning_id`, `reasoning_summary`), `additional_content`, `tool_approval_requests` |
| `tool_result` | `tool_results` (`tool_call_id`, `tool_name`, `args`, `result`, `tool_call_result_id`, `artifacts`), `tool_approval_responses` |

A tool call whose arguments cannot be used (text that is not JSON, a number, a
list of values) is stored as core records it: `arguments` is the marker `"]"`
(`UNUSABLE_ARGUMENTS_RECORD`), with `arguments_malformed: true` beside it. The
model's own text is never kept. The marker can never be read, so a marked call
never runs, whatever is decided about it; a call flagged `arguments_malformed`
is unusable whatever arguments it carries. It reaches the client the same way.
**A client must not send such a call to a provider as it is.** Refuse the
request, or send `{}` where the provider's API accepts that; never put the
marker on the wire. An empty string is no arguments, and reaches the client as
`{}`.

Every call is stored as what ran. An accepted call's `arguments` is the decoded
object; text with extra spacing is not kept as it came. Its provider-native
items in `additional_content` carry the same value, in the form the provider
carries it:

- an OpenAI `function_call`'s `arguments`, or a `function.arguments`, is the
  canonical JSON string;
- a `tool_use` input is the object;
- a malformed call's fields are the marker.

Other items are matched to nothing and reach the client exactly as they were
returned, a free-text custom tool input included.

An item in those lists that names a malformed call by `id` or `call_id` is
sealed whatever its `type` says. Every field of it that can carry arguments
(`arguments`, `input`, `partial_json`, `function.arguments`) becomes the
marker.

`additional_content` beyond `output_items`, `content_blocks` and `tool_calls`
is persisted exactly as supplied. Do not put raw provider responses there;
they can carry the unvalidated text of refused tool calls. Your model client
builds the runtime's rows, so this applies to what it returns in
`LlmResponse.additional_content`, as well as to what a host records.

A step at the end of the thread whose call has no result yet is answered in
the request: "Tool call has no stored result, it may have run" on a resume, the
replaced result once a new message has replaced the step. `placed_rows()`, the
thread as a reader takes it, leaves such a call open: nothing has answered it.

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
sitting next to it. (Every failed run's row and `RunFailed` event name the
exception's class and harness code with a fixed description, never its message:
the harness has no content capture of its own.) The run row and the `RunFailed`
event name the CODE, not the message — the message quotes the values that missed, and an event carrying those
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

A reply that gives two of its calls the same id, two identical calls included,
ends the run with `duplicate_tool_call_id`. None of its calls runs, nobody is
asked, and nothing of the reply is stored. A step already stored with such ids
is read as described under [Approvals](#approvals).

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

`approved` is `True` or `False`: any other value raises a `TypeError`, and nothing is
recorded. A denial is final.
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

- **A call whose answer is not clear does not run.** If a stored step holds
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

A `send()` acts on the recorded decisions first, with an empty prompt or with a
new message; a new message is stored after the results. A run that is already
cancelled or out of time acts on none and stores no message: the decisions
stay for a later `send()`. The same is true of a message sent beside another run
of the session that is still live. It is refused with the code `run_live` while
that run's step has an open call.

A subagent that is called again while one of its own questions is open is not
started. Once a person has answered every question, the next start carries the
answers out first, and then the subagent reads its new task.

What a subagent uses that such an approved call starts is taken from the run that
asked for the approval, also when the call is carried out beside a new message:
from the steps that run had left, and from the shared budget of its plan. The turn
with the new message keeps its own budget. When that turn is an `advance()` of a
plan with a shared budget, it holds the plan's budget itself: the subagent then
spends from that turn, and takes no more steps than the run that asked had left.

A tool can send a message on the session its own run is on. That is refused at
once with the code `session_locked`, and nothing is stored, while an approved
call of that run is running or another call of its step has an approval that was
not carried out yet. The approval stays, and a later `send()` carries it out.

A call that needs nobody is recorded as started too, right before it runs and
in one write with the check that it is still open. One that a row recorded
meanwhile replaced does not run. When the start cannot be stored, neither that
call nor one behind it runs, and each is answered "Not run: the call could not
be started.".

A tool the mode lists that no source supplies never refuses a turn: the turn is
offered the tools that are supplied (inside an agent namespace, a name the
namespace does not register is still refused). A call that was stored while
nothing supplied its tool never runs, even if the tool is supplied by the time
of the resume, and whatever a person decides about it. It is answered "Tool call
was not run because its tool is not offered".

Whoever records a step that asks for approval, the runtime or a host through
`thread().record`, the harness records with that write which of the step's
calls no source supplies. It keys them by call id and approval id, and
replaces any value the writer passed.

**To do that it needs the runtime.** Register it on the harness with
`PrismHarness(runtime=runtime)`. The registered runtime is the one asked, for
every session the harness hands out, whichever runtime later sends on the
session. With none registered, the first runtime that serves the session is
asked. The offer is read under the same lock as the write that stores it, and
only the calls of the step as every reader takes it are recorded: an exact
copy of an earlier call is not one of them.

The session store is trusted storage. The harness judges a step by what the
store holds, so anyone who can write the store directly can forge a recorded
offer, a recorded approval or any other row, and the harness does not defend
against that. Protect the store as you protect the application's own data.

A resume is judged by what its step recorded: the calls no source supplied then
and, on the harness's own row, the tool names it offered. The resuming
runtime's offer can only narrow that. A step without such a record (one of an
earlier version, or one your application recorded with no runtime to ask) is not
refused for it: what was supplied then is not known, and its approvals count.

A record that cannot be read, or that contradicts the names recorded beside it,
is different. Such a step can only be denied. A resume without a denial is
refused with `HarnessError` coded `offer_probe_required`, with nothing written
and nothing run. Once a person denies at least one of its calls, the resume
closes the open calls as not run, and the run moves on.

Rows passed to `thread().record`, and the decision passed to
`record_approval`, are copied once to plain JSON data where they enter; every check and the write
use only that copy. A value strict JSON cannot store (an object, a set,
bytes, a cycle, NaN or Infinity) raises `HarnessError` coded
`unserialisable_value`, which is also a `TypeError`, and nothing is written. A tool call, approval request, tool result or decision
whose own reads disagree with that copy (a `dict`, `list`, `str`, `int` or
`float` subclass that reads otherwise) raises `HarnessError` coded
`inconsistent_host_value` before anything is recorded, run or announced; the
message names the kind of value, never the value. Every identifier (a
call's id, name, result id and reasoning id, an approval id, a tool call
id, a tool name, a result id), in a row, from a model client or in a
decision, must be exactly a `str`: anything else, a `str` subclass
included, raises `inconsistent_host_value` before anything is written.
There are two exceptions. A call id from a model client that is a number, true
or false counts as its JSON text. A decision whose approval id is no text
at all is refused with `approval_not_pending`, as every decision nobody asked
for is.
Rows a host writes that
carry decisions are history only: a decision takes effect through
`record_approval` alone. A tool's return value that cannot be serialised, or
that disagrees with its own serialised form, is not stored: the model reads
that the tool ran and its result could not be recorded.

In what the model is sent, every call of a step that is no longer waiting on
a person has a result: the one recorded, or (none recorded) "Tool call has no
stored result, it may have run", so no provider request carries a tool call
without one. Each step's results are sent directly after it, oldest first,
past any user, assistant text, system or other row written while its calls
ran. There each result answers one call of the step, assigned per result row
in passes (id, tool name and arguments first; then id and tool name; then
id), the same assignment every reader uses, and is sent with that call's ids
and tool name; one that answers no call is not sent. Of two results for
one call the first stands, the one every reader counts. So each call is
answered once, directly after its step, as every provider requires.

A call recorded on the session while a resume runs (a tool's own `send`, or a
host) that parks a NEWER step on approval stops that resume before its next
model step: it raises `HarnessError` coded `run_not_permitted`
(`parked_elsewhere`), what it ran keeps its result, and the newer step stays
waiting. The same holds for a step parked while a step's own calls ran, and
for a row recorded under the running turn's own run id: a run id never says a
row is the harness's. A run that parks reports only the approvals still
pending when it returns. When a row replaced its step meanwhile, it is not
awaiting approval: `finish_reason` and `stopped_because` are `replaced`, or
`parked_elsewhere` when another step still waits on an approval, decided or
not, that no resume has acted on yet. When its step is still paused but every
approval was decided before it returned, it stays `awaiting_approval` with no
pending approvals and `decided_awaiting_resume` true: send an empty prompt to
act on the decisions. A stream consumer must not wait for an approval to
appear in that case.

`parked_elsewhere` reaches you two ways. RAISED: a newer step found while the
run runs (before a model step, or after a step's calls ran) stops it with
`HarnessError` coded `run_not_permitted`, whose text names
`parked_elsewhere`. RETURNED: a newer step found only once the run's end steps
ran (a host's `after_turn` hook, say) gives a response whose `finish_reason`
and `stopped_because` are `parked_elsewhere`, with no pending approvals.
Handle both.

A live turn holds a run lease on its session, renewed before each model step
and each tool and dropped when it ends. A resume (an empty prompt) while
another run on the session holds an unexpired lease is refused with
`HarnessError` coded `run_live` ("run_live: another run on this session is
still running.") and writes nothing: it never answers a step whose run is
still running. Two resumes at once: the second is refused the same way. Retry
it once the live turn ends (its response comes back, or its lease lapses). A new message is still taken beside a live run,
unless a call of that run's step is still open. A worker that died leaves its
lease to lapse after the agent's `lock_ttl`. A run whose lease another worker
took meanwhile writes nothing more of its turn and fails
`session_lock_lost`; a call it started reads "Tool call has no stored result, it
may have run". Restart every worker after upgrading, so none runs an older
version beside one that holds the lease. Recording a decision waits for no run:
a tool can record one on its own session, and it counts for each call that has
not started. No lock error text names a session, a thread, a participant or a
session name.

Only the harness's own rows carry its marks (`harness_started`,
`harness_answers_step`, `harness_ended_by_start`, `harness_superseded`,
`harness_replaced_step`, `harness_steps_used`, `harness_steps_left`, the
paused row's `harness_binding`, `harness_agent_spend`, `harness_tree`,
`harness_plan_ledger` and `harness_tool_names`, and each request's
`harness_call`): the same keys on a row a host records, under any
run id or none, read as absent (a 0.5.x `harness_replaced_step` row is still
read in the one shape that line wrote: replaced denials only). A host's step
therefore resumes on the session's own binding and tree, offering the tools of
the calls a person approved. Read the thread through `thread().rows()`,
which carries that distinction; the stored messages alone do not.

An approval is bound to the exact call the person was shown: every stored
approval request records the call's tool name and the digest of its
arguments, and a call runs only when they still match. An approval belongs
only to the step that first asked for it, so a later row repeating its id
asks for nothing. Any denial is final: a denial recorded after an approval the
resume has not acted on yet revokes it; an approval after a denial is refused.
A decision counts only while its call has neither started nor got an
outcome: one recorded after (by any writer) changes no reader and never what
the model is shown, and the resume re-checks that the approval still stands
right before the call starts. A call that already has an outcome keeps no
approval pending, and a decision on it is refused `approval_not_pending`.
A row whose `tool_calls` holds no object call is not a step for any reader.

A host's assistant row is sent with only its own provider content: reasoning
the harness cannot verify, and provider items or blocks that are not exactly
its text and its calls, are dropped. A host call that carries an earlier
call's id, tool and arguments is a copy, whether the earlier call is still
open or already answered: sent again, its id would appear twice in one
request, and a provider that requires unique call ids refuses that request.
A copy is no call for any reader and is not sent, and its approval requests
go with it; a host row left with no call is no step, and one left with no
call and no text is no row. A call that reuses an id for another tool or
other arguments is another call, and two identical calls in one row are both
calls.

A step resumed without a stored offer the harness wrote (a host's step, or an
older worker's) offers the tools of the calls a person approved, and every one
of them needs a person's approval for the whole resumed run, whatever the mode or the tool policy says.

A decision must answer an approval the session is waiting on. `record_approval()`
raises a `HarnessError` coded `approval_not_pending` for an approval id the run
never issued, and writes nothing, so a made-up id cannot cancel a real one. The
same decision sent again raises no error and writes nothing.

Each call is decided by its own approval. When a stored step's tool call ids
repeat (an application, or an earlier version, can have stored one), the step
cannot say which decision answers which call: none of its gated calls runs,
each is answered "Tool call was not run because another call in this step has
the same id". Which call a result answers is matched by position, so a gated
call stays pending when an ungated call sharing its id has already run. A
result ends a call only of the step whose rows it sits among (after that step,
before the next step with tool calls): matched by its arguments, then its id
and tool name, then its id. A call with such a result is not run any more.

What the model reads is decided by the arguments. A result with the id, the tool
and exactly the arguments of a call of an earlier step is read for that call, also
when it sits among the rows of a later step. The later call with its id then reads
"Tool call has no stored result, it may have run", or a person's no. Of two results
for one call the model reads the later one. An earlier call that a person refused,
and that has no other result, keeps the no.

`runtime.decide(session, approval_id, approved, reason=None)` records the same
decision and also lets an agent plan read it before the run resumes.

## Agent plans

An agent can propose a plan: a goal and an ordered list of steps. A person
approves the plan, and your code works through it one step per turn. Plans are
off unless you turn them on for the runtime and for the mode:

```python
from prism_harness import AgentRuntime, ModeRegistry, Plans

modes = ModeRegistry(
    {"modes": {"chat": {"tools": ["search"], "requires_approval": ["search"], "plans": True}}}
)
runtime = AgentRuntime(
    client=client,
    modes=modes,
    tools=tools,
    plans=Plans({"enabled": True}, index_store=harness.durable_store()),
)
```

The mode's `plans` flag must be `True` or `False`; anything else is refused when
the mode is resolved. With plans on, the model is offered four tools:
`plan_draft`, `plan_complete_step`, `plan_pause_for_person` and
`plan_propose_change`. None of them takes an approval id or names another step.

**A person approves every plan before any step runs.** A draft stops the run
like any approval. Answer it with `runtime.decide()` and resume with
`runtime.send(session, "")`. Only your config can turn this off
(`Plans({"enabled": True, "require_approval": False})`); the model cannot, and
neither can a per-call option. A plan change and a `kind: approve` pause are
always approved by a person. No `ToolPolicy` can name a plan tool, however it is
spelled: such a policy is refused when it is built.

Drive the plan from your code:

```python
handle = runtime.plan(session)  # raises PlansDisabled when plans are off
outcome = handle.advance()  # at most one step: "ran", "waiting", "blocked", "done", "not_active"
handle.current()  # PlanSnapshot or None; .to_dict() for your API
handle.answer_step(step_id, "Paris", None, actor="user:7")
handle.resume(actor="user:7")  # unblock; a failed step gets a retry step
handle.cancel(actor="user:7")
```

Each `advance()` settles the previous step, then runs one turn with the user
message "Continue the plan. Work on step N.". The step's instruction reaches the
model only in the plan context, which is added to the system prompt of every
turn in the session and never stored in the thread. A step is done only when the
agent called `plan_complete_step` and the turn ended cleanly. A step whose turn
ended without that call is tried again, and after `max_attempts` the plan is
blocked. Only one `advance()` runs at a time per session; a second one raises a
`HarnessError` coded `session_locked`. Who may answer, resume or cancel is your
application's decision: authorize first, and pass the person as `actor`.

`cancel()` ends the plan. A turn that is already running goes on to its end, and
its calls that need no approval still run. To stop that turn too, hand
`advance()` a `RunContext` of your own and call `context.ledger.cancel()`.
A plan with a shared budget takes no `RunContext`, so a turn of such a plan that
is already running cannot be stopped from outside; its calls that need no
approval still run.

An approved call that a plan's step asked for does not start once that plan was
cancelled or replaced. The model reads that, and an approval given later is
refused with `approval_not_pending`. This holds for a call that a subagent of the
step asked for too. A plan that is done stops none of its approved calls, and
calls of ordinary turns are not affected. When the plan cannot be read, the call
does not start and its approval stays.

Bounds (Fancy contract g282.3): at most 40 steps (20 by default), 160-character
step titles, 200-character notes, and a plan whose first update would be over
8 KB. A plan over a bound is refused when drafted, never cut short, and nothing
is saved. Every refusal the model sees is a fixed sentence and a code, such as
`[plan.bounds]`.

`Plans` takes the same settings as the PHP package's `prism-harness.plans`
config: `require_approval`, `max_steps`, `max_attempts`, `max_pauses_per_step`,
`max_changes`, `max_advances`, `context: {max_chars, window}`,
`events: {max_bytes}` and `reaper: {stale_after}`. A value out of range is
refused when `Plans` is built.

Every write emits a `PlanUpdated` event (`plan.updated`) carrying the plan id,
revision, status, the approval holding it and step counts. It never carries a
title, instruction, note, question or answer; fetch the plan with
`current()` when the revision changes.

**This Python port does not stream `plan_updated` steps.** It has no run step
stream, so watch `PlanUpdated` events instead.

If a queue or worker advances your plans, register a callback and call
`reap()` on a schedule. It hands every stalled plan to your callback, and
`diagnose(plans=runtime.plans)` fails until it has run recently. Pass
`plans_queued=False` when every advance runs inline.

```python
runtime.plans.reap_using(lambda session_key, plan_id: queue.push(session_key))
runtime.plans.reap()  # every few minutes
```

### Plan budgets

How a plan's steps are budgeted is the app's choice, set in the `Plans`
config's `budget` or per plan with `runtime.plan(session).use_budget({...})`.
The model and per-call options cannot choose it or widen it.

| mode | what it means |
|---|---|
| `per_step` (default) | Each step's turn gets the per-turn budget, as before. |
| `shared` | The plan's own turns also spend from one ledger: `max_steps` model steps in total (required) and optionally `max_cost_usd`. Per-turn limits still apply to each turn. When the ledger is spent, the plan is blocked with `plan_budget_exhausted` and a `PlanBudgetExhausted` event (`plan.budget_exhausted`) is emitted once. |
| `none` | No plan-level budget. Per-turn limits, the plan's own limits and agent spend ceilings still apply. |

```python
plans = Plans({"enabled": True, "budget": {"mode": "shared", "max_steps": 40, "max_cost_usd": 2.0}})

# or for one plan, in host code:
runtime.plan(session).use_budget({"mode": "shared", "max_steps": 12})
runtime.plan(session).budget()  # mode, limits, and what a shared budget has spent
```

A shared ledger lives in the plan store, so it carries across approval pauses,
restarts and workers. Each turn holds what it may spend before it starts and
settles what it spent when it ends, in one locked write each, so two turns are
never granted the same remainder. A hold whose turn never settled is charged in
full once the session lock TTL has passed. A plan's budget is fixed when it is
first chosen or first used: after that its mode cannot change
(`plan.budget_fixed`) and its limits can only be lowered. A step whose turn is
handed a run tree of its own is refused (`plan.budget_context`) rather than run
outside the ledger. An invalid mode or limit raises `PlanBudgetInvalid` when
`Plans` is built. A turn the ledger refuses raises `HarnessError` with code
`plan_budget_exhausted`.

The plan's own turns are the turn `advance()` runs for the step it claimed, the
resume of an approval that step asked for, and a subagent child those turns
started, on any turn the runner did not start: an answer to its approval, a
new message, or a host `RunContext` (narrowed to what the plan has left, never
refused for having one). Any other turn on the session,
such as the person chatting while a step waits on their approval, spends
nothing from the plan's budget and is never refused for it. A decision
(`record_approval()` or `runtime.decide()`) on an approval the step asked for
is accepted and acted on even when the shared budget is spent: acting on a
decision makes no provider call, so the resume runs the approved call and
takes no model step, and the next `advance()` blocks the plan. A plan turn with
a new prompt and nothing left (another turn holds the remainder) is refused
with `plan_budget_exhausted` before anything is recorded. A subagent child paused inside a
plan's turn carries the plan's ledger on its paused row
(`harness_plan_ledger`), so its resume spends from that budget, under the same
rule.

A subagent child started by a tool inside a turn spends from that turn's run
context: its ledger, so a shared plan budget counts the child's steps, and its
limits. The `RunContext` handed to `SubagentRunner.tool()` can only narrow
them: what it has left is counted from the turn's spend so far, and no limit is
raised past the turn's. Called outside a turn, the runner uses that context
unchanged.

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

A read inside `with_lock()` must give the newest committed value. The harness
reads what stands there right before it writes, so a store on a database must
not hand back a value from a transaction that began earlier.

### Custom session stores: `put_if_lease`

A turn writes its rows and run state under a lease on the session. Each such
write is checked against the lease, under the lease key's lock, just before the store
is called. A lease can still be lost between that check and the store's write
(a lock that outlived its TTL, say), and a store can close that window by
offering one optional method:

```python
def put_if_lease(
    self,
    key: str,
    payload: dict[str, Any],
    lease: Callable[[], bool],
    ttl_seconds: float | None = None,
) -> bool: ...
```

Write as `put` would, but only while `lease()` returns `True`, checked in the
same atomic step as the write (one transaction, one script, one lock hold).
When it returns `False`, write nothing and return `False`; the harness then
fails the turn with `session_lock_lost`. Raise only for what `put` would
raise. `MemorySessionStore` and `FileSessionStore` implement it.

A store without it keeps working: its writes are checked just before the
store call, and the harness warns once per store type with a
`RuntimeWarning` naming `put_if_lease`.
