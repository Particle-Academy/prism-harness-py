# Changelog

## Unreleased

### Added

- Sequential provider fallback: a mode's `fallback` list,
  `step_retries`, `fallback_backoff_ms`, `pricing` and `provider_urls` config,
  `ProviderUnavailable`, `LimitWindows`, `RunContext.with_fallback()`, and the
  `run.fell_back` / `run.fallback_skipped` events. Only availability failures
  fall back; every attempt is a counted model step; a chain must be priced at
  start (`budget_unpriced`); a binding is never sent another binding's own
  content, with or without a chain, while every call keeps its `call_id`
  pairing; the wait between attempts is at most 5000 ms.
- Tools that outlast their turn: `pending_tool()`,
  `AgentRuntime.complete_tool()`, `expire_pending_tools()`,
  `pending_tools()`, the `awaiting_tool` run status
  and refusal, the `run.awaiting_tool` event, `run.cancel_requested` /
  `run.cancelled` for a cancelled waiting run, `run.held_tools_cancelled` for
  the held tools of a run that had already ended (decided under the session
  lock so a completion or new turn that lands first wins; marked only after
  the settle, in a key of its own, bounded to the last 20 runs),
  `AgentResponse.awaiting_tool`,
  and the `held` task state. Capabilities are stored only as SHA-256 and
  compared in constant time.
- One cancel for a run waiting on tools that outlast its turn: the durable
  cancel (`session.cancel()` / `runtime.cancel()`) settles its pending calls
  as interrupted, records its held step and ends it `cancelled`; for a run
  that had already ended with its step held it cancels the held tools only
  (`ok`, the run keeping its status). A busy session, or a session no runtime
  serves, keeps the flag and leaves the settle to the next completion, expiry
  or request, which settles the calls as cancelled, never as the job's output.
  A cancel that lands while the step runs ends the run `cancelled` once it
  holds its calls. Whether a waiting run has ended is read from its stored
  status. The pending-call record, the held step, the run's status and the
  held-cancel mark are written only while the run still holds the session's
  lease (`session_lock_lost` otherwise, nothing written).
- A waiting run is cancelled once: `run.cancelled` is announced exactly once
  however many instances or workers cancel it, complete or expire its calls
  at the same moment. Its held calls are settled and its end written in one
  section under the session's cancel lock, so it never reads ended with its
  calls unsettled; another instance holding that lock makes the section wait
  and then see the run done, or, past the wait, refuses it
  (`session_locked`) with nothing written, and the next caller to reach the
  run finishes it.
- A waiting run cancelled directly announces `run.cancel_requested` and then
  `run.cancelled` from the cancel itself, even when its calls must wait for a
  busy session to settle; the settle that later ends it announces nothing
  more. The one announcement is claimed in a durable record beside the
  cancel flags, `<sessionKey>:cancel-announced` =
  `{"runs": {"<runId>": "<iso8601>"}}`, newest 20 kept, so the events match
  the other language ports.
- New event `run.pending_tool_settled` (`PendingToolSettled`): one per held
  call once its step is recorded, with `tool_call_id`, `tool_name`, `status`
  (`done`, `expired` or `cancelled`) and `completed_by`. It comes after
  `run.cancel_requested` and before `run.cancelled`,
  `run.held_tools_cancelled` and a resumed turn's own events, the same place
  as in the other language ports.
- `AgentRuntime.complete_tool()` and `expire_pending_tools()` take a
  keyword-only `actor` (default `"host"`): who completed or expired the call,
  as the host authenticated it. It is stamped on the call and announced as
  `completed_by`. A completion after the deadline, a call a cancel settled
  and an expiry anything else finds are the host's. An actor that is not a
  non-empty plain `str` is refused before anything is written (a `str`
  subclass with `inconsistent_host_value`).
- `AgentRuntime.send()` takes a keyword-only `actor` (default None: nobody),
  who the turn runs as, refused the same way when it is not a non-empty plain
  `str`. A turn resumed after its pending tools settle runs as the `actor`
  passed to the `complete_tool()` or `expire_pending_tools()` call that
  settled its last call, and as nobody when that actor is `"host"` (the
  default, or the same string passed explicitly) or when that
  `complete_tool()` found its call, or another call of the step, already past
  its deadline. A held step's
  resume record
  keeps who its turn ran as under `actor` (never read back) and the named
  agent it spends as under `agent` (renamed from `actor`; still checked
  against the session's agent before a resume).
- `complete_tool()` and `expire_pending_tools()` re-read the run and its
  thread under the session lock before they resume it. A resume that finds
  the session moved on (another run in the slot, a cancel, a new held step,
  a row the harness did not write for that run, a gated call without an
  outcome, or an earlier step left unanswered) does not begin its run and
  writes nothing. One that finds it moved on after its run began answers no
  call and ends that run failed with `run_live`. While the resume holds the
  session, a new message is refused `run_live`; while a new message runs
  beside another turn, the resume is refused `run_live`. Whose rows are whose
  is read only from the thread's record of which rows the harness wrote.

- A durable, cross-process cancel: `session.cancel(run_id)` and
  `runtime.cancel(session, run_id)` return a `CancelOutcome` (`ok`,
  `not-running`, `no-turn`, `unsupported`, `refused`). The flag is written to
  the session's durable store and read before every model step and
  immediately before every tool call; a running call finishes, the next is
  refused with "Not run: the run was cancelled.", and the run ends
  `cancelled` with `run.cancelled` instead of `run.finished` or `run.failed`.
  `run.cancel_requested` is emitted by the process that wrote the flag. A
  cancel that lands during the last step still ends the run cancelled (the
  run's end is written under a cancel lock). The run id must be this
  session's current run or one of its last 20, matched exactly.
- A run parked on a person, including one whose approval was decided but not
  yet acted on, is settled at once: its approvals read `cancelled`
  (`session.approval_status()`), deciding one raises `approval_not_pending`,
  and an empty-prompt resume raises `run_cancelled` with no provider call.
- An empty-prompt resume of any cancelled run (parked, stopped while running,
  or in a tree cancelled later) is refused before it begins: no run, no row,
  no event. `session.run()` reads `failure: "cancelled"` wherever it reads
  `status: "cancelled"`. A turn refused for continuing a cancelled run tree
  ends `cancelled` with `run.cancelled` and no `run.started`.
- Cancelling a run marks the run tree it began in: every run of that tree
  (children, a subagent child parked on an approval, a root parked on its own
  approval) stops, and no later turn continues it. A plan whose step turn was
  cancelled, or whose step is held on approvals of a cancelled run, blocks
  with `run_cancelled`.
- `HarnessError` code `run_cancelled`.
- Upgrading: drain every process on an earlier prism-harness-py release before
  relying on cancel. Until every older harness process is drained, cancel does
  not stop runs on those processes: their tools keep running to the run's own
  end. An earlier build does not read the cancel flag, so during a mixed deploy
  its run continues to its own end and announces it after the cancel. `session.run()` keeps reading `cancelled` for that run, because the
  cancel was recorded first; listeners should treat the first terminal event
  for a run id as final.
- `AgentResponse.decided_awaiting_resume` (and on `StructuredAgentResponse`):
  true when a turn is `awaiting_approval` with an empty `pending_approvals`,
  because every approval its step asked for was decided before it returned.
  Send an empty prompt to act on the decisions; a stream consumer should not
  wait for an approval to appear.
- A live turn holds a run lease on its session (`<sessionKey>:lease` in the
  lock store: `token`, `run_id`, `holder`, `expires_at`), taken before it
  writes anything, renewed before each model step and each tool, and dropped
  when the turn ends. A resume while another run on the session still holds
  an unexpired lease is refused with `HarnessError` coded `run_live`, and
  writes nothing. A new message is still taken beside a live run, unless it
  would deny a call of that run's step, in which case it is refused
  `run_live` too. A lease left by a worker that died lapses at `expires_at`.
- `HarnessError` coded `session_lock_lost`: a run whose lease another worker
  took (it lapsed while a call ran) writes nothing more of its turn and fails
  with "session_lock_lost: the harness run no longer owns the session lock.".
  A call it started reads, and is replayed, "Tool call was interrupted, it
  may have run". Restart workers after upgrading, so that no worker runs an
  older version beside one that writes the lease.

- An optional session-store method, `put_if_lease(key, payload, lease,
  ttl_seconds=None) -> bool`: `put`, only while `lease()` returns true,
  checked in the same step as the write. It returns false, having written
  nothing, when the lease is gone. `MemorySessionStore` and
  `FileSessionStore` implement it. Every write the harness makes under a run
  lease or a session lock's lease goes through it when the store offers it,
  and fails with `session_lock_lost`, writing nothing, when it reports the
  lease lost. A store without it still works, checked just before the store
  call, and is warned about once (`RuntimeWarning`). See "Custom session
  stores" in the README.

- Recording a step that asks for approval asks the runtime that serves the
  session which of the step's calls no source supplies, and stores that
  record with the step. The registered runtime
  (`PrismHarness(runtime=runtime)`) is the one asked, whichever runtime
  later sends on the session; with none registered, the first runtime to
  serve the session is. A step recorded with no runtime to ask is recorded
  without that record: a parked step written by the host can only be
  denied (see the resume refusal below). `offer_probe_required` has one
  meaning: the refusal of a resume whose step's offer cannot be verified.
  The `HarnessError.offer_probe_required()` factory an earlier build of
  this release had is removed; that refusal is
  `HarnessError.offer_unverifiable()`.

- **BREAKING CHANGE:** what a host hands the harness is copied once, where it
  enters, to the plain JSON data a store keeps, and every check and the write
  use only that copy. A row passed to `thread().record` must be JSON data
  (tuples are taken as lists); a value strict JSON cannot store (an object,
  a set, bytes, a cycle, NaN or Infinity) raises `HarnessError` coded
  `unserialisable_value`, which is also a `TypeError`, with "A value in this
  message cannot be stored as JSON, so the message was not recorded.", and
  nothing is written. The same holds for a model client's tool-call fields
  and `record_approval`'s `approval_id` and `reason`. `record_approval` takes
  `approved` as a `bool` and `reason` as a string or None, and raises
  `TypeError` otherwise. A model client's tool call arguments that strict
  JSON cannot store (NaN and Infinity included) are stored as unusable.

- **BREAKING CHANGE:** `HarnessError` coded `inconsistent_host_value`. A tool
  call, approval request, tool result or decision a host passes (in a row, from
  a model client, or to `record_approval`) whose own reads disagree with what
  it serialises to (a `dict`, `list`, `str`, `int` or `float` subclass that
  reads otherwise) is refused before anything is recorded, run or announced,
  with "The {kind} passed to the harness does not match its own serialised
  form, so it was refused." The message names the kind, never a value. A
  subclass that only adds attributes is taken as its plain value.
  Identifiers are stricter: each present id-like field (a tool call's id,
  name, result id and reasoning id; an approval request's approval id and
  tool call id, also in a `tool_approval_request` row's `approvals`, read by
  their `id` too; a tool result's tool call id, tool name and result id, also
  a single-result `tool_result` row's own `tool_call_id`, `name` and
  `tool_call_result_id`; the id, call id and name of each provider item an
  assistant row's `additional_content` carries in `output_items`,
  `content_blocks` or `tool_calls`; a decision's approval id,
  listed, as a `tool_approval_response` row's own or as a row's single
  `tool_approval_response` field, in a row, from a model client, or passed to
  `record_approval` or `AgentRuntime.decide`) must be exactly a `str`.
  Bytes, a number, a bool, another object or any `str` subclass is refused
  with `inconsistent_host_value` before anything is written.
  `AgentRuntime.decide` now checks `approved` and `reason` as
  `record_approval` does.

- A tool handler's return value that cannot be serialised (a set, a cycle,
  bytes), or whose own reads disagree with what it serialises to, is recorded
  as the tool failing, with exactly "The tool's result could not be
  serialised, so it was not recorded." or the `inconsistent_host_value`
  message, and nothing of the value is stored.

- `placed_rows()`: the thread as a reader takes it. It is `placed_view()`
  except that a call of the step at the end of the thread that has no result
  is left open; every request still answers it.

### Changed

- A mode, or a send's own tool list, that names a tool no source supplies
  now offers the tools that are supplied, as the reference does. It raised
  `HarnessError` coded `tool_not_available` before. Inside an agent
  namespace, a name the namespace does not register is still refused.
- **BREAKING CHANGE:** `ToolRegistry.resolve` and `resolve_detailed` leave
  out a name no source supplies (it is never granted) instead of raising
  `tool_not_available`, the one public behaviour the reference and the
  other port share. Pass `strict=True` to refuse such a name. An agent
  namespace still refuses a name it does not register.
- A tool call whose arguments cannot be used is stored, and reaches the model
  client, as the marker `"]"` (`UNUSABLE_ARGUMENTS_RECORD`) with
  `arguments_malformed: true`, instead of as `{}`. The model's text is never
  kept, and a marked call never runs. A client must not send such a call as it
  is (see "What your model client receives").

- When a provider response item's identifiers name both a usable and a
  refused call, both calls are refused. A model step is sealed once, before
  anything about it is decided: the calls that run, with exactly the
  arguments that run, are the ones the stored step records as usable, and
  sealing a stored step again changes nothing.

- A host's assistant row is sent with only its own provider content:
  reasoning it cannot verify, and provider items or blocks that are not
  exactly its own text and calls, are dropped, whatever keys the row stores.
- A host call that carries an earlier call's id, tool and arguments is a
  copy, whether the earlier call is open or already answered: no call for any
  reader or for what is sent, and its approval requests go with it. A host
  row left with no call is no step; one left with no call and no text is no
  row. A call reusing an id for another tool or other arguments is still
  another call. No provider item id or call id is sent twice for a copy.
  Arguments stored as a JSON string are that object or list; any other
  stored value is told apart by its raw value.
- Which call each stored result answers is one assignment, shared by every
  reader and by what is sent: per result row, exact matches (id, tool,
  arguments) first, then id and tool, then id. Only the first result for a
  call is sent, with that call's ids and tool name.
- A step resumed without a stored offer the harness wrote (a host's step, an
  older worker's): every tool its approval requests name needs a person's
  approval for the whole resumed run, a denied one included, whatever the
  mode or the tool policy says.
- A newer step waiting on an approval that was decided but not yet acted on
  still waits: a run stops before answering past it, and a turn whose step it
  replaced reports `parked_elsewhere`, never `replaced`.
- Each call of a batch that needs nobody is checked again, right before it
  runs, to be still open: one answered meanwhile never runs.
- A call with neither a started row nor an outcome is answered "Tool call was
  interrupted, it may have run" on any step, because the 0.5.x line wrote no
  started row for a call that needed nobody. "Not run: the call could not be
  started." is written only when the harness knows the call never started.
- An approved call that is refused instead of run (its tool is not offered to
  the resuming run, or the authorizer refuses it) is no longer reported in
  the response's `tool_calls` or the run record's.
- Two resumes of one session at once: the second is refused `run_live`
  instead of waiting for the first.
- An open call of a resumed step to a tool the mode lists (by name or under
  "*") that no source supplies, or the authorizer refuses, is
  answered "Tool call was not run because its tool is not offered"; it never
  runs.
- The run lease's check and each write it fences are one step: no worker can
  take the lease between them.
- The session's mode, model, provider and run record are changed from what
  is stored at that moment, never from a copy a worker read earlier, so a
  change another worker made meanwhile is not written over.
- Run-state writes (the run's status and completion, its failure path
  included) are fenced by the run lease as thread rows are: a turn whose
  session another worker took writes no run state, and fails with
  `session_lock_lost`.
- A runner start's provisional mode, and the undo of a failed start, are
  written from the state stored at that write: a mode another worker set
  meanwhile is never lost.
- A decision is recorded fenced by the session lock's lease: a holder whose
  lease lapsed after its pending check, while another worker took the
  session, writes no decision row (`session_lock_lost`). A denial wins only
  between decisions made under a valid lock or lease.
- A host row whose every call is a copy, with no text of its own, replaces
  nothing when it is recorded: the paused step's calls are not denied, its
  approvals stay pending, and a decision on them still stands. `Thread.rows()`
  leaves such a row out.
- Arguments that are a bare string, a list of strings or a list of pairs are
  never turned into a map: the call is stored as the marker, answered not
  run, and never runs.
- A call is stored as what ran, when the row is written (the runtime's rows
  and a host's alike): an accepted call's arguments as the decoded object
  (`""`, `null`, `[]`, `{}` and `0` as `{}`), a malformed call's as the
  marker, flagged. Its provider-native items take the same value in the form
  the provider carries it: a JSON string where the item held a string (an
  OpenAI `function_call`'s `arguments`, a `function.arguments`), the object
  where it held an object (a `tool_use` input), the marker when malformed.
  No raw argument text is kept. Items are matched to calls by type and id
  only: any other item, a free-text custom tool input or an empty object
  elsewhere in the content included, is stored and sent exactly as it came.
- `additional_content` beyond `output_items`, `content_blocks` and
  `tool_calls` is persisted exactly as supplied. Do not put raw provider
  responses there; they can carry the unvalidated text of refused tool calls.
  An item of those three lists that names a malformed call is sealed whatever
  its type, in every field that can carry arguments.
- A provider field that carries arguments as text is stored as the
  reference core writes it: no spaces, `/` and non-ASCII escaped, and
  numbers in PHP's form.
- A stored call is judged a copy by what it runs with: a host `{}` copy of a
  call an earlier version stored with the text `"0"` or `"null"` is a copy.
- A call parked for approval, by the runtime or a host, while nothing
  supplied its tool never runs, even when a person approves it and the tool
  is supplied later:
  the resume answers it "Tool call was not run because its tool is not
  offered" (it read "Not run: <tool> is not available to this run."). A new
  message still supersedes it. A step stored by an earlier version, without
  that record, is resumed within the tool names its own row recorded; the
  resuming runtime's offer only ever narrows what a step recorded.
- **BREAKING CHANGE:** a resume whose step cannot be judged by what it
  recorded when it parked (no record on a host's step or on a step with no
  recorded tool names, a record that cannot be read, or one that contradicts
  the step's recorded names) is refused with `HarnessError` coded
  `offer_probe_required`; nothing is written and nothing runs. A new message
  still supersedes the step. Before, such a step was judged by what the
  resuming runtime supplied.
- Upgrade note: a step parked by an earlier version that recorded no offer
  the harness can verify can only be denied on resume; approving it is
  refused. Deny at least one of its calls and resume: every open call of
  the step gets one not-run outcome in one write (an approved call is
  answered "Tool call was not run because its step has no offer record the
  harness can verify"), no tool runs, only `ToolDenied` is emitted, and the
  run moves on within its step allowance. A new message still supersedes
  the step. A resume judges its step again from the thread it reads under
  the session lock and answers only the step it judged: when the paused
  step there is not that step, the resume is refused
  `offer_probe_required`, with nothing written and nothing run. A resume
  that finds its step already answered (no step paused, every call with
  its outcome) runs nothing and is not refused.
- Behaviour change: a call in a parked step whose tool the mode does not list
  at all, and that needed no approval, is now answered "Tool call was not run
  because its tool is not offered" when the step resumes. It read "Tool call
  was interrupted, it may have run" before. This matches the reference
  implementation.
- The DEL character (U+007F) in canonical argument text is left raw, as the
  reference core writes it.

- Each step's results are replayed directly after it, oldest first, past any
  user, assistant text, system or other row written while its calls ran (a
  host's row, a tool's own nested send), then the results given to its calls
  with none. Within a step's results each result answers one call (its own
  call first), is sent with that call's ids, and one that answers no call is
  not sent, so every request a provider is sent answers each call once, in
  that step's own result run.
- Of two results for one call, the first stands in what a provider is sent,
  the one every outcome reader counts; a later one is left out.
- A turn that parked but whose step a row replaced before it returned is not
  awaiting approval: its `finish_reason` and `stopped_because` are `replaced`
  (or `parked_elsewhere` when another step's approvals are pending), with no
  pending approvals. A turn whose step is still paused stays
  `awaiting_approval`, listing only what is still undecided (possibly
  nothing: then an empty prompt acts on the decisions).
- A call whose start the standing denial refused is answered "Not run: this
  call was denied before it started.".
- A step with no stored offer the harness wrote (a host's step, an older
  worker's) offers the tools of every call it asked a person about, approved
  or not; the diagnostic now reads "offering the requested tools only.". A
  call still runs only on its own approval. A host step's call that needed
  nobody and has no result is answered "Tool call was interrupted, it may
  have run" by the resolution.
- The nested-park stop takes a step's owner only from a row the harness
  wrote: a step recorded under the running turn's own run id stops the run.
  After a step's calls run, a newer step another writer parked stops the run
  (`parked_elsewhere`), and a run that parks reports only approvals still
  pending.
- A step's calls that need nobody start in one guarded write: a call a row
  recorded meanwhile already replaced keeps that one outcome and never runs.
  A call whose started row could not be written is answered "Not run: the
  call could not be started.".
- The readers' shared index is reused only while a list still holds the same
  rows, so a list edited in place is read afresh.

- One authority for a run's step allowance. How many model steps a run
  may take is worked out once, when the run begins, by the pure
  `RunBudgets.allowance` (`prism_harness.run_budgets`), and every consumer
  reads that one answer: the loop's step gate, the paused row, a runner start's
  gate, a child's tree hold and the plan's hold.
- A subagent child's step ceiling is the runner's grant: the least of its
  declared `max_steps`, what its parent had left and `max_steps_ceiling`. It
  is saved with the child's binding and is the DELEGATION's lifetime budget.
  The steps the child takes after the runner starts it are counted durably
  beside the ceiling, and every run on the child claims what it may take from
  that count in one locked write. So answers, new messages and host
  `RunContext`s on the child, sequential or at once, never total more than the
  ceiling; a host context can only lower it. A hold whose run never settles
  is charged in full once the lock TTL has passed; when that run does settle,
  the steps it took replace the full charge, so it is counted once. Only a
  runner start writes a fresh count, with the ceiling it saves.
- `::sub::` in a session scope is reserved for subagent children. A subagent
  child session (its scope is a child's, `...::sub::<name>`, or the
  runner saved references, a binding or a tree with it) with no saved ceiling,
  or a saved ceiling or step count that is missing a field or is not a whole
  number, fails closed: it acts on its recorded decisions and takes no model
  step, and a new message to it is refused before anything is recorded. This
  covers a child parked by v0.5.x, which saved only its thread. Only a
  session that is not a subagent child runs on its mode's `max_steps`.
- A run that parks on an approval writes the steps it has used, its children's
  included, on the row it parks on (`harness_steps_used`). Its resume counts
  the larger of that, the child's durable count and the session's own
  transcript count. A value there that is not a whole number from 0 to
  2^53-1 fails closed, and so does a child row without one; a root row
  written before the field existed uses the transcript count.
  `harness_steps_left` is still written, including a shared plan budget's
  narrowing, and nothing reads it to decide a budget.
- `max_steps_ceiling` is absolute on a run's whole count under every context.
  A root under a host `RunContext` runs on the host's budget (what the host
  context has left), not its mode's `max_steps`; `max_steps_ceiling` still
  bounds it.
- `RunBudget` refuses a `max_steps` that is not a whole number of zero or more
  (`TypeError` / `ValueError`), and a subagent declaration's `max_steps` must
  be one (`mode_malformed`). `RunBudgets.allowance` reads any input that is
  not a finite number as 0.
- One decision rule: acting on an approved call makes no provider call, so no
  budget (steps or cost; the run's own, its run tree's or a shared plan
  budget's) refuses a decision or a resume. The resume runs the approved call
  and takes no model step, ending `budget_exhausted`. An approved subagent
  call on a spent run is acted on: its result is the runner's "did not run"
  refusal, and no child model step is taken. A turn with a NEW prompt and
  nothing left is refused before anything is recorded: `plan_budget_exhausted`
  when the plan's grant is what is spent, otherwise `run_not_permitted`.
- A decision the resuming turn could not act on is refused before anything is
  recorded: `child_binding_missing` for a linked child with no saved binding,
  `run_not_permitted` for one nested at or past the depth ceiling.
- A turn whose run context's ledger is cancelled, or whose context's time
  limit is spent, acts on no recorded decision (an approval or a denial) and
  leaves the thread unchanged: it ends on the cancellation or the time before
  any model step, and the decisions stay recorded for a later resume.
- A runner start (`SubagentRunner.run`, and the subagent tool that calls it)
  is decided by ONE start gate, the pure `RunStarts.gate`
  (`prism_harness.run_starts`). Every fact a start depends on is read first,
  with no write of any kind, and the gate is asked once, in a fixed order: a
  task that is not a string (`denied`); a blank task, one made only of
  U+0009-U+000D, U+0020, U+0085, U+00A0, U+1680, U+2000-U+200D, U+2028,
  U+2029, U+202F, U+205F, U+2060, U+3000 and U+FEFF (one explicit set, the
  same in every language, `denied`); nesting at the depth ceiling (`denied`);
  a cancel (`cancelled`); spent time, no steps left, a spent cost cap or
  agent spend ceiling, or a cost cap that cannot be metered (`exhausted`); a
  turn on the child still holding steps from its count, or a pending approval
  on it a person could still answer (`denied`); and a run tree that cannot
  fund the start (`exhausted`). The cancel, time, steps and cost of the
  context the host wired a subagent tool with are facts of that gate too, so
  they stop the tool inside a turn. The reason the parent model reads is
  written by the harness, never the host's cancel text.
- A runner start is narrowed from the ledger as its gate read it: steps spent
  on the run context after that read (by another turn sharing the ledger)
  count against the child, so the context's `max_steps` holds however the
  start is timed.
- A refused start writes nothing: not the child's records (its binding,
  ceiling, references and count), not a run state or run history entry, not
  its mode, not the parent's tree record. A start the gate lets through
  commits in one order: the tree hold, a conditional locked write that
  refuses the start (`exhausted`) when the tree's grant shrank since the
  read; then the child's records, in one locked write that refuses the start
  (`denied`) when a turn claimed steps on the child since the read, or when
  the child now has a pending approval a person could answer (re-read under
  that lock with the gate's rule), releasing the tree hold; then the run
  itself. The child's records and its session mode are written together in
  that one locked write, and everything it writes is PROVISIONAL: marked with
  the start's run id, and treated as absent by every reader (a decision, a
  resume, a new message or host turn on the child, the start gate, the
  delegation count, the paused-row reads) until that run's task row is in the
  child's thread. Confirmation is read from the thread, never written, so a
  start that fails before its task row needs no second write to stay
  harmless: the child reads as one with no binding (`child_binding_missing`),
  no saved ceiling and no count, and a re-delegation is not blocked once the
  start's hold has expired. A record with no mark (written by an earlier
  version) reads as it did; a mark that is not a run id never confirms. The
  undo that puts the child's records and mode back after such a failure is
  housekeeping only, and its failure changes nothing a reader sees. The run a
  start begins is provisional the same way: until its task row, the child's
  run state still reads as the run it is parked on (or as no run, when that
  run's state has expired: the attempt's outcome is written with its mark),
  and the attempted run is absent from its run history. So is the session
  mode it writes: `session.mode()` reads the mode from before the start until
  the task row exists, and a mode the host sets afterwards reads as set.
  The start's OWN run is the one exception: from its commit to the end of that
  run, every reader of the Session object the run uses (a tool provider or
  factory, the authorizer, the plan service, a tool body) reads what the
  start committed, its mode, binding, run tree references, depth, ceiling and
  run, so host code that decides tools from `session.mode()` sees the mode the
  child runs in. Every reader outside that run (another Session object, a
  host turn or a decision, even one entered from inside the run) keeps the
  provisional rule. The view is held in memory only and cleared with the run,
  before a failed start is cleaned up.
  Absent never widens anything: while a start is unconfirmed the child still
  reads as in the run tree and shared plan budget it was last CONFIRMED in,
  so a later start the host drives keeps them, and the child's turns stay
  bounded by that tree and charged to that plan budget. Once the task is
  recorded, a later cancel or time-out only stops its model steps.
- A runner start acts on no decision recorded on the child, whenever it was
  recorded. Its task row ends every call still pending there, recorded as not
  run in the same write, so a re-delegation never runs a call a bare resume
  would refuse, and no later turn acts on it either. A call it ended reads as
  ended, never as approved (a plan reading the thread sees no decision on
  it), and the `ToolDenied` events for those calls are emitted only after the
  task row recording them is durable and the start is marked recorded, so a
  listener that raises cannot undo a start whose task row exists. "Ended by a
  start" is recognised only by `harness_ended_by_start`, a field the harness
  writes last on the row that closes those calls, `{approval_ids: [...]}`
  naming the approval ids it ended (the PHP reference's shape, the same in
  all three languages and pinned by the `harness-thread-rows` corpus; no other
  shape is read), and only for the approvals the turn before it asked for: never by a
  result's text (a tool may return any text) and never by a tool call id
  (providers reuse them across turns), so a person's approval of a call that
  ran, or of a later call under a reused id, always stands.
- A decision a person recorded that a resume could still act on (an approved
  or denied call with no result yet, on a child whose approvals are
  answerable) refuses a runner start exactly like a pending one
  (`child_waiting`, `denied`, nothing written), at the start gate and again
  under the child write's lock: a model cannot void a person's decision by
  delegating. The host resumes the child to act on it.
- A failed run's cleanup (undoing a start, failing the run, `RunFailed`, the
  plan and count bookkeeping) runs first and step by step, and an exception's
  attributes are read only guarded: a host exception that never ran
  `HarnessError`'s constructor, or whose `code` or `document` raises, is
  named by its class and skips none of it. A `BaseException` that is not an
  `Exception` (host code stopping the process) still releases the start's and
  the run's holds, marks the run failed and emits `RunFailed` (its class
  only), and propagates unchanged. Every run event, `RunStarted` included, is
  emitted inside the run's own error handling, so anything raised from it (a
  listener's `BaseException`, an emit that fails) fails that run, root or
  child, by class name, releases its holds and emits `RunFailed`; a run never
  stays `running` because of a listener. The holds are released BEFORE
  `RunFailed` is emitted, so a listener never observes one about to go. A
  raising listener is warned about by its class name only, never its text,
  and a listener error whose text cannot be read does not break the emit. The harness's own log lines name a class
  by the same identifier rule as a failed run. A read that raises refuses the start as `failed`, naming the
  exception's class, with nothing written; the answerability read counts only
  its own answers (no saved binding, too deep) as unanswerable, and any other
  error refuses the start. A child stuck on an approval no decision could act
  on can be started again.
- A tree hold records the start that took it, and only that start releases or
  hands it over: a re-entrant start (from a `RunStarted` listener) that fails
  never releases the hold of the start it re-entered.
- A runner start's own run reads the records it committed on the Session
  object it uses; only the object that committed that start enters this
  view. Any other Session object, whatever run id it is handed, keeps the
  provisional rule.
- Everything the runner does around a child (building its session, reading
  its thread, its count, the budget arithmetic) is framed: any exception comes
  back to the parent as a `failed` result naming the exception's class (and a
  harness error's code), never its message, so no store, host or provider
  text reaches the model. That covers the subagent tool's narrowing of its
  host context and everything inside the child's own run (its store writes,
  its count, its provider client).
- What the runner tells the parent model is chosen by code from fixed
  sentences only: the gate's reasons; for a child that stopped early, one
  sentence per stop (`AgentResponse.stopped_code`, new: `cancelled`, `steps`,
  `cost`, `cost_unenforceable`, `time`), never `stopped_because`, which keeps
  the host's own cancel reason for the host; the child agent's spend ceiling as
  a fixed sentence; and for anything else the exception's class and a code the
  harness itself raises. A refusal's outcome is one of `denied`, `cancelled`
  or `exhausted`, anything else is `failed`, and an exception's `code` is read
  once, guarded. A task lease refused on a cancelled run no longer repeats the
  cancel reason in its message.
- A failed run's state (`session.run()["failure"]`) and its `RunFailed` event
  record the exception's class, the harness error code where there is one, and
  a fixed description (`"HarnessError (model_step_failed): the run failed."`),
  never the exception's message: the harness has no content capture of its
  own, so text a provider, store, host or tool wrote is never kept or emitted.
  A class is named only by an identifier-shaped name (ASCII letters, digits
  and `_`): a class whose `__name__` was set to anything else (a path, a
  dotted module path, text with spaces or line breaks) is named by its nearest
  ancestor that has one, so no file path or line reaches a framed result, the
  parent model, `RunFailed` or a run row.
  The exception itself still reaches the caller. A schema violation still
  records its code.
- `RunBudget` refuses a `max_cost_usd` or `max_seconds` that is NaN, infinite
  or negative (`ValueError`), and so does `RunBudget.from_config`. A limit that
  is present but not a number (text such as `"60"`, `"NAN"`, `"INF"` or
  `"0,50"`, a boolean, a list) is refused the same way, never read as no
  limit; a subagent declaring one makes its mode malformed. A limit
  forged past the constructor is read as spent by the loop's gate and the start
  gate, never as no limit.
- `send_structured()` returns a `StructuredAgentResponse`, with no document,
  when the run parks on an approval or runs out of steps.
- A call a runner start ended reads ended whatever else its step wrote: any
  tool result row after the approval's request and before the next assistant
  step that carries the harness's `harness_ended_by_start` mark naming the
  approval ends it, not only the first row carrying the call's id.
- A step whose tool call ids repeat records every decision on it as a denial,
  with the same text its calls are given ("Tool call was not run because
  another call in this step has the same id"), as the PHP reference does, so
  neither a plan nor a later turn reads one as approved. Results are matched
  to the step's calls by position, never by call id alone: a gated call that
  shares its id with an ungated call that already ran is still pending, so a
  resume denies it and a runner start ends it with its own approval, and its
  approval request is never paired with the ungated call.
- A runner start whose task row is written stands, whatever fails after the
  write (a lock release, an event, a read while its run ends): the harness
  records the task row as written at the write itself, and only a start that
  fails before it is put back. The Session object that committed a start can
  enter that start's own-run view only until its run ends. A run stopped by
  an exception that is not an `Exception` runs the plan's after-turn hook too.

- A decision only ever applies to the step whose approvals were requested:
  every reader that selects the paused step (the decision checks, the
  repeated-id guard, the resolver and the plan readers) uses one rule, and a
  row recorded after the park ends that step for all of them at once. Every
  result row after the step counts, so a row in between never makes an
  answered call read as unanswered.
- A parked step is superseded by a new message, a later assistant step with
  tool calls, or an assistant or user row recorded outside the runs that own
  it (the run that recorded it and every run that recorded one of its
  results); a row a caller records is outside whatever run id it carries. Each of its calls that has no result is answered once, "Tool call
  was not run because a later step replaced it", whatever was decided; nothing of it runs and a
  later decision is refused. Only a resume (an empty prompt) acts on
  decisions.

- Threads the 0.5.x line wrote resume correctly: its `harness_replaced_step`
  row answers only the step at its position, wherever it sits, and its
  approvals read as no decision. An earlier step a later one replaced, or a
  last step a recorded row already superseded, with calls the 0.5.x line
  never answered, gets its one denial when main resumes it, and nothing of it
  runs.
- A stored result counts only for a call of the step whose segment it sits in
  (after that step's assistant row, before the next one with tool calls),
  matched there by its arguments, then its id and tool name, then its id. A
  result whose arguments match an earlier step's call exactly answers a
  same-id call of its own step, never the earlier call, so an approved call
  runs at most once whatever another writer stored. The earlier step's calls
  keep their one "replaced" denial. Pinned by seam tests and the approval
  pairing property test.
- A new message denies the paused step's approved calls that have not run
  yet, even when that turn then fails: the denials and the message's row are
  one write. A resume records a write-ahead `started` row immediately before it
  runs each approved call; a call that has started and has no result is
  answered-in-progress, so a row recorded meanwhile (a host row, another
  worker's new message, or the tool recording on its own session) is
  recorded at once, never waits and is never refused, and denies that call
  nothing. Its result names its step (`harness_answers_step`, honoured only on
  rows the harness wrote) and pairs to it wherever it lands. A started call
  with no result reads "Tool call was interrupted, it may have run" and is
  never run again. Every gated call ends with exactly one stored outcome, and
  a decision on a replaced step is refused at every moment.
- Every stored approval request is bound to its call (`harness_call`: the
  tool name and the digest of the arguments), and a call runs only when that
  still matches; an approval belongs only to the step that first asked for
  it. Any denial is final: a denial recorded after an approval that has not
  been acted on revokes it.
- One rule for what a step is: an assistant row whose `tool_calls` holds at
  least one object call. Any other row is a text row for every reader.
- The history sent to the model keeps each call's own result when two calls
  of one step share an id: a later row replaces only the result of the same
  call (same id, tool name and arguments). Each result is sent once, in its
  own step's place, even when another row sits between the rows holding it.
- A `harness_replaced_step` position written by the 0.5.x line is read as the
  row's thread position, so a thread whose positions do not start at 1 still
  reads its replaced step. New rows are numbered after the highest position.
- The runtime's own in-run recording is private and scoped to the one record
  call it makes; nothing else recorded meanwhile counts as inside the run.
- Only rows the harness wrote carry its marks: every `harness_*` mark on a
  row a host records (any run id or none) reads as absent, for every reader,
  and the denial a host's superseding row makes the harness write is the
  harness's own. That includes the keys a paused row carries (the binding,
  the agent's spend, the run tree, the plan ledger and the tool scope). Readers take `thread().rows()`, which carries that.
- A decision counts only while its call has neither started nor got an
  outcome, and the replay shows the decision that stood when the call was
  resolved; a call starts only while its approval still stands.
- A call that already has an outcome keeps no approval pending.
- A step's calls that need nobody get a started row before they run, so one
  whose result was never recorded reads "Tool call was interrupted, it may
  have run"; every call of a step no longer waiting on a person is sent to the
  model with a result.
- A resume stops before its next model step (`run_not_permitted`,
  `parked_elsewhere`) once a newer step another writer parked on its session
  waits on approval.
- A decision a tool records on its own session waits only the configured
  `lock_wait`, and no lock error text names a session or thread key, a
  participant or a session name.
- Reading a long thread is linear: one index per read, and a resume reads the
  thread a bounded number of times.

### Parity

- harness-plans 0.1.9: the `step_allowance` op (hpl-0072..hpl-0083) runs
  `RunBudgets.allowance`; all twelve rows agree with the reference.
- harness-plans 0.1.10: the `start_gate` op (hpl-0084..hpl-0089) runs
  `RunStarts.gate`; all six rows agree with the reference.
- harness-thread-rows 0.6.0 (35 rows: thr-0009 now replays the decision that
  stood; the new `answer` write and `call_outcomes` / `approval_reads` reads)
  and harness-approval-pairing 0.5.0 (27 rows; apr-0021 now refuses the late
  decision): every row agrees with the reference.

## 0.6.0

Includes every fix released on the 0.5 line in 0.5.1, 0.5.2 and 0.5.3.

### Added

- `binding_route()`: the one rule for which provider/model binding a turn
  runs on and whether it is saved with the session, now asked by the runtime
  and pinned by the harness-plans corpus (hpl-0056..hpl-0058) in all three
  languages. Behaviour is unchanged.
- Plan budgets (G-366): the `Plans` config's `budget.mode` is `per_step` (the
  default, unchanged behaviour), `shared` (one ledger of `max_steps` model
  steps and optionally `max_cost_usd` across the plan's own turns,
  kept in the plan store) or `none`. Host code can choose it per plan with
  `PlanHandle.use_budget()`; `PlanHandle.budget()` reports it. A spent shared
  budget blocks the plan with `plan_budget_exhausted`, emits
  `PlanBudgetExhausted` once, and cannot be resumed. See "Plan budgets" in the
  README.
- A shared plan budget charges only the plan's own turns: the turn
  `advance()` runs for the step it claimed, the resume of an approval that step
  asked for, and a subagent child those turns started, resumed outside the
  runner. A person chatting while a step waits is no longer charged to the plan
  or refused for it. A decision on the step's approval is refused with
  `plan_budget_exhausted`, recording nothing, once the shared budget is spent,
  and the next `advance()` blocks the plan.
- A subagent child started inside a turn spends from the turn's run context,
  as the reference does: its steps and cost count against the turn, a shared
  plan budget included. The `RunContext` given to `SubagentRunner.tool()` can
  only narrow the turn's limits, never widen them.
- A subagent child resumed outside the runner continues the run tree it was
  started in instead of starting a fresh root budget. The tree's allowance is
  kept in the durable store from the first child on; the resumed child holds
  what is left, settles what it spent, and is refused (`run_not_permitted`)
  once it is spent, and a decision on its approval is refused the same way
  before anything is recorded.
- Every turn on a subagent child that the runner did not start continues the
  child's run tree and shared plan budget, not only an empty-prompt resume: a
  new message sent to the child instead of an answer no longer starts a fresh
  root budget, and a `RunContext` the host hands `send()` for the child is
  narrowed to what the tree and the plan budget have left. The references are
  saved with the child session (`Session.child_refs()`) when the runner starts
  it. Which budgets a turn spends from is one pure rule,
  `plans.budget.route()`, pinned by the harness-plans corpus 0.1.5
  (hpl-0053..hpl-0055).
- A subagent tool built for one session no longer borrows another session's
  running turn: `current_turn_run()` takes the tool's session key.

- Agent plans (G-360). An agent proposes a plan, a person approves it, and
  `runtime.plan(session).advance()` works through it one step per turn. Off
  unless both `AgentRuntime(plans=Plans({"enabled": True}))` and the mode's
  `plans` flag are on. See "Agent plans" in the README. This port does not
  stream `plan_updated` steps; it emits a `PlanUpdated` event instead.
- `AgentRuntime.decide()` records an approval decision and lets a plan read it.
- No `ToolPolicy` may name a plan tool, in any spelling.

### Changed

- Approval requests are now written with `arguments_format: 1`, which records
  that the call's arguments were stored as the model sent them.
- An approved call whose request has no `arguments_format` and whose stored
  arguments are empty no longer runs on resume. 0.5.2 and earlier stored a
  call whose arguments arrived as a bare number or boolean as no arguments, so
  the two cannot be told apart. The call's result, recorded with no arguments,
  says the approval expired and asks the model to call the tool again; a new
  call needs a new approval. A `tool_approval_expired` event records it. Approvals pending
  with no arguments when you upgrade expire once, including ones written by the
  previous release.

### Fixed

- A subagent child the runner starts again under a run tree the host built
  is no longer held against the run tree its session saved before (which
  refused it once that tree was spent, or charged it to that tree), and that
  saved tree is kept rather than replaced with nothing, so a later turn the
  runner does not start still continues it instead of a fresh root budget.
  The runner's own context is the runner's for the budget routes too, as in
  the PHP reference.
- A subagent child's depth is saved with its binding, and every later turn on
  the child runs at least that deep, a host context included, as in the PHP
  reference: a resumed child can no longer reset its nesting depth.

- A subagent child the runner starts under a run tree the HOST built (the
  parent's turn was handed a `RunContext` the host made) now saves its
  provider/model binding with the child session, as the PHP reference does.
  Before, only a child under a tree this runtime opened was saved, so the
  child's next turn outside the runner ran on the default provider. Only the
  context the runner itself builds and marks counts as the runner's; a
  context the host builds, or binds again, never saves a binding. Pinned by
  harness-plans hpl-0059 and hpl-0060.

- A subagent child's provider and model binding is now kept with the child
  session's durable data, as prism-harness keeps it, not only on the row a
  paused run stopped on. A new message to a child session, a resume, and a
  turn under a context the host built all run on the binding the runner gave
  the child; before, a new message resolved its provider and model like a
  root run. A child session with saved run tree references and no saved
  binding is refused with `child_binding_missing`, the reference's code,
  before any request. A context the host supplies never replaces the binding
  or run tree a child saved: only the runner's own context writes them.

- Two decisions for the same approval can no longer both be recorded.
  `record_approval()` and `AgentRuntime.decide()` now check that the approval
  is pending and write the decision under the session lock, so a second answer
  (a double click, two reviewers, a retry) waits and is refused with
  `approval_not_pending`. A thread that already holds two decisions for one id
  is read the same way everywhere that decides what runs: the first one
  recorded counts, for the resumed call, for the plan, and for the plan tool's
  own check. The thread view shown to a provider is unchanged.
  Recording a decision now takes the session lock, which is not re-entrant: a
  host that calls `record_approval()` or `decide()` from inside its own
  `session.lock(...)` callback waits for the lock and then gets
  `session_locked`, with nothing written. Record the decision outside the
  lock. The module-level `record_approval()` waits 30 seconds with a
  300-second lock TTL; `AgentRuntime.decide()` uses the runtime's `lock_ttl`
  and `lock_wait`.
- Tool-call arguments nested as deep as the harness accepts (just under 500
  levels) no longer make the approval path raise `RecursionError`. The args
  digest is computed without recursion. A call whose arguments cannot be
  digested is answered as not run, like a call whose arguments are not a JSON
  object, so it can no longer stop every later `send()` of the session.
- A plan tool the authorizer's offer policy withholds is now a tool the run
  does not have. Before, a model calling `plan_draft` (or another plan tool)
  that it was never offered still recorded a proposed plan and asked a person.
- A named agent's `spend_ceiling` now holds across an approval pause: the
  resume counts what the agent spent before the pause. A paused approval row
  records it as `harness_agent_spend`; a malformed value is counted as an
  unpriced call, so a ceiling refuses with `budget_unpriced`. Each new
  `send()` and each `plan().advance()` without a shared `RunContext` is still
  its own run tree; see "Spend ceilings per agent" in the README.
- A subagent child resumed after an approval pause outside the subagent
  runner keeps the provider and model its runner bound it to, recorded on the
  paused row as `harness_binding`, instead of resolving them as a root run.
- A resume reads stored calls with unusable arguments from the turn it
  resumes only. Before, an older turn's unusable call refused a later approved
  call that reused its id.
- A decision for an approval the session is not waiting on is refused with
  `approval_not_pending` (G-354). Before, `record_approval()` wrote any id to
  the thread: a made-up id recorded while a call was pending did nothing for
  that call, which the resume then closed as "No approval response provided",
  and one recorded while nothing was pending invited a model turn with no new
  user message. An id the run never issued, or one already answered, is now
  refused before anything is written.
- A run's step limit (`max_steps`, and `max_steps_ceiling` for a named agent)
  now covers the whole run, including every pause for an approval and every
  resume after one. A resume (`send(session, "")`) continues the paused run's step count
  instead of starting a new one, also when another worker resumes it from
  persisted state. The count is read from the stored thread rows, so no new
  state is written. A resume that finds the limit already reached still runs
  the calls a person approved, then finishes with `budget_exhausted` without
  another model call. A new prompt starts a new run with its own limit, as
  before.

### Added

- `ToolPolicy`, a host-owned list of approval-gated tools that run without
  asking a person (G-326). Built with `ToolPolicy.from_json({"revision": ...,
  "allow": [{"server"?: ..., "tool": ...}], "honor": ...})`, the same JSON
  shape as the PHP and TypeScript harnesses. Passed per launch as
  `AgentRuntime(tool_policy=...)` and replaced live with
  `runtime.set_tool_policy()`; the default `ToolPolicy.none()` changes nothing.
  Matching is exact: a padded, look-alike or case-variant name never matches,
  an entry without `server` never matches a tool that has one, and there are
  no wildcards. Confirmation and approval tools, malformed entries, and tools
  declaring `tier = "destructive"` are refused with `tool_policy_refused`.
  `honor: false` turns the list off. A replacement applies from the next call;
  a call already waiting keeps waiting, and a call the old policy allowed is
  refused if the new one no longer does. The policy is never sent to the model
  and has no tool surface.
- A tool may carry optional `server` (the MCP server it comes from) and `tier`
  (`read_only`, `write`, `destructive`; advisory).
  `ToolRegistry.declarations()` lists the static tools.
- A tool that arrives through `register_provider` is scoped by the registry:
  its `server` is the provider's registered name, whatever the tool itself
  declares (`ScopedTool`). A provider that forgets to set `server`, or a tool
  that claims another server, can no longer make a provider's tool match an
  unscoped entry or another server's entry. Only a natively registered tool
  matches an entry without `server`. Name a provider
  (`register_provider(provider, owner, name)`) to give a policy a stable scope
  to list; an unnamed one is scoped as `provider:<n>`. `AuthorizedTool` now
  exposes `server` and `tier`, which it used to drop.
- Events `ToolAutoAllowed`, `ToolApprovalAsked`, `ToolApproved` and
  `ToolDenied` (`tool_auto_allowed` ... `tool_denied`) for every call to an
  approval-gated tool, carrying `policy_revision`, `server`, `tool`,
  `args_digest` (sha256 of the arguments' RFC 8785 canonical JSON; never the
  arguments), `decided_by` (`policy` or `person`) and `harness_agent`. They are
  emitted whether or not a policy is set.
- `canonical_json()` and `args_digest()`.
- Modes and subagent declarations take an optional `provider` and `model`. A run
  resolves each field as session override, then mode, then agent default, then
  global default.
- A subagent can run as another named agent with `agent: <id>`, only when the
  parent mode lists that id in its `agents`. An unlisted, padded or mixed-case id
  is refused with `mode_malformed` when the mode resolves, before any model call.
  The child's mode is looked up in the named agent.
- `agents.<id>.spend_ceiling` (positive finite USD) caps one agent's spend in a
  run tree, counted in the tree's own ledger. A call by that agent with no
  reported cost fails with `budget_unpriced`. Spend at the ceiling fails with
  `agent_spend_ceiling_exceeded`. A subagent stopped this way returns a framed
  result to its parent. Ceilings are per run tree; there is no per-day window.
- `RunStarted`, `RunFinished` and `RunFailed` carry `harness_agent` for a named
  agent's run. `HarnessEvents.to_dict()` leaves it out when it is `None`.
- `AgentRuntime.mode_for(session)` and `RunLedger.agent_cost_usd(agent)`.

### Breaking changes

- A subagent's child no longer copies the parent's session provider and model.
  The runner no longer writes `using_provider()` / `using_model()` onto the child
  session, and it no longer writes `"unknown"` there for a legacy parent. The
  child now takes the first of: the parent's session override (only with
  `inherit_session_model: True`), the subagent's own `provider` / `model`, the
  mode it runs in, the parent's mode (same agent only), the agent default, and
  the global default. This matches the PHP reference and prism-harness-ts.
- A child session written by an earlier version may still hold a copied
  override. A child run with a binding ignores its session's override slot, so
  that stored value no longer applies.

## 0.5.3

Security-only release on the 0.5 line. Nothing else from main is included.

### Changed

- Approval requests are now written with `arguments_format: 1`, which records
  that the call's arguments were stored as the model sent them.
- An approved call whose request has no `arguments_format` and whose stored
  arguments are empty no longer runs on resume. 0.5.2 and earlier stored a
  call that the client handed over as no arguments as `{}`, and
  prism-ai-core 0.10.0 and earlier handed over some garbled calls that way (a
  Mistral argument that was not a string, an Anthropic input of `false` or
  `0`), so the two cannot be told apart. The call's result, recorded with no
  arguments, says the approval expired and asks the model to call the tool
  again; a new call needs a new approval. A `ToolApprovalExpired` event
  (`run_id`, `session_key`, `tool`, `args_digest` of no arguments,
  `decided_by="policy"`; never the arguments) records it. Only the turn being
  resumed decides this, so a call id reused across turns does not expire a
  marked approval.

### Upgrading

- **One-time expiry.** Approvals that are pending when you upgrade, on a call
  stored with no arguments, expire once instead of running, including ones
  written by 0.5.2, which wrote no marker either. The model is told to call
  the tool again, and the person is asked again. Approvals on calls with
  named arguments are not affected. Resuming a thread written by another
  language's harness is not supported for this check.
- If your code writes approval request rows itself, write
  `arguments_format: 1` only for calls stored exactly as the model sent them.

## 0.5.2

### Fixed

- A run's step limit (`max_steps`, and `max_steps_ceiling` for a named agent)
  now covers the whole run, including every pause for an approval and every
  resume after one. A resume (`send(session, "")`) continues the paused run's
  step count instead of starting a new one, also when another worker resumes
  it from persisted state. The count is read from the stored thread rows, so
  no new state is written. A resume that finds the limit already reached still
  runs the calls a person approved, then finishes with `budget_exhausted`
  without another model call. A new prompt starts a new run with its own
  limit, as before.
- A tool call whose arguments are not a JSON object (unparsed text, a list,
  a number, a map with integer-like keys, or values a follow-up request could
  not carry) no longer fails the turn. It is recorded with no arguments, asks
  nobody to approve it, is not passed to a call policy or handler, and is
  answered to the model as not run. The same check applies when an approved
  call is resumed from stored rows. An empty string, `0`, `null`, `[]` and
  `{}` all mean no arguments, and a tool taking none still runs with `{}`.
  JSON text naming values is read as those values.

No breaking changes.

## 0.5.1

### Fixed

- Resuming a turn that paused for approval offers exactly the tools that turn
  offered, intersected with the mode's current tools.

No breaking changes.

## 0.5.0

### Fixed

- Fixed: on Windows, a lock cleanup refused because another worker still holds the file now waits instead of crashing.

### Breaking changes

- Caller-supplied tool names now narrow a legacy session's mode list by default,
  through both `send()` and `send_structured()`. A name outside the ceiling is
  refused before a model call; an explicit empty list offers no tools.
- To retain legacy replacement behavior, explicitly set
  `allow_legacy_tool_list_widening=True`. This also preserves its previous
  empty-list fallback. The authorizer still applies, and named agents always
  enforce their mode ceiling.
- Remove an explicit `narrow_requested_tools=False`; it now raises a migration
  error naming the new opt-out. Explicit `True` remains valid, but combining it
  with the widening opt-out is a configuration error.

Legacy duplicate-registration and address defaults retain their existing behavior.
