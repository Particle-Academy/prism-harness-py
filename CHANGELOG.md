# Changelog

## Unreleased

### Added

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
  writes nothing. A new message is still taken beside a live run, unless a call
  of that run's step is still open, in which case it is refused `run_live` too;
  it carries out no approval. A lease left by a worker that died lapses at `expires_at`.
- `HarnessError` coded `session_lock_lost`: a run whose lease another worker
  took (it lapsed while a call ran) writes nothing more of its turn and fails
  with "session_lock_lost: the harness run no longer owns the session lock.".
  A call it started reads, and is replayed, "Tool call has no stored result, it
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
  without that record, and its approvals count. `offer_probe_required` has one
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
  and `record_approval`'s `approval_id` and `reason`. A model client's tool call arguments that strict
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
  with `inconsistent_host_value` before anything is written. Two exceptions:
  a call id from a model client that is a number, true or false counts as its
  JSON text, and an approval id passed to `record_approval` or
  `AgentRuntime.decide` that is no text at all is refused with
  `approval_not_pending`.
  `record_approval` and `AgentRuntime.decide` take `approved` as a `bool` and
  `reason` as a string or None, and raise `TypeError` otherwise.

- A tool handler's return value whose own reads disagree with what it
  serialises to is recorded with the `inconsistent_host_value` message, and
  nothing of the value is stored.

- `placed_rows()`: the thread as a reader takes it. It is `placed_view()`
  except that a call of the step at the end of the thread that has no result
  is left open; every request still answers it.

### Changed

- **BREAKING CHANGE:** `record_approval()` takes only `True` or `False` as
  `approved`. Before, any other value counted as a denial. It now raises a
  `TypeError` and records nothing, so the call goes on waiting. When you
  upgrade, turn what your application receives into a `bool` first.

- **BREAKING CHANGE:** an approved call that a plan's step asked for does not
  start once that plan was cancelled or replaced, also one a subagent of the step
  asked for. The model reads "Not run: the plan this call was proposed under was
  cancelled." or "... is no longer active.", and an approval given after that is
  refused with `approval_not_pending`. Only questions stored by this version name
  their plan: one an earlier version stored is acted on as before. A turn that is
  running when you cancel the plan goes on; cancel the ledger of its `RunContext`
  to stop it. A plan with a shared budget takes no `RunContext`, so its running
  turn cannot be stopped from outside.
- When a call ends the run with an error, the calls behind it in the same reply
  read "Not run: the call could not be started." A call that a person approved, or
  that still waits for a person, gets no result: its approval stays.
- A subagent that an approved call starts beside a new message spends from the run
  that asked for the approval: from the steps that run had left, and from the
  shared budget of its plan. The turn with the new message keeps its own budget.
  In an `advance()` of a plan with a shared budget it spends from that turn.
- **BREAKING CHANGE:** a model reply that gives two of its calls the same id is
  refused with the new error code `duplicate_tool_call_id`, two identical calls
  included. None of its calls runs, nobody is asked, and nothing of the reply is
  stored; the next message is taken as usual. 0.5.5 ran two such calls when
  neither needed approval, and an identical one once. Only a model client of your
  own can hand over such a reply: prism-ai-core 0.13.0 refuses it. If yours
  numbers the calls itself, give every call of a reply an id of its own. Steps
  already stored with such ids are read as before.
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
  older worker's): every tool a person approved a call of needs a person's
  approval for the whole resumed run, whatever the mode or the tool policy
  says.
- A newer step waiting on an approval that was decided but not yet acted on
  still waits: a run stops before answering past it, and a turn whose step it
  replaced reports `parked_elsewhere`, never `replaced`.
- A call that needs nobody is recorded as started right before it runs, in one
  write with the check that it is still open: one that a row recorded meanwhile
  replaced or answered does not run. When the start cannot be stored, that call
  and those behind it do not run, and each is answered "Not run: the call could
  not be started.".
- An approved call that is refused instead of run (its tool is not offered to
  the resuming run, or the authorizer refuses it) is no longer reported in
  the response's `tool_calls` or the run record's.
- Two resumes of one session at once: the second is refused `run_live`
  instead of waiting for the first.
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
- A call stored for approval, by the runtime or a host, while nothing
  supplied its tool never runs, even when a person approves it and the tool
  is supplied later: the resume answers it "Tool call was not run because its
  tool is not offered". A step stored by an earlier version, without that
  record, is resumed within the tool names its own row recorded, and its
  approvals count.
- **BREAKING CHANGE:** a step whose record of the tools supplied when it was
  stored cannot be read, or contradicts the tool names beside it, can only be
  denied. A resume without a denial is refused with `HarnessError` coded
  `offer_probe_required`; nothing is written and nothing runs. With at least one
  of its calls denied, the resume closes the open calls as not run and the run
  moves on.
- **BREAKING CHANGE:** a tool that sends a message on the session its own run
  is on is refused at once with `session_locked`, and nothing is stored, while
  an approved call of that run is running or another call of its step has an
  approval that was not carried out yet.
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
- The nested-park stop takes a step's owner only from a row the harness
  wrote: a step recorded under the running turn's own run id stops the run.
  After a step's calls run, a newer step another writer parked stops the run
  (`parked_elsewhere`), and a run that parks reports only approvals still
  pending.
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
- A subagent that is called again while a person can still answer one of its
  questions is not started (`child_waiting`, `denied`, nothing written), at the
  start gate and again under the child write's lock. Once every question is
  answered, the start carries the answers out first: an approved call runs, a
  denied one reads the reason, and then the subagent reads its new task. A start
  that is cancelled or out of time before that stores no task, and the answers
  stay.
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
  limit. A subagent declaring one makes its mode malformed: the error is a
  `HarnessError` coded `mode_malformed` instead of a `ValueError`. A limit
  forged past the constructor is read as spent by the loop's gate and the start
  gate, never as no limit.
- `send_structured()` returns a `StructuredAgentResponse`, with no document,
  when the run parks on an approval or runs out of steps.
- A call a runner start ended reads ended whatever else its step wrote: any
  tool result row after the approval's request and before the next assistant
  step that carries the harness's `harness_ended_by_start` mark naming the
  approval ends it, not only the first row carrying the call's id.
- Results are matched to a step's calls by position, never by call id alone: a
  gated call that shares its id with an ungated call that already ran is still
  pending, so a resume denies it and a runner start ends it with its own
  approval, and its approval request is never paired with the ungated call.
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
- A paused step is replaced by a later assistant step with tool calls, or by an
  assistant or user row recorded outside the runs that own it (the run that
  recorded it and every run that recorded one of its results); a row a caller
  records is outside whatever run id it carries. Its calls without a result are
  answered by the next `send()`, "Tool call was not run because a later step
  replaced it", and a decision on them runs nothing. A new message sent through
  the harness replaces nothing that a person approved: the approved calls are
  carried out first.

- Threads the 0.5.x line wrote resume correctly: its `harness_replaced_step`
  row answers only the step at its position, wherever it sits, and its
  approvals read as no decision.
- A stored result counts only for a call of the step whose segment it sits in
  (after that step's assistant row, before the next one with tool calls),
  matched there by its arguments, then its id and tool name, then its id. A
  result whose arguments match an earlier step's call exactly answers a
  same-id call of its own step, never the earlier call.
- The result of an approved call names its step (`harness_answers_step`,
  honoured only on rows the harness wrote) and pairs to it wherever it lands.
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
- A resume stops before its next model step (`run_not_permitted`,
  `parked_elsewhere`) once a newer step another writer parked on its session
  waits on approval.
- A decision waits for no run: a tool can record one on its own session. No lock
  error text names a session or thread key, a participant or a session name.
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

Includes every fix released on the 0.5 line, 0.5.1 to 0.5.5.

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

## 0.5.5

BREAKING CHANGE: some tool calls that earlier versions ran are no longer run, and some decisions, replies and settings that they accepted are now refused, as described below.

### Before you update

- An approval that was recorded under 0.5.4 or older and has not been acted on yet no longer runs its call when your application, or 0.5.3 or older, stored the step. The model reads that the call may have run. If you deny such a call, the model reads that it may have run, followed by your reason. When 0.5.4 stored the step with its question, the call runs, also when 0.5.3 or older recorded the approval. When your application added the question in a row of its own to a step that harness 0.5.4 or later stored, no approval runs the call. The model then usually reads that the call may have run. If you deny such a call, do it before the conversation goes on, and give a reason: otherwise the model may not read your refusal. `record_approval()` refuses an approval of such a question with `approval_not_pending`, but it can return without an error, and still run nothing, when that step or an earlier one already asked under the same id, or when the question does not name a call of the step by the call's own id.
- An approval that 0.5.4 did not record does not count after the update either. This happens when an approval under the same id was already stored before the step with the question, and no earlier step asked under that id. The model reads `No approval response provided`. Approve again before the next `send()`.
- An approval that your application stores itself with `thread().record()` runs nothing in a step that your application stored too, or that harness 0.5.3 or older stored. The model reads that the call may have run. In a step that harness 0.5.4 or later stored with its question, such an approval still runs its call when it stands in the list of a `tool_result` row or on a `tool_approval_response` row itself. Give the approval with `record_approval()` instead. Never build such a row from client input: check who may approve first. In a step that your application stored with 0.5.5 or later, an approval given with `record_approval()` after such an approval counts and runs the call, unless the call has a result or the conversation has gone on: then it raises no error, but it is not recorded and runs nothing. In a step that your application stored with an older version, an approval given after such an approval is not recorded and runs nothing, and `record_approval()` usually refuses it with `approval_not_pending`.
- Stop all workers of 0.5.3 or older before 0.5.5 runs on the same store, because they do not record that a call has started: 0.5.5 could run a call again that they approved and started, or tell the model that it did not run although it did. If 0.5.3 or older has already worked on a store after 0.5.4 did, stopping its workers is not enough for the chats it worked on: a call it had started can run again. Before you update, check for each approved call without a result whether its tool ran. If it did, record the result of the call, or deny the approval and say in the reason that the tool has already run.
- Stop all workers of an earlier version before this version serves the same sessions. They do not know the lasting mode and do not take the new lock, so they can put an earlier mode back.
- If your processes keep the short-lived state in separate stores that survive the update, such as files on each host, set each session's mode again in every process after the update. Until then, the mode a process stored before counts there and can replace a newer one.
- If a PHP app shares the store, update it to 0.26.12 before it serves the same sessions, and a TypeScript app to `@particle-academy/prism-harness` 0.11.4.
- Two processes that work on one session at the same moment can still get in each other's way: of two runs, only the record of the later one is kept, and what one of them reads can be out of date when it writes. A change of the mode, the model, the provider or a capability is kept. Do other such work inside `session.lock()`. Do not start a turn inside it: a turn that answers an approval takes that lock itself.
- If you wrote your own `SessionStore`, check its `with_lock()`. It must keep out every other process that opens the same store for as long as the callback runs. `ttl_seconds` is only for a holder that has died: the lock must not end while the callback runs, however long that takes. A lock on one key must not keep its holder out of another key: the harness takes a second lock inside the first. If one lock serves all keys of both your stores, changing the model, the provider, the mode or a capability inside `session.lock()` now fails with the error your store raises when it cannot get a lock, or waits without end if your lock has no time limit.
- We recommend prism-ai-core 0.13.0 or later with this version.
- If your server numbers the tool calls of each reply afresh, set `call_ids_restart_per_reply` in prism-ai-core 0.13.0 or later.
- If you pass a mode registry class of your own, its `resolve()` has to know every mode name it hands out. Otherwise a turn that uses the default mode stops at its first tool call with the error your `resolve()` raises, which is `mode_not_configured` if it calls ours.

### Changed

- A session keeps its mode until you switch it with `using_mode()` or call `forget()`. Before, the mode ended with the session's short-lived state, after `ttl_seconds` or when that store lost it, and the next run used the default mode. If your application relied on that, call `forget()` or set the mode again. A looser mode lasts too: switch back with `using_mode()` when you meant it for one turn. `using_mode()` and `forget()` now also write to the durable store, and raise when it cannot be written. `forget()` leaves one entry in the durable store, which says that the mode was forgotten. The entry holds the session's key as the store writes it, and nothing of the conversation. If you wrote your own durable store, it has to accept one more key per session, the session's key followed by `:mode`.
- The start and the end of a run, `using_model()` and `using_provider()` now take a short lock in the durable store, as `using_mode()` and `forget()` do. `using_capability()` and `forget_capability()` take one too. If it cannot be had within five seconds, they raise `session_locked`. At the start of a run nothing has been sent or stored then; at its end the messages and tool results are stored already, so do not send the same message again.
- Right before each approved call starts, the harness reads the conversation again. If your application recorded a user or assistant message since, or a later step with tool calls was recorded, the call does not run. The model reads `Tool call was not run because a later step replaced it`, or that the call may have run where your application, or harness 0.5.3 or older, stored the step. A message recorded after the call has started does not stop it. To stop a call for certain, record a denial for it with `record_approval()`.
- `record_approval()` raises a `HarnessError` with the code `approval_not_pending`, and records nothing, for an approval that was denied before, for a first approval that comes after the call already has a result, for a denial of an approved call that has already started or has a result, and for an approval given again when the first one was stored by an earlier version and the call may have run. When two approval ids ask about the same call, such a late decision can be recorded without an error; it runs nothing. The same holds for a denial of a call that has run when the text of its tool starts like a text the harness stores for a call without a result, such as `Not run: `. Only `True` approves; any other value is a denial.
- A decision for an approval id that was never asked is now refused with `approval_not_pending` and not recorded. Record the step with its question before the decision. If an answer is already stored under such an id, giving the same answer again raises no error and records nothing, and a denial after an approval is recorded. Otherwise a denial under an id nobody was asked about is refused with `approval_not_pending` and is not stored. Your application has to pass the denial on again under the right id; until then nothing stops an approval. Two exceptions: a denial whose id differs from the asked one only by spaces or invisible characters at its ends, or is written as another form of the same number, counts for that question, and a denial whose id holds only such characters is stored and stops the waiting calls of the newest step.
- A call does not run when it is not clear which answer belongs to it, or when a question or an answer stored for its step cannot be read. The model reads the reason.
- A stored denial under an id that no question of the conversation and no call of the newest step has now stops the calls of that step that wait, unless an answer under the same id was stored before the step. The model reads that it is not clear whether they may run. Before, such a denial stopped nothing.
- An approved call no longer runs when its step has a stored question that names no call. The model reads that it is not clear whether the call may run, or that it may have run where your application stored the step, and can ask again. 0.5.4 ran the call, unless two such questions named the same id. There are two exceptions. A question about a call of an earlier step stops nothing once it is answered, when no user or assistant message was stored between the newest step and that answer; an answer after such a message comes too late. A question under an approval id that an earlier step asked first stops nothing either.
- An approved call that also has a question under its second id, its `result_id`, no longer runs, as with two questions under one id. The model reads that it is not clear which answer belongs to the call, or that it may have run where your application stored the step, and can call the tool again. The person then has to be asked again. 0.5.4 ran the call, unless two questions of the step named the same id.
- An approval no longer runs a call when its approval id can be the same number as that of another question, of the same step or an earlier one, and at least one of the two is written with a decimal point or an exponent, such as `5` and `5.0`. The model reads that it is not clear which answer belongs to the call, or that it may have run where your application stored the step, and can call the tool again.
- A result that your application stores under the second id of a call, its `result_id`, now counts for that call: the call does not run, and the model reads the result. 0.5.4 ran the call. Such a result never takes the place of what the tool of a call gave. When the ids of a result could mean two calls, of one step or of two, neither of them is started for its approval, and one without a result of its own reads that it may have run, or the refusal if a person refused it. If a call has two ids, give its result both.
- A stored denial now stops the call in the row of the step or behind it: in the list of a row of any type, or on the row itself beside an `approval_id`. The id can be the approval id or one of the ids of the call. A denial that stands neither in the list of a `tool_result` row nor on a `tool_approval_response` row itself stops all waiting calls of the step, also when it names one of them. A row with `approved` but no `approval_id` on the row itself is your application's own data and no denial, except in a `tool_approval_response` row and in a row of a type the harness does not know.
- An approved call whose stored start is damaged does not run again as long as the harness can still tell that the start is its own and which call it is about. The model then reads that it may have run. When the thread entry has lost its `harness` field or the start itself, or the ids or the step of the start no longer fit the call, the harness may not recognise the start, and the call can run again.
- An approved call does not run when a result is stored for it that cannot be read. The model reads that it may have run. 0.5.4 ran the call. A result with an empty call id, or none, stops an approved call too, unless this step has a call without an id, or an earlier one has such a call of the same tool. Where it can mean only one call, the model reads it. Give each result the id of its call. A result without a call id in a row of a type the harness does not know stops nothing, and neither does a result in a `system`, `tool_approval_request` or `tool_approval_response` row: store results in a `tool_result` row.
- If a reply holds more than one call without an id, those that need approval do not run and nobody is asked. The model reads that it can call the tool again in a reply of its own.
- A call that needs no approval and that a reply holds twice, with the same id, tool and arguments, runs once.
- The mode decides about each call right before it runs. If the mode was switched since the run began and no longer has the tool, or now asks for approval, the call does not run and the model is told. (In a session without a named agent, with `allow_legacy_tool_list_widening`, a tool you name in `send()` does not have to be in the mode. If the mode asks for approval, the call still needs it.) This holds in both directions. If the new mode asks nobody about a tool, the next call of it in the running run starts without asking a person, also when a person refused an earlier call like it. A call that was already asked about still needs its answer.
- A named agent keeps its own copy of its modes, made when the agent is first used. A later change to the configuration or to the application's other modes does not reach it. A tool that now needs approval keeps running without it there. Change such a mode with `modes.for_agent("support").replace(name, mode, owner, owner)`, where `owner` is the label the mode has now; that change counts from the next call.
- The offer policy is asked again right before each call. A call whose tool it no longer allows does not run, and the model is told. This holds for a wrapper class of your own that extends `AuthorizedTool` too, also one you register without an authorizer: its own `offer` policy, which was never asked before, is now asked right before each call. The offer and the call policy now see the session's mode of that moment.
- When your `call` policy raises an error, the run ends with that error and nothing is stored for the call. An approval the call had stays, and a later run can still start the call. This does not hold for a wrapper class of your own with its own `handle()`. Before, the model read the error's text as the result of a failed tool, and the approval was used up.
- A reply that holds a call without a tool name is refused with `tool_not_available`, or by prism-ai-core with a code of its own, before anything of it is stored or run. A call without an id, a name and arguments is left out.
- A reply that does not say which model made its tool calls, as when the provider switched models partway, is refused with `unreplayable_stored_content` before anything of it is stored or run.
- Tool calls made by a model that declined partway, before another model took over the reply, do not run and are not stored. 0.5.4 ran them.
- Nobody is asked about a call that is not clearly for your application to run, such as one with the id of a tool the provider runs itself. It does not run, and the model is told.
- A call without a stored result that may have run reads `Tool call has no stored result, it may have run`. The text was `Tool call was interrupted, it may have run`. It is also what the model reads for a call of a step your application recorded that the harness did not run and no person decided, unless a person was asked and the tool still needs approval, or the step repeats a call unchanged that was still waiting for a person. When a result is stored under an id that is the second id of the call or of another one, and could mean either, the call still reads `Tool call was interrupted, it may have run`.
- The results of one step can stand in another order in a request than before: first the stored ones, in the order they were stored, then the texts the harness makes for calls without one. A call that has started stands in the place of its start. In a step whose calls share an id, or where one has none, they stand in the order of the calls. Each stands under the id of its call.
- `ToolApprovalExpired` carries the digest of the call's own arguments. It used to be that of no arguments.
- The result of a failed subagent says whether calls it made may have run, and no longer holds the error message. The message is on the child's run and its `RunFailed` event.
- When a session store fails while a subagent runs, or a task source fails in `complete_task`, the model no longer reads the error's text. The app finds it on the `RunFailed` event (subagent) or in the log (`complete_task`).
- A run that is cancelled or out of time starts no approved call. The approval stays stored, and a later run can still start the call. If a call is still waiting then, a new message given to that run is not stored: send it again.
- BEHAVIOUR CHANGE: A run that was cancelled or is out of time starts no further tool call, also none that needs no approval. The model is told when the conversation goes on. Before, the remaining calls of that answer still ran. A call that has already started runs to its end. A subagent does not start then either.
- A run with a cost cap stops after a model call that failed, because the provider may have charged for it. Only a request the provider refused before it generated anything counts as free.
- `RunBudget` and a subagent's declared limits refuse a negative, non-finite or text value, and a step count that is not whole, with a ValueError. Before, a declared 2.5 steps counted as 2, and a declared cap written as text counted as no cap.
- A tool gets a copy of its arguments. What it changes in them is not stored.
- Each policy gets its own copy of a call's arguments. What a policy changes there no longer reaches the tool, which gets what the person approved or what the model gave. If your call policy corrected arguments, do that in the tool.
- A tool call whose arguments are nested several hundred levels deep does not run, because they cannot be copied; the model is told so. A call with a key that is not text inside a tuple does not run either.
- A subagent starts only when its task is text and not empty.
- The reason you cancel a run with is no longer repeated to a model. Your application still reads it from `stopped_because` and `cancel_reason`.
- The errors for a held session lock and for a stored payload that cannot be read no longer name the session.
- `FileSessionStore` now asks the system to flush all state it stores to disk before it goes on, so a write can take longer. If the file cannot be flushed, the write raises the system's error and the earlier state stays.

### Fixed

- Every request holds exactly one result for each tool call, directly after its step, under an id that no other call of the request has. A result your application recorded goes to the call with its id, tool and arguments. Where it could belong to more than one call, the model reads that the calls may have run, except in a step with two calls under one id or without an id, or with a call that has two approval questions: see Known limits.
- When two steps have a call with the same id and tool, a result your application stores under that id alone after the later one is sent with the earlier call only when it holds that call's arguments. Behind one more step with tool calls, it is sent with one of the two only when its arguments fit that call alone. A result that is sent with neither call stays in the thread.
- A tool call that a person refused before it started now shows the refusal to the model, also when a later step replaced it, if it is clear that the answer belongs to that call. When the call has an id of its own and one approval question, a result your application stores for it afterwards is kept in the thread but not sent for that call. If a later call has the same id and tool, that result can only count for a later call, and never takes the place of what a tool gave. A result with the call's id that was stored before the refusal is still the one the model reads, unless a later call already had the same id and tool: then it can only count for a later call, and never takes the place of what a tool gave.
- When the harness ran a call and your application then stores a result of its own for it, the model reads your application's result if it was stored before the next step with tool calls. This holds only for a result under the call's own id, or for one without an id when the call has none either. One stored after such a step is kept but not read. When an earlier call has the same id and tool, this is certain only if your result has the arguments of the call that ran and the earlier call had others. Otherwise the model can go on reading what the tool gave.
- If a step holds several calls without an id and your app records a result later, give the result the call's arguments. Without them it is stored, but the model doesn't read it.
- When a call, or the store between two calls, ends the run with an error, the results of the calls before it in the same reply are stored first. Your application gets that first error, also when storing them fails.
- An approval that is recorded while another approved call of the same step is still running now counts: its call can run in the same turn. 0.5.4 stored `No approval response provided` for it.
- When your application stored a result for one call of a step without the name of its tool, or with another tool's name, and a later step with tool calls was stored while another approved call of the first step ran, a call of the later step with the id of one of those two calls can now run on its own approval. The model reads the result of the call that ran at its own step. 0.5.4 did not run the call of the later step. Store each result with the id and the tool name of its call.
- An approval that was stored before the step with its question does not count, also when that step was stored while a call of the step before it was running. When a person then approves under the same id after the question, and no earlier step asked under that id, that approval is now recorded and counts. 0.5.4 did not record it.
- When a tool returns something that cannot be written as JSON, the run goes on. The model reads that the tool ran and that its result is not shown. 0.5.4 ended the run with an error.
- A cost your client reports that is not a finite number of zero or more counts as unknown.
- A tool may return a text, or fail with an error text, that holds half a character, such as a file name that is not valid UTF-8. The request could not be sent then, nor any later one of that conversation. The model now reads that the tool ran and that its result cannot be shown, also for such a text stored before this version. The stored text stays as it is.
- An entry of a stored thread that is not an object stays stored and is not sent to the model. `Thread.messages()` and `count()` include it as a row of the type `harness_unreadable`: skip such rows when you rebuild messages yourself, and do not delete the entry, because it may have been an answer to an approval question.

- A `FileSessionStore` lock left by a process that died no longer blocks its
  session for ever after the machine restarts. The lock is taken over when the
  machine's own records (the Windows System event log, or the systemd journal
  on Linux) show that its owner belonged to an earlier start of this machine.
  Locks written by earlier versions are recovered too.
- On Windows, a lock left by a dead process is recovered after the clock was
  corrected. Each correction moves the boot time that Windows reports, so the
  owner used to look like it came from another start and stayed held.
- A save that removes a dead owner's lock just as its wait runs out now takes the
  free lock instead of failing with `session_locked`.

### Added

- `lock_owner` on a `session_locked` `HarnessError`: `running` when a process
  with the owner's PID runs on this machine, `unproven` when the owner cannot be
  proved dead. The README says what to do about a lock that does not go away.

### Known limits

- A denial of an earlier question may not stop a later call that was approved on its own, even one with the same id, tool and arguments. `record_approval()` can store such a denial without an error. Deny the later call under its own approval id.
- When a subagent stops to wait for a person's yes, its outcome is `completed` and the parent's model is not told that a call waits. That call has not run. Calling the subagent again closes that question without an answer, unless the yes was already stored.
- If calls of two steps have the same id and your application records the result of the earlier call under that id only after the later step, that result counts for the later call: the later call does not run, even when it was approved, and the model can read the result as that call's own. Record each result directly after its step, or give every call its own id. When only the id is the same and the tools differ, a later call that has not run does not run either. The result is then sent with the earlier call, unless that call has run or was refused before, and the model reads that the later call may have run, or the refusal if a person refused it. No error says so when the approval was already stored.
- Where your application stored a result for one call of a step without the name of its tool, or with another tool's name, and 0.5.4 stored the result of another call of that step behind a later step with tool calls, that conversation stays as it is: the model reads that the call may have run, although it did, and a call of the later step with the id of one of the two calls does not run, even when a person approves it. `record_approval()` refuses an approval given after the update with `approval_not_pending`, and the model can read the result of the first step at that call. If the call of the later step is still needed, let the model call the tool again.
- If your application records a step of its own without a question to a person, and a call in it needs approval and has no result yet, the turn right after it offers the model no tools. If that turn is an empty send and it fails, the next turn offers none either, until one has succeeded. Send the message again after that.
- When harness 0.5.3 or older stored a step and your application later adds a question in a row of its own about a call that needed no approval, an approval of that question can run the call again: check first whether its tool ran, and if it did, deny the approval.
- When a stored step holds two calls under one id or without an id, or a call with two approval questions, and your application later stores a result under that id, the model can read that result at the wrong one of the two calls, also at one a person refused. If a person refused the first of a call's two questions, the model can also read that refusal instead of the result. Give every call its own id.
- When calls of a stored step share an id, when an approval id is used for two questions, or when a call has two approval questions, the model can read that a call was refused although your application stored a result for it. What the model reads for such a call can also change from one turn to the next. Both can happen to a call without an id as well. Give every call its own id and every question its own approval id.
- When the harness ran a call without an id and another call of the same tool did not run, a result your application stores for that other call without an id and without arguments is read at the call that ran, in the place of what its tool gave. Give every call its own id, and store each result with the id and the arguments of its call.
- When your application stores a result for a call while the harness runs it, and that result is exactly what the tool gives, a different result your application stores after a later step with tool calls is read in its place. Store no result for a call while the harness runs it.
- When the text a tool gives starts like a text the harness stores for a call that has no result, such as `Not run: ` or `Tool call was not run because `, a result your application stores for that call after a later step with tool calls is read in its place. Let the texts of your tools start in another way.
- When 0.5.4 stored a step with two calls that share an id and a tool, and the tool changed its arguments so that each stored result holds exactly the arguments of the other call, the model reads the two results swapped. Start a new conversation if the model has to rely on them.
- When your application stores two different results for one call and neither has the call's arguments, the model reads neither of them. It reads that the call may have run, or what the tool gave if the harness ran the call. Store one result, with the arguments of its call.
- When your application stores a result under the id of a call and it is not clear that the result belongs to that call, the model can read that the call may have run, also where it read before that the call did not run. Store each result with the id, the tool name and the arguments of its call.
- A result your application stores for a call that needs no approval does not stop that call when the harness has not started it yet, for example while an earlier call of the same reply runs.
- When another run of the harness stores the result of a tool call behind a step that waits for approval, a user or assistant message without tool calls that this run stores after it does not stop the step's approved calls, for example when a person sends a message while an earlier run of the same chat is still working. To stop a call for certain, record a denial for it.
- In a step whose calls share an id, or where one has none, store a result with the id and the tool name of its call. Otherwise the model does not read it at that call, and can read that the call did not run.
- When an approved call does not run, no event names the approval. The reason is usually stored as the call's result in the thread; read it with `session.thread().messages()`. When your application recorded a result for the call, that result stands, and nothing else says that the call did not run. For steps stored by 0.5.3 or older, and for steps your application recorded, nothing may be stored.
- When a run is interrupted, for example with Ctrl+C, while a later call of the same reply runs, the results of that reply's earlier calls are not stored. The model then reads that those calls may have run; they are not run again.
- A capability taken away during a run does not take away the tools that run already has: a tool built from it when the run started keeps what it read then until that run ends or stops for an approval. To stop its calls too, check the capability in the `offer` or `call` policy; both are asked again right before each call.
- An owner that may be alive is still not taken over: one from another machine
  or container, one the records do not show, and one whose record cannot be read
  all stay held. After a restart, a lock therefore also stays held on macOS, in
  every container and WSL2 distribution, in a systemd service with
  `ProtectKernelTunables=yes`, and for a Linux user who cannot read the system
  journal. On any Linux machine it also stays held while another process uses
  the owner's old PID, most likely for services started at boot. These locks
  stayed held before this release too.
  One setup is not supported, because a live owner can be taken for a dead one
  there: a folder shared between a machine and a copy of it made while it ran or
  was hibernated (a clone, a snapshot or a restored backup).
- `FileSessionStore` asks the system to force the record that an approved call has
  started to disk before the tool runs. Windows does not promise this for the last
  step, the rename of the file, so after a power cut or a system crash the call can
  still run again. The same can happen on any system when flushing the folder fails,
  or when data is reported as written before it is, as macOS can do. A power cut was
  not tested on any system.
- An approval given after the conversation went on runs nothing. It is refused, or stored without effect while the call has no stored outcome.
- Store approval ids as text. Prism cannot always tell apart ids that are stored as numbers.
- Use a new approval id for each question. The harness cannot see a question that your application removed from the conversation, so an approval meant for it can count for a new question with the same id. When two steps ask under the same id, an approval given after the second question does not count for it: that call does not run, and `record_approval()` can return without an error.
- An approved call can read that its approval has expired and that it was not run, although it ran, in two cases: a worker of 0.5.3 or older on the same store started it and died before it stored the result, or your application ran the tool itself. Stop all old workers before the update, and store the result of every call your application ran itself.
- When your application stores a step itself and runs one of its calls, the harness does not know that the call ran, and an approval given after that can run it again. Store the result of each call your application runs before you ask for an approval.
- When your application stores a step with questions of its own while an approved call runs, and another call of the same reply gets its result or its answer in the meantime, the harness goes on to your step in the same `send()` and closes the questions nobody has answered yet. The model reads `No approval response provided`, the call does not run, and an approval given after that is refused with `approval_not_pending`. This is new in 0.5.5; 0.5.4 left the questions open. Store the step when the run has ended, or let the model ask for the call again and approve the new question.

### Not tested

- Recovery after a real restart was tested on one Linux system, a Debian 12
  virtual machine, with TypeScript and Python each taking the other's lock. A
  real Windows restart, hibernation, Fast Startup, LXC and macOS were never
  tested.

## 0.5.4

Security fixes on the 0.5 line. Each tool call is now decided only by its own approval, and every approval-gated call ends with exactly one recorded outcome.

BREAKING CHANGE: a security fix that fails closed. Approval-gated calls that could run before are now denied when their step repeats a call id, a request call id or an approval id. They are also denied when their paused step has been replaced by a later step with tool calls, or by a user or assistant message your application records while the approval is pending. A decision recorded for such a step runs nothing.

### Fixed

- If a resumed run's pending step holds two tool calls with the same call id (an empty id counts), none of the step's approval-gated calls run, whatever was decided. The same applies when two approval requests name the same call id, or share one approval id. Each of those calls gets its own result, `Tool call was not run because another call in this step has the same id`, and no later decision or resume runs it. When the ids in a step are distinct, each call is decided on its own approval, as before.
- Stored results are paired with the step's tool calls by position, never through a map keyed by the call id, whether their arguments were stored as a map or as a JSON string. Two identical calls in one step (same id, tool and arguments) each keep their own result. A result counts only for the calls of the step it was recorded after, never for another step's. A call that has its own result never gets a second outcome and never runs again, whatever arguments that result was stored with, and another call's result never ends it.
- When two calls of one step share an id, the history sent to the model keeps each call's own result; a later row replaces only the result of the same call (same id, tool name and arguments).
- The history sent to the model holds each of a step's results once, in the step's place, even when other rows were recorded between its result rows.
- Just before an approved call runs, the harness records one row naming it (`harness_started`, the same stored shape as the PHP reference and the TypeScript port), after reading the decision that stands for it again: a denial recorded since the resume began refuses the call. A started call with no result (the store failed after the tool ran, the process stopped, or the call is still running) is answered `Tool call was interrupted, it may have run` in the history sent to the model, and never runs again; a new approval is a new call. That answer is never stored: the call's own result, when it lands, is its one stored outcome.
- An empty send continues the turn's step count, so a run that ended out of steps stays out of steps, however many empty sends follow.
- Results and decisions are read from every tool result row recorded after the step, not only the first group of them. A call that already has a result never runs again on a later resume.
- A paused step is replaced when a later step with tool calls is recorded after it, or when the application records a user or assistant message on the thread while the approval is pending. Each of the replaced step's approval-gated calls that has no result gets `Tool call was not run because a later step replaced it`, once, and none of them runs. A decision recorded for a replaced step runs nothing.
- Every result row the harness writes for a step (ungated results, a failed step's refusals, a resolution) names the step it answers as `harness_answers_step: {"position": N}`, recorded only through the harness's own path, so a step with tool calls recorded while an approved call runs never takes that call's result, and the call that ran is never recorded as replaced. A mark on a row your application records is ignored. `ThreadMessage.harness` says whether the harness recorded a row.
- A user or assistant message replaces a paused step only when it is recorded outside the runs that own the step; the runtime's own answer after a resume never does.
- An approved call refused because its tool is not available to the run, or because it is not authorized, is no longer listed in the run's `tool_calls`.
- A deny is final. An approve recorded after a deny, or a decision repeated, records nothing. A deny recorded after an approve revokes it while the call has not started.
- The result rows the harness writes for a step are sent to the model right after that step, even when other rows were recorded between them.
- An assistant message your application records is sent with its provider-native content (`additional_content`) only when that content is the message's own: its tool items (Anthropic content blocks of a `*tool_use` type, OpenAI output items of a `*_call` type) are exactly the message's `tool_calls` by id and name, its text is the message's `content`, and it holds no reasoning item (an Anthropic `thinking` block or `thinking`, `thinking_signature` or `thinking_blocks` key, an OpenAI `reasoning` item) or other item that cannot be checked. Otherwise the message is sent as its text and tool calls, with no provider-native content. Its tool calls are always sent without a `reasoning_id` or `reasoning_summary`, which a client would send back as a reasoning item. Messages the harness records are sent unchanged.
- `send_structured` returns a `StructuredAgentResponse` with `structured` `None` when the run stops for an approval or runs out of steps, instead of failing with an `AssertionError`. Check `finish_reason` before reading `structured`.

### Upgrading

- A thread holding a paused step that was already replaced gets a one-time row on its first resume, answering each unanswered approval-gated call of that step with `Tool call was not run because a later step replaced it`. That row is sent to the model in the replaced step's place, so the step's calls are answered.
- If your application records user or assistant messages while an approval is pending, record the decisions and resume first.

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
