# Changelog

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
