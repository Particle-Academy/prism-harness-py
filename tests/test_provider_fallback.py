"""G-391.6 B: sequential provider fallback.

Every row enters where a host enters (``runtime.send`` / ``send_structured``)
and is checked at the client seam, where a provider would see it: a scripted
fake client that answers per model. No live HTTP. Mirrors the PHP reference's
tests/ProviderFallbackTest.php (a Python client is the host's own, so "the
wire" here is the LlmRequest the client receives).
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable
from typing import Any

import pytest

from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    HarnessError,
    HarnessEvent,
    HarnessEvents,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    MemorySessionStore,
    ModeRegistry,
    Participant,
    PrismHarness,
    RunBudget,
    RunContext,
    Session,
    ToolRegistry,
    record_approval,
    subagent_from_config,
)
from prism_harness.events import RunFallbackSkipped, RunFellBack
from prism_harness.fallback import (
    ANSWERED_BY,
    FallbackBinding,
    LimitWindows,
    ProviderUnavailable,
    RateLimit,
    classify,
)

PRICE = {"inputPerMTok": 1.0, "outputPerMTok": 2.0}
PRICING = {
    "anthropic": {"claude-a": PRICE},
    "openai": {"gpt-a": PRICE, "gpt-b": PRICE},
}


class Wire:
    """The fake provider: scripted replies per model, every request kept."""

    def __init__(self) -> None:
        self.replies: dict[str, list[Callable[[LlmRequest], LlmResponse]]] = {}
        self.sent: list[LlmRequest] = []
        self.ran = 0

    def reply(self, model: str, answer: LlmResponse | BaseException) -> Wire:
        def give(_request: LlmRequest) -> LlmResponse:
            if isinstance(answer, BaseException):
                raise answer
            return answer

        self.replies.setdefault(model, []).append(give)
        return self

    def models(self) -> list[str]:
        return [request.model for request in self.sent]

    def __call__(self, request: LlmRequest) -> LlmResponse:
        self.sent.append(request)
        queue = self.replies.get(request.model, [])
        if not queue:
            raise AssertionError(f"no reply scripted for {request.model}")
        give = queue.pop(0) if len(queue) > 1 else queue[0]
        return give(request)


class Tick:
    def __init__(self, wire: Wire) -> None:
        self._wire = wire

    @property
    def name(self) -> str:
        return "tick"

    def handle(self, args: dict[str, Any]) -> Any:
        self._wire.ran += 1
        return "ticked"


def overloaded() -> ProviderUnavailable:
    return ProviderUnavailable(kind="overloaded", status=529)


def text(value: str, **content: Any) -> LlmResponse:
    return LlmResponse(text=value, finish_reason="stop", cost_usd=0.001, additional_content=content)


def tick_step(model: str) -> LlmResponse:
    """A step that calls tick, carrying the model's OWN content: a reasoning
    id and a thinking signature that only that binding may be sent back."""
    return LlmResponse(
        text="",
        finish_reason="tool_calls",
        cost_usd=0.001,
        tool_calls=[
            LlmToolCall(
                "call_1",
                "tick",
                {},
                result_id=f"fc_OWN_{model}",
                reasoning_id=f"rs_OWN_{model}",
                reasoning_summary=[f"ENC-OWN-{model}"],
            )
        ],
        additional_content={"thinking_signature": f"SIG-OWN-{model}"},
    )


def modes(fallback: object, **extra: Any) -> ModeRegistry:
    chat: dict[str, Any] = {
        "system_prompt": "Be brief.",
        "tools": ["tick"],
        "max_steps": 6,
        "fallback": fallback,
        "provider_options": {"thinking": {"budget": 1024}},
        **extra,
    }
    return ModeRegistry({"default": "chat", "modes": {"chat": chat}})


def a_session(provider: str = "anthropic", model: str = "claude-a") -> Session:
    directory = tempfile.mkdtemp(prefix="prism-harness-fallback-")
    harness = PrismHarness(
        drivers={"memory": MemorySessionStore, "files": lambda: FileSessionStore(directory)},
        stores={"ephemeral": "memory", "durable": "files"},
    )
    session = harness.for_(Participant("User", 1)).session("support")
    session.using_mode("chat").using_provider(provider).using_model(model)
    return session


def a_runtime(
    wire: Wire,
    fallback: list[Any],
    events: HarnessEvents | None = None,
    windows: LimitWindows | None = None,
    waits: list[int] | None = None,
    pricing: dict[str, Any] | None = None,
    **config: Any,
) -> AgentRuntime:
    return AgentRuntime(
        client=wire,
        modes=modes(fallback, **config.pop("mode", {})),
        tools=ToolRegistry().register(Tick(wire)),
        events=events,
        config={"pricing": PRICING if pricing is None else pricing, **config},  # type: ignore[arg-type]
        limit_windows=windows or LimitWindows(),
        fallback_timer=(waits.append if waits is not None else (lambda _ms: None)),
    )


def recorded(events: HarnessEvents) -> list[HarnessEvent]:
    seen: list[HarnessEvent] = []
    events.listen(seen.append)
    return seen


SECONDARY = [{"provider": "openai", "model": "gpt-a"}]


def test_falls_back_on_a_529_to_the_listed_secondary() -> None:
    wire = Wire().reply("claude-a", overloaded()).reply("gpt-a", text("from the secondary"))
    events = HarnessEvents()
    seen = recorded(events)
    session = a_session()
    context = RunContext.root("r", RunBudget(6, max_cost_usd=1.0))

    response = a_runtime(wire, SECONDARY, events).send(session, "go", context=context)

    assert response.text == "from the secondary"
    assert wire.models() == ["claude-a", "gpt-a"]
    # Every attempt is a model step: a fallback never resets the count.
    assert context.ledger.steps == 2
    assert response.steps == 2
    fell = [event for event in seen if isinstance(event, RunFellBack)]
    assert len(fell) == 1
    wire_form = HarnessEvents.to_dict(fell[0])
    assert wire_form["type"] == "run.fell_back"
    assert wire_form["from"] == {"provider": "anthropic", "model": "claude-a", "account": None}
    assert wire_form["to"] == {"provider": "openai", "model": "gpt-a", "account": None}
    assert wire_form["reason"] == "overloaded"
    assert wire_form["primary_may_still_bill"] is False
    assert wire_form["cache_lost"] is True
    # The thread records which binding answered the step.
    assistant = [row for row in session.thread().rows() if row.get("type") == "assistant"]
    assert assistant[0]["additional_content"][ANSWERED_BY] == {
        "provider": "openai",
        "model": "gpt-a",
        "account": None,
    }


@pytest.mark.parametrize("status", [400, 401, 403, 404, 413, 422])
def test_never_falls_back_on_a_4xx(status: int) -> None:
    wire = Wire().reply("claude-a", ProviderUnavailable(status=status))
    events = HarnessEvents()
    seen = recorded(events)

    with pytest.raises(ProviderUnavailable):
        a_runtime(wire, SECONDARY, events).send(a_session(), "go")

    assert wire.models() == ["claude-a"]
    assert not [event for event in seen if isinstance(event, RunFellBack)]


class Refused(Exception):
    code = "response_refused"


class Status(Exception):
    def __init__(self, status: Any = None, status_code: Any = None) -> None:
        super().__init__("status")
        if status is not None:
            self.status = status
        if status_code is not None:
            self.status_code = status_code


def _wrapped(outer: BaseException, inner: BaseException) -> BaseException:
    outer.__cause__ = inner
    return outer


def test_classifies_only_availability_failures() -> None:
    assert classify(ProviderUnavailable(kind="rate_limited", status=429)) == "rate_limited"
    assert classify(ProviderUnavailable(status=529)) == "overloaded"
    assert classify(ProviderUnavailable(status=503)) == "server_error"
    assert classify(ProviderUnavailable(status=400)) is None
    assert classify(ProviderUnavailable(kind="connection")) == "connection"
    # Duck typing: a host client's own error with a numeric status.
    assert classify(Status(status=503)) == "server_error"
    assert classify(Status(status_code=429)) == "rate_limited"
    assert classify(Status(status=True)) is None
    assert classify(Status(status="503")) is None
    assert classify(ConnectionRefusedError("refused")) == "connection"
    # A refusal, wrapped around a 5xx or wrapping one, is still a refusal.
    assert classify(Refused("no")) is None
    assert classify(_wrapped(ProviderUnavailable(status=503), Refused("no"))) is None
    assert classify(_wrapped(RuntimeError("w"), Refused("no"))) is None
    # The harness's own refusals: cancel, budget, deadline (G-430 composes).
    assert classify(HarnessError("run_not_permitted", "cancelled")) is None
    assert classify(HarnessError("budget_unpriced", "x")) is None
    assert classify(HarnessError("step_deadline_exceeded", "x")) is None
    assert (
        classify(_wrapped(RuntimeError("s"), HarnessError("step_deadline_exceeded", "x"))) is None
    )
    # A transport timeout: the call may have billed.
    assert classify(TimeoutError("read")) is None
    assert classify(ConnectionError("cURL error 28: Operation timed out")) is None
    assert classify(ProviderUnavailable("Read timed out", kind="connection")) is None
    assert classify(_wrapped(RuntimeError("step"), ConnectionError("timed out"))) is None
    assert classify(RuntimeError("plain")) is None
    # "stalled" is reserved for G-391.5: nothing produces it yet.
    with pytest.raises(ValueError):
        ProviderUnavailable(kind="stalled")


def test_never_calls_a_provider_the_host_did_not_list() -> None:
    wire = Wire().reply("claude-a", overloaded()).reply("gpt-c", text("must not answer"))
    context = RunContext.root("r", RunBudget(6)).with_fallback(
        [{"provider": "openai", "model": "gpt-c"}]
    )

    with pytest.raises(ProviderUnavailable):
        a_runtime(wire, SECONDARY).send(a_session(), "go", context=context)

    assert wire.models() == ["claude-a"]


def test_a_run_list_narrows_but_keeps_mode_order() -> None:
    wire = Wire().reply("claude-a", overloaded()).reply("gpt-b", text("b"))
    context = RunContext.root("r", RunBudget(6)).with_fallback(
        [{"provider": "openai", "model": "gpt-b"}]
    )
    fallback = [{"provider": "openai", "model": "gpt-a"}, {"provider": "openai", "model": "gpt-b"}]

    assert a_runtime(wire, fallback).send(a_session(), "go", context=context).text == "b"
    assert wire.models() == ["claude-a", "gpt-b"]


def test_an_empty_run_list_turns_fallback_off() -> None:
    wire = Wire().reply("claude-a", overloaded())
    context = RunContext.root("r", RunBudget(6)).with_fallback([])

    with pytest.raises(ProviderUnavailable):
        a_runtime(wire, SECONDARY).send(a_session(), "go", context=context)

    assert wire.models() == ["claude-a"]


@pytest.mark.parametrize(
    "entry",
    [
        {"provider": "openai ", "model": "gpt-a"},
        {"provider": "open\u200bai", "model": "gpt-a"},
        {"provider": "OpenAI\n", "model": "gpt-a"},
        {"provider": "openai", "model": "gpt-a", "api_key": "x"},
        {"provider": "openai", "model": "gpt-a", "account": 7},
        {"provider": "openai"},
        {"provider": "ｏpenai", "model": "gpt-a"},
        {"provider": "-openai", "model": "gpt-a"},
        {"provider": "o" * 129, "model": "gpt-a"},
        "openai",
        ["openai", "gpt-a"],
        None,
    ],
)
def test_refuses_a_near_miss_binding_rather_than_normalising_it(entry: Any) -> None:
    with pytest.raises(ValueError, match="fallback"):
        RunContext.root("r", RunBudget(6)).with_fallback([entry])


def test_refuses_a_malformed_mode_list_at_resolution() -> None:
    for declared in (
        [{"provider": "openai"}],
        {"provider": "openai", "model": "gpt-a"},
        [{"provider": "openai", "model": "gpt-a"}] * 2,
        [{"provider": "openai", "model": f"gpt-{n}"} for n in range(9)],
    ):
        with pytest.raises(ValueError, match="fallback"):
            modes(declared).resolve("chat")


def test_ships_with_no_fallback_and_the_documented_defaults() -> None:
    mode = ModeRegistry({"modes": {"chat": {"system_prompt": ""}}}).resolve("chat")
    assert mode.fallback == ()
    runtime = AgentRuntime(client=Wire(), modes=modes([]), tools=ToolRegistry())
    assert runtime.step_retries(a_session()) == 2
    assert runtime.fallback_backoff_ms(a_session()) == 0


@pytest.mark.parametrize("key", ["step_retries", "fallback_backoff_ms"])
@pytest.mark.parametrize("value", [-1, True, 1.5, "2", None])
def test_refuses_malformed_retry_config(key: str, value: Any) -> None:
    with pytest.raises(ValueError, match=key):
        AgentRuntime(client=Wire(), modes=modes([]), tools=ToolRegistry(), config={key: value})  # type: ignore[arg-type]


@pytest.mark.parametrize("capped", [True, False])
@pytest.mark.parametrize(
    "pricing",
    [
        {**PRICING, "openai": {}},
        {**PRICING, "openai": {"gpt-a": {"inputPerMTok": 1.0}}},
        {**PRICING, "openai": {"gpt-a": {"inputPerMTok": -1, "outputPerMTok": 1}}},
        {**PRICING, "openai": {"gpt-a": {"inputPerMTok": float("nan"), "outputPerMTok": 1}}},
        {**PRICING, "openai": {"gpt-a": {"inputPerMTok": True, "outputPerMTok": 1}}},
        {**PRICING, "anthropic": {}},
    ],
)
def test_refuses_an_unpriced_binding_at_start_with_no_call(
    capped: bool, pricing: dict[str, Any]
) -> None:
    wire = Wire().reply("claude-a", text("must not be asked"))
    budget = RunBudget(6, max_cost_usd=1.0 if capped else None)

    with pytest.raises(HarnessError) as raised:
        a_runtime(wire, SECONDARY, pricing=pricing).send(
            a_session(), "go", context=RunContext.root("r", budget)
        )

    assert raised.value.code == "budget_unpriced"
    assert "prices" in str(raised.value)
    assert wire.sent == []


def test_an_unpriced_mode_without_a_chain_is_not_checked() -> None:
    wire = Wire().reply("claude-a", text("fine"))
    assert a_runtime(wire, [], pricing={}).send(a_session(), "go").text == "fine"


def test_skips_a_binding_that_would_need_a_provider_file_re_uploaded() -> None:
    wire = Wire().reply("claude-a", overloaded()).reply("gpt-a", text("must not answer"))
    events = HarnessEvents()
    seen = recorded(events)
    document = {"kind": "document", "file_id": "file_anthropic_1", "mime_type": "application/pdf"}

    with pytest.raises(ProviderUnavailable):
        a_runtime(wire, SECONDARY, events).send(
            a_session(), "read it", additional_content=[document]
        )

    assert wire.models() == ["claude-a"]
    skipped = [event for event in seen if isinstance(event, RunFallbackSkipped)]
    assert [HarnessEvents.to_dict(event)["reason"] for event in skipped] == ["non_portable_content"]
    assert skipped[0].binding == {"provider": "openai", "model": "gpt-a", "account": None}
    assert not [event for event in seen if isinstance(event, RunFellBack)]


def test_a_file_id_does_not_stop_a_same_provider_binding() -> None:
    wire = Wire().reply("gpt-a", overloaded()).reply("gpt-b", text("same provider"))
    document = {"kind": "document", "file_id": "file_openai_1", "mime_type": "application/pdf"}
    fallback = [{"provider": "openai", "model": "gpt-b"}]

    response = a_runtime(wire, fallback).send(
        a_session("openai", "gpt-a"), "read it", additional_content=[document]
    )

    assert response.text == "same provider"


def test_sends_each_binding_only_its_own_provider_options() -> None:
    """Credential isolation at the seam: the request names the binding and
    nothing of another provider's; the primary's provider_options (which a
    host may use for per-provider settings) never reach another provider."""
    wire = Wire().reply("claude-a", overloaded()).reply("gpt-a", text("ok"))

    a_runtime(wire, SECONDARY).send(a_session(), "go")

    primary, secondary = wire.sent
    assert (primary.provider, primary.model) == ("anthropic", "claude-a")
    assert primary.provider_options == {"thinking": {"budget": 1024}}
    assert (secondary.provider, secondary.model) == ("openai", "gpt-a")
    assert secondary.provider_options == {}
    assert "anthropic" not in json.dumps(secondary.messages)


def test_a_same_provider_binding_keeps_the_mode_options() -> None:
    wire = Wire().reply("gpt-a", overloaded()).reply("gpt-b", text("ok"))

    a_runtime(wire, [{"provider": "openai", "model": "gpt-b"}]).send(
        a_session("openai", "gpt-a"), "go"
    )

    assert wire.sent[1].provider_options == {"thinking": {"budget": 1024}}


def test_passes_over_an_exhausted_window_and_treats_an_unread_one_as_unknown() -> None:
    now = {"t": 1_000_000}
    windows = LimitWindows(lambda: now["t"])
    wire = Wire().reply("claude-a", overloaded()).reply("gpt-b", text("from b"))
    events = HarnessEvents()
    seen = recorded(events)
    fallback = [
        {"provider": "openai", "model": "gpt-a", "account": "team-a"},
        {"provider": "openai", "model": "gpt-b", "account": "team-b"},
    ]
    # team-a: one roomy window and one empty one; the tightest decides.
    windows.observe(
        FallbackBinding("openai", "gpt-a", "team-a"),
        [RateLimit("requests", 100, 90, 1_000_060), RateLimit("tokens", 1000, 0, 1_000_060)],
    )

    assert windows.state(FallbackBinding("openai", "gpt-b", "team-b")) == "unknown"
    response = a_runtime(wire, fallback, events, windows).send(a_session(), "go")
    assert response.text == "from b"
    assert wire.models() == ["claude-a", "gpt-b"]
    skipped = [event for event in seen if isinstance(event, RunFallbackSkipped)]
    assert [(event.reason, event.binding["account"]) for event in skipped] == [
        ("limit_exhausted", "team-a")
    ]
    # Once the window resets it is unknown again, never still full.
    now["t"] = 1_000_061
    assert windows.state(FallbackBinding("openai", "gpt-a", "team-a")) == "unknown"


def test_a_429_marks_the_binding_full_until_its_retry_after() -> None:
    now = {"t": 500}
    windows = LimitWindows(lambda: now["t"])
    binding = FallbackBinding("openai", "gpt-a")
    windows.observe(binding, [], limited=True, retry_after=30)
    assert windows.state(binding) == "exhausted"
    now["t"] = 530
    assert windows.state(binding) == "unknown"
    # No retry-after: a minute.
    windows.observe(binding, [], limited=True)
    now["t"] = 589
    assert windows.state(binding) == "exhausted"
    now["t"] = 590
    assert windows.state(binding) == "unknown"


def test_a_429_from_the_primary_is_recorded_against_its_window() -> None:
    windows = LimitWindows(lambda: 100)
    wire = (
        Wire()
        .reply("claude-a", ProviderUnavailable(kind="rate_limited", status=429, retry_after=45))
        .reply("gpt-a", text("ok"))
    )

    a_runtime(wire, SECONDARY, windows=windows).send(a_session(), "go")

    assert windows.state(FallbackBinding("anthropic", "claude-a")) == "exhausted"


def test_reads_the_answering_bindings_limits() -> None:
    windows = LimitWindows(lambda: 100)
    answer = LlmResponse(
        text="ok",
        finish_reason="stop",
        cost_usd=0.0,
        rate_limits=[{"name": "requests", "limit": 10, "remaining": 0, "resets_at": 160}],
    )
    wire = Wire().reply("claude-a", answer)

    a_runtime(wire, SECONDARY, windows=windows).send(a_session(), "go")

    assert windows.state(FallbackBinding("anthropic", "claude-a")) == "exhausted"


def test_sends_a_fallback_binding_no_other_models_own_content_and_stores_the_original() -> None:
    wire = (
        Wire()
        .reply("gpt-a", tick_step("gpt-a"))
        .reply("gpt-a", ProviderUnavailable(status=500))
        .reply("gpt-b", text("done"))
    )
    session = a_session("openai", "gpt-a")

    a_runtime(wire, [{"provider": "openai", "model": "gpt-b"}]).send(session, "go")

    assert wire.models() == ["gpt-a", "gpt-a", "gpt-b"]
    assert wire.ran == 1
    own_retry, fallback = json.dumps(wire.sent[1].messages), json.dumps(wire.sent[2].messages)
    # Positive control: the primary's own retry carried its own content.
    assert "ENC-OWN-gpt-a" in own_retry
    assert "SIG-OWN-gpt-a" in own_retry
    # The fallback binding never sees it, but keeps the call and its result.
    assert "ENC-OWN-gpt-a" not in fallback
    assert "rs_OWN_gpt-a" not in fallback
    assert "SIG-OWN-gpt-a" not in fallback
    assert "call_1" in fallback
    assert "ticked" in fallback
    # The stored step is the original, its own content intact, recorded once.
    stored = [row for row in session.thread().rows() if row.get("type") == "assistant"]
    assert len(stored) == 2
    assert "ENC-OWN-gpt-a" in json.dumps(stored[0])
    assert "SIG-OWN-gpt-a" in json.dumps(stored[0])


def test_a_tool_that_ran_is_never_run_again_across_a_fallback() -> None:
    wire = (
        Wire()
        .reply("claude-a", tick_step("claude-a"))
        .reply("claude-a", overloaded())
        .reply("gpt-a", text("done"))
    )

    a_runtime(wire, SECONDARY).send(a_session(), "go")

    assert wire.ran == 1
    assert wire.models() == ["claude-a", "claude-a", "gpt-a"]
    assert "SIG-OWN-claude-a" not in json.dumps(wire.sent[2].messages)
    assert "ticked" in json.dumps(wire.sent[2].messages)


def test_the_run_stays_on_the_binding_that_answered() -> None:
    wire = (
        Wire()
        .reply("claude-a", overloaded())
        .reply("gpt-a", tick_step("gpt-a"))
        .reply("gpt-a", text("done"))
    )
    session = a_session()
    runtime = a_runtime(wire, SECONDARY)

    runtime.send(session, "go")
    assert wire.models() == ["claude-a", "gpt-a", "gpt-a"]
    # The answering binding's own content goes back to it unchanged.
    assert "ENC-OWN-gpt-a" in json.dumps(wire.sent[2].messages)

    # The next run starts on the primary again, and the primary is not sent
    # the secondary's own content.
    wire.reply("claude-a", text("primary again"))
    wire.replies["claude-a"] = [wire.replies["claude-a"][-1]]
    runtime.send(session, "again")
    assert wire.models()[-1] == "claude-a"
    assert "ENC-OWN-gpt-a" not in json.dumps(wire.sent[-1].messages)
    # R3 (F7 corrected): the call_id pairing is kept, never own content.
    assert "fc_OWN_gpt-a" in json.dumps(wire.sent[-1].messages)
    assert "ticked" in json.dumps(wire.sent[-1].messages)


def test_keeps_a_parked_approval_through_a_fallback() -> None:
    wire = Wire().reply("claude-a", overloaded()).reply("gpt-a", tick_step("gpt-a"))
    session = a_session()

    response = a_runtime(wire, SECONDARY, mode={"requires_approval": ["tick"]}).send(session, "go")

    assert response.finish_reason == "awaiting_approval"
    assert len(response.pending_approvals) == 1
    assert wire.ran == 0
    record_approval(session, response.pending_approvals[0].id, True)


def test_counts_every_attempt_against_the_step_budget() -> None:
    wire = Wire().reply("claude-a", overloaded()).reply("gpt-a", text("must not answer"))

    with pytest.raises(HarnessError) as raised:
        a_runtime(wire, SECONDARY).send(
            a_session(), "go", context=RunContext.root("r", RunBudget(1))
        )

    assert raised.value.code == "run_not_permitted"
    assert wire.models() == ["claude-a"]


def test_caps_a_step_at_one_call_plus_step_retries() -> None:
    wire = Wire().reply("claude-a", overloaded()).reply("gpt-a", overloaded())
    wire.reply("gpt-b", text("must not answer"))
    fallback = [{"provider": "openai", "model": "gpt-a"}, {"provider": "openai", "model": "gpt-b"}]

    with pytest.raises(ProviderUnavailable):
        a_runtime(wire, fallback, step_retries=1).send(a_session(), "go")

    assert wire.models() == ["claude-a", "gpt-a"]


def test_the_default_cap_allows_three_calls_and_rethrows_the_original() -> None:
    first = overloaded()
    wire = Wire().reply("claude-a", first).reply("gpt-a", overloaded())
    wire.reply("gpt-b", ProviderUnavailable(status=503))
    fallback = [{"provider": "openai", "model": "gpt-a"}, {"provider": "openai", "model": "gpt-b"}]

    with pytest.raises(ProviderUnavailable) as raised:
        a_runtime(wire, fallback).send(a_session(), "go")

    assert wire.models() == ["claude-a", "gpt-a", "gpt-b"]
    assert raised.value.status == 503


def test_waits_through_the_injected_timer_between_attempts() -> None:
    waits: list[int] = []
    wire = Wire().reply("claude-a", overloaded()).reply("gpt-a", text("ok"))

    a_runtime(wire, SECONDARY, waits=waits, fallback_backoff_ms=250).send(a_session(), "go")

    assert waits == [250]


def test_no_backoff_waits_nothing() -> None:
    waits: list[int] = []
    wire = Wire().reply("claude-a", overloaded()).reply("gpt-a", text("ok"))

    a_runtime(wire, SECONDARY, waits=waits).send(a_session(), "go")

    assert waits == []


def test_never_falls_back_after_a_cancel() -> None:
    context = RunContext.root("r", RunBudget(6))

    def cancelling(request: LlmRequest) -> LlmResponse:
        context.ledger.cancel("stop")
        raise overloaded()

    wire = Wire()
    wire.replies["claude-a"] = [cancelling]
    wire.reply("gpt-a", text("must not answer"))

    with pytest.raises(ProviderUnavailable):
        a_runtime(wire, SECONDARY).send(a_session(), "go", context=context)

    assert wire.models() == ["claude-a"]


def test_falls_back_in_a_structured_turn() -> None:
    wire = Wire().reply("claude-a", overloaded())
    wire.reply(
        "gpt-a",
        LlmResponse(
            text='{"ok":true}', finish_reason="stop", cost_usd=0.0, structured={"ok": True}
        ),
    )
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}

    response = a_runtime(wire, SECONDARY).send_structured(a_session(), "go", schema)

    assert response.structured == {"ok": True}
    assert wire.models() == ["claude-a", "gpt-a"]
    assert wire.sent[1].schema == schema


def test_changes_nothing_for_a_mode_with_no_fallback_list() -> None:
    wire = Wire().reply("claude-a", overloaded()).reply("claude-a", text("x"))
    events = HarnessEvents()
    seen = recorded(events)
    session = a_session()
    context = RunContext.root("r", RunBudget(6))

    with pytest.raises(ProviderUnavailable):
        a_runtime(wire, [], events).send(session, "go", context=context)

    assert wire.models() == ["claude-a"]
    assert not [event for event in seen if isinstance(event, (RunFellBack, RunFallbackSkipped))]
    # Unchanged step counting: a failed call with no fallback records no step.
    assert context.ledger.steps == 0

    wire.replies["claude-a"] = [lambda _request: text("plain")]
    a_runtime(wire, [], events).send(session, "again")
    assistant = [row for row in session.thread().rows() if row.get("type") == "assistant"]
    assert ANSWERED_BY not in assistant[-1]["additional_content"]


def test_a_child_run_does_not_inherit_the_narrowing() -> None:
    context = RunContext.root("r", RunBudget(6)).with_fallback([])
    assert context.fallback == ()
    assert context.with_fallback(None).fallback is None
    child = context.for_child(subagent_from_config("helper", {"mode": "chat"}), "parent")
    assert child.fallback is None


# -- independent review of G-391.6 (F4, F6, F7, F10) --------------------------------


class Boom:
    """A tool whose own failure reads like a provider's."""

    name = "boom"

    def handle(self, args: dict[str, Any]) -> Any:
        raise ProviderUnavailable(kind="connection")


def test_f4_a_tool_that_fails_like_a_provider_never_triggers_a_fallback() -> None:
    """F4 in this port: no tool runs during an attempt (the client returns,
    then the runtime runs the step's calls), and a tool's own failure is its
    result, never the attempt's. Pinned so that never changes silently."""
    boom_step = LlmResponse(
        text="",
        finish_reason="tool_calls",
        cost_usd=0.0,
        tool_calls=[LlmToolCall("call_b", "boom", {})],
    )
    wire = Wire().reply("claude-a", boom_step).reply("claude-a", text("after the tool"))
    wire.replies["gpt-a"] = []
    events = HarnessEvents()
    seen = recorded(events)
    runtime = AgentRuntime(
        client=wire,
        modes=modes(SECONDARY, tools=["tick", "boom"]),
        tools=ToolRegistry().register(Tick(wire)).register(Boom()),
        events=events,
        config={"pricing": PRICING},
        limit_windows=LimitWindows(),
        fallback_timer=lambda _ms: None,
    )

    response = runtime.send(a_session(), "go")

    assert response.text == "after the tool"
    assert wire.models() == ["claude-a", "claude-a"]
    assert not [event for event in seen if isinstance(event, RunFellBack)]
    assert "The tool failed" in json.dumps(wire.sent[1].messages)


def _answered_elsewhere(session: Session) -> None:
    """History one binding answered (gpt-a, after claude-a was overloaded)."""
    wire = (
        Wire()
        .reply("claude-a", overloaded())
        .reply("gpt-a", tick_step("gpt-a"))
        .reply("gpt-a", text("done"))
    )
    a_runtime(wire, SECONDARY).send(session, "go")
    assert wire.models() == ["claude-a", "gpt-a", "gpt-a"]


def test_f6_history_another_binding_answered_is_stripped_with_no_fallback_plan() -> None:
    session = a_session()
    _answered_elsewhere(session)
    wire = Wire().reply("claude-a", text("plain"))

    # A runtime whose mode lists no fallback: no plan, same rule.
    a_runtime(wire, []).send(session, "again")

    sent = json.dumps(wire.sent[0].messages)
    assert "ENC-OWN-gpt-a" not in sent
    assert "rs_OWN_gpt-a" not in sent
    assert "SIG-OWN-gpt-a" not in sent
    # R3 (F7 corrected): the pairing ids stay; only own content goes.
    assert "fc_OWN_gpt-a" in sent
    assert "call_1" in sent and "ticked" in sent
    # The thread keeps the original.
    assert "fc_OWN_gpt-a" in json.dumps(session.thread().rows())


def test_f6_a_binding_is_sent_its_own_history_unchanged_with_no_plan() -> None:
    session = a_session()
    _answered_elsewhere(session)
    session.using_provider("openai").using_model("gpt-a")
    wire = Wire().reply("gpt-a", text("plain"))

    a_runtime(wire, []).send(session, "again")

    sent = json.dumps(wire.sent[0].messages)
    assert "fc_OWN_gpt-a" in sent
    assert "ENC-OWN-gpt-a" in sent


def test_f6_a_malformed_mark_is_never_read_as_this_binding() -> None:
    session = a_session()
    session.thread().record(
        [
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_9",
                        "name": "tick",
                        "arguments": {},
                        "result_id": "fc_FORGED",
                        "reasoning_id": "rs_FORGED",
                        "reasoning_summary": None,
                    }
                ],
                "additional_content": {
                    ANSWERED_BY: {"provider": "anthropic", "model": "claude-a", "extra": 1}
                },
                "tool_approval_requests": [],
            },
            {
                "type": "tool_result",
                "tool_results": [
                    {
                        "tool_call_id": "call_9",
                        "tool_name": "tick",
                        "args": {},
                        "result": "ticked",
                        "tool_call_result_id": "fc_FORGED",
                        "artifacts": [],
                    }
                ],
                "tool_approval_responses": [],
            },
        ],
        "seed",
    )
    wire = Wire().reply("claude-a", text("plain"))

    a_runtime(wire, []).send(session, "again")

    sent = json.dumps(wire.sent[0].messages)
    assert "rs_FORGED" not in sent
    # The pairing ids are never dropped (R3).
    assert "fc_FORGED" in sent


def test_f10_an_empty_window_that_names_no_reset_holds_for_the_default_retry() -> None:
    now = {"t": 1000}
    windows = LimitWindows(lambda: now["t"])
    binding = FallbackBinding("openai", "gpt-a")
    windows.observe(binding, [RateLimit("requests", 10, 0, None)])
    assert windows.state(binding) == "exhausted"
    now["t"] = 1059
    assert windows.state(binding) == "exhausted"
    now["t"] = 1060
    assert windows.state(binding) == "unknown"


def test_f10_windows_are_keyed_by_the_providers_base_url_too() -> None:
    windows = LimitWindows(lambda: 100)
    full = Wire().reply("claude-a", ProviderUnavailable(kind="rate_limited", status=429))
    full.reply("gpt-a", text("ok"))
    tenant_a: dict[str, Any] = {"provider_urls": {"anthropic": "https://a.example/v1"}}
    a_runtime(full, SECONDARY, windows=windows, **tenant_a).send(a_session(), "go")

    events = HarnessEvents()
    seen = recorded(events)
    # claude-a is full at tenant A's endpoint; listed as a fallback from
    # gpt-a, it is skipped there and eligible at tenant B's.
    back = [{"provider": "anthropic", "model": "claude-a"}]
    wire = Wire().reply("gpt-a", overloaded()).reply("claude-a", text("from b"))
    other: dict[str, Any] = {"provider_urls": {"anthropic": "https://b.example/v1"}}
    response = a_runtime(wire, back, events, windows, **other).send(
        a_session("openai", "gpt-a"), "go"
    )
    assert response.text == "from b"
    assert not [event for event in seen if isinstance(event, RunFallbackSkipped)]

    again = Wire().reply("gpt-a", overloaded())
    with pytest.raises(ProviderUnavailable):
        a_runtime(again, back, events, windows, **tenant_a).send(a_session("openai", "gpt-a"), "go")
    skipped = [event for event in seen if isinstance(event, RunFallbackSkipped)]
    assert [event.reason for event in skipped] == ["limit_exhausted"]


def _pairing(messages: list[dict[str, Any]], call_id: str) -> tuple[object, object]:
    """The call's result id (its call_id on OpenAI's wire) on the
    function_call, and the one on its function_call_output."""
    call = next(
        entry
        for message in messages
        if message.get("type") == "assistant"
        for entry in message.get("tool_calls", [])
        if entry.get("id") == call_id
    )
    output = next(
        entry
        for message in messages
        if message.get("type") == "tool_result"
        for entry in message.get("tool_results", [])
        if entry.get("tool_call_id") == call_id
    )
    return call.get("result_id"), output.get("tool_call_result_id")


def test_r3_the_call_id_pairing_is_on_the_wire_for_the_call_and_its_output() -> None:
    wire = Wire().reply("gpt-a", tick_step("gpt-a")).reply("gpt-a", text("done"))
    session = a_session("openai", "gpt-a")

    a_runtime(wire, []).send(session, "go")

    assert _pairing(wire.sent[1].messages, "call_1") == ("fc_OWN_gpt-a", "fc_OWN_gpt-a")


def test_r3_a_fallback_hop_keeps_the_pairing_and_carries_no_own_content() -> None:
    """Recorded under gpt-a, replayed to claude-a after gpt-a fails: the
    call and its output keep their call_id; no reasoning, encrypted content
    or signature of gpt-a crosses."""
    wire = (
        Wire()
        .reply("gpt-a", tick_step("gpt-a"))
        .reply("gpt-a", ProviderUnavailable(status=503))
        .reply("claude-a", text("done"))
    )
    session = a_session("openai", "gpt-a")

    a_runtime(wire, [{"provider": "anthropic", "model": "claude-a"}]).send(session, "go")

    assert wire.models() == ["gpt-a", "gpt-a", "claude-a"]
    hop = wire.sent[2].messages
    assert _pairing(hop, "call_1") == ("fc_OWN_gpt-a", "fc_OWN_gpt-a")
    sent = json.dumps(hop)
    assert "rs_OWN_gpt-a" not in sent
    assert "ENC-OWN-gpt-a" not in sent
    assert "SIG-OWN-gpt-a" not in sent


def test_r8_the_backoff_is_capped_at_five_seconds() -> None:
    waits: list[int] = []
    wire = Wire().reply("claude-a", overloaded()).reply("gpt-a", text("ok"))

    a_runtime(wire, SECONDARY, waits=waits, fallback_backoff_ms=60_000).send(a_session(), "go")

    assert waits == [5000]


class Dispatching:
    """A host client that runs a tool itself inside the call (as a provider
    SDK's own tool loop would), then fails with a provider-mapped 429."""

    def __init__(self, wire: Wire) -> None:
        self.wire = wire

    def __call__(self, request: LlmRequest) -> LlmResponse:
        self.wire.sent.append(request)
        if request.model == "claude-a":
            request.tools[0].handle({})
            raise ProviderUnavailable(kind="rate_limited", status=429)
        return text("from the secondary")


def test_f5_a_tool_dispatched_inside_a_failed_attempt_blocks_any_fallback() -> None:
    """The harness counts every dispatch of an offered tool during an
    attempt: one that ran means no fallback, a provider-mapped 429 included.
    The secondary has its own account, so the 429's window cannot hide the
    rule."""
    wire = Wire()
    events = HarnessEvents()
    seen = recorded(events)
    runtime = AgentRuntime(
        client=Dispatching(wire),
        modes=modes([{"provider": "openai", "model": "gpt-a", "account": "own"}]),
        tools=ToolRegistry().register(Tick(wire)),
        events=events,
        config={"pricing": PRICING},
        limit_windows=LimitWindows(),
        fallback_timer=lambda _ms: None,
    )

    with pytest.raises(ProviderUnavailable):
        runtime.send(a_session(), "go")

    assert wire.ran == 1
    assert wire.models() == ["claude-a"]
    assert not [event for event in seen if isinstance(event, RunFellBack)]


def test_a_counted_tool_survives_a_client_that_copies_its_tools() -> None:
    import copy

    from prism_harness.fallback import CountedTool

    wire = Wire()
    counter = [0]
    counted = CountedTool(Tick(wire), counter)

    for clone in (copy.copy(counted), copy.deepcopy(counted)):
        assert clone.name == "tick"
    assert counted.handle({}) == "ticked"
    assert counter == [1]
