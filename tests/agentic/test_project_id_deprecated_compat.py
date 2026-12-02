"""0.11.x code that passes or reads per-span/per-trace project_id must keep working.

The project is resolved from the api_key, so project_id is deprecated
everywhere: on DisseqtTrace, DisseqtSpan and EnrichedSpan it is accepted,
ignored and warned about; on DisseqtAgenticClient it still works but warns.
"""

import warnings

import pytest

from disseqt_agentic_sdk.enums import SpanKind
from disseqt_agentic_sdk.models.span import EnrichedSpan
from disseqt_agentic_sdk.span import DisseqtSpan
from disseqt_agentic_sdk.trace import DisseqtTrace


def test_trace_accepts_project_id_with_deprecation_warning():
    with pytest.warns(DeprecationWarning, match="project_id argument is deprecated"):
        trace = DisseqtTrace(name="t", project_id="proj_456")
    assert trace.project_id == "proj_456"


def test_span_accepts_project_id_with_deprecation_warning():
    with pytest.warns(DeprecationWarning, match="project_id argument is deprecated"):
        span = DisseqtSpan(
            trace_id="a" * 32, name="s", kind=SpanKind.AGENT_EXEC, project_id="proj_456"
        )
    assert span.project_id == "proj_456"


def test_enriched_span_accepts_project_id_with_deprecation_warning():
    with pytest.warns(DeprecationWarning, match="project_id argument is deprecated"):
        span = EnrichedSpan(trace_id="a" * 32, span_id="b" * 16, project_id="proj_456")
    assert span.project_id == "proj_456"
    # Ignored: never put on the wire.
    assert "project_id" not in span.to_dict()


def test_positional_args_keep_their_0_11_2_order():
    # 0.11.2: DisseqtTrace(name, trace_id, org_id, project_id, user_id, ...)
    with pytest.warns(DeprecationWarning):
        trace = DisseqtTrace("t", None, "org", "proj", "user")
    assert trace.user_id == "user"
    # 0.11.2: DisseqtSpan(trace_id, name, kind, span_id, parent_span_id, project_id, user_id, ...)
    with pytest.warns(DeprecationWarning):
        span = DisseqtSpan("a" * 32, "s", SpanKind.AGENT_EXEC, None, None, "proj", "user")
    assert span.user_id == "user"


def test_no_warning_when_project_id_is_not_passed():
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        trace = DisseqtTrace(name="t")
        span = trace.start_span("s", SpanKind.AGENT_EXEC)
        span.end()
        trace.end()
        assert trace.project_id == ""
        assert span.project_id == ""


def test_client_project_id_warns_but_still_works():
    from disseqt_agentic_sdk import DisseqtAgenticClient

    with pytest.warns(DeprecationWarning, match="project_id argument is deprecated"):
        client = DisseqtAgenticClient(
            api_key="k", project_id="proj_456", application_id="app", service_name="svc"
        )
    try:
        assert client.project_id == "proj_456"
    finally:
        client.shutdown()


def test_client_without_project_id_does_not_warn():
    from disseqt_agentic_sdk import DisseqtAgenticClient

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        client = DisseqtAgenticClient(api_key="k", application_id="app", service_name="svc")
    client.shutdown()
