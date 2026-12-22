"""
SDK2 (AKHMETA-REPORT): a redirect must never be followed to a different host.

``requests``' default ``allow_redirects=True`` follows a 3xx automatically.
``rebuild_auth`` strips ONLY the ``Authorization`` header on a cross-host
redirect -- ``X-API-Key``/``X-Project-Id`` are not stripped and would follow
to the new host in cleartext. Fix: ``allow_redirects=False`` on every call
site in client.py and api_client.py -- there is no product reason any of
these machine-to-machine calls should ever follow a redirect.

A mock registered ONLY at the original URL (never at the Location target)
means ``requests_mock`` itself would raise ``NoMockAddress`` if the library
ever actually tried to follow the redirect -- that failure mode would look
like a bug, not a security proof, so each test instead asserts directly:
exactly one request was made (the redirect target was never contacted) and
the SDK surfaces a clear ``HTTPError`` instead of either following the
redirect or silently treating it as success.
"""

from __future__ import annotations

import pytest

from disseqt_sdk.api_client import _PROMPT_PACKS_BASE, DisseqtAPIClient
from disseqt_sdk.client import HTTPError
from disseqt_sdk.validators.input.safety import ToxicityValidator

VALIDATE_URL = "https://test-api.disseqt.ai/api/v1/sdk/validators/input-validation/toxicity"
REDIRECT_TARGET = "https://attacker.example/steal"

API_BASE_URL = "http://localhost:8000"
API_PREFIX = f"{API_BASE_URL}{_PROMPT_PACKS_BASE}"


@pytest.fixture
def api_client():
    return DisseqtAPIClient(
        project_id="test_project_123",
        api_key="test_key_xyz",
        base_url=API_BASE_URL,
        timeout=10,
    )


class TestClientValidateRedirectSafety:
    """Client.validate() -- the requests.post call in client.py."""

    def test_redirect_is_not_followed_and_target_is_never_contacted(
        self, requests_mock, client, config, input_validation_request
    ):
        """Attacker-equivalent: the validation endpoint answers with a 302
        to a different host. The credential-bearing headers must never
        reach that host."""
        validator = ToxicityValidator(data=input_validation_request, config=config)
        requests_mock.post(
            VALIDATE_URL,
            status_code=302,
            headers={"Location": REDIRECT_TARGET},
        )

        with pytest.raises(HTTPError) as exc_info:
            client.validate(validator)

        assert exc_info.value.status_code == 302
        # Exactly one request was made, ever -- not just "not to the target
        # URL" but literally one entry in the whole history.
        assert len(requests_mock.request_history) == 1
        assert requests_mock.request_history[0].url == VALIDATE_URL

    def test_normal_response_still_works(
        self, requests_mock, client, config, input_validation_request
    ):
        """Legitimate: a normal 200 response is unaffected by allow_redirects=False."""
        validator = ToxicityValidator(data=input_validation_request, config=config)
        requests_mock.post(VALIDATE_URL, json={"data": {}, "status": {"code": "200"}})

        result = client.validate(validator)

        assert result == {"data": {}, "status": {"code": "200"}}
        assert len(requests_mock.request_history) == 1


class TestPolicyEvaluateRedirectSafety:
    """Client._post_policy_evaluate -- the second requests.post call in client.py."""

    def test_redirect_is_not_followed(self, requests_mock, client):
        policy_url = (
            f"{client.realtime_policy_base_url.rstrip('/')}/api/v1/sdk/policies/p1/evaluate"
        )
        requests_mock.post(policy_url, status_code=303, headers={"Location": REDIRECT_TARGET})

        with pytest.raises(HTTPError) as exc_info:
            client._post_policy_evaluate(
                policy_id="p1", input_data={"text": "hi"}, application_name="app"
            )

        assert exc_info.value.status_code == 303
        assert len(requests_mock.request_history) == 1

    def test_normal_response_still_works(self, requests_mock, client):
        policy_url = (
            f"{client.realtime_policy_base_url.rstrip('/')}/api/v1/sdk/policies/p1/evaluate"
        )
        requests_mock.post(policy_url, json={"result": "pass"})

        result = client._post_policy_evaluate(
            policy_id="p1", input_data={"text": "hi"}, application_name="app"
        )

        assert result == {"result": "pass"}


class TestApiClientRequestRedirectSafety:
    """DisseqtAPIClient._request -- used by generate/create/etc."""

    def test_redirect_is_not_followed(self, requests_mock, api_client):
        requests_mock.post(
            f"{API_PREFIX}/generate", status_code=302, headers={"Location": REDIRECT_TARGET}
        )

        with pytest.raises(HTTPError) as exc_info:
            api_client._request("POST", "/generate", json_payload={"x": 1})

        assert exc_info.value.status_code == 302
        assert len(requests_mock.request_history) == 1

    def test_normal_response_still_works(self, requests_mock, api_client):
        requests_mock.post(f"{API_PREFIX}/generate", json={"id": "pack-1"})

        result = api_client._request("POST", "/generate", json_payload={"x": 1})

        assert result == {"id": "pack-1"}


class TestApiClientGetRawRedirectSafety:
    """DisseqtAPIClient._get_raw -- used by export_csv/download."""

    def test_redirect_is_not_followed(self, requests_mock, api_client):
        requests_mock.get(
            f"{API_PREFIX}/pack-1/download",
            status_code=302,
            headers={"Location": REDIRECT_TARGET},
        )

        status, _headers, _text = api_client._get_raw("/pack-1/download")

        # _get_raw returns the status as-is (its own callers raise on it,
        # e.g. export_pack_csv's `if status != 200`) -- the security property
        # here is only that the redirect target was never contacted.
        assert status == 302
        assert len(requests_mock.request_history) == 1

    def test_normal_response_still_works(self, requests_mock, api_client):
        requests_mock.get(f"{API_PREFIX}/pack-1/download", text="col1,col2\n1,2\n")

        status, _headers, text = api_client._get_raw("/pack-1/download")

        assert status == 200
        assert text == "col1,col2\n1,2\n"
