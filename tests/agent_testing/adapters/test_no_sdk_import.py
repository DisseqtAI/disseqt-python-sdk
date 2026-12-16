"""The package imports and runs with neither provider SDK installed."""

import subprocess
import sys
import textwrap

BLOCK_AND_IMPORT = textwrap.dedent("""
    import sys
    for name in ("openai", "anthropic", "httpx"):
        sys.modules[name] = None  # any import of it now raises ImportError
    import disseqt_agent_testing
    import disseqt_agent_testing.tokens
    import disseqt_agent_testing.harness.adapters.openai_chat
    import disseqt_agent_testing.harness.adapters.anthropic_messages
    import disseqt_agent_testing.runner.reconcile
    import disseqt_agent_testing.runner.retries
    from disseqt_agent_testing.harness.adapters.openai_chat import OpenAIChatAdapter
    from disseqt_agent_testing.harness.adapters.anthropic_messages import AnthropicMessagesAdapter
    print("imported without provider SDKs")
    """)


def test_package_and_adapters_import_without_provider_sdks() -> None:
    result = subprocess.run(
        [sys.executable, "-c", BLOCK_AND_IMPORT], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert "imported without provider SDKs" in result.stdout
