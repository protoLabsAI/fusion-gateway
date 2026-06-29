"""Unit tests — no live gateway needed; sub-calls are stubbed."""

from __future__ import annotations

import types

import pytest

from fusion_gateway import fusion_provider as fp


# ── config / recursion guard ─────────────────────────────────────────────────


def test_default_config_resolves():
    cfg = fp._resolve_config("self-moa")
    assert cfg.judge == "protolabs/smart"
    assert cfg.panel[0][1] == 3  # 3 samples


def test_unknown_config_raises():
    with pytest.raises(ValueError):
        fp._resolve_config("does-not-exist")


def test_recursion_guard_panel():
    bad = fp.FusionConfig(panel=[("protolabs/fusion", 2, 0.7)], judge="x")
    with pytest.raises(ValueError, match="recurse"):
        fp._assert_no_recursion(bad)


def test_recursion_guard_judge():
    bad = fp.FusionConfig(panel=[("ok", 2, 0.7)], judge="fusion")
    with pytest.raises(ValueError, match="recurse"):
        fp._assert_no_recursion(bad)


# ── helpers ──────────────────────────────────────────────────────────────────


def test_last_user_text_plain():
    msgs = [{"role": "user", "content": "hello"}]
    assert fp._last_user_text(msgs) == "hello"


def test_last_user_text_multimodal():
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": "data:..."}},
            ],
        }
    ]
    assert fp._last_user_text(msgs) == "describe"


def test_usage_sum():
    a = {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
    b = {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}
    assert fp._add_usage(a, b)["total_tokens"] == 33


def test_judge_block_includes_all_candidates():
    block = fp._judge_user_block("Q?", ["A1", "A2", "A3"])
    assert "Candidate 1" in block and "Candidate 3" in block
    assert "A2" in block


# ── end-to-end with a stubbed gateway client ─────────────────────────────────


class _FakeMessage:
    def __init__(self, content):
        self.content = content


class _FakeChoice:
    def __init__(self, content):
        self.message = _FakeMessage(content)


class _FakeUsage:
    prompt_tokens = 5
    completion_tokens = 7
    total_tokens = 12


class _FakeResp:
    def __init__(self, content):
        self.choices = [_FakeChoice(content)]
        self.usage = _FakeUsage()


class _FakeClient:
    """Records calls; panel returns distinct answers, judge returns synthesis."""

    def __init__(self):
        self.calls = []
        self.chat = types.SimpleNamespace(
            completions=types.SimpleNamespace(create=self._create)
        )

    async def _create(self, *, model, messages, temperature, **kw):
        self.calls.append({"model": model, "temperature": temperature})
        # judge call is the one with a system message containing "judge"
        is_judge = messages and messages[0].get("role") == "system"
        content = "FINAL SYNTHESIS" if is_judge else f"candidate from {model}"
        return _FakeResp(content)


@pytest.fixture
def fake_client(monkeypatch):
    client = _FakeClient()
    monkeypatch.setattr(fp, "AsyncOpenAI", lambda **kw: client)
    monkeypatch.setenv("FUSION_GATEWAY_KEY", "test-key")
    return client


async def test_run_fans_out_and_judges(fake_client):
    cfg = fp.CONFIGS["self-moa"]
    res = await fp.handler._run(cfg, [{"role": "user", "content": "hi"}], {})
    assert res.content == "FINAL SYNTHESIS"
    # 3 panel samples + 1 judge = 4 calls
    assert len(fake_client.calls) == 4
    # judge ran at temperature 0
    assert fake_client.calls[-1]["temperature"] == 0.0
    # usage accumulated across all sub-calls
    assert res.usage["total_tokens"] == 12 * 4


async def test_single_candidate_skips_judge(fake_client):
    cfg = fp.FusionConfig(panel=[("solo-model", 1, 0.7)], judge="solo-model")
    res = await fp.handler._run(cfg, [{"role": "user", "content": "hi"}], {})
    assert res.content == "candidate from solo-model"
    assert len(fake_client.calls) == 1  # no judge pass
