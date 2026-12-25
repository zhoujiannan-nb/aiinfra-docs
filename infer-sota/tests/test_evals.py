# -*- coding: utf-8 -*-
"""evals 评测框架单测：checks / 套件构建与打分 / client / runner / report / service / storage。

全部离线：不请求真实端点（client 用注入的 fake session，runner 用注入的 FakeChatClient），
套件单测用 tmp 目录下的小 fixture 或测试专用假套件，不联网、不读真实 config/data。
"""
import json
import os
import random
import re
import sqlite3
import threading
import time

import pytest
import requests

from collections import Counter

from evals import bench_data, checks, report, runner
from evals import suites as suites_mod
from evals.client import ChatClient, ChatResult, normalize_usage
from evals.service import (EvalService, mask_secret, normalize_endpoint,
                           public_endpoint, suite_catalog, tier_catalog)
from evals.suites import aime as aime_suite
from evals.suites import jsonschema_bench as jsb_suite
from evals.suites import longctx_agg as lca_suite
from evals.suites import supergpqa as sgpqa_suite

# =====================================================================
# checks：计数 / 约束 / JSON
# =====================================================================


def test_text_counters():
    assert checks.count_words("Hello world, it's 2024-01-02") == 4
    assert checks.count_words("") == 0
    assert checks.count_chars("你好 世界\n!") == 5
    assert checks.count_sentences("第一句。第二句！第三句？") == 3
    assert checks.count_sentences("Only one sentence") == 1
    assert checks.count_paragraphs("a\n\nb\n\nc") == 3
    assert checks.count_paragraphs("a\nb") == 1
    assert checks.count_paragraphs("") == 0
    assert checks.count_bullets("- a\n- b\n* c\n1. d") == 3
    assert checks.count_bullets("- a\n- b\n* c\n1. d", dash_only=False) == 4
    assert checks.count_bullets("no bullets here") == 0
    assert checks.count_cjk("abc 中文 123") == 2
    assert checks.count_ascii_letters("abc 中文 DEF") == 6


def test_has_word_and_count_word():
    assert checks.has_word("Hello world", "hello") is True
    assert checks.has_word("helloworld", "hello") is False
    assert checks.has_word("你好世界", "世界") is True
    assert checks.has_word("X-1 and x-1", "x-1") is True
    assert checks.has_word("anything", "") is True
    assert checks.count_word("a b a A", "a") == 3
    assert checks.count_word("aaa", "a") == 0          # ASCII 词按词边界
    assert checks.count_word("但是但是", "但是") == 2   # 非 ASCII 按子串
    assert checks.count_word("anything", "") == 0


@pytest.mark.parametrize("c,text,expect", [
    ({"type": "word_count", "exact": 3}, "one two three", True),
    ({"type": "word_count", "exact": 3}, "one two", False),
    ({"type": "word_count", "min": 2, "max": 4}, "one", False),
    ({"type": "char_count", "max": 5}, "你好 世界!", True),      # 不计空白 → 5
    ({"type": "char_count", "min": 6}, "你好 世界!", False),
    ({"type": "sentence_count", "exact": 3}, "第一句。第二句！第三句？", True),
    ({"type": "sentence_count", "max": 2}, "第一句。第二句！第三句？", False),
    ({"type": "paragraph_count", "exact": 3}, "a\n\nb\n\nc", True),
    ({"type": "paragraph_count", "exact": 2}, "a\nb\nc", False),
    ({"type": "bullets", "min": 3}, "- one\n- two\n- three", True),
    ({"type": "bullets", "exact": 2}, "- one\n- two\n- three", False),
    ({"type": "must_include", "words": ["foo", "世界"]}, "foo 你好世界", True),
    ({"type": "must_include", "words": ["foo", "世界"]}, "foo 你好", False),
    ({"type": "must_exclude", "words": ["bad"]}, "good answer", True),
    ({"type": "must_exclude", "words": ["bad"]}, "a bad answer", False),
    ({"type": "min_occurrences", "word": "apple", "count": 2}, "apple and Apple", True),
    ({"type": "min_occurrences", "word": "apple", "count": 2}, "apple only", False),
    ({"type": "exact_keyword_count", "word": "apple", "count": 1}, "an apple", True),
    ({"type": "exact_keyword_count", "word": "apple", "count": 1}, "apple apple", False),
    ({"type": "ordered_words", "words": ["first", "second", "third"]}, "first then second then third", True),
    ({"type": "ordered_words", "words": ["first", "second", "third"]}, "first third second", False),
    ({"type": "start_with", "text": "好的，"}, "好的，这是回答。", True),
    ({"type": "start_with", "text": "好的，"}, "这是回答。", False),
    ({"type": "end_with", "text": "以上。"}, "内容到此结束，以上。", True),
    ({"type": "end_with", "text": "以上。"}, "以上。后面还有", False),
    ({"type": "json_valid", "required_keys": ["a", "b"]}, '{"a": 1, "b": 2}', True),
    ({"type": "json_valid", "required_keys": ["a", "b"]}, '{"a": 1}', False),
    ({"type": "json_valid", "required_keys": []}, "[1, 2]", False),
    ({"type": "json_valid", "required_keys": []}, "not json", False),
    ({"type": "case", "value": "upper"}, "HELLO 123", True),
    ({"type": "case", "value": "upper"}, "Hello 123", False),
    ({"type": "case", "value": "upper"}, "12345", False),
    ({"type": "case", "value": "lower"}, "hello world", True),
    ({"type": "case", "value": "lower"}, "Hello world", False),
    ({"type": "no_chars", "chars": ["，", "；"]}, "你好世界、再见", True),
    ({"type": "no_chars", "chars": ["，", "；"]}, "你好，世界", False),
    ({"type": "forbidden_letter", "letter": "z"}, "The quick brown fox", True),
    ({"type": "forbidden_letter", "letter": "z"}, "a Zebra", False),
    ({"type": "language", "value": "zh"}, "这是中文回答，包含足够多的汉字。", True),
    ({"type": "language", "value": "zh"}, "This is an English answer only.", False),
    ({"type": "language", "value": "zh"}, "这是中文 This is English text", False),
    ({"type": "language", "value": "en"}, "This is an English answer.", True),
    ({"type": "language", "value": "en"}, "这是英文 This", False),
    ({"type": "language", "value": "en"}, "", False),
    ({"type": "wrapped", "start": "《", "end": "》", "word": "指南"}, "请阅读《安装指南》了解", True),
    ({"type": "wrapped", "start": "《", "end": "》", "word": "指南"}, "请阅读《说明书》了解", False),
    ({"type": "wrapped", "start": "《", "end": "》"}, "请阅读《安装手册》了解", True),
    ({"type": "wrapped", "start": "《", "end": "》"}, "请阅读 安装手册 了解", False),
])
def test_check_constraint(c, text, expect):
    ok, detail = checks.check_constraint(c, text)
    assert bool(ok) is expect, detail
    assert isinstance(detail, str) and detail


def test_language_en_accepts_short_numeric_replies():
    # 指令遵循的 filler “只回答数字” 回复 "63" / "42" 必须算合规英文回复
    for s in ("63", "42", "OK", "ok"):
        ok, detail = checks.check_constraint({"type": "language", "value": "en"}, s)
        assert ok is True, (s, detail)
    ok, _ = checks.check_constraint({"type": "language", "value": "en"}, "   ")
    assert ok is False


def test_unknown_constraint_fails():
    ok, detail = checks.check_constraint({"type": "no_such_type"}, "anything")
    assert ok is False and "未知约束" in detail


@pytest.mark.parametrize("c", [
    {"type": "word_count", "exact": 5},
    {"type": "char_count", "min": 10, "max": 20},
    {"type": "sentence_count", "min": 2, "max": 4},
    {"type": "paragraph_count", "exact": 2},
    {"type": "bullets", "min": 3},
    {"type": "must_include", "words": ["甲", "乙"]},
    {"type": "must_exclude", "words": ["丙"]},
    {"type": "min_occurrences", "word": "x", "count": 2},
    {"type": "exact_keyword_count", "word": "x", "count": 1},
    {"type": "ordered_words", "words": ["a", "b"]},
    {"type": "start_with", "text": "好的，"},
    {"type": "end_with", "text": "以上。"},
    {"type": "json_valid", "required_keys": ["a"]},
    {"type": "case", "value": "upper"},
    {"type": "no_chars", "chars": ["，"]},
    {"type": "forbidden_letter", "letter": "z"},
    {"type": "language", "value": "en"},
    {"type": "wrapped", "start": "《", "end": "》", "word": "指南"},
])
def test_describe_constraint_is_chinese_and_matches_checker(c):
    d = checks.describe_constraint(c)
    assert isinstance(d, str) and d
    assert "未知约束" not in d
    ok, _ = checks.check_constraint(c, "")
    assert isinstance(ok, bool)


def test_score_constraints_partial_and_strict():
    cs = [{"type": "must_include", "words": ["OK"]}, {"type": "char_count", "max": 5}]
    r = checks.score_constraints(cs, "OK")
    assert r["pass"] is True and r["score"] == 1.0 and r["passed"] == 2 and r["total"] == 2
    r = checks.score_constraints(cs, "NO")
    assert r["pass"] is False and r["score"] == 0.5 and r["passed"] == 1 and r["total"] == 2
    assert [c["name"] for c in r["checks"]] == ["must_include", "char_count"]


def test_extract_json_variants():
    assert checks.extract_json('{"a": 1}') == ({"a": 1}, None)
    obj, err = checks.extract_json('```json\n{"a": 1, "b": [1, 2]}\n```')
    assert err is None and obj == {"a": 1, "b": [1, 2]}
    obj, err = checks.extract_json('这是结果：\n{"a": {"b": 2}} \n以上。')
    assert err is None and obj == {"a": {"b": 2}}
    # 字符串里的括号 / 嵌套结构不能被括号配平截断
    obj, err = checks.extract_json('prefix {"a": "x}y", "b": [1, {"c": 2}]} suffix')
    assert err is None and obj == {"a": "x}y", "b": [1, {"c": 2}]}
    obj, err = checks.extract_json("结果 [1, 2, 3] 完")
    assert err is None and obj == [1, 2, 3]
    for bad in ("", "   "):
        obj, err = checks.extract_json(bad)
        assert obj is None and err == "empty response"
    for bad in ("not json at all", "prefix {broken} suffix", '{"a": 1'):
        obj, err = checks.extract_json(bad)
        assert obj is None and err, bad


SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer", "minimum": 0, "maximum": 150},
        "role": {"type": "string", "enum": ["admin", "user"]},
        "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3},
        "meta": {"type": "object", "properties": {"active": {"type": "boolean"}},
                 "required": ["active"], "additionalProperties": False},
    },
    "required": ["name", "age", "role", "tags"],
    "additionalProperties": False,
}
VALID_INSTANCE = {"name": "Alice", "age": 30, "role": "admin", "tags": ["a", "b"],
                  "meta": {"active": True}}


def _mut(**kw):
    d = json.loads(json.dumps(VALID_INSTANCE))
    d.update(kw)
    return d


@pytest.mark.parametrize("inst,ok", [
    (VALID_INSTANCE, True),
    ({"name": "A", "age": 0, "role": "user", "tags": ["x"]}, True),
    ({"age": 30, "role": "admin", "tags": ["a"]}, False),                     # 缺 required
    (_mut(age="30"), False),                                                  # 类型错
    (_mut(age=True), False),                                                  # bool 不算 integer
    (_mut(age=-1), False),                                                    # minimum
    (_mut(age=151), False),                                                   # maximum
    (_mut(role="root"), False),                                               # enum
    (_mut(tags=[]), False),                                                   # minItems
    (_mut(tags=["a", "b", "c", "d"]), False),                                 # maxItems
    (_mut(tags="a"), False),                                                  # 数组类型
    (_mut(tags=["a", 1]), False),                                             # items 类型
    (_mut(extra=1), False),                                                   # additionalProperties
    (_mut(meta={"active": "yes"}), False),
    (_mut(meta={}), False),
    (_mut(meta={"active": True, "x": 1}), False),
])
def test_validate_json_schema(inst, ok):
    got_ok, errs = checks.validate_json_schema(inst, SCHEMA)
    assert got_ok is ok, errs
    assert isinstance(errs, list)
    if not ok:
        assert errs
    # 兜底实现（无 jsonschema 依赖时）语义一致
    mini = checks._mini_validate(inst, SCHEMA, "$")
    assert (len(mini) == 0) is ok, mini


def test_get_path_and_value_equal():
    obj = {"a": {"b": [10, {"c": 20}]}, "empty": {}}
    assert checks.get_path(obj, "a.b.0") == 10
    assert checks.get_path(obj, "a.b.1.c") == 20
    assert checks.get_path(obj, "empty") == {}
    with pytest.raises(KeyError):
        checks.get_path(obj, "a.x")
    with pytest.raises(IndexError):
        checks.get_path(obj, "a.b.5")

    assert checks.value_equal(True, True) is True
    assert checks.value_equal(1, True) is False        # want bool 时要求 got 也是 bool
    assert checks.value_equal(128.0000001, 128) is True
    assert checks.value_equal(129, 128) is False
    assert checks.value_equal("128.0", 128) is True
    assert checks.value_equal("abc", 128) is False
    assert checks.value_equal("  x ", "x") is True
    assert checks.value_equal([1, 2], [1, 2]) is True
    assert checks.value_equal({"a": 1}, {"a": 1}) is True


# =====================================================================
# suites：注册表 / 各套件构建
# =====================================================================


def test_resolve_suites():
    ALL = ["supergpqa", "aime", "longctx_agg", "jsonschema_bench"]
    assert suites_mod.ALL_SUITES == ALL and len(suites_mod.ALL_SUITES) == 4
    assert set(suites_mod.MODULES) == set(ALL)
    for alias in ("open", "tier1", "layer1", "all"):
        assert suites_mod.SUITE_GROUPS[alias] == ALL
    assert "tier2" not in suites_mod.SUITE_GROUPS and "tier3" not in suites_mod.SUITE_GROUPS
    assert "agent" not in suites_mod.SUITE_GROUPS
    assert suites_mod.DEFAULT_SUITES == ALL
    # 默认（None / '' / []）= 全部 4 套件（172 题）
    assert suites_mod.resolve_suites(None) == ALL
    assert suites_mod.resolve_suites("") == ALL
    assert suites_mod.resolve_suites([]) == ALL
    assert suites_mod.resolve_suites("open") == ALL
    assert suites_mod.resolve_suites("tier1") == ALL
    assert suites_mod.resolve_suites("layer1") == ALL
    assert suites_mod.resolve_suites("all") == ALL
    assert suites_mod.resolve_suites("ALL") == ALL
    assert suites_mod.resolve_suites("supergpqa") == ["supergpqa"]
    assert suites_mod.resolve_suites("aime") == ["aime"]
    assert suites_mod.resolve_suites("longctx_agg") == ["longctx_agg"]
    assert suites_mod.resolve_suites("aime,jsonschema_bench") == ["aime", "jsonschema_bench"]
    assert suites_mod.resolve_suites(["aime", "aime", "longctx_agg"]) == ["aime", "longctx_agg"]
    assert suites_mod.resolve_suites("jsonschema_bench,open") == ["jsonschema_bench", "supergpqa", "aime", "longctx_agg"]
    # 旧套件名 / 旧分组名已移除 → 报错
    for bad in ("multi_if", "bfcl", "longbench_v2", "agent_tasks", "longctx_curve",
                "longctx_synth", "tier2", "tier3", "agent", "self", "nope", "aime,nope"):
        with pytest.raises(ValueError):
            suites_mod.resolve_suites(bad)
    # 单层元信息：1 项（open），spec 可直接喂给 resolve_suites
    from evals import TIER_META, SUITE_TIER
    assert len(TIER_META) == 1
    assert TIER_META[0]["spec"] == "open" and TIER_META[0]["tier"] == "tier1"
    assert TIER_META[0]["suites"] == ALL
    for t in TIER_META:
        assert suites_mod.resolve_suites(t["spec"]) == t["suites"]
    assert SUITE_TIER == {n: "tier1" for n in ALL}


def _check_map(score):
    return {c["name"]: c for c in score["checks"]}


# =====================================================================
# client：fake session 下的解析 / 重试 / 错误分类
# =====================================================================


class FakeResp:
    def __init__(self, status=200, payload=None, headers=None, text=""):
        self.status_code = status
        self._payload = payload
        self.headers = headers or {}
        self.text = text

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class FakeSession:
    def __init__(self, posts=None, gets=None):
        self.posts = list(posts or [])
        self.gets = list(gets or [])
        self.calls = []

    def post(self, url, headers=None, json=None, timeout=None):
        self.calls.append({"method": "POST", "url": url, "headers": headers,
                           "json": json, "timeout": timeout})
        r = self.posts.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    def get(self, url, headers=None, timeout=None):
        self.calls.append({"method": "GET", "url": url, "headers": headers,
                           "json": None, "timeout": timeout})
        r = self.gets.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def _ok_payload(content="hi", reasoning="think", tool_calls=None, finish="stop",
                usage=None, reasoning_content=None, include_reasoning=True):
    msg = {"role": "assistant", "content": content}
    if include_reasoning and reasoning is not None:
        msg["reasoning"] = reasoning
    if reasoning_content is not None:
        msg["reasoning_content"] = reasoning_content
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    if usage is None:
        usage = {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30,
                 "completion_tokens_details": {"reasoning_tokens": 7}}
    return {"id": "cmpl-1", "model": "m-served",
            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": usage}


def _client(sess, **kw):
    kw.setdefault("sleep", lambda s: None)
    return ChatClient("https://h/proxy/model/api", api_key="sk-test", model="m",
                      session_factory=lambda: sess, **kw)


def test_normalize_usage():
    assert normalize_usage(None) == {"prompt_tokens": 0, "completion_tokens": 0,
                                     "total_tokens": 0, "reasoning_tokens": 0}
    u = normalize_usage({"prompt_tokens": "5", "completion_tokens": 6, "total_tokens": 11,
                         "completion_tokens_details": {"reasoning_tokens": 4}})
    assert u == {"prompt_tokens": 5, "completion_tokens": 6, "total_tokens": 11,
                 "reasoning_tokens": 4}
    # 顶层 reasoning_tokens 兜底
    assert normalize_usage({"prompt_tokens": 1, "reasoning_tokens": 3})["reasoning_tokens"] == 3


def test_client_url_and_headers():
    c = ChatClient("https://h/proxy/model/api", api_key="sk-test", model="m")
    assert c.url("/chat/completions") == "https://h/proxy/model/api/v1/chat/completions"
    assert c.url("models") == "https://h/proxy/model/api/v1/models"
    assert ChatClient("https://h/v1/").url("/models") == "https://h/v1/models"
    assert ChatClient("https://h/").url("models") == "https://h/v1/models"
    assert c._headers() == {"Content-Type": "application/json",
                            "Authorization": "Bearer sk-test"}
    assert ChatClient("https://h")._headers() == {"Content-Type": "application/json"}


def test_client_chat_success_parses_reasoning_tool_calls_usage():
    calls = [{"id": "call_1", "type": "function",
              "function": {"name": "get_weather", "arguments": '{"city":"北京"}'}}]
    payload = _ok_payload(content="天气晴", reasoning="我先想一想", tool_calls=calls,
                          finish="tool_calls")
    sess = FakeSession(posts=[FakeResp(200, payload)])
    c = _client(sess)
    r = c.chat([{"role": "user", "content": "北京天气?"}], temperature=0.0, max_tokens=64,
               tools=[{"type": "function", "function": {"name": "get_weather"}}],
               tool_choice="auto", extra={"chat_template_kwargs": {"thinking": True},
                                          "temperature": 9.9})
    assert r.ok is True and r.status_code == 200
    assert r.content == "天气晴" and r.reasoning == "我先想一想"
    assert r.tool_calls == calls and r.finish_reason == "tool_calls"
    assert r.usage == {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30,
                       "reasoning_tokens": 7}
    assert r.attempts == 1 and r.error is None and r.error_type is None
    assert r.response_id == "cmpl-1" and r.model == "m-served"
    assert r.latency_s is not None and r.latency_s >= 0
    sent = sess.calls[0]
    assert sent["url"] == "https://h/proxy/model/api/v1/chat/completions"
    assert sent["headers"]["Authorization"] == "Bearer sk-test"
    body = sent["json"]
    assert body["model"] == "m" and body["messages"] == [{"role": "user", "content": "北京天气?"}]
    assert body["temperature"] == 0.0 and body["max_tokens"] == 64
    assert body["tool_choice"] == "auto" and len(body["tools"]) == 1
    # extra 里已存在的键不覆盖显式参数
    assert body["chat_template_kwargs"] == {"thinking": True}
    assert body["temperature"] == 0.0
    assert "response_format" not in body and "top_p" not in body and "seed" not in body


def test_client_chat_reasoning_content_fallback_and_content_variants():
    # reasoning_content 兜底
    sess = FakeSession(posts=[FakeResp(200, _ok_payload(
        reasoning_content="rc", include_reasoning=False))])
    r = _client(sess).chat([{"role": "user", "content": "x"}])
    assert r.ok is True and r.reasoning == "rc"

    # content 为多段数组
    payload = _ok_payload(content=None)
    payload["choices"][0]["message"]["content"] = [{"type": "text", "text": "ab"}, "cd"]
    sess = FakeSession(posts=[FakeResp(200, payload)])
    r = _client(sess).chat([{"role": "user", "content": "x"}])
    assert r.ok is True and r.content == "abcd"

    # content=None + tool_calls → content 归一为空串，reasoning 缺省为空串
    tc = [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]
    payload = _ok_payload(content=None, tool_calls=tc, include_reasoning=False)
    sess = FakeSession(posts=[FakeResp(200, payload)])
    r = _client(sess).chat([{"role": "user", "content": "x"}])
    assert r.ok is True and r.content == "" and r.reasoning == "" and r.tool_calls == tc

    # usage 缺失 → 全 0
    payload = _ok_payload()
    payload.pop("usage")
    sess = FakeSession(posts=[FakeResp(200, payload)])
    r = _client(sess).chat([{"role": "user", "content": "x"}])
    assert r.ok is True and r.usage == {"prompt_tokens": 0, "completion_tokens": 0,
                                        "total_tokens": 0, "reasoning_tokens": 0}


def test_client_retry_on_429_respects_retry_after():
    sleeps = []
    sess = FakeSession(posts=[
        FakeResp(429, {"error": {"message": "rate limited"}}, headers={"Retry-After": "2"}),
        FakeResp(200, _ok_payload()),
    ])
    c = ChatClient("https://h/api", api_key="k", model="m", max_retries=3,
                   sleep=sleeps.append, session_factory=lambda: sess)
    r = c.chat([{"role": "user", "content": "x"}])
    assert r.ok is True and r.attempts == 2 and r.content == "hi"
    assert sleeps == [2.0]
    assert len(sess.calls) == 2


def test_client_retry_exhausted_on_500():
    sleeps = []
    sess = FakeSession(posts=[FakeResp(500, {"error": {"message": "boom"}})] * 3)
    c = ChatClient("https://h/api", api_key="k", model="m", max_retries=2,
                   backoff_base=1.5, sleep=sleeps.append, session_factory=lambda: sess)
    r = c.chat([{"role": "user", "content": "x"}])
    assert r.ok is False and r.status_code == 500 and r.attempts == 3
    assert r.error_type == "http_error"
    assert r.error == "HTTP 500: boom"
    assert sleeps == [1.5, 3.0]
    assert len(sess.calls) == 3


def test_client_4xx_not_retried():
    for status, etype in ((400, "bad_request"), (401, "auth"), (403, "auth"),
                          (404, "not_found"), (422, "bad_request")):
        sleeps = []
        sess = FakeSession(posts=[FakeResp(status, {"error": {"message": "nope"}})])
        c = ChatClient("https://h/api", api_key="k", model="m", max_retries=3,
                       sleep=sleeps.append, session_factory=lambda: sess)
        r = c.chat([{"role": "user", "content": "x"}])
        assert r.ok is False and r.status_code == status and r.attempts == 1, status
        assert r.error_type == etype and r.error == "HTTP %d: nope" % status
        assert sleeps == [] and len(sess.calls) == 1


def test_client_network_error_retry_and_exhaust():
    sleeps = []
    sess = FakeSession(posts=[requests.ConnectionError("boom"), FakeResp(200, _ok_payload())])
    c = ChatClient("https://h/api", api_key="k", model="m", max_retries=2,
                   sleep=sleeps.append, session_factory=lambda: sess)
    r = c.chat([{"role": "user", "content": "x"}])
    assert r.ok is True and r.attempts == 2 and sleeps == [1.5]

    sleeps = []
    sess = FakeSession(posts=[requests.ConnectionError("boom"), requests.Timeout("slow")])
    c = ChatClient("https://h/api", api_key="k", model="m", max_retries=1,
                   sleep=sleeps.append, session_factory=lambda: sess)
    r = c.chat([{"role": "user", "content": "x"}])
    assert r.ok is False and r.error_type == "network" and r.attempts == 2
    assert r.status_code is None and "network error" in r.error and "slow" in r.error
    assert len(sleeps) == 1


def test_client_bad_json_and_bad_response():
    # 200 但响应不是 JSON → 重试
    sleeps = []
    sess = FakeSession(posts=[FakeResp(200, ValueError("not json")), FakeResp(200, _ok_payload())])
    c = ChatClient("https://h/api", api_key="k", model="m", max_retries=2,
                   sleep=sleeps.append, session_factory=lambda: sess)
    r = c.chat([{"role": "user", "content": "x"}])
    assert r.ok is True and r.attempts == 2

    sleeps = []
    sess = FakeSession(posts=[FakeResp(200, ValueError("not json"))] * 2)
    c = ChatClient("https://h/api", api_key="k", model="m", max_retries=1,
                   sleep=sleeps.append, session_factory=lambda: sess)
    r = c.chat([{"role": "user", "content": "x"}])
    assert r.ok is False and r.error_type == "bad_json" and r.attempts == 2

    # 200 但没有 choices → 不重试，bad_response
    sleeps = []
    sess = FakeSession(posts=[FakeResp(200, {"error": {"message": "oops"}})])
    c = ChatClient("https://h/api", api_key="k", model="m", max_retries=3,
                   sleep=sleeps.append, session_factory=lambda: sess)
    r = c.chat([{"role": "user", "content": "x"}])
    assert r.ok is False and r.error_type == "bad_response" and r.attempts == 1
    assert "oops" in r.error and sleeps == []


def test_client_list_models_and_ping():
    sess = FakeSession(gets=[FakeResp(200, {"data": [{"id": "m1"}, {"id": "m2"}, {"x": 1}]})])
    c = _client(sess)
    assert c.list_models() == ["m1", "m2"]
    call = sess.calls[0]
    assert call["method"] == "GET" and call["url"] == "https://h/proxy/model/api/v1/models"
    assert call["headers"]["Authorization"] == "Bearer sk-test"

    sess = FakeSession(gets=[FakeResp(500, {"error": {"message": "down"}})])
    with pytest.raises(RuntimeError) as ei:
        _client(sess).list_models()
    assert "HTTP 500" in str(ei.value) and "down" in str(ei.value)

    sess = FakeSession(gets=[FakeResp(200, ValueError("x"))])
    with pytest.raises(RuntimeError):
        _client(sess).list_models()

    sess = FakeSession(posts=[FakeResp(200, _ok_payload(content="收到"))])
    r = _client(sess).ping()
    assert r.ok is True
    body = sess.calls[0]["json"]
    assert body["max_tokens"] == 64 and body["temperature"] == 0
    assert body["messages"] == [{"role": "user", "content": "只回复两个字：收到"}]


# =====================================================================
# runner：execute_case / 端到端落库 / 指纹 / dry-run / 校准
# =====================================================================


def _chat_ok(content="ok", reasoning="r" * 5000, tool_calls=None, finish_reason="stop",
             usage=None, latency_s=0.05):
    if usage is None:
        usage = {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16,
                 "reasoning_tokens": 3}
    return ChatResult(ok=True, status_code=200, content=content, reasoning=reasoning,
                      tool_calls=tool_calls or [], finish_reason=finish_reason,
                      usage=dict(usage), latency_s=latency_s, error=None, error_type=None,
                      model="fake-model", response_id="resp-1", attempts=1)


def _chat_err(error="HTTP 500: boom", status_code=500, error_type="http_error", attempts=3):
    return ChatResult(ok=False, status_code=status_code, content="", reasoning="",
                      tool_calls=[], finish_reason=None,
                      usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
                             "reasoning_tokens": 0},
                      latency_s=0.01, error=error, error_type=error_type,
                      model="fake-model", response_id="", attempts=attempts)


class FakeChatClient:
    """按脚本返回 ChatResult；responder(messages, params) 返回 None 时用默认成功结果。"""

    def __init__(self, responder=None):
        self.calls = []
        self.responder = responder

    def chat(self, messages, **params):
        self.calls.append({"messages": [dict(m) for m in messages], "params": dict(params)})
        if self.responder is not None:
            r = self.responder(messages, params)
            if r is not None:
                return r
        return _chat_ok("ok")


EP = {"name": "fake-ep", "base_url": "http://127.0.0.1:9/v1", "model": "fake-model",
      "temperature": 0.0, "price_in": None, "price_out": None, "provider": "test"}


def _quiet(*a, **k):
    pass


# ---- 测试专用假套件（不依赖公开基准数据，只经 suites_mod.MODULES 注入） ----
def _demo_cases(seed=0, limit=None):
    cases = [{
        "case_key": "demo:%02d" % i, "suite": "demo",
        "kind": "single" if i < 2 else "other",
        "messages": [{"role": "user", "content": "Q%d" % i}],
        "request": {"max_tokens": 256}, "check": {"expect": "ok"},
        "meta": {"i": i},
    } for i in range(3)]
    return cases[:limit] if limit else cases


def _demo_score(case, output):
    if not output.get("ok"):
        return {"pass": False, "score": 0.0, "status": "error",
                "checks": [{"name": "request", "pass": False,
                            "detail": output.get("error") or "request failed"}]}
    expect = case["check"]["expect"]
    ok = output.get("content") == expect
    return {"pass": ok, "score": 1.0 if ok else 0.0,
            "checks": [{"name": "content", "pass": ok,
                        "detail": "content=%r expect=%r" % (output.get("content"), expect)}]}


def _demo_mt_cases(seed=0, limit=None):
    cases = [{
        "case_key": "demo_mt:00", "suite": "demo_mt", "kind": "multi",
        "turns": ["t1", "t2", "t3"], "request": {"max_tokens": 512},
        "check": {"expect": "ok"}, "meta": {},
    }]
    return cases[:limit] if limit else cases


def _demo_mt_score(case, output):
    if not output.get("ok"):
        return {"pass": False, "score": 0.0, "status": "error",
                "checks": [{"name": "request", "pass": False,
                            "detail": output.get("error") or "request failed"}]}
    replies = output.get("replies") or []
    ok = len(replies) == len(case["turns"]) and all(r == "ok" for r in replies)
    return {"pass": ok, "score": 1.0 if ok else 0.0,
            "checks": [{"name": "replies", "pass": ok, "detail": "replies=%r" % (replies,)}]}


class _DemoSuite:
    NAME = "demo"
    MAX_TOKENS = 256

    def default_cases(self, seed=0):
        return 3

    def build_cases(self, seed=0, limit=None, **opts):
        return _demo_cases(seed=seed, limit=limit)

    def score(self, case, output):
        return _demo_score(case, output)


class _DemoMultiSuite:
    NAME = "demo_mt"
    MAX_TOKENS = 512

    def default_cases(self, seed=0):
        return 1

    def build_cases(self, seed=0, limit=None, **opts):
        return _demo_mt_cases(seed=seed, limit=limit)

    def score(self, case, output):
        return _demo_mt_score(case, output)


@pytest.fixture
def demo_suites(monkeypatch):
    """向套件注册表注入两个测试假套件（不触碰真实 4 个公开基准，测试结束自动还原）。"""
    monkeypatch.setitem(suites_mod.MODULES, "demo", _DemoSuite())
    monkeypatch.setitem(suites_mod.MODULES, "demo_mt", _DemoMultiSuite())
    return _DemoSuite, _DemoMultiSuite


def test_gen_eval_id_and_fingerprint(store, demo_suites):
    rid = runner.gen_eval_id(store)
    assert re.fullmatch(r"E\d{17}", rid), rid
    assert store.has_eval_run(rid) is False

    plan = runner.build_plan(["demo"], seed=0, limit=2)
    assert list(plan) == ["demo"] and len(plan["demo"]) == 2
    fp1 = runner.dataset_fingerprint(plan, 0, 1)
    assert re.fullmatch(r"[0-9a-f]{16}", fp1)
    # 同参数可复现；seed / repeat 改变则不同
    assert runner.dataset_fingerprint(runner.build_plan(["demo"], seed=0, limit=2), 0, 1) == fp1
    assert runner.dataset_fingerprint(runner.build_plan(["demo"], seed=1, limit=2), 1, 1) != fp1
    assert runner.dataset_fingerprint(plan, 0, 2) != fp1
    assert runner.dataset_fingerprint(plan, 1, 1) != fp1
    # 套件范围不同指纹也不同（多了 demo_mt），但共同套件内单题 check 稳定
    fp_all = runner.dataset_fingerprint(runner.build_plan(["demo", "demo_mt"], seed=0), 0, 1)
    assert fp_all != fp1
    # 题面（messages/turns）参与指纹：改题干不改 case_key/check 也会换指纹
    import copy
    plan_mod = copy.deepcopy(plan)
    plan_mod["demo"][0]["messages"][0]["content"] += "（补充说明）"
    assert runner.dataset_fingerprint(plan_mod, 0, 1) != fp1
    assert runner.prompt_digest(plan_mod["demo"][0]) != runner.prompt_digest(plan["demo"][0])
    assert re.fullmatch(r"[0-9a-f]{12}", runner.prompt_digest(plan["demo"][0]))
    assert runner.prompt_digest(runner.build_plan(["demo"], seed=0, limit=2)["demo"][0]) \
        == runner.prompt_digest(plan["demo"][0])
    mt_plan = runner.build_plan(["demo_mt"], seed=0, limit=1)
    mt_mod = copy.deepcopy(mt_plan)
    mt_mod["demo_mt"][0]["turns"][0] += "（补充说明）"
    assert runner.dataset_fingerprint(mt_mod, 0, 1) != runner.dataset_fingerprint(mt_plan, 0, 1)
    assert runner.prompt_digest(mt_mod["demo_mt"][0]) != runner.prompt_digest(mt_plan["demo_mt"][0])


def test_run_eval_end_to_end(store, tmp_path, demo_suites):
    fc = FakeChatClient()
    run = runner.run_eval(store, EP, suites="demo", limit=3, seed=0,
                          conc=2, client=fc, log=_quiet)
    rid = run["id"]
    assert re.fullmatch(r"E\d{17}", rid)
    assert run["status"] == "ok" and run["endpoint"] == "fake-ep" and run["model"] == "fake-model"
    assert run["suites"] == ["demo"]
    assert run["started_at"] and run["finished_at"]
    s = run["summary"]
    t = s["totals"]
    cases = store.get_eval_cases(rid)
    assert len(cases) == 3 and len(fc.calls) == 3
    assert {c["status"] for c in cases} == {"ok"}
    # payload 记录题面摘要，供 eval-compare 判断同 case_key 是否同一道题
    assert all(re.fullmatch(r"[0-9a-f]{12}", (c.get("payload") or {}).get("prompt_sha") or "")
               for c in cases)
    assert t["cases"] == 3
    assert t["passed"] == sum(1 for c in cases if c["score"]["pass"])
    assert t["pass_rate"] == round(t["passed"] / 3, 4)
    assert t["errors"] == 0 and t["unsupported"] == 0 and t["truncated"] == 0
    assert t["requests"] == 3
    assert t["prompt_tokens"] == 33 and t["completion_tokens"] == 15
    assert t["reasoning_tokens"] == 9 and t["total_tokens"] == 48
    assert t["avg_latency_s"] == 0.05 and t["est_cost"] is None
    # 思考长度（CoT）指标：逐题 reasoning_tokens 中位/均值、占比、截断率
    assert t["cot_cases"] == 3
    assert t["reasoning_median"] == 3.0 and t["reasoning_mean"] == 3.0
    assert t["completion_median"] == 5.0 and t["completion_mean"] == 5.0
    assert t["reasoning_share"] == round(9 / 15, 4) and t["truncated_rate"] == 0.0
    su = s["suites"]["demo"]
    assert su["label"] == "demo"          # 未知套件名回退为原名
    assert su["cases"] == 3 and su["dataset_cases"] == 3 and su["passed"] == t["passed"]
    assert su["score"] == round(sum(c["score"]["score"] for c in cases) / 3, 4)
    assert su["total_tokens"] == 48 and su["reasoning_tokens"] == 9 and su["avg_latency_s"] == 0.05
    assert su["cot_cases"] == 3 and su["reasoning_median"] == 3.0 and su["reasoning_mean"] == 3.0
    assert su["completion_median"] == 5.0 and su["reasoning_per_case"] == [3, 3, 3]
    assert su["reasoning_share"] == round(9 / 15, 4)
    assert su["est_cost"] is None
    assert sum(v["cases"] for v in su["by_kind"].values()) == 3
    assert s["dataset_fingerprint"] == run["config"]["dataset_fingerprint"]
    assert re.fullmatch(r"[0-9a-f]{16}", s["dataset_fingerprint"])
    assert s["seed"] == 0 and s["limit"] == 3 and s["repeat"] == 1
    assert s["temperature"] == 0.0 and s["options"] == {}
    assert s["endpoint"] == {"name": "fake-ep", "model": "fake-model",
                             "base_url": "http://127.0.0.1:9/v1", "provider": "test"}

    # 请求参数：temperature 取端点配置，max_tokens 取套件默认，不带 tools/response_format
    for call in fc.calls:
        p = call["params"]
        assert p["temperature"] == 0.0 and p["max_tokens"] == _DemoSuite.MAX_TOKENS
        assert set(p) == {"temperature", "max_tokens"}

    # 落库用例：payload 含 meta/check/prompt_sha/prompt_chars；reasoning 截断到 4000；usage 齐全
    for c in cases:
        assert c["suite"] == "demo" and c["kind"] in ("single", "other")
        assert set(c["payload"]) == {"meta", "check", "prompt_sha", "prompt_chars"}
        assert c["payload"]["prompt_chars"] > 0
        assert c["payload"]["check"] == {"expect": "ok"}
        assert c["payload"]["meta"]["i"] in (0, 1, 2)
        resp = c["response"]
        assert resp["ok"] is True and resp["content"] == "ok"
        assert len(resp["reasoning"]) == runner.RAW_KEEP_REASONING_CHARS
        assert resp["usage"]["prompt_tokens"] == 11 and resp["turns"] == 1
        assert resp["truncated"] is False and resp["finish_reason"] == "stop"
        assert c["raw_file"].endswith("demo.jsonl")
        assert c["duration_s"] == 0.05

    # 原始 JSONL 轨迹：每用例一行，含 prompt 快照与 output/score
    raw = os.path.join(os.path.dirname(store.db_path), "evals", rid, "demo.jsonl")
    assert c["raw_file"] == raw
    with open(raw, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    assert len(recs) == 3
    for rec in recs:
        assert rec["run_id"] == rid and rec["suite"] == "demo"
        assert rec["status"] == "ok" and rec["temperature"] == 0.0
        assert rec["prompt"]["messages"][0]["role"] == "user"
        assert rec["output"]["content"] == "ok"
        assert len(rec["output"]["reasoning"]) == runner.RAW_KEEP_REASONING_CHARS
        assert rec["score"]["pass"] in (True, False) and "checks" in rec["score"]
    assert {r["case_key"] for r in recs} == {c["case_key"] for c in cases}

    # 列表 / 查询 / 计数
    assert store.list_eval_runs()[0]["id"] == rid
    got = store.get_eval_run(rid, with_cases=True)
    assert len(got["cases"]) == 3 and got["summary"]["totals"]["cases"] == 3
    assert store.stats()["eval_runs"] == 1
    text = report.render_run(run)
    assert rid in text and "demo" in text and "合计" in text


def test_run_eval_repeat_produces_r1_r2(store, demo_suites):
    fc = FakeChatClient()
    run = runner.run_eval(store, EP, suites="demo_mt", limit=1, repeat=2, seed=0,
                          conc=2, client=fc, log=_quiet)
    rid = run["id"]
    cases = store.get_eval_cases(rid)
    assert [c["case_key"] for c in cases] == ["demo_mt:00#r1", "demo_mt:00#r2"]
    # 每轮 3 次请求 × 2 次采样 = 6 次
    assert len(fc.calls) == 6
    t = run["summary"]["totals"]
    assert t["cases"] == 2 and t["requests"] == 6 and t["prompt_tokens"] == 66
    assert t["completion_tokens"] == 30 and t["total_tokens"] == 96 and t["reasoning_tokens"] == 18
    for c in cases:
        assert c["response"]["turns"] == 3 and len(c["response"]["replies"]) == 3
        assert c["response"]["usage"]["prompt_tokens"] == 33
        assert c["response"]["usage"]["completion_tokens"] == 15
        assert c["response"]["usage"]["total_tokens"] == 48
        assert c["response"]["truncated"] is False
    raw = os.path.join(os.path.dirname(store.db_path), "evals", rid, "demo_mt.jsonl")
    with open(raw, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    assert sorted(r["case_key"] for r in recs) == ["demo_mt:00#r1", "demo_mt:00#r2"]
    # 指纹包含 repeat
    fp_expected = runner.dataset_fingerprint(
        runner.build_plan(["demo_mt"], seed=0, limit=1), 0, 2)
    assert run["summary"]["dataset_fingerprint"] == fp_expected
    assert run["config"]["repeat"] == 2


def test_run_eval_conc_bounds_inflight_and_is_recorded(store, demo_suites):
    lock = threading.Lock()
    state = {"cur": 0, "max": 0, "n": 0}

    def responder(m, p):
        with lock:
            state["cur"] += 1
            state["n"] += 1
            state["max"] = max(state["max"], state["cur"])
        time.sleep(0.04)
        with lock:
            state["cur"] -= 1
        return _chat_ok("ok", reasoning="")

    fc = FakeChatClient(responder=responder)
    run = runner.run_eval(store, EP, suites="demo", limit=3, seed=0, conc=2, client=fc,
                          log=_quiet)
    assert run["status"] == "ok" and run["config"]["conc"] == 2
    assert state["n"] == 3 and state["max"] == 2      # 并发按 2 跑且不超过 2
    assert run["summary"]["totals"]["cases"] == 3
    assert run["summary"]["cancelled"] is False
    assert run["summary"]["planned_cases"] == 3 and run["summary"]["completed_cases"] == 3
    assert len(store.get_eval_cases(run["id"])) == 3
    # 并发 1：严格串行
    state.update(cur=0, max=0, n=0)
    run1 = runner.run_eval(store, EP, suites="demo", limit=2, seed=0, conc=1,
                           client=FakeChatClient(responder=responder), log=_quiet)
    assert run1["config"]["conc"] == 1 and state["max"] == 1 and state["n"] == 2


def test_run_eval_cancel_stops_new_tasks_and_keeps_inflight(store, demo_suites):
    ev = threading.Event()
    log_lines = []
    bar = threading.Barrier(2, timeout=5)     # 两个在途请求都已发出后才触发中断

    def responder(m, p):
        bar.wait()
        ev.set()          # 并发 2 → 两个在途请求返回前请求中断，第 3 题不再提交
        return _chat_ok("ok", reasoning="")

    fc = FakeChatClient(responder=responder)
    run = runner.run_eval(store, EP, suites="demo", limit=3, seed=0, conc=2, client=fc,
                          log=log_lines.append, cancel=ev)
    assert run["status"] == "cancelled"
    s = run["summary"]
    assert s["cancelled"] is True and s["planned_cases"] == 3 and s["completed_cases"] == 2
    assert s["totals"]["cases"] == 2 and s["totals"]["passed"] == 2
    assert len(fc.calls) == 2
    assert "已中断" in (run["error"] or "") and "2/3" in run["error"]
    assert run["finished_at"]
    # 在途请求照常打分、落库、写轨迹
    cases = store.get_eval_cases(run["id"])
    assert len(cases) == 2 and all(c["score"]["pass"] for c in cases)
    raw = os.path.join(os.path.dirname(store.db_path), "evals", run["id"], "demo.jsonl")
    with open(raw, encoding="utf-8") as f:
        recs = [json.loads(x) for x in f if x.strip()]
    assert len(recs) == 2
    assert any("评测已中断" in x for x in log_lines)


def test_run_eval_cancel_before_start_creates_cancelled_run_with_no_calls(store, demo_suites):
    ev = threading.Event()
    ev.set()
    fc = FakeChatClient()
    started = []
    run = runner.run_eval(store, EP, suites="demo", limit=3, seed=0, conc=2, client=fc,
                          log=_quiet, cancel=ev, on_start=started.append)
    assert fc.calls == []
    assert started == [run["id"]]
    assert run["status"] == "cancelled"
    assert "0/3" in (run["error"] or "")
    s = run["summary"]
    assert s["cancelled"] is True and s["completed_cases"] == 0 and s["planned_cases"] == 3
    assert store.get_eval_cases(run["id"]) == []


def test_run_eval_completed_before_cancel_keeps_ok_status(store, demo_suites):
    # 全部用例都已提交/在途，中断请求即使迟到也不该把完整运行标成 cancelled
    ev = threading.Event()
    bar = threading.Barrier(3, timeout=5)

    def responder(m, p):
        bar.wait()        # 3 个用例全部已提交并到达这里后才请求中断
        ev.set()
        return _chat_ok("ok", reasoning="")

    run = runner.run_eval(store, EP, suites="demo", limit=3, seed=0, conc=3,
                          client=FakeChatClient(responder=responder), log=_quiet, cancel=ev)
    assert run["status"] == "ok"
    assert run["summary"]["cancelled"] is False
    assert run["summary"]["totals"]["cases"] == 3


def test_run_eval_recreates_run_row_when_deleted_mid_run(store, demo_suites):
    log_lines = []
    state = {}

    def responder(m, p):
        if "deleted" not in state:
            state["deleted"] = True
            state["rid"] = runner_id[0]
            # 模拟运行中记录被外部删除（此前会导致所有用例落库外键失败 → 详情无用例）
            store.delete_eval_run(runner_id[0])
        return _chat_ok("ok", reasoning="")

    runner_id = []
    fc = FakeChatClient(responder=responder)
    run = runner.run_eval(store, EP, suites="demo", limit=3, seed=0, conc=1, client=fc,
                          log=log_lines.append, on_start=runner_id.append)
    assert run["status"] == "ok" and run["summary"]["totals"]["cases"] == 3
    assert run["error"] is None
    cases = store.get_eval_cases(run["id"])
    assert len(cases) == 3 and all(c["score"]["pass"] for c in cases)
    assert any("曾被删除" in x for x in log_lines)
    assert not any("落库失败" in x for x in log_lines)


def test_case_row_from_raw_without_and_with_prompt_snapshot():
    rec = {"run_id": "E1", "case_key": "lb2:x", "suite": "longbench_v2", "kind": "single_qa",
           "status": "ok", "meta": {"id": "x"}, "check": {"answer": "A"}, "prompt": None,
           "output": {"ok": True, "content": "A", "latency_s": 2.5,
                      "usage": {"total_tokens": 10}, "replies": ["A"], "reasoning": "r" * 10},
           "score": {"pass": True, "score": 1.0, "checks": []}}
    row = runner.case_row_from_raw(rec, "/tmp/lb2.jsonl")
    assert row["run_id"] == "E1" and row["case_key"] == "lb2:x" and row["duration_s"] == 2.5
    # 长上下文题面不写进轨迹 → 无法还原 prompt_sha/prompt_chars
    assert "prompt_sha" not in row["payload"] and "prompt_chars" not in row["payload"]
    assert row["payload"]["meta"] == {"id": "x"} and row["payload"]["check"] == {"answer": "A"}
    assert row["response"]["content"] == "A" and row["response"]["latency_s"] == 2.5
    assert row["raw_file"] == "/tmp/lb2.jsonl"
    rec2 = {"run_id": "E1", "case_key": "mif:1:1:en", "suite": "multi_if", "kind": "en",
            "status": "ok", "meta": {}, "check": {"turns": []},
            "prompt": {"turns": ["ab", "cde"]}, "output": {"ok": True, "content": "x"},
            "score": {"pass": True, "score": 1.0, "checks": []}}
    row2 = runner.case_row_from_raw(rec2, "/tmp/mif.jsonl")
    assert row2["payload"]["prompt_chars"] == 5
    assert row2["payload"]["prompt_sha"] == runner.prompt_digest({"turns": ["ab", "cde"]})
    rec3 = {"run_id": "E1", "case_key": "bfcl:1:single", "suite": "bfcl", "kind": "single",
            "status": "ok", "meta": {}, "check": {},
            "prompt": {"messages": [{"role": "user", "content": "hi"}]},
            "output": {"ok": True, "content": "y"}, "score": {"pass": True, "score": 1.0}}
    row3 = runner.case_row_from_raw(rec3, "/tmp/bfcl.jsonl")
    assert row3["payload"]["prompt_chars"] == 2
    assert row3["payload"]["prompt_sha"] == runner.prompt_digest(
        {"messages": [{"role": "user", "content": "hi"}]})


def test_run_eval_dry_does_not_call_or_persist(store, demo_suites):
    fc = FakeChatClient()
    r = runner.run_eval(store, EP, suites="demo", limit=2, seed=0, dry=True,
                        client=fc, log=_quiet)
    assert r["dry"] is True and r["suites"] == ["demo"]
    assert r["seed"] == 0 and r["limit"] == 2 and r["repeat"] == 1 and r["options"] == {}
    assert r["plan"]["demo"]["cases"] == 2
    assert r["plan"]["demo"]["kinds"] == {"single": 2}
    assert r["plan"]["demo"]["sample_keys"] == ["demo:00", "demo:01"]
    fp_expected = runner.dataset_fingerprint(
        runner.build_plan(["demo"], seed=0, limit=2), 0, 1)
    assert r["dataset_fingerprint"] == fp_expected
    assert fc.calls == []
    assert store.list_eval_runs() == []
    assert not os.path.exists(os.path.join(os.path.dirname(store.db_path), "evals"))


def test_run_eval_endpoint_req_params_passthrough(store, demo_suites):
    # endpoint.extra.req_params（如 qoder 网关的 reasoning_effort）原样并入每个请求的 extra，
    # 不改变 temperature/max_tokens；写入 run config；dry-run 回显；无 req_params 时不带 extra 键。
    ep = dict(EP, extra={"note": "x", "req_params": {"reasoning_effort": "high"}})
    fc = FakeChatClient()
    run = runner.run_eval(store, ep, suites="demo", limit=2, seed=0, client=fc, log=_quiet)
    assert len(fc.calls) == 2
    for call in fc.calls:
        p = call["params"]
        assert set(p) == {"temperature", "max_tokens", "extra"}
        assert p["extra"] == {"reasoning_effort": "high"}
        assert p["temperature"] == 0.0 and p["max_tokens"] == _DemoSuite.MAX_TOKENS
    assert run["config"]["req_params"] == {"reasoning_effort": "high"}
    assert run["summary"]["dataset_fingerprint"] == run["config"]["dataset_fingerprint"]

    # 无 req_params（extra 只有 note / 没有 extra 键）→ 请求 params 不出现 extra，config 不出现 req_params
    for ep2 in (dict(EP, extra={"note": "only"}), dict(EP), dict(EP, extra={"req_params": "bad"})):
        fc2 = FakeChatClient()
        run2 = runner.run_eval(store, ep2, suites="demo", limit=1, seed=0, client=fc2, log=_quiet)
        assert set(fc2.calls[0]["params"]) == {"temperature", "max_tokens"}
        assert "req_params" not in run2["config"]
        assert run2["id"] != run["id"]

    # 续跑沿用 run 已记录的 req_params（即使端点配置已被改动）：先造一个被取消的半程 run
    import threading as _th
    cancel = _th.Event()
    seen = []

    def responder(messages, params):
        seen.append(messages[0]["content"])
        if len(seen) >= 2:
            cancel.set()
        return _chat_ok("ok")

    fc_r = FakeChatClient(responder=responder)
    half = runner.run_eval(store, ep, suites="demo", limit=3, seed=0, conc=1,
                           client=fc_r, log=_quiet, cancel=cancel)
    rid = half["id"]
    assert half["status"] == "cancelled" and len(seen) == 2
    ep_changed = dict(EP, extra={"req_params": {"reasoning_effort": "low"}})
    fc3 = FakeChatClient()
    done = runner.run_eval(store, ep_changed, conc=1, client=fc3, log=_quiet, resume_id=rid)
    assert done["status"] == "ok" and [c["messages"][0]["content"] for c in fc3.calls] == ["Q2"]
    assert fc3.calls[0]["params"]["extra"] == {"reasoning_effort": "high"}
    assert done["config"]["req_params"] == {"reasoning_effort": "high"}

    # dry-run 回显 req_params
    d = runner.run_eval(store, ep, suites="demo", limit=1, seed=0, dry=True, log=_quiet)
    assert d["req_params"] == {"reasoning_effort": "high"}
    d2 = runner.run_eval(store, dict(EP), suites="demo", limit=1, seed=0, dry=True, log=_quiet)
    assert d2["req_params"] == {}


def test_run_eval_request_error_and_unsupported(store, demo_suites, bench_cache, monkeypatch):
    # 1) 请求失败 → status=error，计入 errors（不是 unsupported），run 本身仍 ok
    fc = FakeChatClient(responder=lambda m, p: _chat_err())
    run = runner.run_eval(store, EP, suites="demo", limit=1, seed=0, client=fc, log=_quiet)
    t = run["summary"]["totals"]
    assert run["status"] == "ok" and t["cases"] == 1 and t["errors"] == 1
    assert t["unsupported"] == 0 and t["passed"] == 0
    case = store.get_eval_cases(run["id"])[0]
    assert case["status"] == "error" and case["case_key"] == "demo:00"
    assert case["response"]["ok"] is False and case["response"]["error"] == "HTTP 500: boom"
    assert case["response"]["status_code"] == 500
    assert case["score"]["pass"] is False and case["score"]["checks"][0]["name"] == "request"
    assert "status" not in case["score"]          # status 被 runner 提走存到列里
    assert run["summary"]["suites"]["demo"]["errors"] == 1

    # 2) jsonschema_bench：评分时校验器异常（远程 $ref 等）→ status=unsupported，不计 errors
    # （只替换评分阶段的 _validate；建题池仍用真实 jsonschema 校验 schema 合法性）
    _write_jsb(bench_cache)
    monkeypatch.setattr(jsb_suite, "_validate",
                        lambda obj, schema: (False, [], RuntimeError("remote ref not allowed")))
    fc = FakeChatClient(responder=lambda m, p: _chat_ok('{"k": "v"}', reasoning=""))
    run = runner.run_eval(store, EP, suites="jsonschema_bench", limit=1, seed=0, client=fc,
                          log=_quiet)
    t = run["summary"]["totals"]
    assert t["cases"] == 1 and t["unsupported"] == 1 and t["errors"] == 0 and t["passed"] == 0
    case = store.get_eval_cases(run["id"])[0]
    assert case["case_key"] == "jsb:github_ultra:ultra_1"
    assert case["status"] == "unsupported" and case["suite"] == "jsonschema_bench"
    assert case["score"]["pass"] is False and case["score"]["score"] == 0.0
    su = run["summary"]["suites"]["jsonschema_bench"]
    assert su["unsupported"] == 1 and su["errors"] == 0
    # 请求只带通用参数：不启用 response_format / tools
    assert set(fc.calls[0]["params"]) == {"temperature", "max_tokens"}
    assert fc.calls[0]["params"]["max_tokens"] == jsb_suite.MAX_TOKENS


def test_execute_case_multi_turn_accumulates_and_tracks_messages(demo_suites):
    case = suites_mod.build_cases("demo_mt", seed=0, limit=1)[0]
    fc = FakeChatClient()
    out = runner.execute_case(fc, case, 0.0)
    assert out["ok"] is True and out["requests"] == 3 and out["turns"] == 3
    assert len(out["replies"]) == 3 and out["replies"] == ["ok"] * 3
    assert out["finish_reasons"] == ["stop"] * 3 and out["truncated"] is False
    assert out["usage"] == {"prompt_tokens": 33, "completion_tokens": 15,
                            "total_tokens": 48, "reasoning_tokens": 9}
    assert out["content"] == "ok"
    # 每轮 messages 逐步累积：user / (user, assistant, user) / 5 条
    assert [len(c["messages"]) for c in fc.calls] == [1, 3, 5]
    assert fc.calls[0]["messages"][0] == {"role": "user", "content": case["turns"][0]}
    assert fc.calls[1]["messages"][1] == {"role": "assistant", "content": "ok"}
    assert fc.calls[1]["messages"][2] == {"role": "user", "content": case["turns"][1]}
    for c in fc.calls:
        assert c["params"]["temperature"] == 0.0
        assert c["params"]["max_tokens"] == _DemoMultiSuite.MAX_TOKENS


def test_execute_case_multi_turn_failure_midway(demo_suites):
    case = suites_mod.build_cases("demo_mt", seed=0, limit=1)[0]
    state = {"n": 0}

    def responder(messages, params):
        state["n"] += 1
        if state["n"] == 2:
            return _chat_err(error="HTTP 500: mid fail", attempts=1)
        return _chat_ok("hi", reasoning="")

    fc = FakeChatClient(responder=responder)
    out = runner.execute_case(fc, case, 0.0)
    assert out["ok"] is False and out["error"] == "HTTP 500: mid fail"
    assert out["error_type"] == "http_error" and out["status_code"] == 500
    assert out["requests"] == 2 and out["turns"] == 2 and out["failed_turn"] == 2
    assert out["replies"] == ["hi"] and out["content"] == ""
    assert out["truncated"] is False
    assert out["usage"]["prompt_tokens"] == 11        # 只累计成功的那一轮
    # 失败的多轮用例打分 → request 失败
    r = suites_mod.score("demo_mt", case, out)
    assert r["pass"] is False and r["score"] == 0.0 and r["checks"][0]["name"] == "request"
    assert r["status"] == "error"


# =====================================================================
# report：McNemar / 配对对比 / 文本渲染
# =====================================================================


def test_run_eval_resume_skips_done_and_recomputes(store, demo_suites):
    """中断的 run（2/3 题已落库）→ --resume 只补跑缺的 1 题，并合并已有用例重算 summary。"""
    import threading as _th
    cancel = _th.Event()
    seen = []

    def responder(messages, params):
        seen.append(messages[0]["content"])
        if len(seen) >= 2:
            cancel.set()
        return _chat_ok("ok")

    fc1 = FakeChatClient(responder=responder)
    run = runner.run_eval(store, EP, suites="demo", limit=3, seed=0, conc=1,
                          client=fc1, log=_quiet, cancel=cancel)
    rid = run["id"]
    assert run["status"] == "cancelled" and len(seen) == 2
    assert len(store.get_eval_cases(rid)) == 2
    fp_old = run["config"]["dataset_fingerprint"]

    # 续跑：不传 suites/limit/seed → 沿用原 run 的配置；只请求缺的 demo:02
    fc2 = FakeChatClient()
    run2 = runner.run_eval(store, None, conc=1, client=fc2, log=_quiet, resume_id=rid)
    assert run2["id"] == rid and run2["status"] == "ok"
    assert [c["messages"][0]["content"] for c in fc2.calls] == ["Q2"]
    assert fc2.calls[0]["params"] == {"temperature": 0.0, "max_tokens": _DemoSuite.MAX_TOKENS}
    cases = store.get_eval_cases(rid)
    assert len(cases) == 3
    t = run2["summary"]["totals"]
    assert t["cases"] == 3 and t["passed"] == 3 and t["requests"] == 3
    assert t["total_tokens"] == 48 and t["completion_tokens"] == 15
    assert t["reasoning_tokens"] == 9 and t["prompt_tokens"] == 33
    assert run2["summary"]["cancelled"] is False and run2["summary"]["completed_cases"] == 3
    assert run2["summary"]["planned_cases"] == 3
    assert run2["config"]["dataset_fingerprint"] == fp_old
    assert run2["config"]["seed"] == 0 and run2["config"]["limit"] == 3
    assert run2["config"]["temperature"] == 0.0
    assert run2["endpoint"] == "fake-ep" and run2["model"] == "fake-model"
    # 轨迹 JSONL 追加写：原 2 条保留 + 新增 1 条 = 3 行
    raw = os.path.join(os.path.dirname(os.path.abspath(store.db_path)), "evals", rid, "demo.jsonl")
    with open(raw, encoding="utf-8") as f:
        assert len([ln for ln in f if ln.strip()]) == 3

    # 已完成的 run 再续跑：不请求任何用例、summary 不变
    fc3 = FakeChatClient()
    run3 = runner.run_eval(store, EP, conc=1, client=fc3, log=_quiet, resume_id=rid)
    assert run3["status"] == "ok" and fc3.calls == []
    assert run3["summary"]["totals"]["passed"] == 3

    # 不存在的 runID → ValueError
    with pytest.raises(ValueError):
        runner.run_eval(store, EP, client=fc3, log=_quiet, resume_id="E-NOT-EXIST")
    # 指纹不一致（旧 config 与当前套件/seed 不符）→ 拒绝续跑
    bad = dict(runner.run_eval(store, EP, suites="demo_mt", limit=1, seed=0,
                               client=FakeChatClient(), log=_quiet))
    row = store.get_eval_run(bad["id"])
    row["config"] = dict(row["config"], dataset_fingerprint="0" * 16)
    row["suites"] = ["demo"]                     # 套件是 demo，但指纹写错
    store.save_eval_run(row)
    with pytest.raises(ValueError):
        runner.run_eval(store, EP, client=fc3, log=_quiet, resume_id=bad["id"])


def test_mcnemar_exact_known_values():
    assert report.mcnemar_exact(0, 0) == 1.0
    assert report.mcnemar_exact(1, 0) == 1.0
    assert report.mcnemar_exact(1, 1) == 1.0            # 2 * 3/4 = 1.5 → 截到 1.0
    assert report.mcnemar_exact(0, 5) == pytest.approx(0.0625)
    assert report.mcnemar_exact(5, 0) == report.mcnemar_exact(0, 5)
    assert report.mcnemar_exact(10, 0) == pytest.approx(2 / 1024)
    assert report.mcnemar_exact(2, 8) == pytest.approx(0.109375)
    assert report.mcnemar_exact(8, 2) == report.mcnemar_exact(2, 8)


def _resp(tokens=100, latency=1.0):
    return {"ok": True, "content": "x",
            "usage": {"total_tokens": tokens, "prompt_tokens": tokens - 10,
                      "completion_tokens": 10, "reasoning_tokens": 1},
            "latency_s": latency}


def _check_of(check=None):
    return {"check": check if check is not None else {"scenario": "single"}, "meta": {}}


def _mk_saved_run(store, rid, rows, fp="fp-a", seed=0, repeat=1, suites_summary=None,
                  status="ok"):
    n = len(rows)
    passed = sum(1 for r in rows if r["pass"])
    summary = {
        "suites": suites_summary or {},
        "totals": {"cases": n, "passed": passed,
                   "pass_rate": round(passed / n, 4) if n else 0.0,
                   "errors": 0, "unsupported": 0, "truncated": 0, "requests": n,
                   "prompt_tokens": 90 * n, "completion_tokens": 10 * n,
                   "reasoning_tokens": n, "total_tokens": 100 * n,
                   "avg_latency_s": 1.0, "est_cost": None},
        "dataset_fingerprint": fp, "seed": seed, "limit": None, "repeat": repeat,
        "temperature": 0.0,
        "endpoint": {"name": "ep-x", "model": "model-x", "base_url": "https://x/api",
                     "provider": "test"},
        "options": {}, "duration_s": 1.5,
    }
    run = {"id": rid, "endpoint": "ep-x", "model": "model-x",
           "collected_at": "2026-01-01 00:00:00", "status": status,
           "suites": sorted({r["suite"] for r in rows}),
           "config": {"seed": seed, "limit": None, "repeat": repeat, "conc": 2,
                      "temperature": 0.0, "options": {}, "dataset_fingerprint": fp},
           "summary": summary, "error": None, "started_at": "2026-01-01 00:00:00",
           "finished_at": "2026-01-01 00:00:02"}
    store.save_eval_run(run)          # eval_cases 有外键指向 eval_runs，先存运行再存用例
    for r in rows:
        store.save_eval_case({
            "run_id": rid, "case_key": r["key"], "suite": r["suite"],
            "kind": r.get("kind", "k"), "status": r.get("status", "ok"),
            "payload": r.get("payload", _check_of()),
            "response": r.get("response", _resp()),
            "score": {"pass": r["pass"], "score": r["score"],
                      "checks": r.get("checks", [] if r["pass"] else
                                      [{"name": "c1", "pass": False, "detail": "bad"}])},
            "raw_file": "", "duration_s": 0.1})
    return run


def _suite_summary(tokens=0, reasoning=0, latency=0.0, cases=0, passed=0, **kw):
    d = {"total_tokens": tokens, "reasoning_tokens": reasoning, "avg_latency_s": latency,
         "cases": cases, "passed": passed, "pass_rate": 0.0, "score": 0.0, "errors": 0,
         "unsupported": 0, "truncated": 0, "prompt_tokens": 0, "completion_tokens": 0,
         "requests": cases, "by_kind": {}, "est_cost": None}
    d.update(kw)
    return d


A_SUITES = {"supergpqa": _suite_summary(500, 40, 1.5, cases=4, passed=3,
                                   pass_rate=0.75, score=0.875)}
A_ROWS = [
    {"key": "sgpqa:00:single", "suite": "supergpqa", "pass": True, "score": 1.0,
     "response": _resp(100, 1.0)},
    {"key": "sgpqa:01:single", "suite": "supergpqa", "pass": False, "score": 0.5,
     "response": _resp(200, 2.0),
     "checks": [{"name": "tool:get_weather", "pass": False, "detail": "args mismatch"}]},
    {"key": "sgpqa:02:single", "suite": "supergpqa", "pass": True, "score": 1.0,
     "response": _resp(100, 1.0)},
    {"key": "sgpqa:03:single", "suite": "supergpqa", "pass": True, "score": 1.0,
     "response": _resp(100, 1.0)},
]
B_SUITES = {"supergpqa": _suite_summary(250, 20, 1.0, cases=3, passed=2),
            "jsonschema_bench": _suite_summary(40, 2, 0.4, cases=1, passed=0)}
B_ROWS = [
    {"key": "sgpqa:00:single", "suite": "supergpqa", "pass": False, "score": 0.0,
     "response": _resp(50, 0.5)},
    {"key": "sgpqa:01:single", "suite": "supergpqa", "pass": True, "score": 1.0,
     "response": _resp(100, 1.0)},
    {"key": "sgpqa:02:single", "suite": "supergpqa", "pass": True, "score": 1.0,
     "response": _resp(100, 1.0)},
    {"key": "jsb:00:github_ultra:u1", "suite": "jsonschema_bench", "pass": False, "score": 0.0,
     "response": _resp(40, 0.4)},
]


def test_compare_runs_paired_stats_and_render(store):
    ra = _mk_saved_run(store, "EA000000000000001", A_ROWS, fp="fp-a", suites_summary=A_SUITES)
    rb = _mk_saved_run(store, "EB000000000000001", B_ROWS, fp="fp-a", suites_summary=B_SUITES)
    cmp = report.compare_runs(store, ra["id"], rb["id"])
    assert cmp["a"]["id"] == ra["id"] and cmp["b"]["id"] == rb["id"]
    assert cmp["a"]["dataset_fingerprint"] == "fp-a" and cmp["b"]["dataset_fingerprint"] == "fp-a"
    assert cmp["warnings"] == []
    assert cmp["check_mismatch"] == 0
    assert cmp["unpaired_a"] == 1 and cmp["unpaired_b"] == 1

    st = cmp["suites"]["supergpqa"]
    assert st["label"] == "SuperGPQA 学科知识十选一（M-A-P 开源基准，100 题）"
    assert st["median_completion_ratio_a_over_b"] == 1.0   # 同 completion_tokens=10
    assert st["a_trunc"] == 0 and st["b_trunc"] == 0
    assert st["n_paired"] == 3
    assert st["a_pass"] == 2 and st["b_pass"] == 2
    assert st["a_pass_rate"] == round(2 / 3, 4) and st["b_pass_rate"] == round(2 / 3, 4)
    assert st["delta_pass_rate"] == 0.0
    assert st["a_only"] == 1 and st["b_only"] == 1
    assert st["both_pass"] == 1 and st["both_fail"] == 0
    assert st["agree_rate"] == round(1 / 3, 4)      # 只有 sgpqa:02 双方结论一致（同过）
    assert st["mcnemar_p"] == 1.0
    assert st["a_mean_score"] == 0.8333 and st["b_mean_score"] == 0.6667
    assert st["delta_mean_score"] == -0.1667
    assert st["median_token_ratio_a_over_b"] == 2.0
    assert st["median_token_ratio_when_both_pass"] == 1.0
    assert st["median_latency_ratio_a_over_b"] == 2.0
    assert st["a_only_cases"] == 1 and st["b_only_cases"] == 0
    assert st["a_tokens"] == 500 and st["b_tokens"] == 250
    assert st["a_reasoning_tokens"] == 40 and st["b_reasoning_tokens"] == 20
    assert st["a_avg_latency_s"] == 1.5 and st["b_avg_latency_s"] == 1.0
    # 思考长度（CoT）逐题配对指标：_resp 里 reasoning_tokens=1 / completion_tokens=10
    assert st["a_cot_cases"] == 3 and st["b_cot_cases"] == 3
    assert st["a_median_reasoning"] == 1.0 and st["b_median_reasoning"] == 1.0
    assert st["a_mean_reasoning"] == 1.0 and st["b_mean_reasoning"] == 1.0
    assert st["median_reasoning_ratio_a_over_b"] == 1.0
    assert st["sum_reasoning_ratio_a_over_b"] == 1.0
    assert st["a_reasoning_sum"] == 3 and st["b_reasoning_sum"] == 3
    assert st["a_reasoning_share"] == round(3 / 30, 4) and st["b_reasoning_share"] == round(3 / 30, 4)

    js = cmp["suites"]["jsonschema_bench"]
    assert js["label"] == "JSONSchemaBench 真实 schema 原生合规（EPFL，20 题）"
    assert js["n_paired"] == 0 and js["a_only_cases"] == 0 and js["b_only_cases"] == 1
    assert js["a_tokens"] == 0 and js["b_tokens"] == 40

    tot = cmp["total"]
    assert tot["n_paired"] == 3 and tot["a_pass"] == 2 and tot["b_pass"] == 2
    assert tot["a_only"] == 1 and tot["b_only"] == 1 and tot["both_pass"] == 1
    assert tot["mcnemar_p"] == 1.0 and tot["median_token_ratio_a_over_b"] == 2.0
    assert tot["a_mean_score"] == 0.8333 and tot["b_mean_score"] == 0.6667

    # 文本渲染
    txt = report.render_compare(cmp)
    assert "配对对比" in txt and ra["id"] in txt and rb["id"] in txt
    assert "A独胜" in txt and "McNemar" in txt and "合计" in txt
    assert "CoT比" in txt and "思考长度" in txt and "推理%A/B" in txt and "逐题CoT比" in txt
    assert "思考: CoT中位 A=" in txt
    assert "75.0%" in txt and "66.7%" in txt or "75.0%" in txt
    assert "supergpqa" in txt and "jsonschema_bench" in txt
    assert "无配对用例（A 独有 0 / B 独有 1" in txt
    assert "未配对: A 独有 1 条, B 独有 1 条" in txt
    assert "⚠" not in txt

    # 单次运行报告
    txt = report.render_run(ra)
    assert ra["id"] in txt and "model-x" in txt and "ep-x" in txt
    assert "supergpqa" in txt and "合计" in txt and "75.0%" in txt
    assert "seed=0 limit=None repeat=1 conc=2 temperature=0.0" in txt
    assert "指纹=fp-a" in txt
    assert "CoT中位" in txt and "CoT均" in txt and "思考长度(CoT)" in txt and "推理%" in txt
    assert "kinds:" not in txt                         # 只有 1 种 kind 时不展开
    txt = report.render_run(ra, failures_only=True)
    assert "未通过用例（0 / 0）" in txt             # 没带 cases 的 run 无法列出失败用例
    ra_cases = store.get_eval_run(ra["id"], with_cases=True)
    txt = report.render_run(ra_cases, failures_only=True)
    assert "未通过用例（1 / 4）" in txt
    assert "sgpqa:01:single" in txt and "tool:get_weather→args mismatch" in txt
    assert "content: x" in txt
    # without cases → failures 列表为空
    ra_plain = store.get_eval_run(ra["id"])
    assert "未通过用例（0 / 0）" in report.render_run(ra_plain, failures_only=True)
    assert report.render_run(store.get_eval_run(rb["id"])).count("jsonschema_bench") >= 1


def test_compare_warns_when_run_not_ok(store):
    ra = _mk_saved_run(store, "EA000000000000010", A_ROWS, fp="fp-a", suites_summary=A_SUITES)
    rb = _mk_saved_run(store, "EB000000000000010", B_ROWS, fp="fp-a", suites_summary=B_SUITES,
                       status="cancelled")
    cmp = report.compare_runs(store, ra["id"], rb["id"])
    assert cmp["a"]["status"] == "ok" and cmp["b"]["status"] == "cancelled"
    assert len(cmp["warnings"]) == 1
    assert "B 运行状态为 cancelled" in cmp["warnings"][0]
    assert "未完整跑完" in cmp["warnings"][0]
    assert cmp["total"]["n_paired"] == 3          # 仍按已落库用例正常配对
    txt = report.render_compare(cmp)
    assert "cancelled" in txt and "⚠" in txt
    # 两次都是 ok → 不产生该警告
    rc = _mk_saved_run(store, "EC000000000000010", B_ROWS, fp="fp-a", suites_summary=B_SUITES)
    cmp2 = report.compare_runs(store, ra["id"], rc["id"])
    assert cmp2["warnings"] == []


def test_compare_runs_warnings_and_check_mismatch(store):
    ra = _mk_saved_run(store, "EAAAAAAAAAAAAAA1", A_ROWS, fp="fp-a", suites_summary=A_SUITES)

    # 1) 同 case_key 但 check 不一致 → 排除配对并 warning
    c_rows = [
        {"key": "sgpqa:00:single", "suite": "supergpqa", "pass": True, "score": 1.0},
        {"key": "sgpqa:01:single", "suite": "supergpqa", "pass": True, "score": 1.0,
         "payload": _check_of({"scenario": "different"})},
        {"key": "sgpqa:02:single", "suite": "supergpqa", "pass": True, "score": 1.0},
    ]
    rc = _mk_saved_run(store, "ECCCCCCCCCCCCCCC1", c_rows, fp="fp-a",
                       suites_summary={"supergpqa": _suite_summary(300, 3, 1.0, 3, 3)})
    cmp = report.compare_runs(store, ra["id"], rc["id"])
    assert cmp["check_mismatch"] == 1
    assert cmp["unpaired_a"] == 2 and cmp["unpaired_b"] == 1        # A: sgpqa:01(check 不同) + sgpqa:03；C: sgpqa:01
    assert cmp["total"]["n_paired"] == 2
    assert cmp["total"]["a_pass"] == 2 and cmp["total"]["b_pass"] == 2
    assert len(cmp["warnings"]) == 1 and "约束定义" in cmp["warnings"][0]
    assert "sgpqa:01:single" in cmp["warnings"][0]
    txt = report.render_compare(cmp)
    assert "其中同 case_key 但 check 不同被排除 1 条" in txt

    # 2) repeat>1 提示（指纹相同，仅 repeat 不同）
    d_rows = [{"key": k, "suite": "supergpqa", "pass": True, "score": 1.0}
              for k in ("sgpqa:00:single", "sgpqa:01:single", "sgpqa:02:single")]
    rd = _mk_saved_run(store, "EDDDDDDDDDDDDDDD1", d_rows, fp="fp-a", repeat=2,
                       suites_summary={"supergpqa": _suite_summary(300, 3, 1.0, 3, 3)})
    cmp = report.compare_runs(store, ra["id"], rd["id"])
    assert len(cmp["warnings"]) == 1 and "repeat>1" in cmp["warnings"][0]
    assert cmp["total"]["n_paired"] == 3

    # 2b) 同 case_key / 同 check，但题面摘要不同（题干改过）→ 排除配对并 warning
    def _with_sha(key, sha):
        return {"key": key, "suite": "supergpqa", "pass": True, "score": 1.0,
                "payload": {"check": {"scenario": "single"}, "meta": {}, "prompt_sha": sha}}

    p_rows_a = [_with_sha("sgpqa:00:single", "aaaaaaaaaaaa"), _with_sha("sgpqa:01:single", "bbbbbbbbbbbb"),
                _with_sha("sgpqa:02:single", "cccccccccccc")]
    p_rows_b = [_with_sha("sgpqa:00:single", "aaaaaaaaaaaa"), _with_sha("sgpqa:01:single", "bbbbbbbbbbbb"),
                _with_sha("sgpqa:02:single", "cccccccccccc")]
    rp_a = _mk_saved_run(store, "EPAAAAAAAAAAAAA1", p_rows_a, fp="fp-p",
                         suites_summary={"supergpqa": _suite_summary(300, 3, 1.0, 3, 3)})
    rp_b = _mk_saved_run(store, "EPBBBBBBBBBBBBB1", p_rows_b, fp="fp-p",
                         suites_summary={"supergpqa": _suite_summary(300, 3, 1.0, 3, 3)})
    cmp = report.compare_runs(store, rp_a["id"], rp_b["id"])
    assert cmp["total"]["n_paired"] == 3 and cmp["prompt_mismatch"] == 0 and cmp["warnings"] == []

    p_rows_c = [_with_sha("sgpqa:00:single", "aaaaaaaaaaaa"), _with_sha("sgpqa:01:single", "XXXXbbbbbbbb"),
                _with_sha("sgpqa:02:single", "cccccccccccc")]
    rp_c = _mk_saved_run(store, "EPCCCCCCCCCCCCC1", p_rows_c, fp="fp-p",
                         suites_summary={"supergpqa": _suite_summary(300, 3, 1.0, 3, 3)})
    cmp = report.compare_runs(store, rp_a["id"], rp_c["id"])
    assert cmp["prompt_mismatch"] == 1 and cmp["check_mismatch"] == 0
    assert cmp["total"]["n_paired"] == 2
    assert cmp["unpaired_a"] == 1 and cmp["unpaired_b"] == 1
    assert any("题面" in w and "sgpqa:01:single" in w for w in cmp["warnings"])
    txt = report.render_compare(cmp)
    assert "题面不同被排除 1 条" in txt
    # 旧记录没有 prompt_sha → 退回只比 check，不误排除
    cmp = report.compare_runs(store, rp_a["id"], rd["id"])
    assert cmp["prompt_mismatch"] == 0 and cmp["total"]["n_paired"] == 3

    # 3) 指纹 / seed 不一致 → warning；完全没有可配对用例
    e_rows = [{"key": "zz:01", "suite": "supergpqa", "pass": True, "score": 1.0}]
    re_ = _mk_saved_run(store, "EEEEEEEEEEEEEEE1", e_rows, fp="fp-e", seed=5,
                        suites_summary={"supergpqa": _suite_summary(50, 1, 0.5, 1, 1)})
    cmp = report.compare_runs(store, ra["id"], re_["id"])
    assert cmp["total"]["n_paired"] == 0
    assert cmp["unpaired_a"] == 4 and cmp["unpaired_b"] == 1
    assert any("指纹不一致" in w for w in cmp["warnings"])
    assert cmp["suites"]["supergpqa"]["n_paired"] == 0
    assert cmp["suites"]["supergpqa"]["median_token_ratio_a_over_b"] is None
    txt = report.render_compare(cmp)
    assert "没有任何可配对的用例" in txt
    assert len(cmp["warnings"]) == 1 and "指纹不一致" in cmp["warnings"][0]

    # 不存在的运行
    with pytest.raises(ValueError):
        report.compare_runs(store, ra["id"], "E-NOT-EXIST")
    with pytest.raises(ValueError):
        report.compare_runs(store, "E-NOT-EXIST", ra["id"])


def test_render_run_with_kinds_and_cost():
    run = {
        "id": "EX", "endpoint": "ep", "model": "m", "status": "ok",
        "started_at": "t0", "finished_at": "t1", "config": {},
        "summary": {
            "suites": {
                "bfcl": {
                    "cases": 3, "passed": 2, "pass_rate": 0.6667, "score": 0.8,
                    "errors": 1, "unsupported": 0, "truncated": 1,
                    "prompt_tokens": 1500, "completion_tokens": 600,
                    "reasoning_tokens": 300, "total_tokens": 2100,
                    "avg_latency_s": 2.5, "est_cost": 0.0123,
                    "by_kind": {"single": {"cases": 2, "passed": 2, "pass_rate": 1.0, "score": 1.0},
                                "parallel": {"cases": 1, "passed": 0, "pass_rate": 0.0, "score": 0.4}},
                },
            },
            "totals": {"cases": 3, "passed": 2, "pass_rate": 0.6667, "errors": 1,
                       "unsupported": 0, "truncated": 1, "prompt_tokens": 1500,
                       "completion_tokens": 600, "reasoning_tokens": 300,
                       "total_tokens": 2100, "avg_latency_s": 2.5, "est_cost": 0.0123},
            "dataset_fingerprint": "abcd1234abcd1234", "duration_s": 9.9,
            "endpoint": {"base_url": "https://x/api", "provider": "vllm"},
            "options": {},
        },
    }
    txt = report.render_run(run)
    assert "EX" in txt and "状态=ok" in txt
    assert "Base: https://x/api  供应商: vllm" in txt
    assert "长上下文" not in txt
    assert "kinds: single 2/2  parallel 0/1" in txt
    assert "估算成本: ¥0.0123" in txt
    assert "估算总成本: ¥0.0123" in txt
    assert "66.7%" in txt and "50.0%" in txt
    assert "推理 token 300，占 completion 的 50.0%" in txt
    assert "合计" in txt and "1500" in txt and "600" in txt and "2.50" in txt


# =====================================================================
# service：端点配置 / 服务层编排
# =====================================================================


def test_mask_secret_and_public_endpoint():
    assert mask_secret("") == ""
    assert mask_secret(None) == ""
    assert mask_secret("abc") == "ab***"
    assert mask_secret("sk-1234567890") == "sk-123…7890"

    ep = {"name": "e", "api_key": "sk-1234567890abcdef", "base_url": "https://x/api",
          "model": "m", "extra": {"note": "n"}}
    pub = public_endpoint(ep)
    assert "api_key" not in pub
    assert pub["has_key"] is True and pub["api_key_masked"] == "sk-123…cdef"
    assert "sk-1234567890abcdef" not in json.dumps(pub, ensure_ascii=False)
    assert ep["api_key"] == "sk-1234567890abcdef"          # 不修改入参

    pub = public_endpoint({"name": "e2", "api_key": ""})
    assert pub["has_key"] is False and pub["api_key_masked"] == "" and "api_key" not in pub
    assert public_endpoint(None) is None


def test_normalize_endpoint_defaults_and_full(monkeypatch):
    ep = normalize_endpoint({"name": "ep-1", "base_url": "https://example.com/api/", "model": "m1"})
    assert ep["base_url"] == "https://example.com/api"
    assert ep["temperature"] == 0.0 and ep["display_name"] == "ep-1" and ep["provider"] == ""
    assert ep["api_key"] == ""
    assert ep["context_window"] is None and ep["max_tokens"] is None
    assert ep["price_in"] is None and ep["price_out"] is None and ep["extra"] == {}

    ep = normalize_endpoint({"name": "ds.v41-prod_1", "display_name": "显示", "provider": "vllm",
                             "base_url": " https://h/proxy/model/api ", "api_key": " sk-abcdef123456 ",
                             "model": "DeepSeek-V4.1-Flash", "context_window": "262144",
                             "max_tokens": "32764", "temperature": "0.2", "price_in": "1.5",
                             "price_out": 2, "extra": {"note": "x"}})
    assert ep["api_key"] == "sk-abcdef123456"
    assert ep["context_window"] == 262144 and ep["max_tokens"] == 32764
    assert ep["temperature"] == 0.2 and ep["price_in"] == 1.5 and ep["price_out"] == 2.0
    assert ep["extra"] == {"note": "x"} and ep["base_url"] == "https://h/proxy/model/api"

    # 非法数值回退默认值
    ep = normalize_endpoint({"name": "ep-2", "base_url": "https://x", "model": "m",
                             "context_window": "abc", "max_tokens": "", "temperature": "hot",
                             "price_in": "n/a", "extra": "not-a-dict"})
    assert ep["context_window"] is None and ep["max_tokens"] is None
    assert ep["temperature"] == 0.0 and ep["price_in"] is None and ep["extra"] == {}

    # api_key_env：从环境变量读 key；显式 api_key 优先
    monkeypatch.setenv("EVALS_TEST_API_KEY", "sk-from-env-0001")
    ep = normalize_endpoint({"name": "ep-3", "base_url": "https://x", "model": "m",
                             "api_key_env": "EVALS_TEST_API_KEY"})
    assert ep["api_key"] == "sk-from-env-0001"
    ep = normalize_endpoint({"name": "ep-3", "base_url": "https://x", "model": "m",
                             "api_key": "sk-explicit-0002", "api_key_env": "EVALS_TEST_API_KEY"})
    assert ep["api_key"] == "sk-explicit-0002"
    monkeypatch.delenv("EVALS_TEST_API_KEY", raising=False)
    ep = normalize_endpoint({"name": "ep-3", "base_url": "https://x", "model": "m",
                             "api_key_env": "EVALS_TEST_API_KEY"})
    assert ep["api_key"] == ""


@pytest.mark.parametrize("bad", [
    {"name": "a", "base_url": "https://x", "model": "m"},               # 名字太短
    {"name": "bad name", "base_url": "https://x", "model": "m"},        # 空格
    {"name": "-lead", "base_url": "https://x", "model": "m"},           # 非字母数字开头
    {"name": "ok-name", "base_url": "ftp://x", "model": "m"},           # 协议
    {"name": "ok-name", "base_url": "", "model": "m"},
    {"name": "ok-name", "base_url": "https://x", "model": ""},           # 缺 model
    {"name": "ok-name", "base_url": "https://x"},
    {"name": "x" * 60, "base_url": "https://x", "model": "m"},           # 名字太长
    {"base_url": "https://x", "model": "m"},
])
def test_normalize_endpoint_rejects(bad):
    with pytest.raises(ValueError):
        normalize_endpoint(bad)


def test_service_sync_save_delete(store, tmp_path, monkeypatch):
    cfg = tmp_path / "endpoints.json"
    cfg.write_text(json.dumps({"endpoints": [
        {"name": "ep-a", "base_url": "https://a/api", "model": "m-a",
         "api_key": "sk-aaaa11112222"},
        {"name": "ep-b", "base_url": "https://b/api", "model": "m-b",
         "api_key_env": "EVALS_TEST_KEY_XYZ"},
        {"name": "bad name!", "base_url": "https://c/api", "model": "m-c"},
    ]}), encoding="utf-8")
    monkeypatch.setenv("EVALS_TEST_KEY_XYZ", "sk-bbbb33334444")
    svc = EvalService(store, config_path=str(cfg))
    logs = []
    assert svc.sync_from_config(log=logs.append) == ["ep-a", "ep-b"]
    assert any("跳过非法端点" in x for x in logs)
    assert [e["name"] for e in svc.list_endpoints()] == ["ep-a", "ep-b"]
    assert svc.get_endpoint("ep-b")["api_key"] == "sk-bbbb33334444"
    assert svc.get_endpoint("bad name!") is None
    # 再次同步幂等
    assert svc.sync_from_config() == ["ep-a", "ep-b"]
    assert len(svc.list_endpoints()) == 2

    # 文件不存在 / 内容非法：返回空、不抛异常
    svc2 = EvalService(store, config_path=str(tmp_path / "missing.json"))
    assert svc2.sync_from_config() == []
    bad_cfg = tmp_path / "bad.json"
    bad_cfg.write_text("{not json", encoding="utf-8")
    logs = []
    assert EvalService(store, config_path=str(bad_cfg)).sync_from_config(log=logs.append) == []
    assert any("读取" in x for x in logs)

    # 保存：更新时不回传 key 则保留旧值
    ep = svc.save_endpoint({"name": "ep-a", "base_url": "https://a2/api", "model": "m-a2",
                            "api_key": ""})
    assert ep["api_key"] == "sk-aaaa11112222"
    got = svc.get_endpoint("ep-a")
    assert got["base_url"] == "https://a2/api" and got["api_key"] == "sk-aaaa11112222"
    assert got["model"] == "m-a2"
    # 显式新 key 覆盖
    svc.save_endpoint({"name": "ep-a", "base_url": "https://a2/api", "model": "m-a2",
                       "api_key": "sk-new99998888"})
    assert svc.get_endpoint("ep-a")["api_key"] == "sk-new99998888"
    # 新端点
    svc.save_endpoint({"name": "ep-c", "base_url": "https://c/api", "model": "m-c"})
    assert [e["name"] for e in svc.list_endpoints()] == ["ep-a", "ep-b", "ep-c"]
    # 非法配置
    with pytest.raises(ValueError):
        svc.save_endpoint({"name": "x", "base_url": "https://x", "model": "m"})
    # 删除
    assert svc.delete_endpoint("ep-c") is True
    assert svc.get_endpoint("ep-c") is None
    assert svc.delete_endpoint("ep-c") is False
    assert [e["name"] for e in svc.list_endpoints()] == ["ep-a", "ep-b"]


def test_service_test_endpoint(store, svc, monkeypatch):
    svc.save_endpoint({"name": "ep-t", "base_url": "https://t/api", "model": "m",
                       "api_key": "sk-1234567890"})
    seen = {}

    class FakeC:
        def __init__(self, ep, timeout):
            seen["base"] = ep["base_url"]
            seen["timeout"] = timeout
            seen["key"] = ep["api_key"]
            seen.setdefault("mode", "models")

        def list_models(self):
            if seen["mode"] == "models":
                return ["m", "m2"]
            raise RuntimeError("GET /v1/models HTTP 500: proxy error")

        def ping(self):
            if seen["mode"] == "chat_ok":
                return ChatResult(ok=True, status_code=200, content="收到", reasoning="",
                                  tool_calls=[], finish_reason="stop",
                                  usage=normalize_usage({}), latency_s=0.02,
                                  error=None, error_type=None, model="m",
                                  response_id="", attempts=1)
            if seen["mode"] == "chat_err":
                return ChatResult(ok=False, status_code=401, content="", reasoning="",
                                  tool_calls=[], finish_reason=None,
                                  usage=normalize_usage({}), latency_s=0.02,
                                  error="HTTP 401: bad key", error_type="auth",
                                  model="m", response_id="", attempts=1)
            raise AssertionError("models 可用时不应再发 chat 探测")

    monkeypatch.setattr(runner, "client_from_endpoint", lambda ep, timeout=600: FakeC(ep, timeout))
    # 1) GET /v1/models 可用：直接返回模型列表（不消耗 token）
    r = svc.test_endpoint("ep-t")
    assert r["ok"] is True and r["method"] == "models"
    assert r["models"] == ["m", "m2"] and r["status_code"] == 200
    assert seen == {"base": "https://t/api", "timeout": 30, "key": "sk-1234567890", "mode": "models"}
    # 2) 网关不开放 /v1/models（500）→ 退回一次极短 chat 探测；端点实际可用 → ok
    seen["mode"] = "chat_ok"
    r = svc.test_endpoint("ep-t")
    assert r["ok"] is True and r["method"] == "chat" and r["status_code"] == 200
    assert r["reply"] == "收到" and r["models"] == []
    assert "500" in r["models_error"] and "/v1/models" in r["models_error"]
    # 3) chat 也不通 → 明确报错（带状态码与 /v1/models 的失败原因）
    seen["mode"] = "chat_err"
    r = svc.test_endpoint("ep-t")
    assert r["ok"] is False and r["status_code"] == 401
    assert "401" in r["error"] and "/v1/models" in r["error"]
    with pytest.raises(ValueError):
        svc.test_endpoint("no-such-endpoint")


def test_service_run_dry_list_delete(store, svc, demo_suites):
    svc.save_endpoint({"name": "ep-run", "base_url": "https://r/api", "model": "m-run",
                       "api_key": "sk-1234567890"})

    # dry_run 不落库、不请求
    d = svc.dry_run("ep-run", suites=["demo"], limit=2)
    assert d["dry"] is True and d["plan"]["demo"]["cases"] == 2
    assert svc.list_runs() == []

    fc = FakeChatClient(responder=lambda m, p: _chat_ok("not-ok", reasoning=""))
    run = svc.run("ep-run", suites="demo", limit=2, seed=0, conc=2, client=fc,
                  log=_quiet)
    rid = run["id"]
    assert run["status"] == "ok" and run["summary"]["totals"]["cases"] == 2
    assert len(fc.calls) == 2
    runs = svc.list_runs()
    assert [r["id"] for r in runs] == [rid]
    assert svc.get_run(rid)["id"] == rid
    assert svc.list_runs(endpoint="other") == []
    txt = svc.render_run(rid)
    assert rid in txt and "demo" in txt and "合计" in txt
    txt = svc.render_run(rid, failures_only=True)
    assert "未通过用例（2 / 2）" in txt and "demo:00" in txt

    raw = svc.raw_path(rid, "demo")
    assert os.path.isfile(raw)
    raw_dir = os.path.dirname(raw)
    assert os.path.isdir(raw_dir)
    assert svc.delete_run(rid) is True
    assert svc.get_run(rid) is None
    assert not os.path.exists(raw_dir)
    assert svc.delete_run(rid) is False
    with pytest.raises(ValueError):
        svc.render_run(rid)
    with pytest.raises(ValueError):
        svc.run("no-such-endpoint", suites="demo", limit=1, client=FakeChatClient(),
                log=_quiet)
    with pytest.raises(ValueError):
        svc.run("ep-run", suites="no_such_suite", limit=1, client=FakeChatClient(), log=_quiet)


def test_service_run_passes_conc_and_cancel(store, svc, demo_suites):
    svc.save_endpoint({"name": "ep-c", "base_url": "https://r/api", "model": "m"})
    ev = threading.Event()
    started = []
    bar = threading.Barrier(2, timeout=5)     # 并发 2 → 两个在途请求都已发出后才触发中断

    def responder(m, p):
        bar.wait()
        ev.set()          # 两个在途请求返回前请求中断，第 3 题不再提交
        return _chat_ok("ok", reasoning="")

    fc = FakeChatClient(responder=responder)
    run = svc.run("ep-c", suites="demo", limit=3, seed=0, conc=2, client=fc, log=_quiet,
                  cancel=ev, on_start=started.append)
    assert started == [run["id"]]
    assert run["config"]["conc"] == 2
    assert run["status"] == "cancelled"
    assert len(fc.calls) == 2
    s = run["summary"]
    assert s["cancelled"] is True and s["planned_cases"] == 3 and s["completed_cases"] == 2
    assert s["totals"]["cases"] == 2 and s["totals"]["passed"] == 2
    assert "2/3" in (run["error"] or "")
    assert len(store.get_eval_cases(run["id"])) == 2


def test_service_repair_cases_from_raw_restores_details(store, svc, demo_suites):
    svc.save_endpoint({"name": "ep-rep", "base_url": "https://r/api", "model": "m"})
    fc = FakeChatClient(responder=lambda m, p: _chat_ok("ok", reasoning=""))
    run = svc.run("ep-rep", suites="demo", limit=2, seed=0, client=fc, log=_quiet)
    rid = run["id"]
    orig = {c["case_key"]: c for c in store.get_eval_cases(rid)}
    assert sorted(orig) == ["demo:00", "demo:01"]
    # 模拟“有通过率但没有用例详情”：只有 run 行（summary 含通过率/tokens），eval_cases 为空
    store.delete_eval_run(rid)               # 级联删掉 eval_cases（原始 JSONL 保留）
    store.save_eval_run(run)
    assert store.get_eval_run(rid, with_cases=True)["cases"] == []
    assert run["summary"]["totals"]["passed"] == 2

    rep = svc.repair_cases(rid)
    assert rep == {"runs": 1, "inserted": 2, "skipped": 0}
    cases = {c["case_key"]: c for c in store.get_eval_cases(rid)}
    assert sorted(cases) == ["demo:00", "demo:01"]
    for key, c in cases.items():
        o = orig[key]
        assert c["suite"] == o["suite"] and c["kind"] == o["kind"] and c["status"] == o["status"]
        assert c["score"] == o["score"] and c["payload"] == o["payload"]
        assert c["response"] == o["response"]
        assert c["raw_file"] == o["raw_file"] and c["duration_s"] == o["duration_s"]
    # 再跑一次幂等：已存在的用例不重复补、不覆盖
    rep2 = svc.repair_cases(rid)
    assert rep2["inserted"] == 0 and rep2["skipped"] == 2
    assert len(store.get_eval_cases(rid)) == 2
    # 全部 run 扫描模式
    rep3 = svc.repair_cases()
    assert rep3["inserted"] == 0
    # 不存在的 run：不抛错，补 0 条
    assert svc.repair_cases("E00000000000000000") == {"runs": 0, "inserted": 0, "skipped": 0}


def test_service_compare_and_catalog(store, svc, demo_suites):
    svc.save_endpoint({"name": "ep-cmp", "base_url": "https://r/api", "model": "m"})
    a = svc.run("ep-cmp", suites="demo", limit=3, seed=0, client=FakeChatClient(), log=_quiet)
    b = svc.run("ep-cmp", suites="demo", limit=3, seed=0, client=FakeChatClient(), log=_quiet)
    cmp = svc.compare(a["id"], b["id"])
    assert cmp["total"]["n_paired"] == 3
    assert cmp["warnings"] == []
    t = cmp["total"]
    assert t["both_fail"] + t["both_pass"] + t["a_only"] + t["b_only"] == 3
    txt = svc.render_compare(a["id"], b["id"])
    assert "配对对比" in txt and "合计" in txt and a["id"] in txt
    # 不同参数（limit 不同但前 1 题相同）→ 按共同且 check 一致的题配对
    c = svc.run("ep-cmp", suites="demo", limit=1, seed=0, client=FakeChatClient(), log=_quiet)
    cmp2 = svc.compare(a["id"], c["id"])
    assert cmp2["total"]["n_paired"] == 1
    assert cmp2["unpaired_a"] == 2 and cmp2["unpaired_b"] == 0

    cat = suite_catalog()
    assert [x["name"] for x in cat] == suites_mod.ALL_SUITES
    assert all(x["label"] for x in cat)
    by_name = {x["name"]: x for x in cat}
    assert len(cat) == 4
    # 精简后 4 个套件，默认共 172 题（catalog 不能触发数据下载）
    assert {k: v["default_cases"] for k, v in by_name.items()} == {
        "supergpqa": 100, "aime": 40, "longctx_agg": 12, "jsonschema_bench": 20,
    }
    assert sum(x["default_cases"] for x in cat) == 172
    for n in ("supergpqa", "jsonschema_bench"):
        assert by_name[n]["short"] and by_name[n]["desc"]
        assert set(by_name[n]) == {"name", "label", "short", "desc", "tier", "tag", "default_cases"}
        assert by_name[n]["tier"] == "tier1" and by_name[n]["tag"] == "开源基准"
        assert "group" not in by_name[n]
    assert "开源" in by_name["supergpqa"]["label"] and "100 题" in by_name["supergpqa"]["label"]
    assert "JSONSchemaBench" in by_name["jsonschema_bench"]["label"] and "20 题" in by_name["jsonschema_bench"]["label"]
    for n in ("aime", "longctx_agg"):
        assert by_name[n]["tier"] == "tier1"
        assert by_name[n]["tag"] and by_name[n]["short"]
    for n in by_name:
        # 卡片介绍 ≤50 字：只说考什么能力 + 怎么判分
        assert len(by_name[n]["desc"]) <= 50, (n, len(by_name[n]["desc"]))
        assert by_name[n]["desc"].startswith("考"), n
    # 已删除的旧套件不在目录里
    assert set(by_name) == {"supergpqa", "aime", "longctx_agg", "jsonschema_bench"}
    assert suites_mod.SUITE_OPTIONS == {
        "supergpqa": (),
        "aime": (),
        "longctx_agg": (),
        "jsonschema_bench": ("cats", "max_schema_chars", "min_schema_chars"),
    }
    # 分层目录：单层 open(172)，题量之和与套件目录一致
    tiers = tier_catalog()
    assert [t["spec"] for t in tiers] == ["open"]
    assert [t["tier"] for t in tiers] == ["tier1"]
    by_tier = {t["spec"]: t for t in tiers}
    assert by_tier["open"]["suites"] == suites_mod.ALL_SUITES
    for spec, want in (("open", 172),):
        assert sum(by_name[n]["default_cases"] for n in by_tier[spec]["suites"]) == want
        assert by_tier[spec]["label"] and by_tier[spec]["desc"]
        assert set(by_tier[spec]) == {"tier", "spec", "label", "desc", "suites"}


# =====================================================================
# storage：eval_endpoints / eval_runs / eval_cases 往返
# =====================================================================


def test_storage_endpoint_roundtrip(store):
    ep = normalize_endpoint({"name": "ds-ep", "display_name": "显示名", "provider": "vllm",
                             "base_url": "https://h/api", "api_key": "sk-keepme12345",
                             "model": "M", "context_window": "262144", "max_tokens": "32764",
                             "temperature": "0.3", "price_in": "2", "price_out": "8",
                             "extra": {"note": "n", "nested": {"a": 1}}})
    store.upsert_eval_endpoint(ep)
    got = store.get_eval_endpoint("ds-ep")
    assert got["display_name"] == "显示名" and got["provider"] == "vllm"
    assert got["api_key"] == "sk-keepme12345" and got["base_url"] == "https://h/api"
    assert got["context_window"] == 262144 and got["max_tokens"] == 32764
    assert got["temperature"] == 0.3 and got["price_in"] == 2.0 and got["price_out"] == 8.0
    assert got["extra"] == {"note": "n", "nested": {"a": 1}}
    assert got["created_at"]
    # upsert 更新保留 created_at
    created = got["created_at"]
    store.upsert_eval_endpoint(dict(ep, display_name="新名字", temperature=0.0))
    got2 = store.get_eval_endpoint("ds-ep")
    assert got2["display_name"] == "新名字" and got2["temperature"] == 0.0
    assert got2["created_at"] == created
    # 未填的数值列存 0（context_window/max_tokens），价格保持 NULL
    store.upsert_eval_endpoint(normalize_endpoint(
        {"name": "ds-ep2", "base_url": "https://h/api", "model": "M"}))
    g3 = store.get_eval_endpoint("ds-ep2")
    assert g3["context_window"] == 0 and g3["max_tokens"] == 0
    assert g3["price_in"] is None and g3["price_out"] is None and g3["extra"] == {}
    assert [e["name"] for e in store.list_eval_endpoints()] == ["ds-ep", "ds-ep2"]
    assert store.delete_eval_endpoint("ds-ep2") is True
    assert store.delete_eval_endpoint("ds-ep2") is False
    assert store.get_eval_endpoint("ds-ep2") is None


def test_storage_run_and_cases_roundtrip(store):
    run = {"id": "E20260101000000001", "endpoint": "ep", "model": "m",
           "collected_at": "2026-01-01 00:00:00", "status": "running",
           "suites": ["bfcl", "jsonschema_bench"],
           "config": {"seed": 0, "repeat": 1,
                      "options": {"jsonschema_bench": {"max_schema_chars": 16000}}},
           "summary": {}, "error": None, "started_at": "2026-01-01 00:00:00",
           "finished_at": ""}
    store.save_eval_run(run)
    assert store.has_eval_run(run["id"]) is True
    got = store.get_eval_run(run["id"])
    assert got["suites"] == ["bfcl", "jsonschema_bench"]
    assert got["config"]["options"]["jsonschema_bench"]["max_schema_chars"] == 16000
    assert got["status"] == "running" and "cases" not in got
    # 更新状态与 summary
    store.save_eval_run(dict(run, status="ok", summary={"totals": {"cases": 2}},
                             finished_at="2026-01-01 00:00:05"))
    got = store.get_eval_run(run["id"])
    assert got["status"] == "ok" and got["summary"]["totals"]["cases"] == 2
    assert got["finished_at"] == "2026-01-01 00:00:05"

    # 用例写入（payload/response/score 为 JSON 往返）
    for i, suite in enumerate(["bfcl", "jsonschema_bench", "bfcl"]):
        store.save_eval_case({
            "run_id": run["id"], "case_key": "%s:%d" % (suite, i), "suite": suite,
            "kind": "k", "status": "ok",
            "payload": {"meta": {"i": i}, "check": {"c": i}, "prompt_chars": 10},
            "response": {"ok": True, "content": "x"},
            "score": {"pass": i != 1, "score": 0.0 if i == 1 else 1.0, "checks": []},
            "raw_file": "/tmp/x.jsonl", "duration_s": 0.1})
    cases = store.get_eval_cases(run["id"])
    assert len(cases) == 3
    assert [c["case_key"] for c in cases] == ["bfcl:0", "bfcl:2", "jsonschema_bench:1"]
    by_key = {c["case_key"]: c for c in cases}
    assert by_key["jsonschema_bench:1"]["score"]["pass"] is False
    tc = store.get_eval_cases(run["id"], suite="bfcl")
    assert [c["case_key"] for c in tc] == ["bfcl:0", "bfcl:2"]
    assert tc[0]["payload"]["check"] == {"c": 0} and tc[0]["response"]["content"] == "x"
    assert tc[0]["duration_s"] == 0.1
    with_cases = store.get_eval_run(run["id"], with_cases=True)
    assert len(with_cases["cases"]) == 3
    # 同 case_key 重跑覆盖（不产生重复行）
    store.save_eval_case({"run_id": run["id"], "case_key": "bfcl:0", "suite": "bfcl",
                          "kind": "k", "status": "ok", "payload": {},
                          "response": {"content": "new"}, "score": {"pass": True},
                          "raw_file": "", "duration_s": 0.2})
    assert len(store.get_eval_cases(run["id"])) == 3
    tc = store.get_eval_cases(run["id"], suite="bfcl")
    assert tc[0]["response"]["content"] == "new" and tc[0]["score"]["pass"] is True

    # 列表 / 过滤 / 排序 / 统计
    store.save_eval_run(dict(run, id="E20260101000000002", endpoint="ep2"))
    store.save_eval_run(dict(run, id="E20260101000000003", endpoint="ep"))
    assert [r["id"] for r in store.list_eval_runs()] == [
        "E20260101000000003", "E20260101000000002", "E20260101000000001"]
    assert [r["id"] for r in store.list_eval_runs(endpoint="ep2")] == ["E20260101000000002"]
    assert [r["id"] for r in store.list_eval_runs(limit=1)] == ["E20260101000000003"]
    assert store.stats()["eval_runs"] == 3
    # 删除运行（含 cases）
    assert store.delete_eval_run(run["id"]) is True
    assert store.has_eval_run(run["id"]) is False
    assert store.get_eval_run(run["id"]) is None
    assert store.get_eval_cases(run["id"]) == []
    assert store.delete_eval_run(run["id"]) is False
    assert store.stats()["eval_runs"] == 2


def test_storage_eval_case_fk_error_rolls_back(store):
    # 外键失败（run 行不存在）：必须回滚，不能把写事务挂在共享连接上挡住后续所有写入
    with pytest.raises(sqlite3.IntegrityError):
        store.save_eval_case({"run_id": "E-no-such-run", "case_key": "demo:00",
                              "suite": "demo", "kind": "k", "status": "ok",
                              "payload": {}, "response": {}, "score": {}, "raw_file": "",
                              "duration_s": 0.1})
    con2 = sqlite3.connect(store.db_path, timeout=0.05)
    try:
        con2.execute("BEGIN IMMEDIATE")     # 若仍有未结束的写事务这里会 database is locked
        con2.rollback()
    finally:
        con2.close()
    # 正常写入仍然可用
    store.save_eval_run({"id": "E20260101000000009", "endpoint": "ep", "model": "m",
                         "collected_at": "2026-01-01 00:00:00", "status": "ok",
                         "suites": ["demo"], "config": {}, "summary": {}, "error": None,
                         "started_at": "2026-01-01 00:00:00", "finished_at": ""})
    store.save_eval_case({"run_id": "E20260101000000009", "case_key": "demo:00",
                          "suite": "demo", "kind": "k", "status": "ok", "payload": {},
                          "response": {}, "score": {"pass": True}, "raw_file": "",
                          "duration_s": 0.1})
    assert [c["case_key"] for c in store.get_eval_cases("E20260101000000009")] == ["demo:00"]
    # 批量写入里混入坏 run_id → 整批回滚（不留半截），连接也不被脏事务占住
    with pytest.raises(sqlite3.IntegrityError):
        store.save_eval_cases([
            {"run_id": "E20260101000000009", "case_key": "demo:01", "suite": "demo",
             "kind": "k", "status": "ok", "payload": {}, "response": {}, "score": {},
             "raw_file": "", "duration_s": 0.1},
            {"run_id": "E-no-such-run", "case_key": "demo:02", "suite": "demo",
             "kind": "k", "status": "ok", "payload": {}, "response": {}, "score": {},
             "raw_file": "", "duration_s": 0.1},
        ])
    assert [c["case_key"] for c in store.get_eval_cases("E20260101000000009")] == ["demo:00"]
    con3 = sqlite3.connect(store.db_path, timeout=0.05)
    try:
        con3.execute("BEGIN IMMEDIATE")
        con3.rollback()
    finally:
        con3.close()
    # 空批量是 no-op
    store.save_eval_cases([])
    store.save_eval_cases(None)


# =====================================================================
# 精简基准套件：supergpqa / aime / longctx_agg / jsonschema_bench（离线小 fixture）
# =====================================================================


@pytest.fixture
def bench_cache(tmp_path, monkeypatch):
    """把基准数据缓存指到 tmp 目录并启用离线模式（缺数据直接报错，不联网）。"""
    root = tmp_path / "bench_cache"
    root.mkdir()
    monkeypatch.setenv("INFER_SOTA_BENCH_CACHE", str(root))
    monkeypatch.setenv("INFER_SOTA_OFFLINE", "1")
    return root


def test_bench_data_cache_and_offline(bench_cache):
    rel = "aime/aimo-validation-aime.parquet"
    with pytest.raises(RuntimeError):          # 离线 + 缺数据 → 报错，不发起下载
        bench_data.ensure(rel)
    assert bench_data.cache_root() == bench_cache
    p = bench_cache / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text('{"id": "x"}\n', encoding="utf-8")
    assert bench_data.ensure(rel) == p          # 已缓存 → 直接返回
    with pytest.raises(FileNotFoundError):
        bench_data.ensure("no_such/thing.bin")
    lic = {v[1] for v in bench_data.SOURCES.values()}
    assert lic <= {"apache-2.0", "mit", "odc-by"}
    # 只登记 4 套件所需数据源
    assert set(bench_data.SOURCES) == {
        "jsonschema_bench/Github_hard/test-00000-of-00001.parquet",
        "jsonschema_bench/Github_ultra/test-00000-of-00001.parquet",
        "aime/aimo-validation-aime.parquet",
        "supergpqa/SuperGPQA-all.jsonl",
    }
    for rel in ("aime/aimo-validation-aime.parquet", "supergpqa/SuperGPQA-all.jsonl"):
        url, url_lic, note = bench_data.SOURCES[rel]
        assert url.startswith("https://huggingface.co/datasets/") and url_lic and note
    assert bench_data.SOURCES["aime/aimo-validation-aime.parquet"][1] == "apache-2.0"
    assert bench_data.SOURCES["supergpqa/SuperGPQA-all.jsonl"][1] == "odc-by"
    assert bench_data.SOURCES["jsonschema_bench/Github_hard/test-00000-of-00001.parquet"][1] == "mit"
    # 已删除套件不再登记
    assert not any(k.startswith(("multi_if/", "bfcl/", "longbench_v2/", "nltk")) for k in bench_data.SOURCES)


def test_open_bench_suites_missing_data_offline(bench_cache):
    for mod in (jsb_suite, aime_suite, sgpqa_suite):
        assert callable(getattr(mod, "default_cases"))
        with pytest.raises(RuntimeError):
            mod.build_cases(seed=0)
    # 缺数据时 catalog 仍能给出默认题量（不触发数据加载）
    by_name = {x["name"]: x for x in suite_catalog()}
    assert set(by_name) == {"supergpqa", "aime", "longctx_agg", "jsonschema_bench"}
    assert by_name["aime"]["default_cases"] == 40
    assert by_name["supergpqa"]["default_cases"] == 100
    assert by_name["longctx_agg"]["default_cases"] == 12
    assert by_name["jsonschema_bench"]["default_cases"] == 20
    # longctx_agg 离线直接可构建（纯程序化）
    cs = lca_suite.build_cases(seed=0)
    assert len(cs) == 12 and all(c["suite"] == "longctx_agg" for c in cs)
    assert all(runner._case_prompt_snapshot(c) is None for c in cs)   # 长 prompt 不进 raw 快照


# ---------------- JSONSchemaBench ----------------

JSB_HARD_1 = json.dumps({"type": "object", "required": ["name", "age"],
                         "properties": {"name": {"type": "string"},
                                        "age": {"type": "integer", "minimum": 0}}})
JSB_HARD_2 = json.dumps({"type": "array", "minItems": 2, "items": {"type": "string"}})
JSB_TRIVIAL = json.dumps({"type": "object", "properties": {"x": {"type": "string"}}})
JSB_BAD = json.dumps({"type": "nonsense"})
JSB_BIG = json.dumps({"type": "object", "required": ["a"],
                      "properties": {"a": {"type": "string", "description": "x" * 100}}})
JSB_REF = json.dumps({"type": "object", "properties": {"a": {"$ref": "#/definitions/nope"}}})
JSB_K8S = json.dumps({"$schema": "http://json-schema.org/draft-07/schema#", "type": "object",
                      "required": ["apiVersion"], "properties": {"apiVersion": {"type": "string", "enum": ["v1"]}}})
JSB_SP = json.dumps({"type": "object", "required": ["e"], "properties": {"e": {"type": "string"}}})
JSB_ULTRA = json.dumps({"type": "object", "required": ["k"], "properties": {"k": {"type": "string"}}})


def _write_jsb_parquet(root, cat_dir, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq
    p = root / "jsonschema_bench" / cat_dir / "test-00000-of-00001.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"json_schema": [r[0] for r in rows], "unique_id": [r[1] for r in rows]}), p)


def _write_jsb(root):
    _write_jsb_parquet(root, "Github_hard", [
        (JSB_HARD_1, "gh_hard_1"), (JSB_HARD_2, "gh_hard_2"), (JSB_TRIVIAL, "gh_trivial"),
        (JSB_BAD, "gh_bad"), (JSB_BIG, "gh_big"), (JSB_REF, "gh_ref")])
    _write_jsb_parquet(root, "Github_ultra", [(JSB_ULTRA, "ultra_1")])


def test_jsonschema_bench_pool_and_build(bench_cache):
    _write_jsb(bench_cache)
    assert jsb_suite.default_cases(seed=0) == 20
    # 池过滤：{} 可合规 / 非法 schema / 不可解析 $ref 都不入池；字符上限/下限生效
    assert [u for u, _raw, _s in jsb_suite._pool("github_hard", 16000)] == ["gh_big", "gh_hard_1", "gh_hard_2"]
    assert [u for u, _raw, _s in jsb_suite._pool("github_hard", 80)] == ["gh_hard_2"]
    exp_min = sorted(u for u, raw in [("gh_big", JSB_BIG), ("gh_hard_1", JSB_HARD_1), ("gh_hard_2", JSB_HARD_2)]
                     if len(raw) >= 100)
    assert [u for u, _raw, _s in jsb_suite._pool("github_hard", 16000, min_chars=100)] == exp_min
    # 默认难子集：github_ultra 10 + 大号 github_hard 10（>=8000 字符）；小 fixture 的 hard 都不够大 → 只剩 ultra
    assert jsb_suite.DEFAULT_CATS == {"github_ultra": 10, "github_hard": 10}
    assert jsb_suite.BASE_CATS == {"github_ultra": 6, "github_hard": 5}
    assert jsb_suite.DEFAULT_MIN_SCHEMA_CHARS == {"github_hard": 8000}
    cases = jsb_suite.build_cases(seed=0)
    assert [c["case_key"] for c in cases] == ["jsb:github_ultra:ultra_1"]
    assert cases[0]["request"] == {"max_tokens": 4096}         # 不用 response_format / 约束解码
    p = cases[0]["messages"][0]["content"]
    assert p.startswith("Generate a JSON value that conforms to the following JSON Schema.")
    assert "Output only the JSON value" in p and JSB_ULTRA in p
    # 加回小号 hard（min_schema_chars=0）才可见
    with_hard = jsb_suite.build_cases(seed=0, cats={"github_hard": 2, "github_ultra": 1},
                                      min_schema_chars={"github_hard": 0})
    assert len(with_hard) == 3
    assert {c["kind"] for c in with_hard} == {"github_hard", "github_ultra"}
    hard_only = jsb_suite.build_cases(seed=0, cats={"github_hard": 2}, min_schema_chars={"github_hard": 0})
    assert len(hard_only) == 2 and all(c["suite"] == "jsonschema_bench" for c in hard_only)
    # 已删除的子集（kubernetes / snowplow）不再可抽 → 忽略，不产生用例
    assert jsb_suite.build_cases(seed=0, cats={"kubernetes": 1}, min_schema_chars={"github_hard": 0}) == []
    # 旧 11 题（ultra 6 + hard 5）的抽样序列不变：k<=BASE 时与旧版 `rng = Random(seed*SEED_MULT+29)` 完全一致
    pool_h = jsb_suite._pool("github_hard", 16000, min_chars=0)
    exp_old = sorted([x[0] for x in random.Random(0 * jsb_suite.SEED_MULT + 29).sample(pool_h, 2)])
    got = [c["case_key"] for c in jsb_suite.build_cases(seed=0, cats={"github_hard": 2},
                                                        min_schema_chars={"github_hard": 0})]
    assert got == ["jsb:github_hard:%s" % u for u in exp_old]
    # 扩题（k>BASE）时第二轮独立 rng 从剩余池补足、不丢弃第一轮旧题；总量受池大小封顶
    big = jsb_suite.build_cases(seed=0, cats={"github_hard": 5}, min_schema_chars={"github_hard": 0})
    assert len(big) == 3 and set(x["case_key"] for x in hard_only) <= set(x["case_key"] for x in big)
    # min/max 字符过滤：max=80 只留 gh_hard_2；min=100 只留够大的
    tiny = jsb_suite.build_cases(seed=0, cats={"github_hard": 9}, min_schema_chars={"github_hard": 0},
                                 max_schema_chars={"github_hard": 80})
    assert [x["case_key"] for x in tiny] == ["jsb:github_hard:gh_hard_2"]
    big2 = jsb_suite.build_cases(seed=0, cats={"github_hard": 9}, min_schema_chars={"github_hard": 100})
    assert [x["case_key"] for x in big2] == ["jsb:github_hard:%s" % u for u in exp_min]
    # 同 seed 可复现；换 seed 抽样变化（3 条 hard 池抽 1 条）
    opts = {"cats": {"github_hard": 1}, "min_schema_chars": {"github_hard": 0}}
    assert [x["case_key"] for x in jsb_suite.build_cases(seed=0, **opts)] == \
        [x["case_key"] for x in jsb_suite.build_cases(seed=0, **opts)]
    picks = {tuple(x["case_key"] for x in jsb_suite.build_cases(seed=s, **opts)) for s in range(8)}
    assert len(picks) == 3


def _jsb_case(schema):
    return {"case_key": "jsb:test:x", "suite": "jsonschema_bench", "kind": "test",
            "messages": [{"role": "user", "content": "x"}], "request": {"max_tokens": 2048},
            "check": {"unique_id": "x", "subset": "test", "schema": schema, "schema_chars": 0},
            "meta": {}}


def test_jsonschema_bench_score(monkeypatch):
    obj_case = _jsb_case({"type": "object", "required": ["a"],
                          "properties": {"a": {"type": "integer", "minimum": 1}}})
    ok = jsb_suite.score(obj_case, {"ok": True, "content": '{"a": 1}', "finish_reason": "stop"})
    assert ok["pass"] is True and ok["score"] == 1.0 and ok["status"] == "ok"
    assert _check_map(ok)["json_parse"]["pass"] and _check_map(ok)["schema_valid"]["pass"]
    # 围栏代码块也能抽出来
    fence = jsb_suite.score(obj_case, {"ok": True, "content": '```json\n{"a": 2}\n```', "finish_reason": "stop"})
    assert fence["pass"] is True and fence["score"] == 1.0
    # 可解析但不合规 → 0.2 部分分
    bad = jsb_suite.score(obj_case, {"ok": True, "content": '{"a": 0}', "finish_reason": "stop"})
    assert bad["pass"] is False and bad["score"] == 0.2
    assert _check_map(bad)["json_parse"]["pass"] is True and _check_map(bad)["schema_valid"]["pass"] is False
    # 不是 JSON → 0 分
    nope = jsb_suite.score(obj_case, {"ok": True, "content": "nope", "finish_reason": "stop"})
    assert nope["pass"] is False and nope["score"] == 0.0 and _check_map(nope)["json_parse"]["pass"] is False
    # 被截断 → 不算通过
    tr = jsb_suite.score(obj_case, {"ok": True, "content": '{"a": 1}', "finish_reason": "length"})
    assert tr["pass"] is False and _check_map(tr)["not_truncated"]["pass"] is False
    # 数组 schema
    arr_case = _jsb_case({"type": "array", "minItems": 2, "items": {"type": "integer"}})
    assert jsb_suite.score(arr_case, {"ok": True, "content": "[1, 2]", "finish_reason": "stop"})["pass"] is True
    assert jsb_suite.score(arr_case, {"ok": True, "content": "[1]", "finish_reason": "stop"})["score"] == 0.2
    # 按 $schema 选 draft-07 validator
    d7 = _jsb_case({"$schema": "http://json-schema.org/draft-07/schema#", "type": "object",
                    "required": ["x"], "properties": {"x": {"type": "number"}}})
    assert jsb_suite.score(d7, {"ok": True, "content": '{"x": 1.5}', "finish_reason": "stop"})["pass"] is True
    assert jsb_suite.score(d7, {"ok": True, "content": '{"x": "s"}', "finish_reason": "stop"})["score"] == 0.2
    # 校验器异常（远程 $ref 等）→ unsupported
    def boom(_schema):
        raise RuntimeError("remote ref not allowed")
    monkeypatch.setattr(jsb_suite, "_validator_for", boom)
    uns = jsb_suite.score(obj_case, {"ok": True, "content": '{"a": 1}', "finish_reason": "stop"})
    assert uns["status"] == "unsupported" and uns["pass"] is False and uns["score"] == 0.0
    monkeypatch.undo()
    err = jsb_suite.score(obj_case, {"ok": False, "error": "HTTP 500"})
    assert err["status"] == "error" and err["pass"] is False and err["score"] == 0.0


def test_open_bench_suites_dry_run_plan(bench_cache):
    """runner.build_plan 走统一入口（options 过滤 + 指纹），4 个精简套件都能出计划。"""
    _write_supergpqa(bench_cache)
    _write_aime_parquet(bench_cache)
    _write_jsb(bench_cache)
    _BENCH_OPT = {"jsonschema_bench": {"cats": {"github_hard": 2}, "min_schema_chars": {"github_hard": 0}},
                  "unknown_suite": {"x": 1}}
    plan = runner.build_plan(["supergpqa", "aime", "longctx_agg", "jsonschema_bench"], seed=0,
                             limit=2, options=_BENCH_OPT)
    assert list(plan) == ["supergpqa", "aime", "longctx_agg", "jsonschema_bench"]
    assert [len(v) for v in plan.values()] == [2, 2, 2, 2]
    assert all(c["suite"] == "supergpqa" for c in plan["supergpqa"])
    assert all(c["case_key"].startswith("lca:agg:") for c in plan["longctx_agg"])
    ps = runner.plan_summary(plan)
    assert ps["longctx_agg"]["approx_prompt_chars"] > 0 and ps["jsonschema_bench"]["cases"] == 2
    fp = runner.dataset_fingerprint(plan, 0, 1)
    assert re.fullmatch(r"[0-9a-f]{16}", fp)
    assert runner.dataset_fingerprint(runner.build_plan(
        ["supergpqa", "aime", "longctx_agg", "jsonschema_bench"], seed=0, limit=2,
        options=_BENCH_OPT), 0, 1) == fp
    # 改选项 → 换指纹
    plan2 = runner.build_plan(["supergpqa", "aime", "longctx_agg", "jsonschema_bench"], seed=0,
                              limit=2, options=dict(_BENCH_OPT, jsonschema_bench={"cats": {"github_ultra": 1}}))
    assert runner.dataset_fingerprint(plan2, 0, 1) != fp


# =====================================================================
# 第二层 · AIME 数学精确答案（固定 40 题）
# =====================================================================


def _write_aime_parquet(root):
    """90 道有效题（2022–2024 × I/II × 15）+ 3 行无效题（非整数答案 / 空答案 / 超范围）。"""
    import pyarrow as pa
    import pyarrow.parquet as pq
    rows = {"id": [], "problem": [], "solution": [], "answer": [], "url": []}
    for year in (2022, 2023, 2024):
        for paper in ("I", "II"):
            for num in range(1, 16):
                val = (year * 137 + num * 53 + (3 if paper == "II" else 0)) % 1000
                rows["id"].append("%d-%s-%d" % (year, paper, num))
                rows["problem"].append(
                    "Let x be the integer with x = %d (mod 97). Find x. [%d AIME %s Problem %d]"
                    % (num, year, paper, num))
                rows["solution"].append("Work: x = %d." % val)
                rows["answer"].append("%03d" % val)
                rows["url"].append(
                    "https://artofproblemsolving.com/wiki/index.php/%d_AIME_%s_Problems/Problem_%d"
                    % (year, paper, num))
    rows["id"] += ["bad-1", "bad-2", "bad-3"]
    rows["problem"] += ["Broken problem 1", "Broken problem 2", "Broken problem 3"]
    rows["solution"] += ["-", "-", "-"]
    rows["answer"] += ["080 or 081 (both were accepted)", "", "1000"]
    rows["url"] += [
        "https://artofproblemsolving.com/wiki/index.php/2022_AIME_I_Problems/Problem_99",
        "https://artofproblemsolving.com/wiki/index.php/2022_AIME_I_Problems/Problem_98",
        "https://artofproblemsolving.com/wiki/index.php/2022_AIME_I_Problems/Problem_97",
    ]
    p = root / "aime" / "aimo-validation-aime.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(rows), p)


def test_aime_pool_and_build_cases(bench_cache):
    _write_aime_parquet(bench_cache)
    pool = aime_suite.load_pool()
    assert len(pool) == 90
    assert [(r["year"], r["paper"], r["num"]) for r in pool] == sorted(
        (r["year"], r["paper"], r["num"]) for r in pool)
    assert all(isinstance(r["answer"], int) and 0 <= r["answer"] <= 999 for r in pool)
    assert all(r["answer_raw"].isdigit() for r in pool)
    assert any(r["answer_raw"].startswith("0") for r in pool)      # 前导零（如 "067"）保留在 answer_raw
    assert len({r["answer_raw"] for r in pool}) > 1

    assert aime_suite.default_cases(seed=0) == 40
    cases = aime_suite.build_cases(seed=0)
    assert len(cases) == 40
    # 六套卷固定 7 / 7 / 7 / 7 / 6 / 6，覆盖 2022–2024 全部六套卷
    kinds = {}
    for c in cases:
        kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
    assert kinds == {"2022-I": 7, "2022-II": 7, "2023-I": 7, "2023-II": 7,
                     "2024-I": 6, "2024-II": 6}
    assert len({c["case_key"] for c in cases}) == 40
    for c in cases:
        assert c["suite"] == "aime" and c["case_key"].startswith("aime:")
        chk = c["check"]
        assert c["case_key"] == "aime:%d-%s-%02d" % (chk["year"], chk["paper"], chk["num"])
        assert c["kind"] == "%d-%s" % (chk["year"], chk["paper"])
        assert isinstance(chk["answer"], int) and 0 <= chk["answer"] <= 999
        assert chk["answer"] == int(chk["answer_raw"])
        assert chk["id"] == "%d-%s-%d" % (chk["year"], chk["paper"], chk["num"])
        assert chk["url"].endswith("/%d_AIME_%s_Problems/Problem_%d" % (
            chk["year"], chk["paper"], chk["num"]))
        assert c["request"] == {"max_tokens": aime_suite.MAX_TOKENS} == {"max_tokens": 24576}
        prompt = c["messages"][0]["content"]
        assert len(c["messages"]) == 1 and c["messages"][0]["role"] == "user"
        assert "\\boxed{}" in prompt and "0 to 999" in prompt
        assert "[%d AIME %s Problem %d]" % (chk["year"], chk["paper"], chk["num"]) in prompt
        assert c["meta"]["problem_chars"] == len("Let x be the integer with x = %d (mod 97). Find x. [%d AIME %s Problem %d]"
                                                 % (chk["num"], chk["year"], chk["paper"], chk["num"]))
    # 固定 40 题：与评测 seed 无关（同数据 → 同题序 / 同题面 / 同 check）
    for s in (1, 7, 12345):
        other = aime_suite.build_cases(seed=s)
        assert [(c["case_key"], c["messages"][0]["content"], c["check"]) for c in other] == \
               [(c["case_key"], c["messages"][0]["content"], c["check"]) for c in cases]
    # 题号不重复（同卷内抽样无放回）
    assert len({(c["check"]["year"], c["check"]["paper"], c["check"]["num"]) for c in cases}) == 40
    # limit 截断
    assert [c["case_key"] for c in aime_suite.build_cases(limit=5)] == [c["case_key"] for c in cases[:5]]


@pytest.mark.parametrize("text,expect", [
    ("Work...\n\\boxed{042}", 42),
    ("The final answer is $116$.", 116),
    ("Therefore I get \\boxed{\\text{116}}", 116),
    ("Thus **87**", 87),
    ("After simplifying:\n42", 42),
    ("so the remainder is 7", 7),
    ("\\boxed{7} and earlier \\boxed{9}", 9),
    ("Answer: 004", 4),
    ("no digits here", None),
    ("", None),
])
def test_aime_extract_answer(text, expect):
    got, _how = aime_suite.extract_answer(text)
    assert got == expect


def test_aime_score(bench_cache):
    _write_aime_parquet(bench_cache)
    c = aime_suite.build_cases()[0]
    want = c["check"]["answer"]
    ok = aime_suite.score(c, {"ok": True, "content": "Long reasoning...\n\\boxed{%03d}" % want,
                              "finish_reason": "stop"})
    assert ok["pass"] is True and ok["score"] == 1.0 and ok["status"] == "ok"
    assert {ch["name"]: ch["pass"] for ch in ok["checks"]} == {
        "answer_extract": True, "answer_match": True}
    # 前导零写法 \\boxed{067} 与整数 67 等价
    c0 = dict(c, check=dict(c["check"], answer=7, answer_raw="007"))
    z = aime_suite.score(c0, {"ok": True, "content": "\\boxed{007}", "finish_reason": "stop"})
    assert z["pass"] is True and z["score"] == 1.0
    # 答错 → pass False / score 0（二值）
    wrong = (want + 1) % 1000
    res = aime_suite.score(c, {"ok": True, "content": "\\boxed{%03d}" % wrong, "finish_reason": "stop"})
    assert res["pass"] is False and res["score"] == 0.0
    assert _check_map(res)["answer_match"]["pass"] is False
    assert _check_map(res)["answer_extract"]["pass"] is True
    # 抽不到答案
    nil = aime_suite.score(c, {"ok": True, "content": "I cannot solve it.", "finish_reason": "stop"})
    assert nil["pass"] is False and nil["score"] == 0.0 and _check_map(nil)["answer_extract"]["pass"] is False
    # 截断（即使抽到正确答案也判失败）
    tr = aime_suite.score(c, {"ok": True, "content": "\\boxed{%03d}" % want, "finish_reason": "length"})
    assert tr["pass"] is False and tr["score"] == 0.0 and _check_map(tr)["not_truncated"]["pass"] is False
    # 请求失败 → error（runner 会 pop status）
    err = aime_suite.score(c, {"ok": False, "error": "HTTP 500"})
    assert err["status"] == "error" and err["pass"] is False and err["score"] == 0.0
    # 缺 "ok" 字段也按失败处理
    err2 = aime_suite.score(c, {"content": "\\boxed{%03d}" % want})
    assert err2["status"] == "error" and err2["pass"] is False


# =====================================================================
# 第二层 · SuperGPQA 学科十选一（按 seed 分层抽 40 题）
# =====================================================================

SGPQA_DISCS = (("Science", 30), ("Engineering", 20), ("Medicine", 10))


def _write_supergpqa(root, disc_counts=None):
    """60 道有效题（Science 30 / Engineering 20 / Medicine 10）+ 7 行无效行。"""
    disc_counts = disc_counts or SGPQA_DISCS
    p = root / "supergpqa" / "SuperGPQA-all.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for disc, n in disc_counts:
        for i in range(n):
            opts = ["%s candidate %d for item %02d" % (disc, j, i) for j in range(10)]
            letter = sgpqa_suite.LETTERS[(i * 3 + len(disc)) % 10]
            idx = sgpqa_suite.LETTERS.index(letter)
            lines.append(json.dumps({
                "uuid": "%s-%03d" % (disc[:3].lower(), i),
                "question": "Which option about %s item %02d is correct?" % (disc, i),
                "options": opts, "answer": opts[idx], "answer_letter": letter,
                "discipline": disc, "field": "field-" + disc, "subfield": "sub-" + disc,
                "difficulty": ("easy", "middle", "hard")[i % 3], "is_calculation": bool(i % 2),
            }))

    def bad(uuid, **kw):
        base = {"uuid": uuid, "question": "Q?", "options": ["o%d" % j for j in range(10)],
                "answer": "o0", "answer_letter": "A", "discipline": "Science", "field": "f",
                "subfield": "s", "difficulty": "easy", "is_calculation": False}
        base.update(kw)
        return json.dumps(base)

    lines += [
        bad("bad-9opts", options=["o%d" % j for j in range(9)], answer="o0"),          # 只有 9 个选项
        bad("bad-dup", options=["o0", "o0"] + ["o%d" % j for j in range(2, 10)]),      # 重复选项
        bad("bad-emptyopt", options=[""] + ["o%d" % j for j in range(1, 10)], answer=""),
        bad("bad-letter", answer_letter="K"),                                          # 非法字母
        bad("bad-mismatch", answer="WRONG TEXT"),                                      # 字母与文本不符
        bad("bad-question", question="   "),                                           # 空题干
        "{not valid json",                                                             # 坏行
        "",
    ]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def test_supergpqa_pool_and_allocate(bench_cache):
    _write_supergpqa(bench_cache)
    pool = sgpqa_suite.load_pool()
    assert len(pool) == 60
    assert [r["uuid"] for r in pool] == sorted(r["uuid"] for r in pool)
    assert not any(r["uuid"].startswith("bad-") for r in pool)
    for r in pool:
        assert len(r["options"]) == 10 and len(set(r["options"])) == 10
        assert r["answer_letter"] in sgpqa_suite.LETTERS
        assert r["options"][sgpqa_suite.LETTERS.index(r["answer_letter"])] == r["answer"]
        assert r["discipline"] in ("Science", "Engineering", "Medicine")
        assert r["question"] and r["field"].startswith("field-") and r["subfield"].startswith("sub-")
        assert r["difficulty"] in ("easy", "middle", "hard") and isinstance(r["is_calculation"], bool)
    # 最大余数法分配 40 个名额：Science 20 / Engineering 13 / Medicine 7
    alloc = sgpqa_suite.allocate_by_group({"Science": 30, "Engineering": 20, "Medicine": 10}, 40)
    assert alloc == {"Science": 20, "Engineering": 13, "Medicine": 7}
    assert sum(alloc.values()) == 40 and all(alloc[d] <= n for d, n in
                                             (("Science", 30), ("Engineering", 20), ("Medicine", 10)))
    # 余数相同按学科名排序；名额不超过池大小
    assert sgpqa_suite.allocate_by_group({"C": 1, "A": 1, "B": 1}, 2) == {"A": 1, "B": 1, "C": 0}
    assert sgpqa_suite.allocate_by_group({"A": 1, "B": 50}, 40) == {"A": 1, "B": 39}
    assert sgpqa_suite.allocate_by_group({}, 40) == {}
    assert sgpqa_suite.allocate_by_group({"A": 5}, 0) == {"A": 0}


def test_supergpqa_build_cases(bench_cache):
    # 池 120 题（Science 60 / Engineering 40 / Medicine 20）→ 默认抽 100 题
    disc_counts = (("Science", 60), ("Engineering", 40), ("Medicine", 20))
    _write_supergpqa(bench_cache, disc_counts=disc_counts)
    assert sgpqa_suite.default_cases(seed=0) == 100
    assert sgpqa_suite.BASE_CASES == 40 and sgpqa_suite.DEFAULT_CASES == 100
    cases = sgpqa_suite.build_cases(seed=0)
    assert len(cases) == 100
    kinds = {}
    for c in cases:
        kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
    assert kinds == {"Science": 50, "Engineering": 33, "Medicine": 17}
    # 按 (discipline, uuid) 排序（与抽取顺序无关的稳定展示顺序）
    assert [(c["check"]["discipline"], c["check"]["uuid"]) for c in cases] == \
           sorted((c["check"]["discipline"], c["check"]["uuid"]) for c in cases)
    assert len({c["case_key"] for c in cases}) == 100

    # 原始有效行（按 uuid）
    orig = {}
    for line in (bench_cache / "supergpqa" / "SuperGPQA-all.jsonl").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if str(r.get("uuid", "")).startswith("bad-"):
            continue
        orig[r["uuid"]] = r
    assert len(orig) == 120

    for c in cases:
        chk = c["check"]
        o = orig[chk["uuid"]]
        assert c["suite"] == "supergpqa" and c["case_key"] == "sgpqa:" + chk["uuid"]
        assert c["kind"] == chk["discipline"] == o["discipline"]
        assert c["request"] == {"max_tokens": sgpqa_suite.MAX_TOKENS} == {"max_tokens": 16384}
        assert chk["answer"] in sgpqa_suite.LETTERS
        assert chk["answer_text"] == o["answer"]
        assert chk["original_letter"] == o["answer_letter"]
        assert chk["field"] == o["field"] and chk["subfield"] == o["subfield"]
        assert chk["difficulty"] == o["difficulty"] and chk["is_calculation"] == o["is_calculation"]
        prompt = c["messages"][0]["content"]
        assert o["question"] in prompt and "Answer: X" in prompt
        # 选项重排：prompt 里 A–J 十行恰为原始 10 个选项的一个排列，且答案字母那行的文本 == 正确答案文本
        lines = re.findall(r"(?m)^([A-J])\. (.+)$", prompt)
        assert [x[0] for x in lines] == list(sgpqa_suite.LETTERS)
        mapped = dict(lines)
        assert len(mapped) == 10
        assert set(mapped.values()) == set(o["options"])
        assert mapped[chk["answer"]] == chk["answer_text"] == o["options"][
            sgpqa_suite.LETTERS.index(o["answer_letter"])]
        # 新答案下标与字母一致
        assert sgpqa_suite.LETTERS.index(chk["answer"]) == c["meta"]["answer_index"]
        assert list(mapped.values())[c["meta"]["answer_index"]] == chk["answer_text"]
    # 旧 40 题子集不变：第一轮抽样（tag=0，rng=Random(seed*SEED_MULT+131)，40 名额按学科比例）
    # 与旧版 40 题算法逐题一致，且这 40 题全部包含在 100 题里
    pool = sgpqa_suite.load_pool()
    groups = {}
    for r in pool:
        groups.setdefault(r["discipline"], []).append(r)
    rng = random.Random(0 * sgpqa_suite.SEED_MULT + 131)
    alloc = sgpqa_suite.allocate_by_group({d: len(v) for d, v in groups.items()}, 40)
    assert alloc == {"Science": 20, "Engineering": 13, "Medicine": 7}
    old_picked = []
    for disc in sorted(groups):
        old_picked.extend(rng.sample(groups[disc], alloc[disc]))
    old_keys = set("sgpqa:" + r["uuid"] for r in old_picked)
    assert len(old_keys) == 40 and old_keys <= set(c["case_key"] for c in cases)
    # pool 不足 100 题时按池大小截断（60 题池 → 60 题）
    _write_supergpqa(bench_cache)
    small = sgpqa_suite.build_cases(seed=0)
    assert len(small) == 60 and sgpqa_suite.default_cases(seed=0) == 100
    _write_supergpqa(bench_cache, disc_counts=disc_counts)
    # 同 seed 完全可复现（题集 / 题面 / 选项顺序 / check 全同）
    again = sgpqa_suite.build_cases(seed=0)
    assert [(c["case_key"], c["messages"][0]["content"], c["check"], c["meta"]) for c in again] == \
           [(c["case_key"], c["messages"][0]["content"], c["check"], c["meta"]) for c in cases]
    # 换 seed：换一批题 + 选项顺序变化（按 (seed, uuid) 重排）
    other = sgpqa_suite.build_cases(seed=1)
    assert len(other) == 100
    keys0 = [c["case_key"] for c in cases]
    keys1 = [c["case_key"] for c in other]
    assert keys0 != keys1 and len(set(keys1)) == 100
    k0 = {c["case_key"]: c for c in cases}
    k1 = {c["case_key"]: c for c in other}
    common = set(k0) & set(k1)
    assert common, "两个 seed 应有部分重题，便于观察选项重排"
    assert any(k0[k]["messages"][0]["content"] != k1[k]["messages"][0]["content"] for k in common)
    # 同一道题、换 seed：题干不变、选项顺序与答案字母重映射（答案文本一致）
    k = sorted(common)[0]
    assert k0[k]["check"]["answer_text"] == k1[k]["check"]["answer_text"]
    p0 = dict(re.findall(r"(?m)^([A-J])\. (.+)$", k0[k]["messages"][0]["content"]))
    p1 = dict(re.findall(r"(?m)^([A-J])\. (.+)$", k1[k]["messages"][0]["content"]))
    assert p0[k0[k]["check"]["answer"]] == p1[k1[k]["check"]["answer"]] == k0[k]["check"]["answer_text"]
    assert set(p0.values()) == set(p1.values())
    # limit
    assert [c["case_key"] for c in sgpqa_suite.build_cases(seed=0, limit=6)] == keys0[:6]
    # limit 大于默认题量时仍只返回 100 题
    assert len(sgpqa_suite.build_cases(seed=0, limit=200)) == 100


@pytest.mark.parametrize("text,expect,how", [
    ("Step by step...\nAnswer: C", "C", "answer_kw"),
    ("The final answer is (D).", "D", "answer_is"),
    ("Therefore the correct option is (J).", "J", "answer_is"),
    ("Final answer: B. Because the others fail.", "B", "answer_kw"),
    ("answer: j", "J", "answer_kw"),
    ("Hmm... \\boxed{E}", "E", "boxed"),
    ("long reasoning\n\nF", "F", "line"),
    ("**B**", "B", "line"),
    ("I pick\nG. Some option text here", "G", "opt_line"),
    ("(I) only one option shown", "I", "paren_unique"),
    ("The answer is a fraction.", None, ""),
    ("I think the answer is 42", None, ""),
    ("(H) first\n(I) second", None, ""),
    ("", None, ""),
])
def test_supergpqa_extract_choice(text, expect, how):
    got, got_how = sgpqa_suite.extract_choice(text)
    assert got == expect and got_how == how


def test_supergpqa_score(bench_cache):
    _write_supergpqa(bench_cache)
    c = sgpqa_suite.build_cases(seed=0)[0]
    want = c["check"]["answer"]
    ok = sgpqa_suite.score(c, {"ok": True, "content": "Reasoning...\nAnswer: %s" % want,
                               "finish_reason": "stop"})
    assert ok["pass"] is True and ok["score"] == 1.0 and ok["status"] == "ok"
    assert {ch["name"]: ch["pass"] for ch in ok["checks"]} == {"answer_extract": True, "answer_match": True}
    wrong = sgpqa_suite.LETTERS[(sgpqa_suite.LETTERS.index(want) + 1) % 10]
    res = sgpqa_suite.score(c, {"ok": True, "content": "Answer: %s" % wrong, "finish_reason": "stop"})
    assert res["pass"] is False and res["score"] == 0.0
    assert _check_map(res)["answer_match"]["pass"] is False and _check_map(res)["answer_extract"]["pass"] is True
    nil = sgpqa_suite.score(c, {"ok": True, "content": "I am not sure.", "finish_reason": "stop"})
    assert nil["pass"] is False and nil["score"] == 0.0 and _check_map(nil)["answer_extract"]["pass"] is False
    tr = sgpqa_suite.score(c, {"ok": True, "content": "Answer: %s" % want, "finish_reason": "length"})
    assert tr["pass"] is False and tr["score"] == 0.0 and _check_map(tr)["not_truncated"]["pass"] is False
    err = sgpqa_suite.score(c, {"ok": False, "error": "timeout"})
    assert err["status"] == "error" and err["pass"] is False and err["score"] == 0.0


# =====================================================================
# 长上下文聚合 12 条（longctx_agg；纯程序化、无需外部数据）
# =====================================================================

LCA_KEYS = [
    "lca:agg:8k#1", "lca:agg:8k#2",
    "lca:agg:16k#1", "lca:agg:16k#2",
    "lca:agg:24k#1", "lca:agg:24k#2",
    "lca:agg:32k#1", "lca:agg:32k#2", "lca:agg:32k#3",
    "lca:agg:48k#1", "lca:agg:48k#2", "lca:agg:48k#3",
]


def test_longctx_build_cases_structure():
    assert lca_suite.default_cases(seed=0) == 12
    cases = lca_suite.build_cases(seed=0)
    assert [c["case_key"] for c in cases] == LCA_KEYS
    assert [c["kind"] for c in cases] == ["agg"] * 12
    for c in cases:
        m = c["meta"]
        assert c["suite"] == "longctx_agg"
        assert len(c["messages"]) == 1 and c["messages"][0]["role"] == "user"
        assert c["request"] == {"max_tokens": lca_suite.MAX_TOKENS} == {"max_tokens": 24576}
        prompt = c["messages"][0]["content"]
        assert len(prompt) == m["chars"]
        assert m["task"] == c["kind"] == "agg" and c["check"]["task"] == "agg"
        assert m["target_tokens"] in (8000, 16000, 24000, 32000, 48000)
        assert c["case_key"] == "lca:agg:%dk#%s" % (
            m["target_tokens"] // 1000, c["case_key"].split("#")[1])
        # 账本按目标 token×4 字符填充；prompt 总长 ≥ 标称 token×4
        assert m["chars"] >= m["target_tokens"] * 4
        assert m["approx_tokens"] == m["chars"] // 4
        # 全部长于 raw 快照阈值：不进原始 JSONL（只存 prompt_sha / prompt_chars）
        assert m["chars"] > runner.RAW_INCLUDE_PROMPT_MAX_CHARS
        assert runner._case_prompt_snapshot(c) is None
    # 长度档：8k×2 / 16k×2 / 24k×2 / 32k×3 / 48k×3
    by = {c["case_key"]: c for c in cases}
    assert [by[k]["meta"]["target_tokens"] for k in LCA_KEYS] == [
        8000, 8000, 16000, 16000, 24000, 24000, 32000, 32000, 32000, 48000, 48000, 48000]
    # 同 seed 完全可复现（题面 / check / meta 全同）
    again = lca_suite.build_cases(seed=0)
    assert [(c["case_key"], c["messages"][0]["content"], c["check"], c["meta"]) for c in again] == \
           [(c["case_key"], c["messages"][0]["content"], c["check"], c["meta"]) for c in cases]
    # 换 seed：case_key 固定不变，但 12 条内容与 check 全部随 seed 变化（防背答案）
    other = lca_suite.build_cases(seed=1)
    assert [c["case_key"] for c in other] == LCA_KEYS
    assert all(a["messages"][0]["content"] != b["messages"][0]["content"] for a, b in zip(cases, other))
    assert all(a["check"] != b["check"] for a, b in zip(cases, other))
    # limit
    assert [c["case_key"] for c in lca_suite.build_cases(limit=3)] == LCA_KEYS[:3]


def _lca_doc(case):
    prompt = case["messages"][0]["content"]
    m = re.search(r"<(document|ledger)>\n(.*?)\n</\1>", prompt, re.S)
    assert m, case["case_key"]
    return m.group(2)


def test_longctx_generated_agg_content():
    cases = lca_suite.build_cases(seed=0)
    assert len(cases) == 12
    for idx, c in enumerate(cases):
        doc = _lca_doc(c)
        chk = c["check"]
        lines = doc.splitlines()
        assert lines[0] == "Transaction ID | Date | Account | Merchant | Amount (USD)"
        rows = lines[1:]
        assert len(rows) == c["meta"]["n_records"] and len(rows) > 100
        accounts, total_cents, tx_ids = set(), 0, []
        n_target = 0
        for ln in rows:
            parts = [x.strip() for x in ln.split("|")]
            assert len(parts) == 5, ln
            tx, date, acct, merchant, amt = parts
            assert re.fullmatch(r"TX\d{5}", tx) and re.fullmatch(r"2024-\d{2}-\d{2}", date)
            assert merchant in lca_suite._AGG_MERCHANTS
            assert re.fullmatch(r"\d{1,3}(,\d{3})*\.\d{2}", amt), amt
            cents = int(amt.replace(",", "").replace(".", ""))
            accounts.add(acct)
            tx_ids.append(tx)
            if acct == chk["account"]:
                n_target += 1
                total_cents += cents
        assert len(tx_ids) == len(set(tx_ids))
        assert len(accounts) == lca_suite._AGG_ACCOUNT_COUNT == 12
        assert len(accounts - {chk["account"]}) == 11
        # 目标账号不能是其他账号的前缀（避免 "AC-123" 误命中 "AC-1234"——这里全是 4 位数字）
        assert all(len(a) == 7 for a in accounts)
        assert n_target == chk["tx_count"] == c["meta"]["target_tx"]
        assert 9 <= chk["tx_count"] <= 14
        assert total_cents == chk["total_cents"]
        assert lca_suite._fmt_money(total_cents) == chk["total"]
        assert re.fullmatch(r"\d{1,3}(,\d{3})*\.\d{2}", chk["total"])
        # 题面包含目标账号与"最后一行为 Total: <amount>"
        prompt = c["messages"][0]["content"]
        assert "whose account is %s?" % chk["account"] in prompt and "Total: <amount>" in prompt
        # 换 seed：目标账号 / 合计 / 记录数变化（同 key 逐题对照）
        other = lca_suite.build_cases(seed=1)[idx]
        assert other["case_key"] == c["case_key"]
        assert other["check"]["total_cents"] != chk["total_cents"] or other["check"]["account"] != chk["account"]


@pytest.mark.parametrize("text,expect_cents,how", [
    ("Summing the 9 rows...\nTotal: 4,872.35", 487235, "total_kw"),
    ("Total: $4,872.35", 487235, "total_kw"),
    ("total USD 4872.35", 487235, "total_kw"),
    ("**Total:** 1,000.5", 100050, "total_kw"),
    ("The total is 0.00 dollars", 0, "total_kw"),
    ("So the answer is 4872.35", 487235, "last_lines"),
    ("The final amount is 4,872.35 dollars.\nDone.", 487235, "last_lines"),
    ("no money here", None, ""),
    ("", None, ""),
])
def test_longctx_extract_total_cents(text, expect_cents, how):
    cents, _raw, got_how = lca_suite.extract_total_cents(text)
    assert cents == expect_cents and got_how == how


def test_longctx_score_agg():
    c = [x for x in lca_suite.build_cases(seed=0) if x["kind"] == "agg"][0]
    chk = c["check"]
    want = chk["total"]
    ok = lca_suite.score(c, {"ok": True, "content": "Found %d transactions for %s.\nTotal: %s" % (
        chk["tx_count"], chk["account"], want), "finish_reason": "stop"})
    assert ok["pass"] is True and ok["score"] == 1.0 and ok["status"] == "ok"
    assert {x["name"]: x["pass"] for x in ok["checks"]} == {"answer_extract": True, "answer_match": True}
    # 去掉千分位逗号 / 加 $ 前缀 等价
    plain = want.replace(",", "")
    assert lca_suite.score(c, {"ok": True, "content": "Total: $%s" % plain, "finish_reason": "stop"})["pass"] is True
    assert lca_suite.score(c, {"ok": True, "content": "final answer %s" % plain, "finish_reason": "stop"})["pass"] is True
    # 差 1 分 → 失败（精确到分）
    cents = int(want.replace(",", "").replace(".", ""))
    off = lca_suite._fmt_money(cents + 1)
    bad = lca_suite.score(c, {"ok": True, "content": "Total: %s" % off, "finish_reason": "stop"})
    assert bad["pass"] is False and bad["score"] == 0.0 and _check_map(bad)["answer_match"]["pass"] is False
    # 抄成干扰账号的合计（用另一个数）→ 失败
    other = lca_suite.score(c, {"ok": True, "content": "Total: 100.00", "finish_reason": "stop"})
    assert other["pass"] is False and other["score"] == 0.0
    nil = lca_suite.score(c, {"ok": True, "content": "I could not compute it.", "finish_reason": "stop"})
    assert nil["pass"] is False and nil["score"] == 0.0 and _check_map(nil)["answer_extract"]["pass"] is False
    tr = lca_suite.score(c, {"ok": True, "content": "Total: %s" % want, "finish_reason": "length"})
    assert tr["pass"] is False and tr["score"] == 0.0 and _check_map(tr)["not_truncated"]["pass"] is False
    err = lca_suite.score(c, {"ok": False, "error": "HTTP 500"})
    assert err["status"] == "error" and err["pass"] is False and err["score"] == 0.0


def test_all_suites_dry_run_plan(bench_cache):
    """runner.build_plan 走统一入口：精简 4 套 172 题出计划 + 指纹；AIME 固定、其余随 seed 变。"""
    _write_supergpqa(bench_cache, disc_counts=(("Science", 60), ("Engineering", 40), ("Medicine", 20)))
    _write_aime_parquet(bench_cache)
    _write_jsb(bench_cache)
    names = suites_mod.resolve_suites("all")
    assert names == ["supergpqa", "aime", "longctx_agg", "jsonschema_bench"]
    opt = {"jsonschema_bench": {"cats": {"github_hard": 2}, "min_schema_chars": {"github_hard": 0}}}
    plan = runner.build_plan(names, seed=0, options=opt)
    assert list(plan) == names
    assert [len(plan[n]) for n in names] == [100, 40, 12, 2]
    ps = runner.plan_summary(plan)
    assert ps["aime"]["cases"] == 40 and len(ps["aime"]["kinds"]) == 6
    assert ps["supergpqa"]["cases"] == 100 and sum(ps["supergpqa"]["kinds"].values()) == 100
    assert ps["longctx_agg"]["cases"] == 12
    assert ps["longctx_agg"]["approx_prompt_chars"] > 1_300_000
    fp = runner.dataset_fingerprint(plan, 0, 1)
    assert re.fullmatch(r"[0-9a-f]{16}", fp)
    # 同 seed 同参数 → 同指纹
    assert runner.dataset_fingerprint(runner.build_plan(names, seed=0, options=opt), 0, 1) == fp
    # seed 变化：题量不变、指纹变化（supergpqa 抽样 + longctx_agg 内容随 seed 变）
    plan1 = runner.build_plan(names, seed=1, options=opt)
    assert [len(plan1[n]) for n in names] == [100, 40, 12, 2]
    fp1 = runner.dataset_fingerprint(plan1, 1, 1)
    assert fp1 != fp and fp1 != runner.dataset_fingerprint(plan1, 0, 1)
    # 只有 AIME 的题目固定（与 seed 无关）
    a0 = [c["case_key"] for c in plan["aime"]]
    a7 = [c["case_key"] for c in plan1["aime"]]
    assert a0 == a7 and len(a0) == 40
    assert runner.prompt_digest(plan["aime"][0]) == runner.prompt_digest(plan1["aime"][0])
    # longctx_agg / supergpqa 的 prompt 摘要随 seed 变
    assert runner.prompt_digest(plan["longctx_agg"][0]) != runner.prompt_digest(plan1["longctx_agg"][0])
    assert runner.prompt_digest(plan["supergpqa"][0]) != runner.prompt_digest(plan1["supergpqa"][0])


def test_leaderboard_selection_and_render(store):
    from evals import leaderboard

    def mk(rid, ep, suite, cases, passed, tokens, fp="fp0"):
        ss = {"cases": cases, "passed": passed, "pass_rate": round(passed / cases, 4),
              "score": round(passed / cases, 4), "tokens": tokens, "total_tokens": tokens,
              "prompt_tokens": tokens // 2, "completion_tokens": tokens // 2,
              "reasoning_tokens": tokens // 4, "truncated": 0, "errors": 0,
              "requests": cases, "avg_latency_s": 2.0,
              "dataset_fingerprint": fp}
        per = tokens // 4 // cases
        ss.update({"cot_cases": cases, "reasoning_median": per, "reasoning_mean": per,
                   "reasoning_share": 0.5, "truncated_rate": 0.0,
                   "reasoning_per_case": [per] * cases})
        store.save_eval_run({
            "id": rid, "endpoint": ep, "model": "m-" + ep, "collected_at": "",
            "status": "ok", "suites": [suite], "config": {"seed": 0, "dataset_fingerprint": fp},
            "summary": {"suites": {suite: ss}, "totals": {"cases": cases, "passed": passed}},
            "error": None, "started_at": "", "finished_at": ""})

    mk("E1", "ep-full", "supergpqa", 100, 80, 900000)
    mk("E2", "ep-full", "supergpqa", 1, 1, 9000)      # 冒烟（题量少）不应盖掉 E1
    # repeat=3 的运行（3 条采样）：题量比 E1 少、且不是 repeat=1，不得盖掉 E1
    ss_r = {"cases": 3, "passed": 2, "pass_rate": 0.6667, "score": 0.6667, "tokens": 9000,
            "total_tokens": 9000, "prompt_tokens": 4500, "completion_tokens": 4500,
            "reasoning_tokens": 2250, "truncated": 0, "errors": 0, "requests": 3,
            "avg_latency_s": 2.0, "dataset_fingerprint": "fp0"}
    store.save_eval_run({"id": "E8", "endpoint": "ep-full", "model": "m", "collected_at": "",
                         "status": "ok", "suites": ["supergpqa"],
                         "config": {"seed": 0, "repeat": 3, "dataset_fingerprint": "fp0"},
                         "summary": {"suites": {"supergpqa": ss_r},
                                     "totals": {"cases": 3, "passed": 2}},
                         "error": None, "started_at": "", "finished_at": ""})
    mk("E3", "ep-quant", "supergpqa", 100, 70, 1200000, fp="fp1")
    mk("E4", "ep-quant", "aime", 40, 40, 40000, fp="fpA")
    mk("E5", "ep-full", "aime", 40, 39, 50000, fp="fpA")
    store.save_eval_run({"id": "E7", "endpoint": "ep-down", "model": "m", "collected_at": "",
                         "status": "error", "suites": ["aime"], "config": {},
                         "summary": {"suites": {"aime": {"cases": 40, "passed": 0}}},
                         "error": "boom", "started_at": "", "finished_at": ""})

    b = leaderboard.build_board(store)
    eps = {r["endpoint"]: r for r in b["endpoints"]}
    assert set(eps) == {"ep-full", "ep-quant"}            # 非 ok 运行（E7）不入选
    assert eps["ep-full"]["runs"]["supergpqa"] == "E1"     # 题量优先于最新
    assert eps["ep-quant"]["runs"]["supergpqa"] == "E3"
    assert eps["ep-full"]["suites"]["supergpqa"]["tokens_per_pass"] == round(900000 / 80, 1)
    assert eps["ep-quant"]["suites"]["supergpqa"]["tokens_per_pass"] == round(1200000 / 70, 1)
    assert eps["ep-full"]["total"]["avg_completion_tokens"] == round((900000 / 2 + 50000 / 2) / 140, 1)
    assert eps["ep-full"]["total"]["reasoning_share"] == 0.5
    # 思考长度（CoT）：套件中位取 summary；合计中位由各选中套件的 reasoning_per_case 合并精算
    assert eps["ep-full"]["suites"]["supergpqa"]["reasoning_median"] == 2250
    assert eps["ep-full"]["suites"]["aime"]["reasoning_median"] == 312
    assert eps["ep-full"]["total"]["cot_cases"] == 140
    assert eps["ep-full"]["total"]["reasoning_median"] == 2250.0
    assert eps["ep-full"]["total"]["reasoning_mean"] == round((225000 + 12500) / 140, 1)
    assert eps["ep-quant"]["total"]["reasoning_median"] == 3000.0
    assert eps["ep-full"]["total"]["cases"] == 140 and eps["ep-full"]["total"]["passed"] == 119
    # 同套件跨端点指纹不一致 → 警告
    assert any("supergpqa" in w for w in b["warnings"])
    assert not any("aime" in w for w in b["warnings"])     # aime 都是 fpA
    # 端点/套件过滤
    b2 = leaderboard.build_board(store, endpoints=["ep-quant"], suites=["aime"])
    assert [r["endpoint"] for r in b2["endpoints"]] == ["ep-quant"]
    assert list(b2["endpoints"][0]["suites"]) == ["aime"]
    b3 = leaderboard.build_board(store, endpoints=["nope"])
    assert b3["endpoints"] == []
    txt = leaderboard.render_board(b)
    assert "横向对比看板" in txt and "SuperGPQA" in txt and "tokens/对" in txt and "均CoT tok" in txt
    assert "CoT中位" in txt and "各套件思考长度" in txt and "推理%" in txt
    assert "ep-full" in txt and "E1" in txt and "⚠" in txt
    assert "暂无" in leaderboard.render_board(b3)

    # 与真实运行链路联通：svc.board 读同一 DB
    svc = EvalService(store)
    b4 = svc.board()
    assert {r["endpoint"] for r in b4["endpoints"]} >= {"ep-full", "ep-quant"}
    assert "横向对比看板" in svc.render_board()

