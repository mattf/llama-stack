# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Tests for scripts/recording_triage.py (the on-demand record-if-missing triage)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

# test_function_name is imported under an alias: a bare module-level name
# starting with "test" would be collected by pytest as a test function.
from recording_triage import (  # noqa: E402
    MAX_PATTERN_CHARS,
    MAX_PATTERN_TESTS,
    DispatchLane,
    MissEvent,
    build_plan,
    existing_recording_hashes,
    lane_from_job_name,
    parse_miss_events,
)
from recording_triage import (
    test_function_name as extract_test_function_name,
)

# The exact Rich console format ogx.log renders in CI (captured from the real
# helper; note the line wrapping and the redacted model/url fields).
WRAPPED_LOG = """
INFO    2026-12-07T16:44:30.100000Z  ogx.log:100 Server started   category=server
ERROR    2026-12-07T16:44:37.009778Z  ogx.testing.api_recorder:792 Recording not found   category=testing
         endpoint=/v1/chat/completions method=POST model=<REDACTED> recording_id=deadbeefcafe0000deadbeefcafe0000deadbeefcafe0000deadbeefcafe0000
         test_context=tests/integration/inference/test_openai_completion.py::test_chat url=<REDACTED>
INFO    2026-12-07T16:44:38.000000Z  uvicorn.error:123 shutdown complete   category=server
"""

ANSI_LOG = (
    "\x1b[31mERROR\x1b[0m    2026-12-07T16:44:37.009778Z  ogx.testing.api_recorder:792 "
    "Recording not found   category=testing endpoint=/v1/chat/completions method=POST "
    "model=<REDACTED> recording_id=deadbeefcafe0000deadbeefcafe0000deadbeefcafe0000deadbeefcafe0000 "
    "test_context=tests/integration/inference/test_openai_completion.py::test_chat url=<REDACTED>"
)

# A miss phrase appearing in pytest output without the structured fields
# (e.g. a failing test echoing the error detail) must not be counted.
NON_STRUCTURED_LOG = """
ERROR    2026-12-07T16:44:37.000000Z  uvicorn.error:100 request finished   category=server
FAILED tests/integration/inference/test_openai_completion.py::test_chat - RuntimeError: Recording not found for request hash: deadbeef
"""


class TestParseMissEvents:
    def test_wrapped_rich_log(self):
        events = parse_miss_events(
            WRAPPED_LOG, job_name="Integration Tests (server, vllm, 3.13, client=latest, inference)"
        )
        assert len(events) == 1
        event = events[0]
        assert event.recording_id == "deadbeefcafe0000deadbeefcafe0000deadbeefcafe0000deadbeefcafe0000"
        assert event.method == "POST"
        assert event.endpoint == "/v1/chat/completions"
        assert event.test_context == "tests/integration/inference/test_openai_completion.py::test_chat"
        assert event.job_name.startswith("Integration Tests")

    def test_ansi_stripped(self):
        events = parse_miss_events(ANSI_LOG)
        assert len(events) == 1
        assert events[0].recording_id == "deadbeefcafe0000deadbeefcafe0000deadbeefcafe0000deadbeefcafe0000"

    def test_multiple_events(self):
        log = WRAPPED_LOG + WRAPPED_LOG
        events = parse_miss_events(log)
        assert len(events) == 2

    def test_non_structured_phrase_is_ignored(self):
        assert parse_miss_events(NON_STRUCTURED_LOG) == []


class TestLaneFromJobName:
    def test_replay_lane(self):
        assert lane_from_job_name("Integration Tests (server, vllm, 3.13, client=latest, inference)") == (
            "vllm",
            "inference",
        )

    def test_replay_lane_library_client(self):
        assert lane_from_job_name("Integration Tests (library, ollama, 3.13, client=published, base)") == (
            "ollama",
            "base",
        )

    def test_generate_matrix_job_is_not_a_lane(self):
        assert lane_from_job_name("generate-matrix") is None


class TestTestFunctionName:
    def test_plain(self):
        assert (
            extract_test_function_name("tests/integration/inference/test_openai_completion.py::test_chat")
            == "test_chat"
        )

    def test_parameterized(self):
        assert (
            extract_test_function_name("tests/integration/inference/test_x.py::test_chat[txt=vllm/llama3.2:3b]")
            == "test_chat"
        )

    def test_no_test(self):
        assert extract_test_function_name("no-test-here") is None


class TestExistingRecordingHashes:
    def test_collects_plain_and_model_list(self, tmp_path):
        (tmp_path / "tests/integration/inference/recordings").mkdir(parents=True)
        (tmp_path / "tests/integration/recordings").mkdir(parents=True)
        (tmp_path / "tests/integration/inference/recordings/aaaabbbb.json").write_text("{}")
        (tmp_path / "tests/integration/recordings/models-ccccdddd-eef00112.json").write_text("{}")
        hashes = existing_recording_hashes(tmp_path)
        assert hashes == {"aaaabbbb", "ccccdddd"}

    def test_empty_tree(self, tmp_path):
        assert existing_recording_hashes(tmp_path) == set()


class TestBuildPlan:
    VLLM_LANE = "Integration Tests (server, vllm, 3.13, client=latest, inference)"
    GPT_LANE = "Integration Tests (server, gpt, 3.13, client=latest, responses)"
    MISSING_HASH = "deadbeefcafe0000deadbeefcafe0000deadbeefcafe0000deadbeefcafe0000"
    PRESENT_HASH = "0000111122223333444455556666777788889999000011112222333344445555"

    def test_missing_hash_dispatches_narrowed(self):
        events = [
            MissEvent(
                recording_id=self.MISSING_HASH,
                test_context="tests/integration/inference/test_openai_completion.py::test_chat[txt=vllm/llama3.2:3b]",
                method="POST",
                endpoint="/v1/chat/completions",
                job_name=self.VLLM_LANE,
            )
        ]
        plan = build_plan(events, existing=set(), failed_jobs=[self.VLLM_LANE])
        assert plan.should_dispatch
        assert plan.lanes == [DispatchLane(setup="vllm", suite="inference", pattern="test_chat")]
        assert plan.providers == ["vllm"]
        assert [e.recording_id for e in plan.missing] == [self.MISSING_HASH]
        assert plan.unmatched_failed_jobs == []

    def test_present_hash_is_a_flake_not_a_dispatch(self):
        events = [
            MissEvent(
                recording_id=self.PRESENT_HASH,
                test_context="tests/integration/inference/test_openai_completion.py::test_chat",
                method="POST",
                endpoint="/v1/chat/completions",
                job_name=self.VLLM_LANE,
            )
        ]
        plan = build_plan(events, existing={self.PRESENT_HASH}, failed_jobs=[self.VLLM_LANE])
        assert not plan.should_dispatch
        assert plan.lanes == []
        assert len(plan.present) == 1

    def test_key_bearing_provider_never_dispatched(self):
        events = [
            MissEvent(
                recording_id=self.MISSING_HASH,
                test_context="tests/integration/responses/test_responses.py::test_background",
                method="POST",
                endpoint="/v1/responses",
                job_name=self.GPT_LANE,
            )
        ]
        plan = build_plan(events, existing=set(), failed_jobs=[self.GPT_LANE])
        assert not plan.should_dispatch
        assert plan.lanes == []
        assert plan.missing == []
        # The gpt-lane miss is reported for a maintainer, not silently dropped
        # and not treated as an unmatched (bug/flake) job.
        assert len(plan.maintainer_path) == 1
        assert plan.unmatched_failed_jobs == []

    def test_secret_free_flag_drives_the_default_allowlist(self):
        # The dispatch allowlist is derived from the Setup.secret_free flags in
        # tests/integration/suites.py (single source of truth, shared with the
        # record workflow) — so a gpt-lane miss goes to the maintainer path and
        # a vllm-lane miss dispatches, with no explicit allowlist passed.
        from tests.integration.suites import SETUP_DEFINITIONS

        assert SETUP_DEFINITIONS["gpt"].secret_free is False
        assert SETUP_DEFINITIONS["vllm"].secret_free is True

        gpt_event = [MissEvent(self.MISSING_HASH, "a/test_r.py::test_r", "POST", "/v1/responses", self.GPT_LANE)]
        vllm_event = [
            MissEvent(self.MISSING_HASH, "a/test_c.py::test_c", "POST", "/v1/chat/completions", self.VLLM_LANE)
        ]
        assert build_plan(gpt_event, existing=set(), failed_jobs=[self.GPT_LANE]).should_dispatch is False
        assert build_plan(vllm_event, existing=set(), failed_jobs=[self.VLLM_LANE]).should_dispatch is True

    def test_unnamable_event_falls_back_to_whole_suite_lane(self):
        # A background worker can log a miss with test_context=None. A partial
        # pattern would commit recordings that leave the lane red (stalling the
        # loop), so the lane falls back to a whole-suite record run, which
        # repairs every missing recording in it — the dispatch still happens.
        events = [
            MissEvent(self.MISSING_HASH, None, "POST", "/v1/chat/completions", self.VLLM_LANE),
        ]
        plan = build_plan(events, existing=set(), failed_jobs=[self.VLLM_LANE])
        assert plan.should_dispatch
        assert plan.lanes == [DispatchLane(setup="vllm", suite="inference", pattern="")]
        assert len(plan.missing) == 1
        assert any("whole suite" in n for n in plan.notes)

    def test_named_and_unnamable_in_same_lane_falls_back_to_whole_suite(self):
        # Mixing a named and an unnamable miss in one lane must not narrow to
        # the named subset — the unnamable recording would stay missing.
        events = [
            MissEvent(self.MISSING_HASH, "a/test_c.py::test_c", "POST", "/v1/chat/completions", self.VLLM_LANE),
            MissEvent(self.MISSING_HASH + "1", None, "POST", "/v1/chat/completions", self.VLLM_LANE),
        ]
        plan = build_plan(events, existing=set(), failed_jobs=[self.VLLM_LANE])
        assert plan.should_dispatch
        assert plan.lanes == [DispatchLane(setup="vllm", suite="inference", pattern="")]
        assert any("whole suite" in n for n in plan.notes)

    def test_no_events_all_failed_jobs_reported(self):
        plan = build_plan(
            [], existing=set(), failed_jobs=["Integration Tests (server, vllm, 3.13, client=latest, inference)"]
        )
        assert not plan.should_dispatch
        assert plan.lanes == []
        assert len(plan.unmatched_failed_jobs) == 1

    def test_per_lane_patterns_not_one_global_pattern(self):
        # Each lane is filtered to the tests that missed in THAT lane: the old
        # single global pattern made every lane run every lane's tests.
        ollama_lane = "Integration Tests (server, ollama, 3.13, client=latest, base)"
        events = [
            MissEvent(self.MISSING_HASH, "a/test_one.py::test_one", "POST", "/v1/chat/completions", self.VLLM_LANE),
            MissEvent(self.MISSING_HASH + "1", "a/test_two.py::test_two", "POST", "/v1/chat/completions", ollama_lane),
        ]
        plan = build_plan(events, existing=set(), failed_jobs=[self.VLLM_LANE, ollama_lane])
        assert plan.providers == ["ollama", "vllm"]
        assert plan.lanes == [
            DispatchLane(setup="ollama", suite="base", pattern="test_two"),
            DispatchLane(setup="vllm", suite="inference", pattern="test_one"),
        ]

    def test_same_setup_different_suites_stays_suite_precise(self):
        # (setup, suite) is the lane key: two suites of one setup are two
        # lanes, each with its own filter.
        other_suite = "Integration Tests (server, vllm, 3.13, client=latest, responses)"
        events = [
            MissEvent(self.MISSING_HASH, "a/test_one.py::test_one", "POST", "/v1/chat/completions", self.VLLM_LANE),
            MissEvent(self.MISSING_HASH + "1", "a/test_two.py::test_two", "POST", "/v1/responses", other_suite),
        ]
        plan = build_plan(events, existing=set(), failed_jobs=[self.VLLM_LANE, other_suite])
        assert plan.lanes == [
            DispatchLane(setup="vllm", suite="inference", pattern="test_one"),
            DispatchLane(setup="vllm", suite="responses", pattern="test_two"),
        ]

    def test_client_variants_collapse_into_one_lane(self):
        # library and server client variants of the same (setup, suite) are one
        # record lane; duplicate test names dedupe.
        library_lane = "Integration Tests (library, vllm, 3.13, client=latest, inference)"
        events = [
            MissEvent(self.MISSING_HASH, "a/test_one.py::test_one", "POST", "/v1/chat/completions", self.VLLM_LANE),
            MissEvent(self.MISSING_HASH + "1", "a/test_one.py::test_one", "POST", "/v1/chat/completions", library_lane),
        ]
        plan = build_plan(events, existing=set(), failed_jobs=[self.VLLM_LANE, library_lane])
        assert plan.lanes == [DispatchLane(setup="vllm", suite="inference", pattern="test_one")]

    def test_pattern_cap_falls_back_to_whole_suite(self, monkeypatch):
        monkeypatch.setattr("recording_triage.MAX_PATTERN_TESTS", 3)
        events = [
            MissEvent(f"{i:064x}", f"a/test_{i}.py::test_{i}", "POST", "/v1/chat/completions", self.VLLM_LANE)
            for i in range(4)
        ]
        plan = build_plan(events, existing=set(), failed_jobs=[self.VLLM_LANE])
        assert plan.should_dispatch
        assert plan.lanes == [DispatchLane(setup="vllm", suite="inference", pattern="")]
        assert any("exceed the pattern cap" in n for n in plan.notes)

    def test_pattern_char_cap_falls_back_to_whole_suite(self, monkeypatch):
        monkeypatch.setattr("recording_triage.MAX_PATTERN_CHARS", 19)
        events = [
            MissEvent(self.MISSING_HASH, "a/test_one.py::test_one", "POST", "/v1/chat/completions", self.VLLM_LANE),
            MissEvent(
                self.MISSING_HASH + "1", "a/test_two.py::test_two", "POST", "/v1/chat/completions", self.VLLM_LANE
            ),
        ]
        plan = build_plan(events, existing=set(), failed_jobs=[self.VLLM_LANE])
        # "test_one or test_two" is 20 chars > the 19-char cap.
        assert plan.lanes == [DispatchLane(setup="vllm", suite="inference", pattern="")]
        assert any("exceed the pattern cap" in n for n in plan.notes)

    def test_plan_json_shape(self):
        events = [
            MissEvent(self.MISSING_HASH, "a/test_one.py::test_one", "POST", "/v1/chat/completions", self.VLLM_LANE),
        ]
        plan = build_plan(events, existing=set(), failed_jobs=[self.VLLM_LANE])
        import json

        doc = json.loads(plan.to_json())
        assert doc["should_dispatch"] is True
        assert doc["dispatch"]["lanes"] == [{"setup": "vllm", "suite": "inference", "pattern": "test_one"}]
        assert doc["dispatch"]["providers"] == "vllm"
        assert doc["dispatch"]["inference_mode"] == "record-if-missing"
        assert doc["dispatch"]["commit_mode"] == "pr"

    def test_lanes_payload_cap_shrinks_patterns(self, monkeypatch):
        # workflow_dispatch inputs are capped at 65,535 chars total; oversized
        # lanes lists shrink by emptying the largest patterns (whole-suite
        # fallback) until they fit.
        monkeypatch.setattr("recording_triage.MAX_LANES_JSON_CHARS", 100)
        ollama_lane = "Integration Tests (server, ollama, 3.13, client=latest, base)"
        events = [
            MissEvent(self.MISSING_HASH, f"a/test_{'a' * 30}.py::test_{'a' * 30}", "POST", "/v1/x", self.VLLM_LANE),
            MissEvent(self.MISSING_HASH + "1", f"a/test_{'b' * 30}.py::test_{'b' * 30}", "POST", "/v1/x", ollama_lane),
        ]
        plan = build_plan(events, existing=set(), failed_jobs=[self.VLLM_LANE, ollama_lane])
        import json

        size = len(json.dumps([{"setup": ln.setup, "suite": ln.suite, "pattern": ln.pattern} for ln in plan.lanes]))
        assert size <= 100 or all(not ln.pattern for ln in plan.lanes)
        assert any("dispatch input cap" in n for n in plan.notes)


def test_pattern_cap_constants_are_bounded():
    # The caps exist so the pytest -k expression can never grow into an
    # oversized command line; both must stay finite and generous.
    assert 0 < MAX_PATTERN_TESTS <= 1000
    assert 0 < MAX_PATTERN_CHARS <= 100_000


def test_fetch_failed_jobs_returns_job_ids_not_urls(monkeypatch):
    # The jobs API has no logs_url field (verified empirically 2026-12-26);
    # fetch_failed_jobs must return job ids, and only for failed jobs.
    import json

    from recording_triage import fetch_failed_jobs

    canned = json.dumps(
        {
            "jobs": [
                {"name": "job-a", "id": 42, "conclusion": "failure"},
                {"name": "job-b", "id": 43, "conclusion": "success"},
                {"name": "job-c", "id": 44, "conclusion": "cancelled"},
            ]
        }
    )
    seen: list[str] = []

    def fake_fetch(url: str, token: str) -> str:
        seen.append(url)
        return canned

    monkeypatch.setattr("recording_triage._fetch", fake_fetch)
    jobs = fetch_failed_jobs("o/r", "123", "tok")
    assert jobs == [("job-a", "42")]
    assert seen == ["https://api.github.com/repos/o/r/actions/runs/123/jobs?per_page=100"]


def test_fetch_job_logs_does_not_send_token_to_redirect(monkeypatch):
    # The logs endpoint answers 302 with a signed blob URL. The follow-up
    # request must NOT carry the Authorization header, or the token leaks
    # to the redirect target.
    import httpx2  # noqa: PLC0415
    import recording_triage

    calls: list[tuple[str, dict[str, str] | None]] = []

    class FakeResponse:
        def __init__(self, status: int, text: str = "", location: str = "") -> None:
            self.status_code = status
            self.text = text
            self.headers = {"location": location} if location else {}

        @property
        def is_redirect(self) -> bool:
            return self.status_code in (301, 302, 303, 307, 308)

        def raise_for_status(self) -> None:
            pass

    def fake_get(url: str, headers: dict[str, str] | None = None, follow_redirects: bool = False) -> FakeResponse:
        calls.append((url, headers))
        if follow_redirects is False and url.endswith("/logs"):
            return FakeResponse(302, location="https://blob.example/logs.txt?sig=x")
        return FakeResponse(200, text="log line one\nlog line two\n")

    monkeypatch.setattr(httpx2, "get", fake_get)
    text = recording_triage.fetch_job_logs("o/r", "99", "secret-token")
    assert text == "log line one\nlog line two\n"
    assert len(calls) == 2
    first_url, first_headers = calls[0]
    second_url, second_headers = calls[1]
    assert first_url == "https://api.github.com/repos/o/r/actions/jobs/99/logs"
    assert first_headers and first_headers.get("Authorization") == "Bearer secret-token"
    assert second_url == "https://blob.example/logs.txt?sig=x"
    assert second_headers is None, "the redirect target must be fetched without auth headers"
