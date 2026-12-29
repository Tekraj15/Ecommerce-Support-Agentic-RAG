"""Agent HTTP API: JSON and SSE responses, auto-resume, structured resume, thread ownership,
validation, and startup configuration checks."""
import json
import os
import unittest
from unittest import mock

from fastapi.testclient import TestClient

from agent.app import create_app
from agent.service import ConfigurationError, build_service
from agent.settings import AgentSettings
from tests.agent_helpers import ALICE, BOB, ScriptedRouter, decision, make_service

TABLE = {
    "where is my order?": decision("order_status"),
    "ORD-1001": decision("order_status", order_id="ORD-1001"),
    "hello": decision("smalltalk"),
}


def client(**settings) -> TestClient:
    settings = {"auth_mode": "dev", **settings}
    return TestClient(create_app(service=make_service(ScriptedRouter(TABLE)), settings=AgentSettings(**settings)))


def as_alice(**extra):
    return {"X-Customer-Email": ALICE, **extra}


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


class TestChatEndpoint(unittest.TestCase):
    def test_json_turn_generates_a_thread_id(self):
        with client() as c:
            body = c.post("/v1/chat", json={"message": "hello"}, headers=as_alice()).json()
        self.assertEqual(len(body["thread_id"]), 32)
        self.assertTrue(body["reply"].startswith("Hello!"))
        self.assertEqual(body["routes"], ["smalltalk"])
        self.assertIsNone(body["interrupt"])
        self.assertEqual([e["event"] for e in body["events"]], ["route", "message", "done"])

    def test_next_message_answers_a_pending_question(self):
        with client() as c:
            first = c.post("/v1/chat", json={"message": "where is my order?", "thread_id": "th-1"},
                           headers=as_alice()).json()
            self.assertEqual(first["interrupt"]["slot"], "order_id")
            second = c.post("/v1/chat", json={"message": "ORD-1001", "thread_id": "th-1"}, headers=as_alice()).json()
        self.assertIn("ORD-1001 has shipped", second["reply"])
        self.assertIsNone(second["interrupt"])

    def test_sse_stream(self):
        with client() as c:
            resp = c.post("/v1/chat", json={"message": "where is my order?", "thread_id": "th-2"},
                          headers=as_alice(Accept="text/event-stream"))
        self.assertEqual(resp.headers["content-type"].split(";")[0], "text/event-stream")
        events = parse_sse(resp.text)
        self.assertEqual([name for name, _ in events], ["route", "message", "interrupt", "done"])
        self.assertEqual(events[0][1], {"routes": ["order_status"]})
        self.assertTrue(events[-1][1]["awaiting_input"])

    def test_validation(self):
        with client(max_message_chars=20) as c:
            self.assertEqual(c.post("/v1/chat", json={"message": ""}).status_code, 422)
            self.assertEqual(c.post("/v1/chat", json={"message": "   "}).status_code, 422)
            self.assertEqual(c.post("/v1/chat", json={"message": "x" * 21}).status_code, 422)
            self.assertEqual(c.post("/v1/chat", json={"message": "hi", "thread_id": "../etc"}).status_code, 422)
            self.assertEqual(c.post("/v1/chat", json={"message": "hi"},
                                    headers={"X-Customer-Email": "not-an-email"}).status_code, 400)


class TestThreads(unittest.TestCase):
    def test_history_and_pending_interrupt(self):
        with client() as c:
            c.post("/v1/chat", json={"message": "where is my order?", "thread_id": "th-3"}, headers=as_alice())
            body = c.get("/v1/threads/th-3", headers=as_alice()).json()
        self.assertEqual([m["role"] for m in body["messages"]], ["user", "assistant"])
        self.assertEqual(body["interrupt"]["slot"], "order_id")

    def test_threads_belong_to_their_customer(self):
        with client() as c:
            c.post("/v1/chat", json={"message": "hello", "thread_id": "th-4"}, headers=as_alice())
            self.assertEqual(c.get("/v1/threads/th-4", headers={"X-Customer-Email": BOB}).status_code, 404)
            self.assertEqual(c.get("/v1/threads/th-4").status_code, 404)  # anonymous
            resp = c.post("/v1/chat", json={"message": "hello", "thread_id": "th-4"},
                          headers={"X-Customer-Email": BOB})
            self.assertEqual(resp.status_code, 404)

    def test_unknown_thread(self):
        with client() as c:
            self.assertEqual(c.get("/v1/threads/nope", headers=as_alice()).status_code, 404)

    def test_structured_resume(self):
        with client() as c:
            c.post("/v1/chat", json={"message": "where is my order?", "thread_id": "th-5"}, headers=as_alice())
            body = c.post("/v1/threads/th-5/resume", json={"value": "ORD-1001"}, headers=as_alice()).json()
        self.assertIn("ORD-1001 has shipped", body["reply"])

    def test_resume_without_a_pending_question(self):
        with client() as c:
            c.post("/v1/chat", json={"message": "hello", "thread_id": "th-6"}, headers=as_alice())
            self.assertEqual(c.post("/v1/threads/th-6/resume", json={"value": "x"}, headers=as_alice()).status_code, 409)
            self.assertEqual(c.post("/v1/threads/zzz/resume", json={"value": "x"}, headers=as_alice()).status_code, 404)


class TestHealthAndIdentity(unittest.TestCase):
    def test_health(self):
        with client() as c:
            self.assertEqual(c.get("/health").json(), {"status": "ok", "checkpointer": "memory"})

    def test_header_is_ignored_outside_dev_mode(self):
        app = create_app(service=make_service(ScriptedRouter({"where is ORD-1001?": decision(
            "order_status", order_id="ORD-1001")})), settings=AgentSettings(auth_mode="jwt"))
        with TestClient(app) as c:
            body = c.post("/v1/chat", json={"message": "where is ORD-1001?"}, headers=as_alice()).json()
        self.assertEqual(body["reply"], "Please sign in so I can look up your orders.")


class TestStartupConfiguration(unittest.TestCase):
    def test_auth_mode_is_required(self):
        with self.assertRaisesRegex(ConfigurationError, "AGENT_AUTH_MODE is not set"):
            build_service(AgentSettings(_env_file=None))

    def test_jwt_mode_needs_a_strong_secret(self):
        with self.assertRaisesRegex(ConfigurationError, "at least 32 bytes"):
            build_service(AgentSettings(auth_mode="jwt", _env_file=None))
        with self.assertRaisesRegex(ConfigurationError, "at least 32 bytes"):
            build_service(AgentSettings(auth_mode="jwt", jwt_secret="short", _env_file=None))

    def test_router_model_needs_its_key(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = AgentSettings(auth_mode="dev", router_model="openai:gpt-5.4-mini", _env_file=None)
            with self.assertRaisesRegex(ConfigurationError, "ROUTER_MODEL=keyword"):
                build_service(settings)

    def test_offline_wiring_builds(self):
        with self.assertLogs(level="WARNING") as logs:
            service, close = build_service(AgentSettings(auth_mode="dev", router_model="keyword", _env_file=None))
        self.assertTrue(any("development only" in line.lower() for line in logs.output))
        try:
            self.assertEqual(service.checkpointer_kind, "memory")
        finally:
            close()


if __name__ == "__main__":
    unittest.main()
