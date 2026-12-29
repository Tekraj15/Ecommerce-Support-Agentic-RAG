"""JWT authentication: token verification rules, the API in jwt mode, and the mint CLI."""
import io
import os
import time
import unittest
from contextlib import redirect_stdout
from unittest import mock

import jwt
from fastapi.testclient import TestClient
from langgraph.store.memory import InMemoryStore

from agent.app import create_app
from agent.auth import InvalidToken, check_secret, main as auth_cli, mint_token, verify_token
from agent.settings import AgentSettings
from tests.agent_helpers import ScriptedRouter, decision, make_service

SECRET = "s" * 40


class TestVerification(unittest.TestCase):
    def test_valid_token(self):
        self.assertEqual(verify_token(mint_token("Alice@Example.com", SECRET), SECRET), "alice@example.com")

    def test_email_claim_wins_over_sub(self):
        token = jwt.encode({"sub": "user-123", "email": "carl@example.com", "exp": time.time() + 60}, SECRET, "HS256")
        self.assertEqual(verify_token(token, SECRET), "carl@example.com")

    def test_rejections(self):
        expired = jwt.encode({"sub": "a@b.co", "exp": time.time() - 3600}, SECRET, "HS256")
        no_exp = jwt.encode({"sub": "a@b.co"}, SECRET, "HS256")
        wrong_key = mint_token("a@b.co", "x" * 40)
        unsigned = jwt.encode({"sub": "a@b.co", "exp": time.time() + 60}, None, algorithm="none")
        other_alg = jwt.encode({"sub": "a@b.co", "exp": time.time() + 60}, SECRET, algorithm="HS512")
        not_email = jwt.encode({"sub": "user-123", "exp": time.time() + 60}, SECRET, "HS256")
        for name, token in [("expired", expired), ("no exp", no_exp), ("wrong key", wrong_key), ("alg none", unsigned),
                            ("HS512", other_alg), ("not an email", not_email), ("garbage", "abc.def.ghi")]:
            with self.subTest(name), self.assertRaises(InvalidToken):
                verify_token(token, SECRET)

    def test_issuer_and_audience(self):
        token = mint_token("a@b.co", SECRET, issuer="shop", audience="support-agent")
        self.assertEqual(verify_token(token, SECRET, issuer="shop", audience="support-agent"), "a@b.co")
        with self.assertRaises(InvalidToken):
            verify_token(token, SECRET, issuer="someone-else", audience="support-agent")
        with self.assertRaises(InvalidToken):
            verify_token(mint_token("a@b.co", SECRET), SECRET, audience="support-agent")  # missing aud

    def test_secret_length(self):
        with self.assertRaises(ValueError):
            check_secret("too-short")
        self.assertEqual(check_secret(SECRET), SECRET)


class TestApiInJwtMode(unittest.TestCase):
    def setUp(self):
        svc = make_service(ScriptedRouter({"where is ORD-1001?": decision("order_status", order_id="ORD-1001")}),
                           store=InMemoryStore())
        settings = AgentSettings(auth_mode="jwt", jwt_secret=SECRET, _env_file=None)
        self.client = TestClient(create_app(service=svc, settings=settings))
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def chat(self, headers):
        return self.client.post("/v1/chat", json={"message": "where is ORD-1001?"}, headers=headers)

    def test_token_identifies_the_customer(self):
        resp = self.chat({"Authorization": f"Bearer {mint_token('alice@example.com', SECRET)}"})
        self.assertIn("ORD-1001 has shipped", resp.json()["reply"])

    def test_no_token_is_anonymous(self):
        self.assertEqual(self.chat({}).json()["reply"], "Please sign in so I can look up your orders.")

    def test_dev_header_is_ignored(self):
        resp = self.chat({"X-Customer-Email": "alice@example.com"})
        self.assertEqual(resp.json()["reply"], "Please sign in so I can look up your orders.")

    def test_bad_tokens_are_401(self):
        expired = jwt.encode({"sub": "alice@example.com", "exp": time.time() - 3600}, SECRET, "HS256")
        for header in (f"Bearer {expired}", "Bearer not-a-token", "Basic abc", "Bearer "):
            with self.subTest(header):
                resp = self.chat({"Authorization": header})
                self.assertEqual(resp.status_code, 401)
                self.assertIn("Bearer", resp.headers["WWW-Authenticate"])

    def test_threads_belong_to_the_token_holder(self):
        alice = {"Authorization": f"Bearer {mint_token('alice@example.com', SECRET)}"}
        carl = {"Authorization": f"Bearer {mint_token('carl@example.com', SECRET)}"}
        self.client.post("/v1/chat", json={"message": "where is ORD-1001?", "thread_id": "tj"}, headers=alice)
        self.assertEqual(self.client.get("/v1/threads/tj", headers=carl).status_code, 404)
        self.assertEqual(self.client.get("/v1/threads/tj", headers=alice).status_code, 200)


class TestComposeStyleEnvironment(unittest.TestCase):
    """docker compose sets unset variables to "" (AGENT_JWT_ISSUER=${AGENT_JWT_ISSUER:-})."""

    def test_empty_variables_count_as_unset(self):
        env = {"AGENT_AUTH_MODE": "jwt", "AGENT_JWT_SECRET": SECRET, "AGENT_JWT_ISSUER": "", "AGENT_JWT_AUDIENCE": "",
               "ROUTER_FALLBACK_MODEL": ""}
        with mock.patch.dict(os.environ, env, clear=True):
            settings = AgentSettings(_env_file=None)
        self.assertIsNone(settings.jwt_issuer)
        self.assertIsNone(settings.jwt_audience)
        self.assertIsNone(settings.router_fallback_model)
        token = mint_token("alice@example.com", SECRET)
        self.assertEqual(verify_token(token, SECRET, settings.jwt_issuer, settings.jwt_audience), "alice@example.com")
        self.assertEqual(verify_token(token, SECRET, "", ""), "alice@example.com")

    def test_api_accepts_tokens_with_compose_style_environment(self):
        env = {"AGENT_AUTH_MODE": "jwt", "AGENT_JWT_SECRET": SECRET, "AGENT_JWT_ISSUER": "", "AGENT_JWT_AUDIENCE": ""}
        with mock.patch.dict(os.environ, env, clear=True):
            settings = AgentSettings(_env_file=None)
        svc = make_service(ScriptedRouter({"where is ORD-1001?": decision("order_status", order_id="ORD-1001")}),
                           store=InMemoryStore())
        with TestClient(create_app(service=svc, settings=settings)) as c:
            resp = c.post("/v1/chat", json={"message": "where is ORD-1001?"},
                          headers={"Authorization": f"Bearer {mint_token('alice@example.com', SECRET)}"})
        self.assertEqual(resp.status_code, 200)
        self.assertIn("ORD-1001 has shipped", resp.json()["reply"])


class TestMintCli(unittest.TestCase):
    def test_mint(self):
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"AGENT_JWT_SECRET": SECRET}, clear=True), redirect_stdout(out):
            self.assertEqual(auth_cli(["mint", "bob@example.com", "--minutes", "5"]), 0)
        self.assertEqual(verify_token(out.getvalue().strip(), SECRET), "bob@example.com")

    def test_mint_refuses_a_weak_secret(self):
        with mock.patch.dict(os.environ, {"AGENT_JWT_SECRET": "weak"}, clear=True), \
                redirect_stdout(io.StringIO()), mock.patch("sys.stderr", io.StringIO()):
            self.assertEqual(auth_cli(["mint", "bob@example.com"]), 2)


if __name__ == "__main__":
    unittest.main()
