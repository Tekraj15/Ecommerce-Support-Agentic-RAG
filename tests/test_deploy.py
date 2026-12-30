"""The Fly.io configs (deploy/fly): the settings that keep the deployment private, single-machine and consistent."""
import re
import shlex
import tomllib
import unittest
from pathlib import Path
from unittest import mock

from uvicorn.config import Config

from agent import smoke
from agent.settings import AgentSettings

FLY = Path("deploy/fly")


def load(name: str) -> dict:
    return tomllib.loads((FLY / f"{name}.toml").read_text(encoding="utf-8"))


class TestFlyConfigs(unittest.TestCase):
    def setUp(self):
        self.apps = {name: load(name) for name in ("platform", "agent", "ui")}

    def test_only_the_ui_is_public(self):
        # The platform trusts X-Customer-Email, so a public address would expose every customer's orders.
        public = [n for n, c in self.apps.items() if "http_service" in c or "services" in c]
        self.assertEqual(public, ["ui"])
        script = (FLY / "deploy.sh").read_text(encoding="utf-8")
        self.assertEqual(script.count("--no-public-ips --yes"), 2)
        self.assertEqual(script.count("--ha=false --"), 3)  # one machine per app

    def test_urls_point_at_the_private_apps(self):
        names = {n: c["app"] for n, c in self.apps.items()}
        platform = f"http://{names['platform']}.internal:{self.apps['platform']['checks']['health']['port']}/api"
        self.assertEqual(self.apps["agent"]["env"]["AGENT_BUSINESS_API_URL"], platform)
        self.assertEqual(self.apps["ui"]["env"]["FLASK_API_URL"], platform)
        self.assertEqual(self.apps["ui"]["env"]["AGENT_API_URL"],
                         f"http://{names['agent']}.internal:{self.apps['agent']['checks']['health']['port']}")

    def test_private_commands_listen_on_ipv6_and_the_checked_port(self):
        for name in ("platform", "agent"):
            shell = shlex.split(self.apps[name]["processes"]["app"])
            self.assertEqual(shell[:2], ["sh", "-c"])
            command = shlex.split(shell[2])
            self.assertEqual(command[command.index("--host") + 1], "")
            self.assertEqual(int(command[command.index("--port") + 1]), self.apps[name]["checks"]["health"]["port"])

    def test_agent_settings_are_known_and_safe(self):
        env = self.apps["agent"]["env"]
        known = {f"AGENT_{field}".upper() for field in AgentSettings.model_fields}
        self.assertEqual({k for k in env if k.startswith("AGENT_")} - known, set())
        self.assertGreater(int(env["AGENT_DAILY_TURN_LIMIT"]), 0)
        for key in ("AGENT_AUTH_MODE", "AGENT_JWT_ISSUER", "AGENT_JWT_AUDIENCE"):
            self.assertEqual(env[key], self.apps["ui"]["env"][key], key)
        self.assertEqual(env["AGENT_AUTH_MODE"], "jwt")

    def test_no_secrets_in_the_configs(self):
        for name, config in self.apps.items():
            for key in config["env"]:
                self.assertIsNone(re.search(r"SECRET|PASSWORD|API_KEY|DATABASE_URL", key), f"{name}: {key}")

    def test_platform_runs_under_uvicorn(self):
        from api.app import create_app

        config = Config(create_app(), interface="wsgi")  # deprecated in uvicorn: this fails when it is removed
        config.load()
        self.assertEqual(config.interface, "wsgi")


class TestSmoke(unittest.TestCase):
    def test_exit_code_follows_the_results(self):
        for ok, code in ((True, 0), (False, 1)):
            with mock.patch.object(smoke, "run", return_value=[("check", ok)]), mock.patch("builtins.print"):
                self.assertEqual(smoke.main([]), code)
