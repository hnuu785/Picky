"""Exercise decision validation without credentials or network access."""

import json
import os
import unittest
from unittest.mock import patch

import httpx2
from google.genai import errors
from PIL import Image

import agent


class HydrogenTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"GEMINI_API_KEY": "test-only"}))
        client = self.enterContext(patch("agent.genai.Client"))
        self.generate = client.return_value.__enter__.return_value.models.generate_content
        self.image = Image.new("RGB", (640, 480))
        self.request = "파란 인형 뽑아줘"
        self.pick = dict(action="pick", color="blue", point_yx=[538, 478], reason="파란 몸통")

    def test_pick_preserves_yx_and_uses_hydrogen(self):
        self.generate.return_value.text = json.dumps(self.pick)
        result = agent.decide(self.request, self.image)
        self.assertEqual(result, agent.Decision("pick", "blue", (538, 478), "파란 몸통"))
        self.generate.assert_called_once()
        self.assertEqual(self.generate.call_args.kwargs["model"], "gemini-4-hydrogen")
        self.assertEqual(self.generate.call_args.kwargs["contents"], [self.image, self.request])

    def test_missing_target(self):
        self.generate.return_value.text = json.dumps(
            dict(action="stop", color=None, point_yx=None, reason="초록 인형 없음")
        )
        result = agent.decide("초록 인형 뽑아줘", self.image)
        self.assertEqual(result.action, "stop")
        self.assertIsNone(result.point_yx)

    def test_rejects_invalid_decisions(self):
        for update in (
            {"point_yx": [0, 1000]}, {"point_yx": [-1, 0]}, {"point_yx": [True, 5]},
            {"point_yx": [float("nan"), 0]}, {"point_yx": [500]}, {"point_yx": None},
            {"action": "stop"}, {"action": "move"}, {"color": "green"}, {"reason": " "},
            {"extra": 1},
        ):
            with self.subTest(update=update):
                self.generate.return_value.text = json.dumps(self.pick | update)
                with self.assertRaises(ValueError):
                    agent.decide(self.request, self.image)

    def test_no_fallback_or_secret_on_connection_error(self):
        self.generate.side_effect = httpx2.ConnectError("sensitive URL")
        with self.assertRaises(RuntimeError) as error:
            agent.decide(self.request, self.image)
        self.assertNotIn("sensitive URL", str(error.exception))
        self.generate.assert_called_once()

    def test_auth_failure_reports_only_status(self):
        self.generate.side_effect = errors.APIError(403, {"error": {"message": "sensitive error"}})
        with self.assertRaisesRegex(RuntimeError, "HTTP 403") as error:
            agent.decide(self.request, self.image)
        self.assertNotIn("sensitive error", str(error.exception))

    def test_missing_key_never_calls_api(self):
        self.enterContext(patch.dict(os.environ, {"GEMINI_API_KEY": ""}))
        with patch("agent.dotenv_values", return_value={}):
            with self.assertRaisesRegex(RuntimeError, "GEMINI_API_KEY"):
                agent.decide(self.request, self.image)
        self.generate.assert_not_called()
