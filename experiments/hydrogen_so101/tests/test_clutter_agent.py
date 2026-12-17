"""Exercise the clutter schema and retry inputs with a local fake client."""

import json
import os
import unittest
from unittest.mock import patch

from PIL import Image

import agent


class ClutterAgentTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"GEMINI_API_KEY": "test-only"}))
        client = self.enterContext(patch("agent.genai.Client"))
        self.generate = client.return_value.__enter__.return_value.models.generate_content
        self.image = Image.new("RGB", (640, 480))
        self.request = "버스 하나 뽑아줘"
        self.pick = dict(action="pick", kind="bus", point_yx=[391, 618], reason="버스 지붕 중앙")

    def test_one_bus_from_many(self):
        self.generate.return_value.text = json.dumps(self.pick)
        result = agent.choose_object(self.request, self.image)
        self.assertEqual(result, agent.ObjectDecision("pick", "bus", (391, 618), "버스 지붕 중앙"))
        call = self.generate.call_args.kwargs
        self.assertEqual(call["model"], "gemini-4-hydrogen")
        self.assertEqual(call["contents"], [self.image, self.request])
        self.assertEqual(call["config"].response_json_schema, agent.OBJECT_DECISION.json_schema())

    def test_retry_can_stop(self):
        self.generate.return_value.text = json.dumps(
            dict(action="stop", kind=None, point_yx=None, reason="다른 버스가 보이지 않음")
        )
        result = agent.choose_object(self.request, self.image, feedback="No grasp")
        self.assertEqual(result.action, "stop")
        self.assertIsNone(result.point_yx)
        self.assertIn("No grasp", self.generate.call_args.kwargs["contents"][1])
        self.generate.assert_called_once()

    def test_invalid_results_cannot_drive_robot(self):
        for update in (
            {"kind": "blue"}, {"kind": None}, {"action": "stop"}, {"action": "move"},
            {"point_yx": [600, 1000]}, {"point_yx": [False, 0]}, {"point_yx": None},
            {"reason": " "}, {"color": "yellow"},
        ):
            with self.subTest(update=update):
                self.generate.return_value.text = json.dumps(self.pick | update)
                with self.assertRaises(ValueError):
                    agent.choose_object(self.request, self.image)
