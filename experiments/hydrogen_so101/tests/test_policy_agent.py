"""Check Phase 4 decisions with a local fake Hydrogen client."""

import json
import os
import unittest
from unittest.mock import patch

from PIL import Image

import agent


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"GEMINI_API_KEY": "test-only"}))
        client = self.enterContext(patch("agent.genai.Client"))
        self.generate = client.return_value.__enter__.return_value.models.generate_content
        self.request = "버스 하나 뽑아줘"
        self.image = Image.new("RGB", (640, 480))
        self.pick = dict(action="pick", target_kind="bus", target_yx=[488, 527],
                         obstacle_kind=None, obstacle_yx=None, reason="버스 양쪽에 공간이 있습니다.")
        self.move = self.pick | dict(action="move_obstacle", obstacle_kind="orca",
                                     obstacle_yx=[491, 490], reason="범고래가 버스를 가립니다.")
        self.stop = self.pick | dict(action="stop", target_kind=None, target_yx=None,
                                     reason="버스를 찾을 수 없습니다.")

    def test_separate_target_and_blocker_then_reobserve(self):
        self.generate.return_value.text = json.dumps(self.move)
        action = agent.choose_action(self.request, self.image)
        self.assertEqual(action, agent.Action("move_obstacle", "bus", (488, 527),
                                              "orca", (491, 490), self.move["reason"]))
        call = self.generate.call_args.kwargs
        self.assertEqual(call["model"], "gemini-4-hydrogen")
        self.assertEqual(call["config"].response_mime_type, "application/json")
        self.assertIn("obstacle_yx", call["config"].system_instruction)
        self.assertEqual(call["contents"], [self.image, self.request])

        self.generate.return_value.text = json.dumps(self.pick | {"target_yx": [490, 510]})
        new_image = Image.new("RGB", (640, 480), "white")
        feedback = "One obstacle was moved. Only pick or stop now."
        action = agent.choose_action(self.request, new_image, feedback)
        self.assertEqual(action.action, "pick")
        self.assertEqual(action.target_yx, (490, 510))
        image, instruction = self.generate.call_args.kwargs["contents"]
        self.assertIs(image, new_image)
        self.assertIn(feedback, instruction)
        self.assertNotIn("failed", instruction)

    def test_direct_pick_and_stop_need_no_obstacle(self):
        for payload in (self.pick, self.stop):
            with self.subTest(action=payload["action"]):
                self.generate.return_value.text = json.dumps(payload)
                action = agent.choose_action(self.request, self.image)
                self.assertEqual(action.action, payload["action"])
                self.assertIsNone(action.obstacle_kind)
                self.assertIsNone(action.obstacle_yx)

    def test_reject_invalid_or_conflicting_coordinates(self):
        for changes in (
            {"target_kind": None}, {"target_yx": None}, {"obstacle_kind": None},
            {"obstacle_yx": None}, {"obstacle_yx": self.move["target_yx"]},
            {"target_yx": [0, -1]}, {"obstacle_yx": [1000, 250]},
            {"obstacle_yx": [True, 50]}, {"obstacle_kind": "wall"},
            {"action": "pick"}, {"action": "stop"}, {"action": "push"},
            {"reason": " "}, {"target_id": "goods_01_bus"},
        ):
            with self.subTest(changes=changes):
                self.generate.return_value.text = json.dumps(self.move | changes)
                with self.assertRaises(ValueError):
                    agent.choose_action(self.request, self.image)
