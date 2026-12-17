"""Test the actual Responses request and decision parsing without network access."""

import base64
from io import BytesIO
import json
import os
import unittest
from unittest.mock import patch

import httpx2
from PIL import Image

import agent
import openai_agent


class OpenAIAgentTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"OPENAI_API_KEY": "test-only"}))
        self.post = self.enterContext(patch("openai_agent.httpx2.post"))
        self.image = Image.new("RGB", (640, 480), "#123456")
        self.request = "버스 하나 뽑아줘"
        self.move = dict(action="move_obstacle", target_kind="bus", target_yx=[345, 505],
                         obstacle_kind="orca", obstacle_yx=[405, 485], reason="가려짐")

    def reply(self, action):
        message = {"type": "message", "status": "completed",
                   "content": [{"type": "output_text", "text": json.dumps(action)}]}
        return {"status": "completed", "output": [{"type": "reasoning"}, message]}

    def ask(self, reply, feedback=""):
        self.post.return_value = httpx2.Response(200, json=reply)
        return openai_agent.choose_action(self.request, self.image, feedback)

    def test_only_rgb_and_request_reach_the_selected_provider(self):
        move = self.ask(self.reply(self.move))
        self.assertEqual(move.obstacle_yx, (405, 485))
        self.post.assert_called_once()
        self.assertEqual(self.post.call_args.args, ("https://api.openai.com/v1/responses",))
        fields = self.post.call_args.kwargs
        self.assertEqual(fields["headers"]["Authorization"], "Bearer test-only")
        body = fields["json"]
        self.assertEqual(body["model"], openai_agent.MODEL)
        self.assertFalse(body["store"])
        self.assertEqual(body["instructions"], agent.ACTION_PROMPT)
        image, text = body["input"][0]["content"]
        self.assertEqual(text, {"type": "input_text", "text": self.request})
        url, data = image["image_url"].split(",")
        self.assertEqual(url, "data:image/png;base64")
        with Image.open(BytesIO(base64.b64decode(data))) as decoded:
            self.assertEqual(decoded.tobytes(), self.image.tobytes())
        fmt = body["text"]["format"]
        self.assertTrue(fmt["strict"])
        self.assertNotIn("prefixItems", json.dumps(fmt))
        for name in ("target_yx", "obstacle_yx"):
            array = fmt["schema"]["properties"][name]["anyOf"][0]
            self.assertEqual((array["minItems"], array["maxItems"]), (2, 2))
            self.assertEqual(array["items"]["maximum"], 999)

    def test_reobserve_after_move(self):
        pick = self.move | dict(action="pick", obstacle_kind=None, obstacle_yx=None)
        self.assertEqual(self.ask(self.reply(pick), "Only pick or stop.").action, "pick")
        content = self.post.call_args.kwargs["json"]["input"][0]["content"]
        self.assertIn("Controller feedback: Only pick or stop.", content[1]["text"])
        stop = pick | dict(action="stop", target_yx=None, target_kind=None)
        self.assertEqual(self.ask(self.reply(stop)).action, "stop")

    def test_reject_partial_refused_ambiguous_and_invalid_results(self):
        valid = self.reply(self.move)
        refused = self.reply(self.move)
        refused["output"][1]["content"] = [{"type": "refusal", "refusal": "No"}]
        for reply in (valid | {"status": "incomplete"}, refused, {},
                      valid | {"output": valid["output"] * 2},
                      self.reply(self.move | {"target_yx": [1, 1000]}),
                      self.reply(self.move | {"obstacle_kind": None})):
            with self.subTest(reply=reply), self.assertRaises((RuntimeError, ValueError)):
                self.ask(reply)

    def test_no_key_skips_http(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}), patch("openai_agent.dotenv_values", return_value={}):
            with self.assertRaisesRegex(RuntimeError, "OPENAI_API_KEY"):
                openai_agent.choose_action(self.request, self.image)
        self.post.assert_not_called()

    def test_no_retry_or_secret_leak(self):
        self.post.return_value = httpx2.Response(429, text="test-only")
        with self.assertRaisesRegex(RuntimeError, "HTTP 429") as error:
            openai_agent.choose_action(self.request, self.image)
        self.assertNotIn("test-only", str(error.exception))
        self.post.assert_called_once()
        self.post.side_effect = httpx2.ConnectError("test-only")
        with self.assertRaises(RuntimeError) as error:
            openai_agent.choose_action(self.request, self.image)
        self.assertNotIn("test-only", str(error.exception))
