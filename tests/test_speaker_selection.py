import unittest
from typing import Any, Dict, List

from main import speaker_selection_method_factory


class DummyAgent:
    def __init__(self, name: str):
        self.name = name


class DummyGroupChat:
    def __init__(self, agents: List[DummyAgent], messages: List[Dict[str, Any]]):
        self.agents = agents
        self.messages = messages


class TestSpeakerSelection(unittest.TestCase):
    def test_speaker_selection_avoids_same_speaker(self):
        agents = [DummyAgent("Optimist"), DummyAgent("Skeptic"), DummyAgent("Analyst")]
        pick = speaker_selection_method_factory(agents_in_order=agents, with_moderator=False)
        msgs: List[Dict[str, Any]] = [{"name": "Optimist", "content": "x"}]
        gc = DummyGroupChat(agents=agents, messages=msgs)
        last_speaker = DummyAgent("Optimist")
        nxt = pick(last_speaker, gc)
        self.assertNotEqual(nxt.name, "Optimist")

    def test_speaker_selection_inserts_moderator_after_cycle(self):
        agents = [
            DummyAgent("Optimist"),
            DummyAgent("Skeptic"),
            DummyAgent("Analyst"),
            DummyAgent("Moderator"),
        ]
        pick = speaker_selection_method_factory(agents_in_order=agents, with_moderator=True)

        # Simulate a full cycle over non-moderators: 3 messages
        msgs: List[Dict[str, Any]] = [{"name": "User", "content": "start"}]
        gc = DummyGroupChat(agents=agents, messages=msgs)

        a1 = pick(None, gc)
        msgs.append({"name": a1.name, "content": "1"})
        a2 = pick(a1, gc)
        msgs.append({"name": a2.name, "content": "2"})
        a3 = pick(a2, gc)
        msgs.append({"name": a3.name, "content": "3"})

        # After the cycle completes, next should be Moderator (if not last)
        a4 = pick(a3, gc)
        self.assertEqual(a4.name, "Moderator")


if __name__ == "__main__":
    unittest.main()

