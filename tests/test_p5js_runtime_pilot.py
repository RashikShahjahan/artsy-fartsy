import unittest

from evaluation.p5js_runtime_pilot import compare


class PairedComparisonTests(unittest.TestCase):
    def test_blank_is_a_render_and_a_visual_miss(self):
        def outcome(status):
            return {}, {"logs": {"status": status}, "reward": int(status == "usable"),
                        "metrics": {"p5js/rendered": int(status != "browser_exception"),
                                    "p5js/status/blank": int(status == "blank"),
                                    "p5js/status/browser_exception": int(status == "browser_exception")}}

        rows = [{"id": "a"}, {"id": "b"}]
        arms = {"parent": [outcome("browser_exception"), outcome("usable")],
                "step1": [outcome("usable"), outcome("blank")]}
        summary, cases = compare(rows, arms)
        self.assertEqual([case["id"] for case in cases], ["a", "b"])
        self.assertEqual(summary["rendered"], {"parent": 1, "step1": 2, "gains": 1, "losses": 0})
        self.assertEqual(summary["visible_4"], {"parent": 1, "step1": 1, "gains": 1, "losses": 1})
        self.assertEqual(summary["both_rendered"], {"n": 1, "parent_visible_4": 1, "step1_visible_4": 0})
