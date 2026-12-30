import unittest

if __package__:
    from . import reward
else:
    import reward


class RewardTest(unittest.TestCase):
    ground_truth = '{"answer": "B", "spans": [[1, 3]]}'

    def test_extra_answer_blocks_fail_the_format_gate(self):
        for answers in (
            "<answer>A</answer><answer>B</answer>",
            "<answer>B</answer><answer>A</answer>",
            "<answer>B</answer><answer>B</answer>",
            "<answer>B</answer><answer>",
            "<answer>B</answer></answer>",
            "<ANSWER>A</ANSWER><answer>B</answer>",
        ):
            text = "<think>[1, 3]</think>" + answers
            for scorer in (reward.compute_score_iou, reward.compute_score_ans, reward.compute_score_ans_iou):
                with self.subTest(answers=answers, scorer=scorer.__name__):
                    result = scorer("tga_rl", text, self.ground_truth)
                    self.assertEqual(result["fmt"], 0)
                    self.assertEqual(result["score"], 0)
                    self.assertEqual(result["acc"], 0)
                    self.assertEqual(result["iou"], 1)

    def test_single_answer_preserves_multi_span_rewards(self):
        text = "<think>[1, 2], [2, 3]</think>\n<answer> B </answer>"
        self.assertEqual(reward.compute_score_iou("tga_rl", text, self.ground_truth)["score"], 0.6)
        self.assertEqual(reward.compute_score_ans("tga_rl", text, self.ground_truth)["score"], 1.1)
        self.assertEqual(reward.compute_score_ans_iou("tga_rl", text, self.ground_truth)["score"], 1.6)

    def test_iou_reward_allows_a_single_wrong_answer(self):
        text = "<think>[1, 3]</think><answer>A</answer>"
        self.assertEqual(reward.compute_score_iou("tga_rl", text, self.ground_truth)["score"], 0.6)
