import unittest

from trainer.train_agent import calculate_rewards, validate_gt_in_text


class NumericRewardTests(unittest.TestCase):
    def test_adjacent_large_integer_answers_stay_distinct(self):
        target = "9007199254740993"
        self.assertEqual(validate_gt_in_text(target, [target]), {target})
        self.assertEqual(validate_gt_in_text("9007199254740992", [target]), set())

    def test_scientific_notation_matches_numeric_targets(self):
        for answer, target in [
            ("答案是 1e3。", "1000"),
            ("The result is 1000.", "1e3"),
            ("The result is -2.5E+4.", "-25000"),
            ("The result is .5.", "0.5"),
        ]:
            with self.subTest(answer=answer, target=target):
                self.assertEqual(validate_gt_in_text(answer, [target]), {target})

    def test_numeric_boundaries_and_existing_tolerance(self):
        self.assertEqual(validate_gt_in_text("model1e3 version", ["1000"]), set())
        self.assertEqual(validate_gt_in_text("1e3suffix", ["1000"]), set())
        self.assertEqual(validate_gt_in_text("1e30", ["1e3"]), set())
        self.assertEqual(validate_gt_in_text("19", ["9"]), set())
        self.assertEqual(validate_gt_in_text("59.0000005", ["59"]), {"59"})
        self.assertEqual(validate_gt_in_text("59.000002", ["59"]), set())
        self.assertEqual(validate_gt_in_text("1,234.5", ["1234.5"]), {"1234.5"})
        self.assertEqual(validate_gt_in_text("The weather is SUNNY", ["sunny"]), {"sunny"})

    def test_training_reward_does_not_reward_a_rounded_integer(self):
        target = "9007199254740993"
        call = '<tool_call>{"name":"calculate_math","arguments":{"expression":"2**53+1"}}</tool_call>'
        tools = [[{"type": "function", "function": {"name": "calculate_math"}}]]
        rewards = calculate_rewards(
            ["Calculate 2**53+1."],
            [target, "9007199254740992"],
            [[target]],
            tools,
            num_gen=2,
            device="cpu",
            turn_outputs_batch=[[call, target], [call, "9007199254740992"]],
        )
        self.assertEqual(rewards.tolist(), [3.0, 0.5])

    def test_training_reward_accepts_an_equivalent_exponent_answer(self):
        call = '<tool_call>{"name":"calculate_math","arguments":{"expression":"10**3"}}</tool_call>'
        rewards = calculate_rewards(
            ["Calculate 10**3."],
            ["1e3"],
            [["1000"]],
            [[{"type": "function", "function": {"name": "calculate_math"}}]],
            num_gen=1,
            device="cpu",
            turn_outputs_batch=[[call, "1e3"]],
        )
        self.assertEqual(rewards.tolist(), [3.0])


if __name__ == "__main__":
    unittest.main()
