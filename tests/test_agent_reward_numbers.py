import unittest

from trainer.train_agent import TOOLS, calculate_rewards, validate_gt_in_text


class AgentRewardNumbersTest(unittest.TestCase):
    def test_comma_separated_answers_are_not_concatenated(self):
        self.assertEqual(validate_gt_in_text('结果分别是5,6。', [5, 6, 56]), {5, 6})
        self.assertEqual(validate_gt_in_text('Values: 10,20,30', [10, 20, 30, 102030]), {10, 20, 30})
        self.assertEqual(validate_gt_in_text('坐标为-3,4', [-3, 4, -34]), {-3, 4})

    def test_thousands_separators_still_form_one_number(self):
        self.assertEqual(validate_gt_in_text('金额为1,234.5，另一项是2,000。', [1234.5, 2000, 234.5]), {1234.5, 2000})
        self.assertEqual(validate_gt_in_text('The result is -1,000,000.', ['-1,000,000', -1000000]), {'-1,000,000', -1000000})

    def test_ground_truth_only_accepts_valid_grouped_numbers(self):
        self.assertEqual(validate_gt_in_text('12', ['1,2']), set())
        self.assertEqual(validate_gt_in_text('1,2', ['1,2']), {'1,2'})
        self.assertEqual(validate_gt_in_text('1000', ['1,000']), {'1,000'})

    def test_existing_numeric_boundaries_and_text_answers(self):
        for text, gt in [('19', 9), ('1000', 100), ('2.5公里', 5), ('-3度', 3), ('A9', 9), ('v1.5', 1.5)]:
            with self.subTest(text=text):
                self.assertEqual(validate_gt_in_text(text, [gt]), set())
        self.assertEqual(validate_gt_in_text('答案是59。北京', [59, '北京']), {59, '北京'})

    def test_incorrect_comma_list_does_not_receive_numeric_reward(self):
        tool_output = '<tool_call>{"name":"calculate_math","arguments":{"expression":"7*8"}}</tool_call>'
        rewards = calculate_rewards(
            ['prompt'], ['结果是5,6'], [[56]], [[TOOLS[0]]], 1,
            device='cpu', turn_outputs_batch=[[tool_output, '结果是5,6']],
        )
        self.assertAlmostEqual(rewards.item(), 0.5)


if __name__ == '__main__':
    unittest.main()
