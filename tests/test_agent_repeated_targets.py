import json

import pytest
import torch

from trainer.train_agent import TOOLS, calculate_rewards, execute_tool, validate_gt_in_text


@pytest.mark.parametrize(
    "expressions,ground_truth,answer,expected_reward",
    [
        # Official agent_rl_math.jsonl row 23 asks for these three results, including 9**3 twice.
        (["7775-6837", "9**3", "9**3"], ["938", "729", "729"], "结果是938和729。", 3.0),
        (["7775-6837", "9**3", "9**3"], ["938", "729", "729"], "结果是729。", 13 / 6),
        (["7775-6837", "9**3", "9**3"], ["938", "729", "729"], "结果是938。", 4 / 3),
        (["7775-6837", "9**3", "9**3"], ["938", "729", "729"], "结果是100。", 0.5),
        (["9**3", "27**2"], ["729", "729"], "结果是729。", 3.0),
        (["9**3", "27**2"], ["729", "729"], "结果是100。", 0.5),
        (["7775-6837", "9**3"], ["938", "729"], "结果是938和729。", 3.0),
        (["7775-6837", "9**3"], ["938", "729"], "结果是729。", 1.75),
        (["7775-6837", "9**3"], ["938", "729"], "结果是100。", 0.5),
    ],
)
def test_agent_reward_preserves_repeated_target_weight(expressions, ground_truth, answer, expected_reward):
    tool_calls = []
    for expression, target in zip(expressions, ground_truth):
        arguments = {"expression": expression}
        assert execute_tool("calculate_math", arguments, {"calculate_math"}) == {"result": target}
        tool_calls.append(
            "<tool_call>" + json.dumps({"name": "calculate_math", "arguments": arguments}) + "</tool_call>"
        )

    rewards = calculate_rewards(
        prompts=["请计算表达式。"],
        completions=[answer],
        gt_batch=[ground_truth],
        tools_batch=[[TOOLS[0]]],
        num_gen=1,
        turn_outputs_batch=[["".join(tool_calls), answer]],
        device="cpu",
    )

    torch.testing.assert_close(rewards, torch.tensor([expected_reward]))


def test_verifier_keeps_set_and_presence_semantics():
    targets = ["938", "729", "729"]
    assert validate_gt_in_text("结果是729。", targets) == {"729"}
    assert validate_gt_in_text("结果是938和729。", targets) == {"938", "729"}
    assert validate_gt_in_text("结果是729和729。", targets) == {"729"}
    assert validate_gt_in_text("结果是100。", targets) == set()


def test_empty_targets_keep_the_existing_tool_count_penalty():
    tool_call = '<tool_call>{"name":"calculate_math","arguments":{"expression":"9**3"}}</tool_call>'
    rewards = calculate_rewards(
        prompts=["请计算表达式。"],
        completions=["结果是729。"],
        gt_batch=[[]],
        tools_batch=[[TOOLS[0]]],
        num_gen=1,
        turn_outputs_batch=[[tool_call, "结果是729。"]],
        device="cpu",
    )
    torch.testing.assert_close(rewards, torch.tensor([-0.5]))
