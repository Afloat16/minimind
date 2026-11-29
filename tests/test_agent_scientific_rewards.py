import json

import pytest
import torch

from trainer.train_agent import (
    TOOLS,
    calculate_rewards,
    execute_tool,
    validate_gt_in_text,
)


@pytest.mark.parametrize(
    "text,ground_truth,expected",
    [
        ("答案是1e-3。", "0.001", True),
        ("答案是2.5E+3。", "2500", True),
        ("结果为-1.2e-3。", "-0.0012", True),
        ("结果为+6E-4。", "0.0006", True),
        ("结果为0.001。", "1e-3", True),
        ("结果为0.00001。", 1e-5, True),
        ("The result is 1000.", "1E3", True),
        ("结果为1,000e-3。", "1", True),
        ("结果为1e-3。", "3", False),
        ("结果为2.5e+3。", "3", False),
        ("结果为6e-5。", "5", False),
        ("结果为-1e-3。", "3", False),
        ("结果为1e-3。", "1", False),
        ("结果为2.5e+3。", "2.5", False),
        ("编号A1e-3。", "3", False),
        ("编号v2E+3。", "3", False),
        ("编号A1e-3。", "0.001", False),
        ("编号x2E3。", "2000", False),
        ("答案是59。", "59", True),
        ("The answer is 59.", "59", True),
        ("答案：1,000", "1000", True),
        ("约3.0", "3", True),
        ("温度-3", "-3", True),
        ("答案是19", "9", False),
        ("结果为1000", "100", False),
        ("共2.5公里", "5", False),
        ("温度-3", "3", False),
        ("编号A9", "9", False),
        ("型号x2", "2", False),
        ("版本v1.5", "1.5", False),
        ("欢迎来到北京。", "北京", True),
        ("Welcome to Beijing.", "beijing", True),
    ],
)
def test_ground_truth_matches_scientific_values_not_exponents(
    text, ground_truth, expected
):
    assert validate_gt_in_text(text, [ground_truth]) == (
        {ground_truth} if expected else set()
    )


@pytest.mark.parametrize(
    "expression,ground_truth,correct_answer,wrong_answer",
    [
        ("1 / 100000", 1e-5, "0.00001", "5"),
        ("2 + 3", 5, "5", "1e-05"),
        ("1250 * 2", 2500, "2.5E+3", "3"),
    ],
)
def test_math_tool_answers_receive_the_correct_agent_reward(
    expression, ground_truth, correct_answer, wrong_answer
):
    arguments = {"expression": expression}
    tool_result = execute_tool("calculate_math", arguments, {"calculate_math"})
    assert float(tool_result["result"]) == ground_truth
    tool_call = (
        "<tool_call>"
        + json.dumps({"name": "calculate_math", "arguments": arguments})
        + "</tool_call>"
    )
    responses = [
        f"计算结果是{answer}。"
        for answer in (tool_result["result"], correct_answer, wrong_answer)
    ]

    rewards = calculate_rewards(
        prompts=["请计算表达式。"],
        completions=responses,
        gt_batch=[[ground_truth]],
        tools_batch=[[TOOLS[0]]],
        num_gen=len(responses),
        turn_outputs_batch=[[tool_call, response] for response in responses],
        device="cpu",
    )

    # A valid tool call earns 0.5; only a numerically correct final answer adds the 2.5 GT reward.
    torch.testing.assert_close(rewards, torch.tensor([3.0, 3.0, 0.5]))
