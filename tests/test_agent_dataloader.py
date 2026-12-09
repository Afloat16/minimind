"""Exercise agent collation in real multiprocessing workers and native training."""

import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import subprocess
import sys

import datasets  # noqa: F401 - keep the training scripts' Windows DLL import order
import pytest
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from dataset.lm_dataset import AgentRLDataset
from trainer import train_agent
from trainer.trainer_utils import SkipBatchSampler


REPO = Path(__file__).resolve().parents[1]


def _write_samples(path, samples):
    path.write_text(
        "".join(json.dumps(sample, ensure_ascii=False) + "\n" for sample in samples),
        encoding="utf-8",
    )


@pytest.mark.parametrize("method", ["spawn", "forkserver"])
def test_worker_batches_preserve_variable_tool_conversations(tmp_path, method):
    if method not in mp.get_all_start_methods():
        pytest.skip(f"{method} is unavailable on this platform")
    weather = {"type": "function", "function": {"name": "weather", "parameters": {}}}
    math_tool = {"type": "function", "function": {"name": "calculate_math", "parameters": {}}}
    samples = [
        {"conversations": [
            {"role": "system", "content": "Use tools.", "tools": json.dumps([weather])},
            {"role": "user", "content": "北京天气？"},
            {"role": "assistant", "content": "晴。"},
        ], "gt": ["晴"]},
        {"conversations": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ], "gt": []},
        {"conversations": [
            {"role": "system", "content": "Two tools.", "tools": [weather, math_tool]},
            {"role": "user", "content": "First check weather, then calculate."},
            {"role": "assistant", "content": "", "tool_calls": [{"name": "weather", "arguments": {}}]},
            {"role": "tool", "content": "晴"},
            {"role": "user", "content": "Now two plus three."},
            {"role": "assistant", "content": "Five"},
        ], "gt": ["晴", "5"]},
    ]
    data_path = tmp_path / "agent.jsonl"
    _write_samples(data_path, samples)
    tokenizer = AutoTokenizer.from_pretrained(REPO / "model", local_files_only=True)
    dataset = AgentRLDataset(data_path, tokenizer)
    indices = [2, 0, 1]
    common = dict(
        dataset=dataset,
        batch_sampler=SkipBatchSampler(indices, batch_size=2),
        collate_fn=train_agent.collate_fn,
    )
    expected = list(DataLoader(**common, num_workers=0))
    actual = list(DataLoader(
        **common,
        num_workers=1,
        multiprocessing_context=mp.get_context(method),
        timeout=45,
    ))
    assert actual == expected
    assert [len(batch["messages"]) for batch in actual] == [2, 1]
    assert [len(messages) for batch in actual for messages in batch["messages"]] == [5, 2, 1]
    assert actual[0]["tools"] == [[weather, math_tool], [weather]]
    assert actual[1]["tools"] == [None]
    assert actual[0]["gt"] == [["晴", "5"], ["晴"]]
    assert actual[1]["gt"] == [[]]


def _run_native_cli(root, workers, method, as_module=False):
    root.mkdir()
    (root / "trainer").mkdir()
    (root / "model").mkdir()
    for filename in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(REPO / "model" / filename, root / "model" / filename)
    data_path = root / "agent.jsonl"
    _write_samples(data_path, [
        {"conversations": [
            {"role": "user", "content": "计算二加三。"},
            {"role": "assistant", "content": "五。"},
        ], "gt": []},
        {"conversations": [
            {"role": "user", "content": "What is two plus three?"},
            {"role": "assistant", "content": "Five."},
        ], "gt": []},
    ])
    startup = root / "startup"
    startup.mkdir()
    # Run the actual file/module entry point, with no runpy wrapper. Only select
    # the process context and disable the external 1.8B reward-model dependency.
    # The existing reward_model=None rule-reward path, native MiniMind, rollout,
    # DataLoader, backward pass, AdamW, scheduler and checkpoint writer all run.
    (startup / "sitecustomize.py").write_text(
        "import datasets\n"
        "import multiprocessing as mp\n"
        "import os\n"
        "import torch\n"
        "from trainer import trainer_utils\n"
        "torch.set_num_threads(1)\n"
        "mp.set_start_method(os.environ['MINIMIND_TEST_START_METHOD'], force=True)\n"
        "trainer_utils.LMForRewardModel = lambda *args, **kwargs: None\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env.update({
        "PYTHONPATH": os.pathsep.join([str(startup), str(REPO)]),
        "MINIMIND_TEST_START_METHOD": method,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    })
    entry = ["-m", "trainer.train_agent"] if as_module else [str(REPO / "trainer/train_agent.py")]
    command = [sys.executable, *entry,
        "--device", "cpu", "--dtype", "bfloat16", "--from_weight", "none",
        "--hidden_size", "32", "--num_hidden_layers", "1", "--use_moe", "0",
        "--batch_size", "2", "--num_workers", str(workers), "--epochs", "1",
        "--num_generations", "2", "--max_gen_len", "4", "--max_seq_len", "64",
        "--max_total_len", "128", "--thinking_ratio", "0", "--learning_rate", "0.001",
        "--reward_model_path", "disabled-at-test-boundary",
        "--data_path", str(data_path), "--save_dir", str(root / "out"),
        "--save_weight", "agent_spawn",
    ]
    completed = subprocess.run(
        command, cwd=root / "trainer", env=env, capture_output=True, text=True, timeout=90,
    )
    (root / "cli.log").write_text(completed.stdout + completed.stderr, encoding="utf-8")
    assert completed.returncode == 0, completed.stdout + completed.stderr
    checkpoint = torch.load(
        root / "checkpoints/agent_spawn_32_resume.pth", map_location="cpu", weights_only=True,
    )
    assert checkpoint["step"] == 1
    assert all(torch.isfinite(value).all() for value in checkpoint["model"].values())
    optimizer_states = checkpoint["optimizer"]["state"].values()
    assert optimizer_states
    assert all(state["step"].item() == 1 for state in optimizer_states)
    assert any(torch.count_nonzero(state["exp_avg"]) for state in optimizer_states)
    training_log = [line for line in completed.stdout.splitlines() if line.startswith("Epoch:")]
    assert training_log
    return {"checkpoint": checkpoint, "training_log": training_log}


@pytest.fixture(scope="module")
def single_process_checkpoint(tmp_path_factory):
    return _run_native_cli(tmp_path_factory.mktemp("agent-single") / "run", 0, "spawn")


def _assert_equal_state(actual, expected):
    if isinstance(actual, torch.Tensor):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    elif isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            _assert_equal_state(actual[key], expected[key])
    elif isinstance(actual, (list, tuple)):
        assert len(actual) == len(expected)
        for value, reference in zip(actual, expected):
            _assert_equal_state(value, reference)
    else:
        assert actual == expected


@pytest.mark.parametrize("method,as_module", [("spawn", False), ("spawn", True), ("forkserver", True)])
def test_native_cli_worker_training_matches_single_process(
    tmp_path, method, as_module, single_process_checkpoint,
):
    if method not in mp.get_all_start_methods():
        pytest.skip(f"{method} is unavailable on this platform")
    actual = _run_native_cli(tmp_path / "run", 1, method, as_module=as_module)
    _assert_equal_state(actual, single_process_checkpoint)
