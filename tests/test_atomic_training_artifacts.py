import os
from pathlib import Path
import stat
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
from contextlib import nullcontext

import datasets  # noqa: F401  # Import before torch, as in the training entry points.
import torch
from torch.utils.data import DataLoader, TensorDataset

from model.model_lora import apply_lora, merge_lora, save_lora
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer import train_full_sft
from trainer.trainer_utils import lm_checkpoint


def partial_save(data, destination, *args, **kwargs):
    # Fail after an actual write, as a full disk or interrupted serialization can.
    if hasattr(destination, 'write'):
        destination.write(b'incomplete checkpoint')
        destination.flush()
    else:
        with open(destination, 'wb') as stream:
            stream.write(b'incomplete checkpoint')
    raise OSError('injected write failure')


class AtomicTrainingArtifactTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = MiniMindConfig(
            hidden_size=32, num_hidden_layers=1, vocab_size=64,
            num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=32,
        )
        self.model = MiniMindForCausalLM(self.config)

    def assert_no_temporary_files(self):
        self.assertEqual(list(self.root.rglob('*.tmp')), [])

    def previous_artifact(self, path):
        torch.save({'previous': torch.arange(5)}, path)
        return path.read_bytes()

    def train_one_batch(self):
        run = self.root / 'run'
        run.mkdir(exist_ok=True)
        out = self.root / 'out'
        out.mkdir(exist_ok=True)
        args = SimpleNamespace(
            device='cpu', epochs=1, learning_rate=1e-3, warmup_ratio=0.0,
            accumulation_steps=1, grad_clip=1.0, log_interval=1,
            save_interval=1, save_dir=str(out), save_weight='full_sft',
        )
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=args.learning_rate)
        ids = torch.tensor([[3, 4, 5, 6, 7, 8], [8, 7, 6, 5, 4, 3]])
        loader = DataLoader(TensorDataset(ids, ids.clone()), batch_size=2)
        previous_directory = os.getcwd()
        try:
            os.chdir(run)
            with mock.patch.multiple(
                train_full_sft, create=True, args=args, model=self.model,
                lm_config=self.config, optimizer=optimizer,
                scaler=torch.cuda.amp.GradScaler(enabled=False), autocast_ctx=nullcontext(),
            ):
                train_full_sft.train_epoch(0, loader, len(loader))
        finally:
            os.chdir(previous_directory)

    def test_training_export_survives_write_failure(self):
        out = self.root / 'out'
        out.mkdir()
        destination = out / 'full_sft_32.pth'
        previous = self.previous_artifact(destination)
        with mock.patch('torch.save', side_effect=partial_save):
            with self.assertRaises(OSError):
                self.train_one_batch()
        self.assertEqual(destination.read_bytes(), previous)
        torch.testing.assert_close(torch.load(destination)['previous'], torch.arange(5))
        self.assert_no_temporary_files()

    def test_lora_replace_failure_preserves_previous_file(self):
        apply_lora(self.model, rank=4)
        destination = self.root / 'adapter.pth'
        previous = self.previous_artifact(destination)
        with mock.patch('os.replace', side_effect=OSError('injected replace failure')):
            with self.assertRaisesRegex(OSError, 'replace failure'):
                save_lora(self.model, destination)
        self.assertEqual(destination.read_bytes(), previous)
        self.assert_no_temporary_files()

    def test_successful_sft_step_exports_weights_and_resumable_optimizer(self):
        before = self.model.model.embed_tokens.weight.detach().clone()
        self.train_one_batch()
        self.assertFalse(torch.equal(before, self.model.model.embed_tokens.weight))
        exported = torch.load(self.root / 'out/full_sft_32.pth', map_location='cpu')
        self.assertEqual(exported.keys(), self.model.state_dict().keys())
        for key, value in self.model.state_dict().items():
            torch.testing.assert_close(exported[key], value.half())
        resumed = lm_checkpoint(self.config, save_dir=str(self.root / 'checkpoints'))
        self.assertEqual((resumed['epoch'], resumed['step']), (0, 1))
        self.assertTrue(resumed['optimizer']['state'])
        restored = MiniMindForCausalLM(self.config)
        restored.load_state_dict(resumed['model'])
        for key, value in self.model.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[key], value)
        self.assertTrue(self.model.training)
        self.assert_no_temporary_files()

    def test_lora_and_merged_exports_preserve_previous_file_on_write_failure(self):
        apply_lora(self.model, rank=4)
        adapter = self.root / 'adapter.pth'
        save_lora(self.model, adapter)
        destination = self.root / 'export.pth'
        for merged in (False, True):
            with self.subTest(merged=merged):
                previous = self.previous_artifact(destination)
                with mock.patch('torch.save', side_effect=partial_save):
                    with self.assertRaisesRegex(OSError, 'write failure'):
                        if merged:
                            merge_lora(self.model, adapter, destination)
                        else:
                            save_lora(self.model, destination)
                self.assertEqual(destination.read_bytes(), previous)
                self.assert_no_temporary_files()

    def test_failed_first_lora_export_leaves_no_incomplete_artifact(self):
        apply_lora(self.model, rank=4)
        destination = self.root / 'adapter.pth'
        with mock.patch('torch.save', side_effect=partial_save):
            with self.assertRaises(OSError):
                save_lora(self.model, destination)
        self.assertFalse(destination.exists())
        self.assert_no_temporary_files()

    def test_resume_write_failure_preserves_old_resume_and_cleans_temporary(self):
        optimizer = torch.optim.AdamW(self.model.parameters())
        kwargs = dict(model=self.model, optimizer=optimizer, save_dir=str(self.root))
        lm_checkpoint(self.config, step=1, **kwargs)
        previous = (self.root / 'full_sft_32_resume.pth').read_bytes()
        real_save = torch.save
        calls = 0

        def fail_resume(data, destination, *args, **options):
            nonlocal calls
            calls += 1
            if calls == 2:
                return partial_save(data, destination)
            return real_save(data, destination, *args, **options)

        with mock.patch('torch.save', side_effect=fail_resume):
            with self.assertRaises(OSError):
                lm_checkpoint(self.config, step=2, **kwargs)
        self.assertEqual((self.root / 'full_sft_32_resume.pth').read_bytes(), previous)
        self.assertEqual(lm_checkpoint(self.config, save_dir=str(self.root))['step'], 1)
        self.assert_no_temporary_files()

    @unittest.skipUnless(os.name == 'posix', 'POSIX permissions and symlinks')
    def test_existing_permissions_and_symlink_target_are_preserved(self):
        apply_lora(self.model, rank=4)
        destination = self.root / 'adapter.pth'
        torch.save({}, destination)
        destination.chmod(0o640)
        link = self.root / 'current.pth'
        link.symlink_to(destination.name)
        save_lora(self.model, link)
        self.assertTrue(link.is_symlink())
        self.assertEqual(stat.S_IMODE(destination.stat().st_mode), 0o640)
        self.assertTrue(torch.load(destination))
        self.assert_no_temporary_files()

    @unittest.skipUnless(os.name == 'posix', 'POSIX permissions')
    def test_private_weights_remain_private_while_the_temporary_file_is_written(self):
        apply_lora(self.model, rank=4)
        destination = self.root / 'private.pth'
        torch.save({}, destination)
        destination.chmod(0o600)
        real_save = torch.save
        modes = []

        def inspect_save(data, target, *args, **kwargs):
            info = os.fstat(target.fileno()) if hasattr(target, 'fileno') else os.stat(target)
            modes.append(stat.S_IMODE(info.st_mode))
            return real_save(data, target, *args, **kwargs)

        previous_umask = os.umask(0o022)
        try:
            with mock.patch('torch.save', side_effect=inspect_save):
                save_lora(self.model, destination)
        finally:
            os.umask(previous_umask)
        self.assertEqual(modes, [0o600])
        self.assertEqual(stat.S_IMODE(destination.stat().st_mode), 0o600)
        self.assertTrue(torch.load(destination))

    def test_successful_lora_and_merge_keep_loadable_state(self):
        apply_lora(self.model, rank=4)
        for name, parameter in self.model.named_parameters():
            if '.lora.B.' in name:
                with torch.no_grad():
                    parameter.fill_(0.125)
        adapter = self.root / 'adapter.pth'
        merged = self.root / 'merged.pth'
        save_lora(self.model, adapter)
        saved = torch.load(adapter)
        self.assertTrue(saved)
        self.assertTrue(all('.lora.' in key for key in saved))
        merge_lora(self.model, adapter, merged)
        restored = MiniMindForCausalLM(self.config).half().eval()
        restored.load_state_dict(torch.load(merged), strict=True)
        self.assertTrue(torch.isfinite(restored(torch.tensor([[3, 4, 5]])).logits).all())
        self.assert_no_temporary_files()

    def test_transformers_conversion_is_loadable_and_preserves_previous_on_failure(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from scripts.convert_model import convert_transformers2torch

        source = self.root / 'transformers'
        model = Qwen3ForCausalLM(Qwen3Config(
            hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            vocab_size=64, max_position_embeddings=32,
        ))
        model.save_pretrained(source)
        destination = self.root / 'converted.pth'
        convert_transformers2torch(source, destination)
        exported = torch.load(destination)
        self.assertEqual(exported.keys(), model.state_dict().keys())
        for key, value in model.state_dict().items():
            torch.testing.assert_close(exported[key], value.half())
        previous = destination.read_bytes()
        with mock.patch('torch.save', side_effect=partial_save):
            with self.assertRaises(OSError):
                convert_transformers2torch(source, destination)
        self.assertEqual(destination.read_bytes(), previous)
        self.assert_no_temporary_files()


if __name__ == '__main__':
    unittest.main()
