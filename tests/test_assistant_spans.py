import unittest

from dataset.lm_dataset import DPODataset, SFTDataset


class AssistantSpanTest(unittest.TestCase):
    def check_masks(self, ids, expected, max_length=None):
        sft = SFTDataset.__new__(SFTDataset)
        dpo = DPODataset.__new__(DPODataset)
        for dataset in (sft, dpo):
            dataset.bos_id = [1, 3, 4]
            dataset.eos_id = [2, 4]
            dataset.max_length = len(ids) if max_length is None else max_length
        self.assertEqual(dpo.generate_loss_mask(ids), expected)
        self.assertEqual(sft.generate_labels(ids), [t if m else -100 for t, m in zip(ids, expected)])

    def test_multiple_turns_and_partial_marker_matches(self):
        ids = [1, 5, 4, 2, 4, 1, 3, 4, 9, 2, 6, 2, 4, 1, 3, 4, 8, 2, 4, 0]
        self.check_masks(ids, [0] * 8 + [1] * 5 + [0] * 3 + [1] * 3 + [0])

    def test_truncation(self):
        ids = [5, 1, 3, 4, 9, 8, 2, 4]
        for limit in range(len(ids) + 1):
            with self.subTest(limit=limit):
                self.check_masks(ids[:limit], ([0] * 4 + [1] * 4)[:limit])
        self.check_masks(ids, [0, 0, 0, 0, 1, 0, 0, 0], max_length=5)
