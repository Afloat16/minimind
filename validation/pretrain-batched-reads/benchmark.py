"""Compare actual source revisions over the same public pretraining corpus prefix."""
import argparse
import hashlib
import importlib.util
import json
import multiprocessing
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--baseline', required=True)
parser.add_argument('--candidate', required=True)
parser.add_argument('--corpus', required=True)
parser.add_argument('--output', required=True)
parser.add_argument('--cpu', type=int, default=2)
args = parser.parse_args()
os.sched_setaffinity(0, {args.cpu})

import torch
import transformers
import datasets
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

datasets.disable_progress_bars()
torch.set_num_threads(1)
roots = {name: Path(getattr(args, name)).resolve() for name in ['baseline', 'candidate']}
corpus = Path(args.corpus).resolve()
modules = {}
sources = {}
for name, root in roots.items():
    file = root / 'dataset/lm_dataset.py'
    spec = importlib.util.spec_from_file_location(f'pretrain_{name}', file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    modules[name] = module
    sources[name] = {'revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
                     'dataset_source_sha256': hashlib.sha256(file.read_bytes()).hexdigest()}
tokenizer = AutoTokenizer.from_pretrained(roots['baseline'] / 'model', local_files_only=True)
def rss_bytes():
    return int(Path('/proc/self/statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE')

class MemorySample:
    def __init__(self):
        self.peak = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample)

    def sample(self):
        while not self.stop.is_set():
            self.peak = max(self.peak, rss_bytes())
            self.stop.wait(0.02)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.peak = max(self.peak, rss_bytes())
        self.stop.set()
        self.thread.join()

report = {'sources': sources, 'corpus_sha256': hashlib.sha256(corpus.read_bytes()).hexdigest(),
          'python': sys.version, 'platform': platform.platform(), 'torch': torch.__version__,
          'transformers': transformers.__version__, 'datasets': datasets.__version__,
          'cpu_affinity': sorted(os.sched_getaffinity(0)), 'torch_threads': torch.get_num_threads(),
          'tokenizers_parallelism': os.environ.get('TOKENIZERS_PARALLELISM'), 'num_workers': 0,
          'scope': 'Complete DataLoader iteration, native default collation, warm OS/Arrow/tokenizer; excludes model compute and dataset construction.',
          'memory_accounting': 'Process RSS sampled every 20 ms; no child processes are launched by these loaders.',
          'token_claim': 'No token count or model quality change claimed.', 'cases': []}

for length in [128, 512]:
    source_datasets = {name: module.PretrainDataset(str(corpus), tokenizer, max_length=length)
                       for name, module in modules.items()}
    for batch_size in [32, 64]:
        loaders = {name: DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
                   for name, dataset in source_datasets.items()}
        digests = {}
        for name, loader in loaders.items():
            digest = hashlib.sha256()
            for inputs, labels in loader:
                digest.update(inputs.numpy().tobytes())
                digest.update(labels.numpy().tobytes())
            digests[name] = digest.hexdigest()
        assert digests['baseline'] == digests['candidate'], digests
        results = []
        for name in ['baseline', 'candidate', 'candidate', 'baseline', 'baseline', 'candidate', 'candidate', 'baseline']:
            with MemorySample() as memory:
                cpu_start = time.process_time()
                started = time.perf_counter()
                count = 0
                for inputs, labels in loaders[name]:
                    count += len(inputs)
                elapsed = time.perf_counter() - started
                cpu = time.process_time() - cpu_start
            results.append({'lane': name, 'elapsed_seconds': elapsed, 'cpu_seconds': cpu,
                            'peak_rss_bytes': memory.peak, 'rows': count})
        median = {name: {metric: statistics.median(row[metric] for row in results if row['lane'] == name)
                         for metric in ['elapsed_seconds', 'cpu_seconds', 'peak_rss_bytes']}
                  for name in loaders}
        case = {'max_length': length, 'batch_size': batch_size, 'rows': len(source_datasets['baseline']),
                'output_sha256': digests['baseline'], 'runs': results, 'medians': median,
                'elapsed_reduction_percent': 100 * (1 - median['candidate']['elapsed_seconds'] / median['baseline']['elapsed_seconds'])}
        report['cases'].append(case)
        Path(args.output).write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps({key: value for key, value in case.items() if key != 'runs'}), flush=True)
report['remaining_multiprocessing_workers'] = [child.pid for child in multiprocessing.active_children()]
assert not report['remaining_multiprocessing_workers'], report['remaining_multiprocessing_workers']
Path(args.output).write_text(json.dumps(report, indent=2) + '\n')
