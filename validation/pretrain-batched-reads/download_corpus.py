"""Download only the pinned first MiB used by the DataLoader verification."""
import argparse
import hashlib
import urllib.request
from pathlib import Path

SOURCE = 'https://huggingface.co/datasets/jingyaogong/minimind_dataset/resolve/312afb4f76391145c6902f765bb51691c09a12f5/pretrain_t2t_mini.jsonl'
EXPECTED_SHA256 = 'c93702b69a4942802e58bca5c4dcae1d9358590c504a62426efb5ed97e0162e3'
parser = argparse.ArgumentParser()
parser.add_argument('output', type=Path)
args = parser.parse_args()
request = urllib.request.Request(SOURCE, headers={'Range': 'bytes=0-1048575'})
with urllib.request.urlopen(request, timeout=40) as response:
    prefix = response.read(1048576)
content = b'\n'.join(prefix.splitlines()[:-1]) + b'\n'
observed = hashlib.sha256(content).hexdigest()
if observed != EXPECTED_SHA256:
    raise ValueError(f'Corpus prefix changed: {observed}')
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_bytes(content)
print(f'{len(content.splitlines())} complete records; {len(content)} bytes; sha256={observed}')
