import os
import stat
import uuid

import torch


def atomic_torch_save(data, path):
    """先写入同目录临时文件，成功后替换，避免保存失败损坏已有权重。"""
    # 跟随符号链接，保持原有 torch.save(path) 的目标文件语义。
    path = os.path.realpath(path)
    temporary = f'{path}.{uuid.uuid4().hex}.tmp'
    created = False
    try:
        # 独占创建避免并发保存共用临时文件，同时保留默认的 umask 权限。
        with open(temporary, 'xb') as stream:
            created = True
            if os.path.exists(path):
                os.chmod(temporary, stat.S_IMODE(os.stat(path).st_mode))
            torch.save(data, stream)
        os.replace(temporary, path)
    finally:
        if created:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
