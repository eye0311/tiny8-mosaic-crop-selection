"""Training callbacks for Full960 and MultiScale."""
import json
import statistics
from pathlib import Path
from time import perf_counter

import torch
from ultralytics.utils.callbacks.base import default_callbacks
epochs = []

def start(trainer):
    global tick
    if trainer.device.type == 'cuda':
        torch.cuda.synchronize(trainer.device)
        torch.cuda.reset_peak_memory_stats(trainer.device)
    tick = perf_counter()

def end(trainer):
    allocated = reserved = None
    if trainer.device.type == 'cuda':
        torch.cuda.synchronize(trainer.device)
        allocated = torch.cuda.max_memory_allocated(trainer.device)/2**20
        reserved = torch.cuda.max_memory_reserved(trainer.device)/2**20
    epochs.append(dict(epoch=trainer.epoch+1,seconds=perf_counter()-tick,
                       allocated_MiB=allocated,reserved_MiB=reserved))
    save(trainer)

def save(trainer):
    profile = dict(epochs=epochs, wall_seconds=perf_counter()-wall,
                   median_seconds=statistics.median(e['seconds'] for e in epochs))
    for k in ('allocated_MiB','reserved_MiB'):
        profile['peak_'+k] = max((e[k] for e in epochs if e[k] is not None),default=None)
    path = Path(trainer.save_dir)/'resource_profile.json'
    path.write_text(json.dumps(profile,indent=2),encoding='utf8')

for event, fn in [('on_train_epoch_start',start),('on_train_epoch_end',end),('on_train_end',save)]:
    default_callbacks[event].append(fn)

wall = perf_counter()
