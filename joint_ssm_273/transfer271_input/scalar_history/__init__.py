"""Batch 271 forecast adapter with a scalar history read and routed gradients."""
from pathlib import Path
from unittest.mock import patch

import input271
from forecast282 import data
from .model import install


class ScalarHistory271(input271.Input271):
    def __init__(self, pure, task, kind, groups, arm):
        if task != 'forecast' or arm != 'scalar_history':
            raise ValueError('Use forecast with the scalar_history arm')
        super().__init__(pure, task, kind, groups, 'memory')
        install(self.graph_model)


def fit(pure, kind, task, arm, groups, windows, case, epoch):
    files = sorted(Path(__file__).parent.glob('*.py'))
    data.fix(case / 'scalar_history_sources.json', {p.name: data.sha(p) for p in files})
    with patch.object(input271, 'Input271', ScalarHistory271):
        return input271.fit(pure, kind, task, arm, groups, windows, case, epoch)
