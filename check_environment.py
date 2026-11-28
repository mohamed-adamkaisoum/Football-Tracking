"""Verification des dependances necessaires au projet."""
import importlib
import json
import platform
from importlib.metadata import version
modules = ['torch', 'torchvision', 'cv2', 'ultralytics', 'filterpy', 'lap', 'numpy', 'scipy', 'matplotlib', 'pandas', 'gdown']
report = {'python': platform.python_version(), 'modules': {}}
for name in modules:
    m = importlib.import_module(name)
    report['modules'][name] = getattr(m, '__version__', 'importe avec succes')
import torch
report['cuda_available'] = torch.cuda.is_available()
print(json.dumps(report, indent=2))
