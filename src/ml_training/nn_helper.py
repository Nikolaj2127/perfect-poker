import torch

import logging

logger = logging.getLogger(__name__)

def get_device():
    if torch.backends.mps.is_available():
        device_type = "mps"
    elif torch.cuda.is_available():
        device_type = "cuda"
    else:
        device_type = "cpu"
    
    device = torch.device(device_type)
    logger.info(f"Device {device} selected")
    print(f"Device {device} selected")
    return device