import os

import torch


def pytest_configure(config):  # noqa: ARG001
    # keep CI and laptop runs deterministic and avoid thread oversubscription
    torch.set_num_threads(int(os.environ.get("NCALG_TEST_THREADS", "2")))
    torch.manual_seed(0)
