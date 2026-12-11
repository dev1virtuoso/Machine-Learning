# CPU-only image for CI, replay, and the mock/MuJoCo dry runs.
# The real robot runs this package inside the ROS 2 environment of the robot
# controller host instead (rclpy is provided by the ROS 2 distribution, not pip).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/mpl \
    PIP_NO_CACHE_DIR=1

# MuJoCo needs a headless GL context for rendering; EGL via libgl1+mesa is the
# portable combination on Linux.  The non-rendering code paths do not need it.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libgl1 \
        libglib2.0-0 \
        libosmesa6 \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/icl-lora
COPY pyproject.toml README.md LICENSE THIRD_PARTY_NOTICES.md ./
COPY src ./src
COPY configs ./configs
COPY tests ./tests
COPY experiments ./experiments
COPY tools ./tools

RUN pip install --upgrade pip \
    && pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -e ".[dev,sim]"

ENV MUJOCO_GL=osmesa

# Smoke test at build time: the identities, the OpenArm model, and the mock
# deployment path must work in the image before it is shipped.
RUN icl-lora verify && icl-lora sim verify \
    && python -m icl_lora.deploy.cli_deploy checkpoint --out artifacts/deploy/mock_head.npz \
    && python -m icl_lora.deploy.cli_deploy run --config configs/runtime_mock.yaml --out /tmp/logs \
    && python -m icl_lora.deploy.cli_deploy replay /tmp/logs/run_*/episode.npz

CMD ["python", "-m", "pytest", "-q"]
