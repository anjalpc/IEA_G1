#!/usr/bin/env bash

set -euo pipefail

CONTAINER="${CONTAINER:-isaac-lab-fixed}"

PROJECT_HOST="/home/ubuntu/workspace/IEA_G1"
PROJECT_CONTAINER="/workspace/IEA_G1"

CHECKPOINT="${CHECKPOINT:-}"
SEED="${SEED:-42}"
VIDEO_LENGTH="${VIDEO_LENGTH:-400}"
SLOW_FACTOR="${SLOW_FACTOR:-4}"

if [[ -z "${CHECKPOINT}" ]]; then
    echo "ERROR: CHECKPOINT is required."
    exit 2
fi

echo "=== PHASE 11 PREFLIGHT ==="

docker inspect "${CONTAINER}" \
    --format \
    'status={{.State.Status}} exit={{.State.ExitCode}} oom={{.State.OOMKilled}}'

docker exec "${CONTAINER}" \
    test -f "${CHECKPOINT}"

PROJECT_COMMIT="$(
    git -C "${PROJECT_HOST}" rev-parse HEAD
)"

UNITREE_COMMIT="$(
    git -C /home/ubuntu/workspace/integration/unitree_rl_lab rev-parse HEAD
)"

ISAACLAB_COMMIT="$(
    git -C /home/ubuntu/workspace/src/IsaacLab rev-parse HEAD
)"

UNITREE_DIFF_SHA="$(
    git -C /home/ubuntu/workspace/integration/unitree_rl_lab \
        diff --binary |
    sha256sum |
    awk '{print $1}'
)"

CHECKPOINT_SHA="$(
    docker exec "${CONTAINER}" \
        sha256sum "${CHECKPOINT}" |
    awk '{print $1}'
)"

RUN_ID="$(date -u +%Y%m%d_%H%M%S)"

RUN_TAG="$(
    printf \
        'phase11__commit_%s__ckpt_%s__seed_%s__%s' \
        "${PROJECT_COMMIT:0:12}" \
        "${CHECKPOINT_SHA:0:12}" \
        "${SEED}" \
        "${RUN_ID}"
)"

HOST_ROOT="${PROJECT_HOST}/runs/phase11_checkpoint_eval/${RUN_TAG}"
CONTAINER_ROOT="${PROJECT_CONTAINER}/runs/phase11_checkpoint_eval/${RUN_TAG}"

mkdir -p "${HOST_ROOT}"

echo "project_commit=${PROJECT_COMMIT}"
echo "unitree_commit=${UNITREE_COMMIT}"
echo "isaaclab_commit=${ISAACLAB_COMMIT}"
echo "unitree_diff_sha256=${UNITREE_DIFF_SHA}"
echo "checkpoint=${CHECKPOINT}"
echo "checkpoint_sha256=${CHECKPOINT_SHA}"
echo "seed=${SEED}"
echo "video_length=${VIDEO_LENGTH}"
echo "run_tag=${RUN_TAG}"


echo
echo "=== RECORD FIXED VIEWS ==="

for VIEW in side front approach contact; do
    echo
    echo "=== VIEW: ${VIEW} ==="

    docker exec "${CONTAINER}" bash -lc "
set -euo pipefail

export UNITREE_RL_LAB_ROOT=/workspace/unitree_rl_lab
export PYTHONPATH=\"/workspace/IEA_G1:\${PYTHONPATH:-}\"

cd /workspace/isaaclab

./isaaclab.sh -p \
    /workspace/IEA_G1/scripts/phase11_record_view.py \
    --task Unitree-IEA-G1-29dof-Stairs-v0 \
    --checkpoint '${CHECKPOINT}' \
    --view '${VIEW}' \
    --output_dir '${CONTAINER_ROOT}/${VIEW}' \
    --video_length '${VIDEO_LENGTH}' \
    --seed '${SEED}' \
    --num_envs 1 \
    --project_commit '${PROJECT_COMMIT}' \
    --isaaclab_commit '${ISAACLAB_COMMIT}' \
    --unitree_rl_commit '${UNITREE_COMMIT}' \
    --unitree_diff_sha256 '${UNITREE_DIFF_SHA}' \
    --headless \
    --enable_cameras
"

    echo "=== FINALIZE ${VIEW} VIDEO ==="

    RAW_CONTAINER="${CONTAINER_ROOT}/${VIEW}/raw"
    DEST_CONTAINER="${CONTAINER_ROOT}/${RUN_TAG}__${VIEW}.mp4"
    DEST_HOST="${HOST_ROOT}/${RUN_TAG}__${VIEW}.mp4"

    docker exec "${CONTAINER}" bash -lc "
set -euo pipefail

mapfile -t MP4S < <(
    find '${RAW_CONTAINER}' \
        -maxdepth 1 \
        -type f \
        -name '*.mp4' \
        -print
)

echo "mp4_count=\${#MP4S[@]}"

if [[ "\${#MP4S[@]}" -ne 1 ]]; then
    echo 'ERROR: expected exactly one MP4 for ${VIEW}'
    printf '%s\\n' "\${MP4S[@]:-}"
    exit 3
fi

mv \
    "\${MP4S[0]}" \
    '${DEST_CONTAINER}'

rmdir '${RAW_CONTAINER}'

test -s '${DEST_CONTAINER}'
"

    test -s "${DEST_HOST}"

    echo "VIDEO=${DEST_HOST}"
done

echo
echo "=== CREATE SLOW-MOTION CONTACT VIDEO ==="

CONTACT_CONTAINER="${CONTAINER_ROOT}/${RUN_TAG}__contact.mp4"
SLOW_CONTAINER="${CONTAINER_ROOT}/${RUN_TAG}__contact__slow${SLOW_FACTOR}x.mp4"

docker exec "${CONTAINER}" bash -lc "
set -euo pipefail

cd /workspace/isaaclab

./isaaclab.sh -p - <<'PYCV'
import cv2
from pathlib import Path

src = Path('${CONTACT_CONTAINER}')
dst = Path('${SLOW_CONTAINER}')
factor = float('${SLOW_FACTOR}')

cap = cv2.VideoCapture(str(src))

if not cap.isOpened():
    raise RuntimeError(f'Could not open input video: {src}')

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print('input_fps =', fps)
print('input_width =', width)
print('input_height =', height)
print('input_frames =', frames)

if fps <= 0:
    raise RuntimeError(f'Invalid input FPS: {fps}')

fourcc = cv2.VideoWriter_fourcc(*'mp4v')

writer = cv2.VideoWriter(
    str(dst),
    fourcc,
    fps / factor,
    (width, height),
)

if not writer.isOpened():
    raise RuntimeError(
        'OpenCV could not create MP4 output with mp4v codec'
    )

written = 0

while True:
    ok, frame = cap.read()

    if not ok:
        break

    writer.write(frame)
    written += 1

cap.release()
writer.release()

print('written_frames =', written)
print('slow_fps =', fps / factor)
print('output =', dst)
print('output_bytes =', dst.stat().st_size)

if written != frames:
    raise RuntimeError(
        f'Frame-count mismatch: input={frames}, written={written}'
    )

if not dst.is_file() or dst.stat().st_size == 0:
    raise RuntimeError('Slow-motion output missing or empty')

print('VALID: OpenCV slow-motion contact recording created')
PYCV
"

test -s \
    "${HOST_ROOT}/${RUN_TAG}__contact__slow${SLOW_FACTOR}x.mp4"

echo
echo "=== WRITE SUITE METADATA ==="

cat > "${HOST_ROOT}/suite.json" <<EOF
{
  "schema": "iea_g1_phase11_suite_v1",
  "run_tag": "${RUN_TAG}",
  "project_commit": "${PROJECT_COMMIT}",
  "unitree_rl_commit": "${UNITREE_COMMIT}",
  "isaaclab_commit": "${ISAACLAB_COMMIT}",
  "unitree_integration_diff_sha256": "${UNITREE_DIFF_SHA}",
  "checkpoint": "${CHECKPOINT}",
  "checkpoint_sha256": "${CHECKPOINT_SHA}",
  "seed": ${SEED},
  "video_length_steps": ${VIDEO_LENGTH},
  "slow_motion_factor": ${SLOW_FACTOR},
  "views": [
    "side",
    "front",
    "approach",
    "contact"
  ]
}
EOF

echo
echo "=== COPY MODE-5 DIFF ==="

git -C /home/ubuntu/workspace/integration/unitree_rl_lab \
    diff --binary -- \
    source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree.py \
    > "${HOST_ROOT}/mode5_asset.patch"

echo
echo "=== HASH ARTIFACTS ==="

find "${HOST_ROOT}" \
    -type f \
    ! -name SHA256SUMS \
    -print0 |
sort -z |
xargs -0 sha256sum \
    > "${HOST_ROOT}/SHA256SUMS"

echo
echo "=== VERIFY HASHES ==="

(
    cd "${HOST_ROOT}"
    sha256sum --check SHA256SUMS
)

echo
echo "=== ARTIFACT INVENTORY ==="

find "${HOST_ROOT}" \
    -maxdepth 2 \
    -type f \
    -printf '%P %s bytes\n' |
sort

echo
echo "PHASE11_RUN=${HOST_ROOT}"
echo "CHECKPOINT_SHA256=${CHECKPOINT_SHA}"
echo "UNITREE_DIFF_SHA256=${UNITREE_DIFF_SHA}"
echo "VALID: Phase 11 recording suite completed"
