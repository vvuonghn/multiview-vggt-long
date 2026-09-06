#!/usr/bin/env bash
set -euo pipefail

# Override these from the environment when needed, for example:
#   CUDA_VISIBLE_DEVICES=1 ./run_nuscenes.sh scene-0003
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

data_root="${NUSCENES_DATA_ROOT:-/home/dal812658/work/data/nuscenes}"
output_root="${NUSCENES_OUTPUT_ROOT:-exps/nuscenes-multiview}"
base_config="${NUSCENES_BASE_CONFIG:-configs/multiview-waymo.yaml}"
python_bin="${PYTHON_BIN:-python}"

camera_order="CAM_FRONT,CAM_FRONT_LEFT,CAM_BACK_LEFT,CAM_BACK,CAM_BACK_RIGHT,CAM_FRONT_RIGHT"
traj_camera="CAM_FRONT"
rotation_refinement_name="visual-consensus-0.50"
run_time="$(date '+%Y-%m-%d-%H-%M-%S')"
run_root="${output_root}/${run_time}"

# Motion visualization is image-only post-processing. These artifacts are not
# passed back into reconstruction, alignment, or evaluation.
motion_camera="CAM_FRONT"
motion_max_width=640
motion_workers="$(nproc)"
motion_opencv_threads_per_worker=1
motion_video_frame_step=2
motion_video_fps=15

if [[ ! -d "${data_root}" ]]; then
    echo "NuScenes data root does not exist: ${data_root}" >&2
    exit 1
fi
if [[ ! -f "${base_config}" ]]; then
    echo "Base config does not exist: ${base_config}" >&2
    exit 1
fi

# Keep this runner self-contained: derive a six-camera NuScenes config without
# modifying the tracked Waymo config.
config_path="$(mktemp /tmp/multiview-nuscenes.XXXXXX.yaml)"
trap 'rm -f "${config_path}"' EXIT
sed \
    -e 's/n_camera: 5/n_camera: 6/' \
    -e 's/camera_order: "FRONT,FRONT_LEFT,FRONT_RIGHT,SIDE_LEFT,SIDE_RIGHT"/camera_order: "CAM_FRONT,CAM_FRONT_LEFT,CAM_BACK_LEFT,CAM_BACK,CAM_BACK_RIGHT,CAM_FRONT_RIGHT"/' \
    -e 's/loop_camera: "FRONT"/loop_camera: "CAM_FRONT"/' \
    -e 's/traj_camera: "FRONT"/traj_camera: "CAM_FRONT"/' \
    -e 's/cameras: "FRONT"/cameras: "CAM_FRONT"/' \
    -e 's/reference_camera: "FRONT"/reference_camera: "CAM_FRONT"/' \
    -e 's/image_resolution: \[1920,1280\]/image_resolution: [1600,900]/' \
    "${base_config}" > "${config_path}"

if (( $# > 0 )); then
    scene_ls=("$@")
else
    mapfile -t scene_ls < <(find "${data_root}" -mindepth 1 -maxdepth 1 -type d -name 'scene-*' -printf '%f\n' | sort)
fi

if (( ${#scene_ls[@]} == 0 )); then
    echo "No NuScenes scene directories found under ${data_root}" >&2
    exit 1
fi

mkdir -p "${run_root}"

for scene in "${scene_ls[@]}"; do
    data_folder="${data_root}/${scene}"
    image_dir="${data_folder}/image"
    scene_run_dir="${run_root}/${scene}"

    if [[ ! -d "${image_dir}" ]]; then
        echo "Missing image directory for ${scene}: ${image_dir}" >&2
        exit 1
    fi

    echo "------------ ${scene} VGGT"
    mkdir -p "${scene_run_dir}"

    # Step 1: reconstruct all six synchronized NuScenes camera views.
    "${python_bin}" vggt-long-multiview-parallel.py \
        --image_dir "${image_dir}" \
        --config "${config_path}" \
        --camera_order "${camera_order}" \
        --loop_camera "${traj_camera}" \
        --traj_camera "${traj_camera}" \
        --save_dir "${scene_run_dir}"

    # Step 2a: evaluate the sequential Sim3-only baseline.
    "${python_bin}" eval/eval_waymo.py \
        --GT "${data_folder}" \
        --pred "${scene_run_dir}/_alignment_variants/sim3" \
        --report_dir "${scene_run_dir}/sim3" \
        --config "${config_path}" \
        --camera_order "${camera_order}" \
        --traj_camera "${traj_camera}" \
        --gt_cameras "${camera_order}" \
        --eval_pcd \
        --eval_traj

    # Step 2b: evaluate the final Sim3 + rig-aware reconstruction.
    "${python_bin}" eval/eval_waymo.py \
        --GT "${data_folder}" \
        --pred "${scene_run_dir}" \
        --report_dir "${scene_run_dir}/sim3+rig_aware" \
        --config "${config_path}" \
        --camera_order "${camera_order}" \
        --traj_camera "${traj_camera}" \
        --gt_cameras "${camera_order}" \
        --eval_pcd \
        --eval_traj

    # Step 2c: apply the Waymo-selected visual rotation consensus without
    # retuning its strength on NuScenes.
    refinement_dir="${scene_run_dir}/${rotation_refinement_name}"
    "${python_bin}" scripts/refine_multicam_rotation.py \
        --source "${scene_run_dir}" \
        --output "${refinement_dir}" \
        --mode visual \
        --image-root "${image_dir}" \
        --intrinsic-root "${data_folder}/intrinsic" \
        --camera-order "${camera_order}" \
        --consensus-strength 0.50

    "${python_bin}" eval/eval_waymo.py \
        --GT "${data_folder}" \
        --pred "${refinement_dir}" \
        --report_dir "${refinement_dir}" \
        --config "${config_path}" \
        --camera_order "${camera_order}" \
        --traj_camera "${traj_camera}" \
        --gt_cameras "${camera_order}" \
        --eval_pcd \
        --eval_traj

    # Step 3: render a reconstruction/trajectory comparison video.
    "${python_bin}" vis/vis_waymo.py \
        --gt "${data_folder}" \
        --pred "${refinement_dir}" \
        --cameras "${camera_order}" \
        --pov-camera "${traj_camera}" \
        --pointcloud pred \
        --pred-point-source combined_ply

    # Step 4: estimate and visualize motion without changing results.
    motion_dir="${scene_run_dir}/motion"
    motion_csv="${motion_dir}/motion.csv"
    mkdir -p "${motion_dir}"

    "${python_bin}" utils/motion.py \
        --image_dir "${image_dir}/${motion_camera}" \
        --max_width "${motion_max_width}" \
        --workers "${motion_workers}" \
        --opencv_threads_per_worker "${motion_opencv_threads_per_worker}" \
        --output "${motion_dir}/motion.png" \
        --csv "${motion_csv}" \
        2>&1 | tee "${motion_dir}/motion.log"

    "${python_bin}" scripts/visualize_kitti_motion_loop_causal.py \
        --image_dir "${image_dir}/${motion_camera}" \
        --motion_csv "${motion_csv}" \
        --poses "${data_folder}/cam2world/${motion_camera}" \
        --kept_loops "${scene_run_dir}/loop_closures.txt" \
        --rejected_loops "${motion_dir}/loop_closures_motion_rejected_stop.txt" \
        --output "${motion_dir}/causal_motion_loop.mp4" \
        --preview "${motion_dir}/causal_motion_loop_preview.png" \
        --frame_step "${motion_video_frame_step}" \
        --fps "${motion_video_fps}" \
        2>&1 | tee "${motion_dir}/causal_motion_loop.log"
done

echo "All NuScenes runs completed under ${run_root}"
