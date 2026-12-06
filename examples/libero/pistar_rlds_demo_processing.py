# 中文导读：RLDS 专家示范转换成含 RECAP 标签的 LeRobot 格式。
# 代码来自 ybpy/pistar；保留算法与运行参数。
"""将 LIBERO 的 RLDS 专家示范转换为带 PI* / RECAP 标签的 LeRobot 数据集。

保留五类条件及监督字段：intervention、value_label、reward、
reward_label、adv_ind。示范轨迹按成功轨迹处理：
intervention 恒为 1；末帧 reward 为 1；adv_ind 恒为 positive。
命令：python examples/libero/pistar_rlds_demo_processing.py --data_dir <RLDS目录>
"""

from collections import Counter
import pathlib
import shutil

from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import numpy as np
import tensorflow_datasets as tfds
import tyro

REPO_NAME = "ybpy/libero_pistar"
RAW_DATASET_NAMES = [
    "libero_10_no_noops",
    "libero_goal_no_noops",
    "libero_object_no_noops",
    "libero_spatial_no_noops",
]


def compute_value_labels(episode_length: int) -> np.ndarray:
    t = np.arange(episode_length, dtype=np.float32)
    value_labels = -(episode_length - 1 - t) / float(episode_length)
    return value_labels.astype(np.float32)


def compute_rewards(episode_length: int) -> np.ndarray:
    rewards = np.zeros((episode_length,), dtype=np.float32)
    rewards[-1] = 1.0
    return rewards


def compute_reward_labels(episode_length: int) -> np.ndarray:
    reward_labels = np.full((episode_length,), -1.0 / float(episode_length), dtype=np.float32)
    reward_labels[-1] = 0.0
    return reward_labels


def _task_from_step(step: dict) -> str:
    instruction = step["language_instruction"]
    return instruction.decode() if isinstance(instruction, bytes) else str(instruction)


def _iter_expert_episodes(raw_dataset, episodes_per_task: int | None, suite_name: str):
    """按套件内任务语言指令限额，保持 TFDS 原始遍历顺序。"""
    counts = Counter()
    for episode in raw_dataset:
        steps = list(episode["steps"].as_numpy_iterator())
        if not steps:
            continue
        task = _task_from_step(steps[0])
        if episodes_per_task is not None and counts[task] >= episodes_per_task:
            continue
        counts[task] += 1
        yield steps
    if episodes_per_task is not None:
        if len(counts) != 10 or any(n != episodes_per_task for n in counts.values()):
            raise ValueError(
                f"{suite_name}: 需要10个任务、每任务{episodes_per_task}条示范；"
                f"实际选中 {dict(counts)}。输出不完整，不应直接用于训练。"
            )
        print(f"{suite_name}: {len(counts)} tasks, {sum(counts.values())} episodes")


def main(
    data_dir: str,
    *,
    repo_name: str = REPO_NAME,
    output_dir: str | None = None,
    overwrite: bool = True,
    push_to_hub: bool = False,
    episodes_per_task: int | None = None,
):
    if episodes_per_task is not None and episodes_per_task <= 0:
        raise ValueError("episodes_per_task must be positive")
    if output_dir:
        output_path = pathlib.Path(output_dir).expanduser() / repo_name
    else:
        output_path = HF_LEROBOT_HOME / repo_name

    if output_path.exists():
        if not overwrite:
            raise FileExistsError(f"Output dataset already exists: {output_path}")
        shutil.rmtree(output_path)

    dataset = LeRobotDataset.create(
        repo_id=repo_name,
        root=output_path,
        robot_type="panda",
        fps=10,
        features={
            "image": {
                "dtype": "image",
                "shape": (256, 256, 3),
                "names": ["height", "width", "channel"],
            },
            "wrist_image": {
                "dtype": "image",
                "shape": (256, 256, 3),
                "names": ["height", "width", "channel"],
            },
            "state": {
                "dtype": "float32",
                "shape": (8,),
                "names": ["state"],
            },
            "actions": {
                "dtype": "float32",
                "shape": (7,),
                "names": ["actions"],
            },
            "intervention": {
                "dtype": "int64",
                "shape": (1,),
                "names": ["intervention_flag"],
            },
            "value_label": {
                "dtype": "float32",
                "shape": (1,),
                "names": ["value_label"],
            },
            "reward": {
                "dtype": "float32",
                "shape": (1,),
                "names": ["reward"],
            },
            "reward_label": {
                "dtype": "float32",
                "shape": (1,),
                "names": ["reward_label"],
            },
            "adv_ind": {
                "dtype": "string",
                "shape": (1,),
                "names": ["adv_ind"],
            },
        },
        image_writer_threads=10,
        image_writer_processes=5,
    )

    total_episodes = 0
    total_frames = 0
    for raw_dataset_name in RAW_DATASET_NAMES:
        print(f"Processing {raw_dataset_name}")
        raw_dataset = tfds.load(raw_dataset_name, data_dir=data_dir, split="train", shuffle_files=False)

        for steps in _iter_expert_episodes(raw_dataset, episodes_per_task, raw_dataset_name):
            episode_length = len(steps)

            value_labels = compute_value_labels(episode_length)
            rewards = compute_rewards(episode_length)
            reward_labels = compute_reward_labels(episode_length)

            for idx, step in enumerate(steps):
                task = _task_from_step(step)

                dataset.add_frame(
                    {
                        "image": step["observation"]["image"],
                        "wrist_image": step["observation"]["wrist_image"],
                        "state": np.asarray(step["observation"]["state"], dtype=np.float32),
                        "actions": np.asarray(step["action"], dtype=np.float32),
                        "intervention": np.asarray([1], dtype=np.int64),
                        "value_label": np.asarray([value_labels[idx]], dtype=np.float32),
                        "reward": np.asarray([rewards[idx]], dtype=np.float32),
                        "reward_label": np.asarray([reward_labels[idx]], dtype=np.float32),
                        "adv_ind": "positive",
                        "task": task,
                    }
                )
                total_frames += 1

            dataset.save_episode()
            total_episodes += 1
            if total_episodes % 50 == 0:
                print(f"  Written {total_episodes} episodes, {total_frames} frames")

    print(f"Done. Wrote {total_episodes} episodes and {total_frames} frames to {output_path}")

    if push_to_hub:
        dataset.push_to_hub(
            tags=["libero", "panda", "rlds", "pistar"],
            private=False,
            push_videos=True,
            license="apache-2.0",
        )


if __name__ == "__main__":
    tyro.cli(main)
