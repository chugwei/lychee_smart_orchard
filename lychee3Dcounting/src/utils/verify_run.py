"""
verify_run.py

 在代码里指定目录，然后运行生成验证输出（静态投影图 / 验证视频 / 一条龙）。

 用法：
   1) 修改下面的 SCENE_DIR / RESULTS_DIR / MODE 等配置
   2) 运行：
        python verify_run.py
"""

from __future__ import annotations

import os
import shutil

from verify.cli import run_projection_verify, run_verify_video


def clean_and_prepare_out_dir(out_dir: str) -> None:
    if os.path.exists(out_dir):
        print(f"[清理] 删除已有结果目录: {out_dir}")
        shutil.rmtree(out_dir)
        print(f"[清理] 目录已删除")
    else:
        print(f"[准备] 输出目录不存在，将创建新目录")


# =========================================================
# 你只需要改这里
# =========================================================

# 录制目录（包含 rgb/data, camera_info.json 等）
SCENE_DIR = r"E:\Myprojects\Litchi\recordings\litchi_A_035"

# 结果目录（包含 final_centers.txt，summary.txt 可选）
RESULTS_DIR = os.path.join(SCENE_DIR, "results_window")
# RESULTS_DIR = os.path.join(SCENE_DIR, "results_window_grabcut")

# 输出模式： "project" | "video" | "all"
MODE = "all"

# 输出目录：None 表示使用默认（results_dir 下的 projection_verify / verify_video / verify）
OUT_DIR = None

# 参数
EVERY_N = 30
FPS = 15
WITH_VOTES = True
INFO_SUFFIX = None  # 例如 "HDBSCAN"


def main() -> None:
    # 确定输出目录
    img_out_dir = OUT_DIR or os.path.join(RESULTS_DIR, "verify")

    # 清理旧结果
    clean_and_prepare_out_dir(img_out_dir)

    print(f"\n{'='*60}")
    print(f"[配置]")
    print(f"  场景目录: {SCENE_DIR}")
    print(f"  结果目录: {RESULTS_DIR}")
    print(f"  输出目录: {img_out_dir}")
    print(f"  模式: {MODE}")
    print(f"{'='*60}\n")

    if MODE == "project":
        print("[开始] 生成投影验证图片...")
        run_projection_verify(
            scene_dir=SCENE_DIR,
            results_dir=RESULTS_DIR,
            out_dir=img_out_dir,
            project_every_n=EVERY_N,
            with_votes=WITH_VOTES,
        )
        print("[完成] 投影验证图片已生成")
        print(f"[输出] {img_out_dir}")
        return

    if MODE == "video":
        print("[开始] 生成验证视频...")
        run_verify_video(
            scene_dir=SCENE_DIR,
            results_dir=RESULTS_DIR,
            out_dir=img_out_dir,
            fps=FPS,
            with_votes=WITH_VOTES,
            info_suffix=INFO_SUFFIX,
        )
        print("[完成] 验证视频已生成")
        print(f"[输出] {img_out_dir}")
        return

    if MODE == "all":
        print("[开始] 生成投影验证图片...")
        run_projection_verify(
            scene_dir=SCENE_DIR,
            results_dir=RESULTS_DIR,
            out_dir=img_out_dir,
            project_every_n=EVERY_N,
            with_votes=WITH_VOTES,
        )
        print("[完成] 投影验证图片已生成")
        print(f"[输出] {img_out_dir}")

        print("\n[开始] 生成验证视频...")
        run_verify_video(
            scene_dir=SCENE_DIR,
            results_dir=RESULTS_DIR,
            out_dir=img_out_dir,
            fps=FPS,
            with_votes=WITH_VOTES,
            info_suffix=INFO_SUFFIX,
        )
        print("[完成] 验证视频已生成")
        print(f"[输出] {img_out_dir}")
        return

    raise ValueError(f"Unknown MODE: {MODE!r}")


if __name__ == "__main__":
    main()

