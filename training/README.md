# 自对弈训练流程

以下命令使用 Bash 和 Isaac Lab 的 Python 环境。用 `local/` 保存自备输入，用 `outputs/` 保存导出和评测结果。PPO 检查点与比赛使用的 TorchScript 模型是两种不同格式。

## 共享 PPO 与站位续训

在本仓库根目录准备课程训练分支。补丁接入奖励塑形、兼容 RSL-RL 3.1.2 的运行配置、初始站位和按比赛步长训练的开关。它只用于训练分支，正式复测使用独立的 `play` 分支。

```bash
PROJECT="$PWD"
git clone --branch main https://github.com/ailab-pku/BadmintonLab-Game.git ../badminton-train
git -C ../badminton-train checkout c5528bf3c976a58a8d4c7c6ce89977e373dc028e
TRAIN="$(cd ../badminton-train && pwd)"
PACKAGE="$TRAIN/source/badmintonlab_game/badmintonlab_game"
git -C "$TRAIN" apply "$PROJECT/training/course-training.patch"
cp "$PROJECT/scripts/initial_stance.py" "$PACKAGE/initial_stance.py"
cp "$PROJECT/training/course_recipe.py" "$PACKAGE/tasks/manager_based/badmintonlab_game/course_recipe.py"
python -m pip install "rsl-rl-lib==3.1.2" "tensordict==0.8.3"
python -m pip install -e "$TRAIN/source/badmintonlab_game"
mkdir -p "$PROJECT/local"
cd "$TRAIN"
```

先运行基线。后续命令里的环境变量设为各次训练日志中对应检查点的绝对路径。

```bash
python scripts/rsl_rl/train.py --headless --plain-floor --recipe baseline \
  --num_envs 1024 --max_iterations 500 --save_interval 100 --seed 42 --run_name baseline-500

# BASE_CKPT = 基线第 499 轮检查点
python scripts/rsl_rl/train.py --headless --plain-floor --recipe shaped \
  --num_envs 1024 --max_iterations 240 --save_interval 60 --seed 42 --run_name shaped-240 \
  --resume --checkpoint "$BASE_CKPT"

# SHAPED_CKPT = 塑形后第 738 轮检查点
python scripts/rsl_rl/train.py --headless --plain-floor --recipe stroke \
  --num_envs 1024 --max_iterations 180 --save_interval 45 --seed 42 --run_name stroke-180 \
  --resume --checkpoint "$SHAPED_CKPT"

# STROKE_CKPT = 出球微调后第 917 轮检查点
python scripts/rsl_rl/train.py --headless --plain-floor --recipe serve_recovery \
  --num_envs 1024 --max_iterations 260 --save_interval 40 --seed 121 --run_name recovery-260 \
  --resume --checkpoint "$STROKE_CKPT"

# RECOVERY_CKPT = 上一步选出的第 1000 轮检查点
python scripts/rsl_rl/train.py --headless --plain-floor --recipe serve_recovery_match \
  --stance-profile "$PROJECT/configs/stance_1055.json" \
  --num_envs 512 --max_iterations 56 --save_interval 20 --seed 431 --run_name stance-56 \
  --resume --checkpoint "$RECOVERY_CKPT" --resume-noise-scale 0.68

# STANCE_CKPT = 上一步的 model_1055.pt
python "$PROJECT/scripts/export_course_policy.py" export "$STANCE_CKPT" "$PROJECT/local/stance_1055.pt"
python "$PROJECT/scripts/export_course_policy.py" check "$PROJECT/local/stance_1055.pt"
```

`--max_iterations` 是本次追加的 PPO 轮数。检查点编号和策略表现可能随软硬件环境及随机性变化。
