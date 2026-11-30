# Demonstration-Free Skill Composition for Navigation and Manipulation

*Australasian Conference on Robotics and Automation (ACRA 2026)*

We study how reinforcement learning policies trained on individual skills can be combined and reused to solve longer tasks without expert demonstrations.

- **Navigation in MiniGrid FourRooms.** A manually specified plan combines two learned skills, `GoTo` and `CrossDoor`. Across 10 previously unseen layouts, the combined skills achieve 55.5% mean success, compared with 2.0% for a flat DQN given the doorway coordinates.

- **Manipulation in Robosuite.** The `Reach` → `Grasp` → `Lift` chain picks up and lifts a cube in 85.8% of 450 evaluation trials. Keeping these three policies frozen and training only an additional `Place` skill gives 71.6% success on cube stacking.

## Train the Robosuite manipulation chain

Train three Stable-Baselines3 SAC policies for the Panda robot in robosuite's Lift task. Training uses only simulator interaction. Reach starts from randomized scenes. The trainer collects simulator states from successful deterministic Reach rollouts, then samples those states to reset Grasp during training. It repeats the process with Grasp to train Lift. During evaluation, the policies hand off control in the same simulation episode.

Section 3.2 and Algorithm 1 of the paper describe how predecessor rollouts supply downstream reset pools. The training defaults come from the full-chain research notebook.

### Set up

From the repository root, use Python 3.11 or 3.12.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Check the installation with a brief Reach run. This writes a model and normalization statistics, and skips success-pool collection.

```bash
python -m hrl train --out runs/smoke --through reach --steps 32 --pool-episodes 0 --device cpu
```

### Train Reach → Grasp → Lift

```bash
python -m hrl train --out runs/lift --seeds 42
```

The defaults are up to 300,000 training steps per skill and 500 collection episodes per handoff. Add more seeds with `--seeds 42 123 456`, or set a different per-skill step budget with `--steps`. Use a new `--out` directory for each independent experiment.

To train in separate commands, keep the output directory and seed the same across stages.

```bash
python -m hrl train --out runs/staged --seeds 42 --through reach
python -m hrl train --out runs/staged --seeds 42 --start-from grasp --through grasp
python -m hrl train --out runs/staged --seeds 42 --start-from lift
```

`--start-from` starts training at the chosen stage and reuses the preceding skill's reset pool. If the pool file is missing, the script tries to collect it from the preceding skill's saved model and normalization statistics. If collection finds zero successes, the following skill requires a stronger preceding policy before training can proceed.

Each skill saves its SAC model, matching `VecNormalize` statistics, and replay buffer under `<out>/<skill>/seed_<seed>/`. Reach and Grasp also save `reach_success_pool.npy` and `grasp_success_pool.npy` in their respective directories. Log files are available in TensorBoard.

```bash
tensorboard --logdir runs/lift/tb
```

### Evaluate the chain

```bash
python -m hrl evaluate --out runs/lift --seeds 42 --episodes 30
```

To evaluate an existing notebook run, point `--out` to its checkpoint directory. Evaluation loads the best checkpoint and its saved observation normalization for each skill when both files are present, with the final model and normalizer as a fallback. It reports end-to-end success and the number of trials that failed at each skill. The default lift target is 0.10 m above the Grasp handoff, matching the notebook's baseline chain evaluation.

### Code layout

| File | Responsibility |
| --- | --- |
| `hrl/__main__.py` | Training and evaluation commands |
| `hrl/chain.py` | Skill order, training settings, and reset-pool handoffs |
| `hrl/envs.py` | Panda Lift environment, rewards, success criteria, and action filtering |
| `hrl/vecenv.py` | Vectorized environments, normalization, and success-state collection |
| `hrl/training.py`, `hrl/sac.py`, `hrl/callbacks.py` | Policy training, exploration noise, checkpointing, and the lift curriculum |
| `hrl/checkpoints.py` | Checkpoint paths |
| `hrl/rollout.py` | End-to-end policy evaluation |

To adapt the chain to another simulated task, define its skill observations, actions, rewards, success conditions, and reset-state handling in the environment. Set the new order and training settings in `hrl/checkpoints.py` and `hrl/chain.py`, then add the corresponding rollout transitions in `hrl/rollout.py`.

## Citation

Madeleine Nouri, Gelareh Mohammadi, and Francisco Cruz. Demonstration-Free Skill Composition for Navigation and Manipulation. *Proceedings of the Australasian Conference on Robotics and Automation (ACRA)*, 2026.

```bibtex
@inproceedings{nouri2026demonstrationfree,
  author    = {Nouri, Madeleine and Mohammadi, Gelareh and Cruz, Francisco},
  title     = {Demonstration-Free Skill Composition for Navigation and Manipulation},
  booktitle = {Proceedings of the Australasian Conference on Robotics and Automation (ACRA)},
  year      = {2026}
}
```
