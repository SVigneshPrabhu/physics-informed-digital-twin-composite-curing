# Physics-Informed Digital Twin for Composite Curing

A reinforcement-learning project for optimising the curing cycle of a thick composite laminate. A PPO agent controls two heating zones in a physics-based simulation that includes heat transfer through the laminate, epoxy cure kinetics and tool thermal lag.

![AI policy compared with the baseline curing cycle](result/final_results.png)

## What this repository contains

The public code in this repository implements:

- a custom Gymnasium environment (`src/Rl_Gym_compo.py`);
- a 1D thermal/cure model through the laminate thickness, integrated with SciPy `solve_ivp`;
- temperature-dependent cure kinetics and an exothermic reaction term;
- tool-side thermal lag and separate tool/bag-side heating actions;
- PPO training with Stable-Baselines3 and parallel environments (`src/ppo_multicore.py`);
- an industry-standard baseline rollout and evaluation plots (`src/RL_validation.py`);
- a near-miss constraint framework (`src/near_miss_constraint_framework.py`).

This repository does **not** contain CFD/COMSOL model files or a TensorFlow implementation. The PPO implementation used here is Stable-Baselines3.

## Reported result

In the reported comparison:

- the learned policy reached **95.0% centre cure completion** while staying below the 180 °C centre-temperature limit;
- the baseline reached **43.2% centre cure completion** in the comparison window;
- the learned cycle time was **196.3 minutes**. The baseline had not completed curing, so the two cycle times should not be read as a direct like-for-like speed comparison.

The success condition in the environment is based on centre cure (`alpha_center >= 0.95`). It is not, by itself, a measurement of spatial cure uniformity across the whole laminate. Minimum cure and spatial variation should be reported separately before making a uniformity claim.

## Near-miss constraints

The environment and `near_miss_constraint_framework.py` implement optional penalties for ramp-rate and thermal-lag violations. The current PPO training script does not enable `use_near_miss_constraints`, so those penalties were not part of the reported training run unless the script was changed locally. Enabling them and rerunning training is a useful next experiment.

## Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the baseline

From the repository root:

```bash
python src/RL_validation.py
```

This runs the standard multi-zone curing profile through the same environment and saves `baseline_industry_standard.png` in the current directory. Add `--show` if you also want to open the plot window.

## Train PPO

From the repository root:

```bash
python src/ppo_multicore.py
```

The default run uses 500,000 timesteps and parallel environments. It creates `logs_final/`, `models_final/` and `results_final/` in the current directory, then evaluates the trained policy against the baseline. Training time depends strongly on CPU count and machine performance.

## Tests

```bash
pip install pytest
pytest
```

The tests cover environment reset/step behaviour, the baseline action shape and the near-miss constraint penalty logic. They are smoke tests, not a validation of the physical model.

## Repository guide

| Path | Purpose |
| --- | --- |
| `src/Rl_Gym_compo.py` | Gymnasium environment, physics model, reward and baseline policy |
| `src/ppo_multicore.py` | PPO training, evaluation and plotting |
| `src/RL_validation.py` | Baseline-only evaluation |
| `src/near_miss_constraint_framework.py` | Optional near-miss constraint penalties |
| `result/final_results.png` | Reported AI-versus-baseline result plot |
| `tests/` | Smoke tests |

## Modelling assumptions and limitations

- The laminate is represented by a 1D through-thickness model, not a full 3D thermal or CFD model.
- Material and kinetic parameters are fixed in the environment defaults; their experimental source and uncertainty should be documented before using the model for process decisions.
- The reward uses centre cure, temperature milestones, warm-up shaping and a hard centre-temperature failure limit.
- The reported result has not yet been reproduced from a clean checkout with a published trained model, training log and fixed dependency versions.
- No experimental curing validation is included in this repository.

## Future work

CFD coupling was considered as a future direction but has not been implemented for this project. Some reference values were informed by earlier CFD simulation work, but no separate CFD simulation was run for this repository. A TensorFlow implementation was also not built; the current PPO code uses Stable-Baselines3.

Other useful next steps are enabling and evaluating the near-miss constraints, reporting minimum/spatial cure variation, publishing a trained model with its exact configuration, and validating the 1D model against higher-fidelity simulation or experimental data.

## Status

Personal research project, 2025. Feedback and discussion welcome.
