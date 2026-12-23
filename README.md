English | [日本語](README.ja.md)

# Residual RL for Tumor Grasping in MuJoCo

A simulation of a robotic hand pinching a tumor on a skin phantom, and a reinforcement learning policy that corrects how it pinches. The goal is to pinch the tumor with the whole surface of the tactile sensor touching it, the condition that a palpation AI from earlier research needs to work.

A *sphere formula* ([explained below](#the-sphere-formula)) computes the grasp by taking the tumor as a sphere. A policy trained with PPO corrects it, which makes it possible to grasp both spherical and ellipsoidal tumors.

This is part of my bachelor's thesis research at Iwata Lab, Waseda University. The robot side is the ROS 2 system in [integrated_paper](https://github.com/Tkaki-W/integrated_paper).

<img src="results/m1_oblique_closed.png" width="480" alt="The tactile sensor finger and the vibrator finger pinching a tumor in MuJoCo">

Of the two fingers that pinch the tumor, one carries a vision-based tactile sensor and the other a vibrator. The sensor touches the tumor with a soft gel surface.

## Results
These are simulation results, evaluated on the 8 tumor shapes used for the evaluation on the real robot.

<img src="docs/success_rate_en.png" width="860" alt="Success rates of the formula alone and with the policy on the test phantoms">

"Formula only" is the sphere formula without the correction. Because it assumes a sphere, it works for most round tumors but fails on elongated ones. It also often fails on a deeply buried one. With the policy, the success rate is 96% or higher on every test phantom.

It was also evaluated on random tumors drawn from the training ranges.

| Random tumors (150 grasp attempts per shape) | Formula only | Formula + policy |
|---|---|---|
| Ellipsoids | 33% | 92% |
| Spheres | 92% | 96% |

In each grasp attempt, a tumor is placed, the hand takes its pose, and the fingers close once. The attempt succeeds when the center of pressure is within 1 mm of the gel center, both fingers touch the tumor, and nothing else touches where it should not. Sensor noise and calibration errors are randomized. All numbers come from one training run of 150,000 grasp attempts.

## What the correction does
<img src="docs/compare_en.png" width="860" alt="On an elongated tumor, the formula alone presses one edge of the gel; with the policy the force is spread almost evenly">

An elongated tumor (2.5:1), without noise. The vibrator finger is hidden so the gel is visible. The formula assumes a sphere, so the fingertip edge of the gel takes most of the force. The policy moves the hand by a few millimeters, and the force spreads over the gel.

## The sphere formula
<img src="docs/sphere_formula_en.png" width="860" alt="Geometry of the sphere formula, across the short axis and along the finger">

The formula takes the tumor as a sphere with top height *R* and radius *r*, both measured by the depth camera, and finds the grasp that puts the gel center on it.

1. **Across the short axis**: for a roll angle *α*, it computes how far the finger slides outward (*s*). The roll axis stays at a fixed height *Z*. It checks every angle in 1° steps, for each finger separately (by geometry only, without grasping anything), and picks the one closest to 45° that keeps the gel off the skin and the fingers from hitting anything. Most tumors get 45°; a deeply buried one gets a smaller angle (28° for the 25 mm sphere, 75% buried)
2. **Along the finger**: the finger closes by bending one joint, so the gel moves back and down. From the bend angle *θ*, it computes how far forward to place the hand (*dx*)

If the tumor is too deep to keep the gel off the skin, it picks the angle that presses the skin the least. The code is in [`hand_sim/baseline.py`](hand_sim/baseline.py).

## The policy
<img src="docs/rl_train.png" width="680" alt="Training: the actor sees only the depth profiles, the critic also sees simulation-only information">

- **Output**: a correction to the hand position (up to ±8 mm along the finger, ±6 mm across, ±3 mm in height) and to the roll of each finger (±10°)
- **Input**: two depth profiles across the tumor, as the real wrist camera measures them, and the values the formula computed from them (48 values)
- **Training**: PPO (Stable-Baselines3). During training, the critic also sees what only the simulation knows, such as the tumor's true shape and the friction. The actor sees only what the robot can measure
- **Reward**: the closer the center of pressure is to the gel center, the higher. Touching with the sensor frame, pressing the skin too hard, or missing the tumor is penalized
- **Matching the real robot**: the hand uses its real CAD meshes, and the depth noise, missing points, and position errors are matched to the real RealSense D405

### Training tumors
Every grasp attempt draws a new tumor at random from these ranges.

| | Range |
|---|---|
| Shape | 80% ellipsoids, 20% spheres |
| Short-axis diameter | 15 to 30 mm |
| Buried fraction | 25 to 75% |
| Long axis : short axis (ellipsoids) | 1:1 to 2.5:1 |
| Height : short axis (ellipsoids) | 0.7:1 to 1:1 |
| Friction coefficient | 0.5 to 1.0 |
| Error in the tumor's position | ±1 mm |
| Error in the tumor's orientation | ±3° |

Depth noise and missing points are also randomized. Tumors for which the formula finds no valid grasp are left out.

## Usage
Python 3.11. `pip install -r requirements.txt`
```
python scripts/train.py                         # train (settings in hand_sim/config.py, TrainConfig)
python scripts/eval.py --name run12             # evaluate on random tumors -> results/<name>/eval.png
python scripts/eval_phantoms.py                 # compare on the 8 test phantoms -> results/<name>/phantoms.*
python scripts/eval.py --video 3                # save videos of the policy and the baseline
python scripts/show_grasp.py                    # view one grasp in the MuJoCo viewer
```
The reported model is `results/run12/final.zip`.
