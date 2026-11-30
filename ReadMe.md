# Insulin Dosing for Type 1 Diabetes with Reinforcement Learning

CSE 4/546 Final Project: Het Patel, Shambhavi Goyal, Ishita Ramrayka

People with type 1 diabetes decide how much insulin to take many times a day. The standard basal-bolus (BB) rule relies on counting the carbohydrates in every meal, which is hard to do well, especially for children. We built a simulated patient environment where meals can be miscounted or forgotten, trained A2C, DQN and Double DQN (DDQN) agents to choose the insulin dose, and compared them with basal-bolus. The final results are for the 10 virtual children.

> This is a simulation-only course project. It must not be used to make real dosing decisions.

## Results

Each policy is tested on the same 10 children for 7 days. Evaluation uses seed 42 and a fixed persona for each child, so every policy sees the same meals, starting glucose and sensor noise.

| Policy | In range (70-180) | Below 70 | Below 54 | Above 180 | Children with a severe event |
|---|---:|---:|---:|---:|---:|
| Basal-bolus | 66.4% | 25.8% | 15.2% | 7.8% | 6 |
| DQN | 35.9% | 0.7% | 0.2% | 63.4% | 2 |
| DDQN | 73.7% | 3.0% | 1.1% | 23.3% | 2 |
| **A2C** | **83.2%** | 2.3% | 0.9% | 14.5% | **1** |

The percentages are the share of time in each glucose range (mg/dL), averaged over the children. They use the true blood glucose, not the sensor reading. "Below 70" includes the time below 54. A severe event means glucose went below 40 or above 600 mg/dL. Training episodes end at a severe event, but evaluation always runs the full week.

In these runs, A2C had the most time in range and the fewest children with a severe event. DQN had the least time low, but it kept glucose high for most of the week.


## Environment

`PatientEnv` ([patient_env.py](glucoagent/env/patient_env.py)) is a [Gymnasium](https://gymnasium.farama.org/) environment for one virtual patient. It uses the UVA/Padova type 1 diabetes model with patient parameters from simglucose. There are 30 patients: 10 children, 10 adolescents and 10 adults.

| | |
|---|---|
| **Step** | One decision every 10 minutes. The body model moves forward 1 minute at a time. |
| **Episode** | 7 days long (1008 steps) in the provided configs. Starting glucose is drawn from 80-200 mg/dL, followed by 120 minutes on basal insulin before the first decision. |
| **Observation** | 45 scaled values: 24 sensor readings (2 hours), 2 glucose trend values, the last 12 insulin doses, insulin on board, announced carbs, carbs on board, time since the last announced meal, carbs in that meal, and time of day (sine and cosine). |
| **Actions** | 12 doses: 0, 0.5, 1, 1.5, 2, 3, 5, 8, 12, 18, 27 or 40 times the patient's basal dose for one step. A continuous mode (0-30 U per step) is also available. |
| **Sensor** | A continuous glucose monitor (CGM) reads glucose under the skin every 5 minutes, with AR(1) noise (standard deviation 11.7 mg/dL, rho 0.9). Readings are limited to 40-400 mg/dL. |
| **Meals** | Daily meals depend on the patient's persona and use 104 foods. Carbs can be miscounted, and meals can be forgotten. There are 6 personas, 2 of them for children. |
| **End of episode** | After the set number of days, or when true glucose goes below 40 or above 600 mg/dL. |

### Reward

The reward at each step is `1 - risk(g) / 100`, where `g` is the true blood glucose in mg/dL. Risk is capped at 100 (inspired from simglucose):

| Glucose | `risk(g)` |
|---|---|
| `g < 90` | `1 + 31 * (exp((90 - g) / 35) - 1)` |
| `90 <= g <= 140` | `((g - 115) / 25)^2` |
| `g > 140` | `1 + 10 * (exp((g - 140) / 115) - 1)` |

Risk rises faster for low glucose than for high glucose. A severe event adds a -100 penalty. The highest possible total for a 7-day episode is 1008.

## Policies

- **Basal-bolus:** gives basal insulin at every step. When a meal is announced, it adds `carbs / CR`. If the sensor reads above 150 mg/dL at that time, it also adds `(CGM - 140) / CF`. CR is the patient's carb ratio and CF is their correction factor.
- **A2C:** uses separate actor and critic networks, 8 environments with 64 steps each per update, and generalized advantage estimation (GAE). It also normalizes observations, starts with a preference for the basal dose, and lowers the learning rate and entropy bonus during training.
- **DQN:** uses experience replay, a target network and epsilon-greedy exploration.
- **DDQN:** uses the same `DQN` class with `is_double: true`. The policy network chooses the next action and the target network scores it.

All RL networks have hidden layers of 512, 256 and 128 units. The provided configs train for 3000 episodes.

## Setup

The project uses Python 3.12. Run these commands from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the experiments

**Run the basal-bolus notebook first.** The training notebooks load its results for their comparison plots.

| Experiment | 1. Run the baseline | 2. Train and evaluate an agent |
|---|---|---|
| Children (results above) | `basal_bolus_children.ipynb` | `train_a2c_children.ipynb`, `train_dqn_children.ipynb`, `train_ddqn_children.ipynb` |
| All age groups | `basal_bolus_baseline.ipynb` | `train_a2c.ipynb`, `train_dqn.ipynb`, `train_ddqn.ipynb` |


### Running on UB CCR

[train-script-example.sh](train-script-example.sh) is a Slurm script that runs a notebook on a GPU node with Apptainer. It needs an Apptainer image with Python 3.12 and a virtual environment with the project requirements installed.

1. Replace every `<...>` placeholders. Keep `<notebook>` in the usage message.
2. Create the log folder, `<PROJECT_DIR>/logs`, before submitting a job.
3. Submit the training job.

```bash
sbatch train-script.sh basal_bolus_children.ipynb
sbatch train-script.sh train_a2c_children.ipynb
```

Executed notebooks are saved in `results/` with the job ID in their names.

### Configs

The files in [configs/](configs/) are named `<algorithm>_<patients>.yaml`. The algorithm is `a2c`, `dqn` or `ddqn`, and the patient group is `children`, `adolescents` or `all`. 

### Output

Training and evaluation results are saved in `output/<run_name>/`:

```text
output/<run_name>/
├── config.yaml           # Config used for the run
├── train_episodes.csv    # Metrics for each training episode
├── train.log             # Training log
├── final.pt              # Final model weights
├── eval/
│   ├── summary.json      # Average metrics
│   ├── per_patient.csv   # Metrics for each patient
│   ├── traces/           # Step-by-step data for each patient
│   └── meals/            # Meal data for each patient
└── plots/
```

## Project structure

```text
├── configs/              # Training configs
├── data/                 # Patient, therapy, food and persona data
├── glucoagent/
│   ├── agents/           # A2C and DQN/DDQN
│   ├── body/             # UVA/Padova patient model
│   ├── buffer/           # Replay and rollout buffers
│   ├── cgm/              # Glucose sensor and noise
│   ├── controllers/      # Policy interface and basal-bolus
│   ├── env/              # Environment, actions, observations, rewards and plots
│   ├── evaluation/       # Evaluation, comparison plots and meal plots
│   ├── loggging/         # Metrics and run logs
│   ├── meal/             # Meal generation
│   ├── networks/         # Neural networks
│   ├── patients/         # Personas and daily meal planning
│   ├── plotting/         # Shared plot styles and result loading
│   ├── tracker/          # Insulin and carbs on board
│   ├── training/         # Training loops and plots
│   └── config.py         # Config loading and saving
├── basal_bolus_*.ipynb   # Baseline notebooks
├── train_*.ipynb         # Agent training and evaluation notebooks
├── train-script-example.sh
└── requirements.txt
```

## Data

- `vpatient_params.csv` and `therapy.csv`: patient parameters and therapy settings from simglucose. See the [data documentation](data/ReadMe.md) for each column and its units.
- `foods.csv`: foods with serving sizes, carbs and FoodData Central IDs (`fdc_id`).
- `personas.yaml`: meal schedules, how regular they are, carb-counting skill and snack habits.

## References

- C. Dalla Man et al. "The UVA/PADOVA Type 1 Diabetes Simulator: New Features." *Journal of Diabetes Science and Technology*, 8(1):26-34, 2014. [doi:10.1177/1932296813514502](https://doi.org/10.1177/1932296813514502)
- J. Xie. [Simglucose](https://github.com/jxx123/simglucose) v0.2.1, 2018.
- M. Towers et al. "Gymnasium: A Standard Interface for Reinforcement Learning Environments." [arXiv:2407.17032](https://arxiv.org/abs/2407.17032), 2024.
- A. Paszke et al. "PyTorch: An Imperative Style, High-Performance Deep Learning Library." *NeurIPS*, 2019.
- PyTorch. [Reinforcement Learning (DQN) Tutorial](https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html), used as a reference for the DQN implementation.
