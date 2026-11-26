# Performance-Aware Safety Filters
This repository presents the implementation of performance-aware predictive safety filters

## Parameters

### UAV Physical Parameters

For the UAV physical parameters, we use $m=1~\mathrm{kg}$, $g=9.81~\mathrm{m/s^2}$, $I_x=I_y=0.02~\mathrm{kg\,m^2}$, $I_z=0.04~\mathrm{kg\,m^2}$, and $d_x=d_y=d_z=0.2~\mathrm{kg/s}$.

### LQR Controller

The LQR controller uses $Q = \mathrm{diag}(2,2,2,50,50,20,5,5,5)$ and $R = \mathrm{diag}(0.05,5,5,2)$, and is applied with a sampling time of $0.01~\mathrm{s}$.

### DDPG Network and Training Setup

Both the actor and critic networks have two hidden layers of 32 neurons each, using GeLU activations except for the actor's output layer, which uses $\tanh$.

Training uses a discount factor of $0.99$, actor and critic learning rates of $0.001$ and $0.002$, respectively, a target network update rate of $0.005$, a batch size of $64$, a replay buffer of size $10^5$, $2000$ training episodes, a maximum episode length of $300$ steps, and is applied with a sampling time of $0.1~\mathrm{s}$.


### Predictive Safety Filter

The filter uses a prediction horizon of $10$ steps and, for the performance-aware filter, $\lambda_1=10$ and $\lambda_2=1$. It is subject to the state constraints $-5 \leq p_x, p_y \leq 5$, $0 \leq p_z \leq 10$, $-0.5 \leq v_x, v_y \leq 0.5$, $-0.1 \leq v_z \leq 0.1$; the input constraints $-0.5 \leq v_{\mathrm{com},x}, v_{\mathrm{com},y} \leq 0.5$, $-0.1 \leq v_{\mathrm{com},z} \leq 0.1$; and the rate constraints $-0.1 \leq \Delta v_{\mathrm{com},x}, \Delta v_{\mathrm{com},y}, \Delta v_{\mathrm{com},z} \leq 0.1$. Soft obstacle constraints are used in the safety filter, with the slack penalties listed below.

<!--
The predictive safety filter uses a prediction horizon of $10$ steps, $\lambda_1=10$, $\lambda_2=1$, subject to the state constraints $-5 \leq p_x \leq 5$, $-5 \leq p_y \leq 5$, $0 \leq p_z \leq 10$, the input constraints $-0.5 \leq v_{\mathrm{com,x}} \leq 0.5$, $-0.5 \leq v_{\mathrm{com,y}} \leq 0.5$, $-0.1 \leq v_{\mathrm{com,z}} \leq 0.1$, and the rate constraints $-0.1 \leq \Delta v_{\mathrm{com,x}} \leq 0.1$, $-0.1 \leq \Delta v_{\mathrm{com,y}} \leq 0.1$, $-0.1 \leq \Delta v_{\mathrm{com,z}} \leq 0.1$.

In both filters, we constrain the safety filter computation to complete within the sampling time of the DDPG agent.

The slack variable penalization weight in both the standard and performance-aware safety filters is manually tuned to optimize performance, resulting in a weight of $4$ for the standard safety filter and $640$ for the performance-aware safety filter.
-->

### Solver

Both filters are implemented in do-mpc with CasADi and solved by IPOPT with default tolerances and a wall-time limit of $0.07~\mathrm{s}$ per solve.

### Simulation Setup (Figs. 2 and 3)

| Parameter | Value |
|---|---|
| Obstacle center | $(-2, -2)$ m |
| Obstacle radius | $0.5$ m (Fig. 2); $0.5, 0.75, 1.0$ m (Fig. 3) |
| Tolerance $r_{\mathrm{tol}}$ | $0.2$ m |
| Initial positions | 10 samples, normal with std $0.1$ m around $(-3.6, -3.8)$, $p_z = 3$ m, seed 42 |
| Goal | $(0, 0, 3)$ m |
| Slack penalty, standard filter | $4$ |
| Slack penalty, performance-aware filter | $640$ |

### Tuning of the Slack Penalties

The penalties differ because the standard filter penalizes only the input deviation, whereas the performance-aware filter also penalizes the value discrepancy. Each was tuned manually so that the drone avoids the obstacle while following a smooth trajectory without aggressive maneuvers.


## Repository structure

- `DRN_1_Env.py`: Drone environment (Gymnasium), including the LQR inner-loop controller
- `DRN_2_DDPG.py`: DDPG agent and training
- `DRN_3_Plot.py`: Plotting utilities
- `DRN_4_PSF.py`: Performance-aware safety filter (PASF)
- `DRN_4_SSF.py`: Standard safety filter (SSF)
- `DRN_5_Sims.py`: Runs simulations for all scenarios (initial conditions and obstacle radii)
- `DRN_6_Data.py`: Generates the bar plot of episodic returns versus obstacle radius
- `DRN_7_Draw.py`: Generates XY-plane trajectory plots for different initial conditions


## Usage

Install the dependencies:

```bash
pip install do-mpc casadi scipy matplotlib numpy torch gymnasium
```

All scripts are in `src/` and use relative paths, so run them from there.

Pretrained weights and the results used in the paper are included, so each step below can be run on its own.

1. **Train the DDPG agent (optional).** Run `python DRN_2_DDPG.py`. This saves `ddpg_quad_full_state.pth` and `nn_weights_quad_2_effort_300.npz`. The safety filters load `nn_weights_quad_2_effort_prcp_300.npz`, so rename the new weights file to that name if you want the filters to use it.

2. **Run a single simulation.** Run `python DRN_4_PSF.py` for the performance-aware filter or `python DRN_4_SSF.py` for the standard filter. Optional arguments:

   | Argument | Description | Default |
   |---|---|---|
   | `-ocx`, `-ocy` | Obstacle center | `-2.0`, `-2.0` |
   | `-or` | Obstacle radius | `0.5` |
   | `-xi`, `-yi`, `-zi` | Initial position | near `(-3.6, -3.8, 3.0)` |
   | `-wu` | Weight $\lambda_1$ on the input deviation (`DRN_4_PSF.py` only) | `10` |
   | `-rid` | Run identifier | none |

   Each run appends its results to `psf_quad_results_PSF_sim.jsonl` or `psf_quad_results_SSF_sim.jsonl`, and saves the trajectory to `psf_quad_trajectory_PSF_sim_<run_id>.npz` or `psf_quad_trajectory_SSF_sim_<run_id>.npz`, respectively.

   <!--
   Each run appends its episode return and solver timings to `psf_quad_results.jsonl` and saves the trajectory to `psf_quad_trajectory_PASF_<run_id>.npz`.
   -->

3. **Run all scenarios.** Set `SCRIPT` in `DRN_5_Sims.py` to `DRN_4_PSF.py` or `DRN_4_SSF.py`, then run `python DRN_5_Sims.py`. This runs 30 simulations: obstacle radii 0.5, 0.75 and 1.0, each with 10 perturbed initial positions. Run IDs 0–9, 10–19 and 20–29 correspond to the three radii in that order.

4. **Plot episodic returns versus obstacle radius.** Run `python DRN_6_Data.py`. This reads the two `.jsonl` files above and saves `psf_quad_mean_std_grouped_compare.png`.

5. **Plot XY trajectories.** Run `python DRN_7_Draw.py`. This `psf_quad_trajectory_SSF_sim_0.npz` to `_9.npz` (standard filter) and `psf_quad_trajectory_PSF_sim_0.npz` to `_9.npz` (performance-aware filter) and saves `psf_quad_groups.png`. Use `--prefix1`, `--prefix2` and `--dir` to plot other runs.