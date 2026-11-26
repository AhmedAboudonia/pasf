"""
Requirements:
    pip install do-mpc casadi scipy matplotlib numpy
"""

import numpy as np
import scipy.linalg
import matplotlib.pyplot as plt
import do_mpc
from casadi import *

import time

IC = np.array([[ 0.03047171, -0.10399841],
                [ 0.07504512,  0.09405647],
                [-0.19510352, -0.13021795],
                [ 0.01278404, -0.03162426],
                [-0.00168012, -0.08530439],
                [ 0.0879398 ,  0.07777919],
                [ 0.00660307,  0.11272412],
                [ 0.04675093, -0.08592925],
                [ 0.03687508, -0.09588826],
                [ 0.08784503, -0.00499259]])

import argparse
parser = argparse.ArgumentParser(description="Run the single-integrator PSF simulation (LQR policy and LQR Q, with rate constraints).")
parser.add_argument('-ocx', '--obs-center-x', type=float, default=-1.75, help='X coordinate of the obstacle center')
parser.add_argument('-ocy', '--obs-center-y', type=float, default=1.0, help='Y coordinate of the obstacle center')
parser.add_argument('-or', '--obs-radius', type=float, default=0.5, help='Radius of the obstacle')
parser.add_argument('-xi', '--x-init', type=float, default=-3.0+IC[0, 0], help='Initial X position')
parser.add_argument('-yi', '--y-init', type=float, default=2.0+IC[0, 1], help='Initial Y position')
parser.add_argument('-rid', '--run-id', type=str, default='', help='Optional run identifier')
parser.add_argument('-wu', '--weight-u', type=float, default=10.0, help='Weight on the ||u - u_theta||^2 term in the MPC cost (default: 10)')
args = parser.parse_args()
obs_center = np.array([args.obs_center_x, args.obs_center_y])
obs_radius = args.obs_radius
x0_phys = np.array([args.x_init, args.y_init])

# System parameters (previously from DRN_1_Env)
dt = 1.0
A = np.eye(2)
B = np.eye(2)
Q_lqr_w = np.array([[10.0, 0.0], [0.0, 1.0]])
R_lqr_w = np.array([[1.0, 0.0], [0.0, 0.1]])

N     = 10
T_sim = 100

nx_phys = 2
n_aug   = 2
nx      = nx_phys + n_aug
nu      = 2

# Input bounds
u_min = np.array([-0.5, -0.5])
u_max = np.array([ 0.5,  0.5])

# Rate bounds
a_min = np.array([-0.1, -0.1])
a_max = np.array([ 0.1,  0.1])


# State bounds
x_min = np.concatenate([np.array([-5.0, -5.0]), u_min])
x_max = np.concatenate([np.array([ 5.0,  5.0]), u_max])

# goal
x_goal  = np.array([0.0, 0.0])

SLACK_PEN  = 600+4*args.weight_u
weight_Q = 1
weight_U = args.weight_u # 10, 100, 1000

# x+ = x + u_x,  y+ = y + u_y
Ad_phys = A
Bd_phys = B

Ad = np.zeros((nx, nx))
Ad[:nx_phys, :nx_phys] = Ad_phys

Bd = np.zeros((nx, nu))
Bd[:nx_phys, :] = Bd_phys
Bd[nx_phys:, :] = np.eye(n_aug)   # u_prev_{k+1} = u_k


# LQR
P_lqr = scipy.linalg.solve_discrete_are(A, B, Q_lqr_w, R_lqr_w)
K_lqr = np.linalg.solve(R_lqr_w + B.T @ P_lqr @ B, B.T @ P_lqr @ A)


def policy_numpy(x_phys):
    e = np.asarray(x_phys).flatten() - x_goal
    return -K_lqr @ e


def Q_numeric_fn(x_phys, u):
    e = np.asarray(x_phys).flatten() - x_goal
    u = np.asarray(u).flatten()
    e_next = A @ e + B @ u
    return float(e @ Q_lqr_w @ e + u @ R_lqr_w @ u + e_next @ P_lqr @ e_next)


def policy_casadi(x_sym):
    e = x_sym - DM(x_goal.reshape(-1, 1))
    return -mtimes(DM(K_lqr), e)


def Q_casadi_fn(x_sym, u_sym):
    e = x_sym - DM(x_goal.reshape(-1, 1))
    e_next = mtimes(DM(A), e) + mtimes(DM(B), u_sym)
    return (mtimes([e.T, DM(Q_lqr_w), e])
            + mtimes([u_sym.T, DM(R_lqr_w), u_sym])
            + mtimes([e_next.T, DM(P_lqr), e_next]))


model = do_mpc.model.Model('discrete')

phys_state_names = ['x', 'y']
aug_state_names  = ['ux_prev', 'uy_prev']
state_names = phys_state_names + aug_state_names

state_syms = [model.set_variable('_x', name) for name in state_names]
(x_, y_, ux_prev_, uy_prev_) = state_syms

ux = model.set_variable('_u', 'ux')
uy = model.set_variable('_u', 'uy')

cost_weight = model.set_variable('_tvp', 'cost_weight')
term_switch = model.set_variable('_tvp', 'term_switch')

x_aug_rhs = vertcat(*state_syms)
u_vec_rhs = vertcat(ux, uy)
x_next_rhs = mtimes(DM(Ad), x_aug_rhs) + mtimes(DM(Bd), u_vec_rhs)

for i, name in enumerate(state_names):
    model.set_rhs(name, x_next_rhs[i])

model.setup()

x_full = vertcat(x_, y_)
u_vec = vertcat(ux, uy)


# Safety Filter
mpc = do_mpc.controller.MPC(model)
mpc.set_param(
    n_horizon=N, t_step=dt, n_robust=0, store_full_solution=True,
    nlpsol_opts={
        'ipopt.print_level': 0,
        'print_time': 0,
        'ipopt.sb': 'yes',
        'ipopt.max_wall_time': 0.06,
    }
)

u_theta_sym = policy_casadi(x_full)
Q_theta_sym = Q_casadi_fn(x_full, u_theta_sym)
Q_val_sym = Q_casadi_fn(x_full, u_vec)
du = u_vec - u_theta_sym

lterm = cost_weight * weight_Q * (Q_val_sym - Q_theta_sym) ** 2 + cost_weight * weight_U * mtimes(du.T, du)

mterm = SX(0)
mpc.set_objective(mterm=mterm, lterm=lterm)
mpc.set_rterm(ux=1e-6, uy=1e-6)

for i, name in enumerate(['ux', 'uy']):
    mpc.bounds['lower', '_u', name] = u_min[i]
    mpc.bounds['upper', '_u', name] = u_max[i]

bounded_state_names = ['x', 'y', 'ux_prev', 'uy_prev']
for name in bounded_state_names:
    i = state_names.index(name)
    mpc.bounds['lower', '_x', name] = x_min[i]
    mpc.bounds['upper', '_x', name] = x_max[i]

# Terminal constraint: safe equilibrium (stopped at any position)
for name in ['ux_prev', 'uy_prev']:
    mpc.terminal_bounds['lower', name] = 0.0
    mpc.terminal_bounds['upper', name] = 0.0

# mpc.set_nl_cons('rate_ux_ub',  ux - ux_prev_, ub=a_max[0])
# mpc.set_nl_cons('rate_ux_lb', -(ux - ux_prev_), ub=-a_min[0])
# mpc.set_nl_cons('rate_uy_ub',  uy - uy_prev_, ub=a_max[1])
# mpc.set_nl_cons('rate_uy_lb', -(uy - uy_prev_), ub=-a_min[1])

# Predicted next position, built from the model's own variables
x_vec_m = vertcat(*[model.x[n] for n in state_names])
u_vec_m = vertcat(*[model.u[n] for n in ['ux', 'uy']])
p_next = mtimes(DM(Ad[0:2, :]), x_vec_m) + mtimes(DM(Bd[0:2, :]), u_vec_m)
mpc.set_nl_cons('obstacle',
    (0.2 + obs_radius) ** 2
    - (obs_center[0] - p_next[0]) ** 2 #  x_
    - (obs_center[1] - p_next[1]) ** 2, #  y_
    ub=0,
    soft_constraint=False,
    penalty_term_cons=SLACK_PEN,
)

tvp_template = mpc.get_tvp_template()


def tvp_fun(t_now):
    for k in range(N + 1):
        tvp_template['_tvp', k, 'cost_weight'] = 1.0 if k == 0 else 0.0
        tvp_template['_tvp', k, 'term_switch'] = 1.0 if k == N - 1 else 0.0
    return tvp_template


mpc.set_tvp_fun(tvp_fun)
mpc.setup()


state = x0_phys.astype(np.float64).copy()

x0_aug = np.concatenate([x0_phys.copy(), np.zeros(n_aug)])
mpc.x0 = x0_aug.reshape(-1, 1)
mpc.set_initial_guess()


# Simulation loop
x_hist = [x0_phys.copy()]
u_hist = []
u_theta_hist = []
Q_theta_hist = []
Q_safe_hist = []
episode_reward = 0.0
timings = []
slack_sum_hist = []

x0_aug_now = x0_aug.reshape(-1, 1).copy()

print(f"\nRunning single-integrator PSF simulation (LQR policy and LQR Q "
      f"+ rate constraints, dt={dt}, rate_max={a_max}) ...")
print(f"{'t':>4}  {'x':>6}  {'y':>6}  "
      f"{'ux_ref':>8}  {'uy_ref':>8}  "
      f"{'ux_safe':>8}  {'uy_safe':>8}")
print("-" * 70)

for t in range(T_sim):
    x_phys_now = state.copy()

    u_theta = policy_numpy(x_phys_now)
    Q_theta_hist.append(Q_numeric_fn(x_phys_now, u_theta))

    start = time.perf_counter()
    u_safe = mpc.make_step(x0_aug_now)
    elapsed = time.perf_counter() - start  # seconds
    timings.append(elapsed)
    # eps = np.array([float(mpc.opt_x_num['_eps', k, 0]) for k in range(N)])
    # slack_sum_hist.append(eps.sum())

    return_status = mpc.S.stats()['return_status']
    if return_status == 'Infeasible_Problem_Detected':
        raise RuntimeError(
            f"MPC safety filter genuinely infeasible at step {t} "
            f"(x0={x0_aug_now.flatten()}, return_status={return_status}). "
            f"Refusing to apply an unverified action."
        )

    Q_safe_hist.append(Q_numeric_fn(x_phys_now, u_safe.flatten()))

    # TRUE PLANT: x+ = x + u_x, y+ = y + u_y
    e = x_phys_now - x_goal
    u_applied = u_safe.flatten()
    reward = -float(e @ Q_lqr_w @ e + u_applied @ R_lqr_w @ u_applied)
    episode_reward += reward
    state = A @ state + B @ u_applied

    x0_aug_now = np.concatenate([
        state.copy(),
        u_applied,
    ]).reshape(-1, 1)

    x_hist.append(state.copy())
    u_hist.append(u_applied)
    u_theta_hist.append(u_theta.copy())

    if t % 1 == 0:
        p = state[0:2]
        print(f"{t:>4}  {p[0]:>6.2f}  {p[1]:>6.2f}  "
              f"{u_theta[0]:>8.3f}  {u_theta[1]:>8.3f}  "
              f"{float(u_safe[0,0]):>8.3f}  {float(u_safe[1,0]):>8.3f}")

print("\nSimulation complete.")

# Clearance: distance from the agent to the obstacle surface
x_hist_arr = np.vstack(x_hist)
dist = np.linalg.norm(x_hist_arr[:, 0:2] - obs_center, axis=1)
min_clearance = float(np.min(dist) - obs_radius)

# # Slack: sum over the horizon at each time step
# slack_sum_hist = np.array(slack_sum_hist)
# active = slack_sum_hist > 1e-3

import json

results_path = 'psf_2D_results_PSF.jsonl'
result_record = {
    'run_id':         args.run_id,
    'obs_center_x':   args.obs_center_x,
    'obs_center_y':   args.obs_center_y,
    'obs_radius':     args.obs_radius,
    'x_init':         args.x_init,
    'y_init':         args.y_init,
    'episode_reward': float(episode_reward),
    'timings_mean_ms': float(np.mean(timings)*1000),
    'timings_std_ms': float(np.std(timings)*1000),
    'timings_max_ms':  float(np.max(timings)*1000),
    'timings_min_ms':  float(np.min(timings)*1000),
    'timings_q1_ms':  float(np.quantile(timings, 0.01)*1000),
    'timings_q5_ms':  float(np.quantile(timings, 0.05)*1000),
    'timings_med_ms':  float(np.quantile(timings, 0.5)*1000),
    'timings_q95_ms':  float(np.quantile(timings, 0.95)*1000),
    'timings_q99_ms':  float(np.quantile(timings, 0.99)*1000),
    'timing':         [float(t*1000) for t in timings],
    'n_steps':        len(u_hist),
    'min_clearance':     min_clearance,
    # 'slack_frequency':   float(np.mean(active)),
    # 'slack_max':         float(np.max(slack_sum_hist)),
    # 'slack_mean_active': float(np.mean(slack_sum_hist[active])) if active.any() else 0.0,
}
with open(results_path, 'a') as f:
    f.write(json.dumps(result_record) + '\n')

print(f"EPISODE_REWARD={episode_reward:.6f}")
print(f"Mean planning time: {np.mean(timings)*1000:.3f} ms")
print(f"Max planning time:  {np.max(timings)*1000:.3f} ms")

# Plot results
Q_theta_hist = np.array(Q_theta_hist)
Q_safe_hist = np.array(Q_safe_hist)
x_hist = np.vstack(x_hist)
u_hist = np.vstack(u_hist)
u_theta_hist = np.vstack(u_theta_hist)
n_steps = len(u_hist)
t_axis = np.arange(n_steps) * dt
t_axis_x = np.arange(n_steps + 1) * dt

traj_path = f'psf_2D_trajectory_PSF_{args.run_id}.npz' if args.run_id else 'psf_2D_trajectory.npz'
np.savez(
    traj_path,
    t_axis=t_axis,
    t_axis_x=t_axis_x,
    x_hist=x_hist,
    u_hist=u_hist,
    u_theta_hist=u_theta_hist,
    Q_theta_hist=Q_theta_hist,
    Q_safe_hist=Q_safe_hist,
    obs_center=obs_center,
    obs_radius=obs_radius,
    x0_phys=x0_phys,
    x_goal=x_goal,
    episode_reward=episode_reward,
)
print(f"Trajectories saved to '{traj_path}'")

# # -- Q value: proposed vs. filtered --
# fig, ax = plt.subplots(figsize=(8, 4))
# ax.plot(t_axis, Q_theta_hist, label=r'$Q(s, u_\theta)$ (proposed)', linewidth=2)
# ax.plot(t_axis, Q_safe_hist, label=r'$Q(s, u_{safe})$ (applied)', linewidth=2, linestyle='--')
# ax.set_xlabel('time'); ax.set_ylabel('Q value')
# ax.set_title("Single integrator LQR Q-function: proposed vs. filtered action")
# ax.legend(); ax.grid(True, alpha=0.3)
# plt.tight_layout()

# # -- Position and inputs over time --
# fig2, axs = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
# pos_labels = ['x', 'y']
# for i in range(2):
#     axs[0, i].plot(t_axis_x, x_hist[:, i]); axs[0, i].axhline(x_goal[i], color='gold', linestyle='--', linewidth=1)
#     axs[0, i].set_ylabel(pos_labels[i]); axs[0, i].grid(alpha=0.3)
#     axs[1, i].step(t_axis, u_hist[:, i], where='post', label='safe')
#     axs[1, i].step(t_axis, u_theta_hist[:, i], where='post', label='ref', linestyle='--', alpha=0.7)
#     axs[1, i].set_ylabel(f'u_{pos_labels[i]}'); axs[1, i].set_xlabel('time')
#     axs[1, i].legend(); axs[1, i].grid(alpha=0.3)
# fig2.suptitle('Single Integrator States and Inputs')
# plt.tight_layout()

# # -- Top-view (x-y) trajectory with obstacle --
# fig3, ax3 = plt.subplots(figsize=(6, 6))
# theta_c = np.linspace(0, 2 * np.pi, 100)
# ax3.plot(obs_center[0] + obs_radius * np.cos(theta_c),
#          obs_center[1] + obs_radius * np.sin(theta_c), 'r-', label='obstacle')
# ax3.plot(x_hist[:, 0], x_hist[:, 1], 'b-', linewidth=2, label='trajectory')
# ax3.plot(x0_phys[0], x0_phys[1], 'go', markersize=8, label='start')
# ax3.plot(x_goal[0], x_goal[1], 'k*', markersize=12, label='goal')
# ax3.set_xlabel('x'); ax3.set_ylabel('y')
# ax3.set_title('Top-view (x-y) trajectory')
# ax3.legend(); ax3.grid(alpha=0.3); ax3.set_aspect('equal')
# plt.tight_layout()

# # plt.savefig('psf_quad_result.png', dpi=100)
# plt.show()
print("Done!")