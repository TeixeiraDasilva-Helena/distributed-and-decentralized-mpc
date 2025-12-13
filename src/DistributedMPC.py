import numpy as np
import casadi as ca
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

class AgentModel:
    """
    Creates agent with:
    3-DOF translational double-integrator:
      x = [px,py,pz, vx,vy,vz]^T
      u = [Fx,Fy,Fz]^T
    Discrete-time zero order hold with time step dt.

    Inputs:
        mass    agent mass (kg)
        dt      time step
    """
    def __init__(self, mass=100.0, dt=0.5):
        self.m = float(mass)
        self.dt = float(dt)
        self.nx = 6   # 3 pos + 3 vel
        self.nu = 3   # 3 forces
        self.A, self.B = self._build_dynamics()

    def _build_dynamics(self):
        dt = self.dt
        m = self.m
        A = np.zeros((6,6))
        B = np.zeros((6,3))
        I3 = np.eye(3)

        # p_{k+1} = p_k + dt * v_k + 0.5 * dt^2 * (1/m) * F_k
        A[0:3,0:3] = I3
        A[0:3,3:6] = dt * I3
        B[0:3,0:3] = 0.5 * dt**2 * (1.0/m) * I3

        # v_{k+1} = v_k + dt * (1/m) * F_k
        A[3:6,3:6] = I3
        B[3:6,0:3] = dt * (1.0/m) * I3

        return A, B
    
def block_diag(mats):
    """Simple numpy block-diagonal for list of 2D arrays."""
    shapes = [m.shape for m in mats]
    tot_r = sum(s[0] for s in shapes)
    tot_c = sum(s[1] for s in shapes)
    out = np.zeros((tot_r, tot_c))
    r = 0; c = 0
    for M in mats:
        rr, cc = M.shape
        out[r:r+rr, c:c+cc] = M
        r += rr; c += cc
    return out

class DistributedMPC:
    """
    Distributed MPC for multiple agents to complete RPO scenarios.

    Inputs:
      agents        list of AgentModel objects
      obstacles     list of spherical obstacles {center, radius}
      horizon       MPC prediction horizon
      leader_idx    index of the leader agent
      lead_goal     goal state for agent 0 (optional)
      r_ref_state   goal relative follower-leader distance
      Q_rel         relative-state weighting matrix
      R             control weighting matrix
      u_min,u_max   input bounds for each agent
      ipopt_options IPOPT solver parms
    """
    def __init__(self, agents, obstacles = None, horizon=20, leader_idx=0, lead_goal = None,
                 r_ref_state=None, Q_rel=None, R=None, u_min=None, u_max=None, ipopt_options=None):
        assert len(agents) >= 2, "Need at least 2 agents for leader-follower."
        self.agents = agents
        self.Nagents = len(agents)
        self.nx_i = agents[0].nx
        self.nu_i = agents[0].nu
        if obstacles is None:
            self.obstacles = []
        else:
            self.obstacles = obstacles
        self.N = int(horizon)
        self.leader_idx = int(leader_idx)
        self.lead_goal = None if lead_goal is None else np.asarray(lead_goal).reshape(self.nx_i)

        # global sizes
        self.nx = self.Nagents * self.nx_i
        self.nu = self.Nagents * self.nu_i

        # stack A, B as block-diagonal
        A_list = [ag.A for ag in agents]
        B_list = [ag.B for ag in agents]
        self.A = block_diag(A_list)
        self.B = block_diag(B_list)

        # Build C_j matrices for each follower to leader distance penalty: (x_j - x_leader)
        self.C_follower_list = []
        for j in range(self.Nagents):
            if j == self.leader_idx:
                continue
            Cj = np.zeros((self.nx_i, self.nx))
            Cj[:, j*self.nx_i:(j+1)*self.nx_i] = np.eye(self.nx_i)
            Cj[:, self.leader_idx*self.nx_i:(self.leader_idx+1)*self.nx_i] = -np.eye(self.nx_i)
            self.C_follower_list.append(Cj)

        # pairwise constraints for followers (difference between full states)
        self.C_pairs_followers = []
        nx_i = agents[0].nx
        for i in range(1, self.Nagents):
            for j in range(i+1, self.Nagents):
                Cij = np.zeros((nx_i, self.nx))
                Cij[:, i*nx_i:(i+1)*nx_i] =  np.eye(nx_i)
                Cij[:, j*nx_i:(j+1)*nx_i] = -np.eye(nx_i)
                self.C_pairs_followers.append(Cij)

        self.n_followers = len(self.C_follower_list)

        # Ppos extracts position from agent state [px,py,pz, vx,vy,vz]
        self.Ppos = np.hstack([np.eye(3), np.zeros((3, self.nx_i-3))])

        # r_ref_state: desired relative state vector of length nx_i (applied to all followers)
        if r_ref_state is None:
            self.r_ref_state = np.zeros(self.nx_i)
        else:
            self.r_ref_state = np.asarray(r_ref_state).reshape(self.nx_i)

        # Q_rel: relative-state cost (applied to each agent-state block)
        if Q_rel is None:
            self.Q_rel = np.eye(self.nx_i)
        else:
            self.Q_rel = np.asarray(Q_rel).reshape((self.nx_i, self.nx_i))

        # R: control cost per agent (nu_i x nu_i)
        if R is None:
            self.R = 1e-3 * np.eye(self.nu_i)
        else:
            self.R = np.asarray(R).reshape((self.nu_i, self.nu_i))
        # big R for all agents (block diagonal)
        R_blocks = [self.R for _ in range(self.Nagents)]
        self.Rbig = block_diag(R_blocks)

        # input limits (per-agent, then tiled)
        if u_min is not None:
            self.u_min = np.tile(np.asarray(u_min).reshape(-1), self.Nagents)
        else:
            self.u_min = None
        if u_max is not None:
            self.u_max = np.tile(np.asarray(u_max).reshape(-1), self.Nagents)
        else:
            self.u_max = None

        # ipopt options
        if ipopt_options is None:
            ipopt_options = {
                'print_time': False,
                'ipopt': {
                    'print_level': 0,
                    'max_iter': 200,
                    'tol': 1e-6,
                }
            }
        self.ipopt_options = ipopt_options

        # Build CasADi problem
        self.build_casadi_problem()

    def build_casadi_problem(self):
        N = self.N; nx = self.nx; nu = self.nu

        # decision vars
        X = ca.SX.sym('X', (N+1)*nx)
        U = ca.SX.sym('U', N*nu)

        def X_slice(k):
            i = k*nx
            return X[i:i+nx]
        def U_slice(k):
            i = k*nu
            return U[i:i+nu]

        cost = 0
        g_list = []
        lbg = []
        ubg = []

        A = ca.DM(self.A)
        B = ca.DM(self.B)
        Rbig = ca.DM(self.Rbig)
        Qrel = ca.DM(self.Q_rel)
        C_list = [ca.DM(Cj) for Cj in self.C_follower_list]
        rref = ca.DM(self.r_ref_state)
        lead_goal_DM = None if self.lead_goal is None else ca.DM(self.lead_goal)

        for k in range(N):
            xk = X_slice(k)
            xk1 = X_slice(k+1)
            uk = U_slice(k)

            # dynamics equality: x_{k+1} - (A x_k + B u_k) = 0
            dyn = xk1 - (A @ xk + B @ uk)
            g_list.append(dyn)
            lbg.extend([0.0]*nx); ubg.extend([0.0]*nx)

            # obstacle avoidance (per agent position)
            eps = 2.0  # safe buffer (float)
            for obs in self.obstacles:
                c_np = np.asarray(obs["center"], dtype=float).reshape(3)
                radius_np = float(obs["radius"])
                R_safe_sq = float((radius_np + eps)**2)

                c = ca.DM(c_np)  # casadi DM for symbolic expressions
                for j in range(self.Nagents):
                    start = j * self.nx_i
                    pj = xk[start:start+3]
                    diff = pj - c
                    dist_sq = ca.dot(diff, diff)
                    # dist_sq - R_safe_sq >= 0 (outside sphere)
                    g_list.append(dist_sq - R_safe_sq)
                    lbg.extend([0.0])
                    ubg.extend([float('inf')])

            # leader tracking cost (optional)
            if lead_goal_DM is not None:
                leader_start = self.leader_idx * self.nx_i
                leader_state = xk[leader_start:leader_start + self.nx_i]
                e_lead = leader_state - lead_goal_DM
                cost += ca.mtimes([e_lead.T, 10000*Qrel, e_lead])

            # cost for each follower relative to leader
            for Cj in C_list:
                rj = Cj @ xk - rref
                cost = cost + ca.mtimes([rj.T, Qrel, rj])

            # spacing of followers (pos_i - pos_j relative to rref[0:3])
            for Cij in self.C_pairs_followers:
                r_ij = self.Ppos @ (Cij @ xk)   # position difference (3,)
                e_ij = r_ij - rref[0:3]
                cost += ca.mtimes([e_ij.T, Qrel[0:3, 0:3], e_ij])

            # control effort (all agents)
            cost = cost + ca.mtimes([uk.T, Rbig, uk])

            # input bounds (inequality constraints)
            if self.u_min is not None:
                g_list.append(uk)
                lbg.extend([float(val) for val in self.u_min])
                ubg.extend([float('inf')]*nu)
            if self.u_max is not None:
                g_list.append(uk)
                lbg.extend([-float('inf')]*nu)
                ubg.extend([float(val) for val in self.u_max])

        # terminal cost (stronger on final relative states)
        xN = X_slice(N)
        for Cj in C_list:
            rN_j = Cj @ xN - rref
            cost = cost + ca.mtimes([rN_j.T, Qrel*10.0, rN_j])

        # stack constraints
        g = ca.vertcat(*g_list) if len(g_list) > 0 else ca.vertcat()
        nlp = {'x': ca.vertcat(X, U), 'f': cost, 'g': g}
        opts = self.ipopt_options
        self.solver = ca.nlpsol('solver', 'ipopt', nlp, opts)

        # store helpers
        self._Xsym = X; self._Usym = U
        self._nx = nx; self._nu = nu
        self._n_vars = (N+1)*nx + N*nu
        self._n_g = int(g.shape[0]) if g.shape else 0
        self._g_lbg = lbg
        self._g_ubg = ubg

    def solve(self, x0, lead_goal = None):
        N = self.N; nx = self.nx; nu = self.nu
        # initial guess
        x0 = np.asarray(x0).reshape(-1)
        X0_guess = np.tile(x0, (N+1,1)).reshape(-1)
        U0_guess = np.zeros(N*nu)
        x_init = np.concatenate([X0_guess, U0_guess])

        # variable bounds (unbounded except X0 fixed)
        lbx = [-float('inf')] * self._n_vars
        ubx = [ float('inf')] * self._n_vars

        # Fix initial state X0
        for i in range(nx):
            lbx[i] = float(x0[i])
            ubx[i] = float(x0[i])

        # ensure lbg/ubg are numeric numpy arrays of dtype float
        lbg = np.array([float(v) for v in self._g_lbg]) if len(self._g_lbg)>0 else np.array([])
        ubg = np.array([float(v) for v in self._g_ubg]) if len(self._g_ubg)>0 else np.array([])

        res = self.solver(x0=x_init, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg)
        stats = self.solver.stats()
        status = stats.get('return_status', None)
        print("IPOPT status:", status)
        if status != 'Solve_Succeeded':
            print("Solver failed or did not converge. Stats:", stats)
            try:
                g_res = np.array(res['g']).astype(float)
                print("Constraint min/max:", g_res.min(), g_res.max())
            except Exception:
                pass
            # fallback: return zeros and a repeated x0 trajectory
            Usol = np.zeros((self.N, self.nu))
            Xsol = np.tile(x0, (self.N+1, 1))
            return Usol, Xsol
        sol = res['x'].full().flatten()
        Xsol = sol[0:(N+1)*nx].reshape((N+1,nx))
        Usol = sol[(N+1)*nx:].reshape((N,nu))
        return Usol, Xsol

    def add_obstacle(self, center, radius):
        center = np.asarray(center).reshape(3)
        self.obstacles.append({"center": center, "radius": float(radius)})
class Two_Agent_DistMPC:
    """
    Distributed MPC for exactly two agents to compete RPO scenarios.

    Inputs:
      agents        list of AgentModel objects
      horizon       MPC prediction horizon
      r_ref         goal relative follower-leader distance
      Q_rel         relative-state weighting matrix
      R             control weighting matrix
      u_min,u_max   input bounds for each agent
      ipopt_options IPOPT solver parms
      obstacles     list of spherical obstacles {center, radius}
      agent_radius  safety radius
      lead_goal     goal state for agent 0 (optional)
    """
    def __init__(self, agents, horizon=20, r_ref=0.0, Q_rel=None, R=None,
                 u_min=None, u_max=None, ipopt_options=None, obstacles=None, agent_radius=0.0,
                 lead_goal=None):
        assert len(agents) == 2, "This MPC is written for exactly 2 agents."
        self.agents = agents
        self.N = int(horizon)
        self.agent_state_size = agents[0].nx
        self.nx = self.agent_state_size * 2
        self.nu = agents[0].nu * 2
        self.r_ref_state = float(r_ref)

        if lead_goal:
            self.lead_goal = np.asarray(lead_goal).reshape(self.agent_state_size)
        else:
            self.lead_goal = None

        # Build joint dynamics
        A1, B1 = agents[0].A, agents[0].B
        A2, B2 = agents[1].A, agents[1].B
        self.A = np.block([[A1, np.zeros_like(A1)], [np.zeros_like(A2), A2]])
        self.B = np.block([[B1, np.zeros_like(B1)], [np.zeros_like(B2), B2]])

        # C extracts relative state r = x2 - x1 (agent_state_size x joint_nx)
        C = np.zeros((self.agent_state_size, self.nx))
        C[:, 0:self.agent_state_size] = -np.eye(self.agent_state_size)
        C[:, self.agent_state_size:2*self.agent_state_size] = np.eye(self.agent_state_size)
        self.C = C

        # default Q_rel and R
        if Q_rel is None:
            # penalize pos and vel by default
            Q_rel = np.zeros((self.agent_state_size, self.agent_state_size))
            Q_rel[0:3,0:3] = 10.0 * np.eye(3)   # position weight
            Q_rel[3:6,3:6] = 1.0 * np.eye(3)    # velocity weight
        self.Q_rel = np.asarray(Q_rel)

        if R is None:
            R = 1e-2 * np.eye(agents[0].nu)
        self.R = np.asarray(R)
        # block diagonal for both agents
        self.Rc = np.block([[self.R, np.zeros_like(self.R)], [np.zeros_like(self.R), self.R]])

        # input limits
        if u_min is not None:
            self.u_min = np.tile(np.asarray(u_min).reshape(-1), 2)
        else:
            self.u_min = None
        if u_max is not None:
            self.u_max = np.tile(np.asarray(u_max).reshape(-1), 2)
        else:
            self.u_max = None

        # obstacles list of {'center':(3,), 'radius':float}
        self.obstacles = []
        if obstacles is not None:
            for ob in obstacles:
                center = np.asarray(ob['center']).reshape(3)
                radius = float(ob['radius'])
                self.obstacles.append({'center': center, 'radius': radius})
        self.agent_radius = float(agent_radius)

        # IPOPT options
        if ipopt_options is None:
            ipopt_options = {
                'print_time': False,
                'ipopt': {
                    'print_level': 0,
                    'max_iter': 200,
                    'tol': 1e-6,
                }
            }
        self.ipopt_options = ipopt_options

        # build casadi problem
        self.build_casadi_problem()

    def build_casadi_problem(self):
        N = self.N
        nx, nu = self.nx, self.nu

        X = ca.SX.sym('X', (N+1)*nx)
        U = ca.SX.sym('U', N*nu)

        def X_slice(k):
            i = k*nx
            return X[i:i+nx]
        def U_slice(k):
            i = k*nu
            return U[i:i+nu]

        cost = 0
        g_list = []
        lbg = []
        ubg = []

        A = ca.DM(self.A)
        B = ca.DM(self.B)
        C = ca.DM(self.C)
        Q = ca.DM(self.Q_rel)
        Rbig = ca.DM(self.Rc)

        for k in range(N):
            xk = X_slice(k)
            xk1 = X_slice(k+1)
            uk = U_slice(k)

            # dynamics equality
            dyn = xk1 - (A @ xk + B @ uk)
            g_list.append(dyn)
            lbg.extend([0.0]*nx); ubg.extend([0.0]*nx)

            # relative state cost r = x2 - x1
            rk = C @ xk - self.r_ref_state
            cost = cost + ca.mtimes([rk.T, Q, rk])

            # control cost
            cost = cost + ca.mtimes([uk.T, Rbig, uk])

            # optional lead_goal cost on agent0 (first agent_state_size entries)
            if self.lead_goal is not None:
                ag0_err = xk[0:self.agent_state_size] - ca.DM(self.lead_goal)
                cost = cost + ca.mtimes([ag0_err.T, Q, ag0_err]) * 0.1  # small weight toward lead_goal

            # input bounds
            if self.u_min is not None:
                g_list.append(uk)
                lbg.extend(list(self.u_min))
                ubg.extend([float('inf')]*nu)
            if self.u_max is not None:
                g_list.append(uk)
                lbg.extend([-float('inf')]*nu)
                ubg.extend(list(self.u_max))

            # obstacle avoidance for each agent (position slice is 0:3 within each agent state)
            if len(self.obstacles) > 0:
                for i_agent in range(2):
                    start = i_agent * self.agent_state_size
                    p_i = xk[start:start+3]
                    for ob in self.obstacles:
                        c = ca.DM(ob['center'])
                        r_safe = float(ob['radius']) + self.agent_radius
                        diff = p_i - c
                        dist_sq = ca.dot(diff, diff)
                        # enforced constraint: dist_sq - r_safe^2 >= 0
                        g_list.append(dist_sq - (r_safe**2))
                        lbg.append(0.0)
                        ubg.append(float('inf'))

        # terminal cost on r_N
        xN = X_slice(N)
        rN = C @ xN
        cost = cost + ca.mtimes([rN.T, Q, rN])

        # stack constraints
        g = ca.vertcat(*g_list) if len(g_list) > 0 else ca.vertcat()
        nlp = {'x': ca.vertcat(X, U), 'f': cost, 'g': g}
        opts = self.ipopt_options
        self.solver = ca.nlpsol('solver', 'ipopt', nlp, opts)

        # store sizes and helper info
        self._Xsym = X; self._Usym = U
        self._nx = nx; self._nu = nu
        self._n_vars = (N+1)*nx + N*nu
        self._n_g = g.shape[0] if g.shape else 0
        self._g_lbg = lbg
        self._g_ubg = ubg

    def solve(self, x0):
        """
        Solve MPC from state x0 (shape: [x_agent0; x_agent1],)
        Returns U_opt (N x nu) and X_opt (N+1 x nx)
        """
        N = self.N; nx = self.nx; nu = self.nu

        x0 = np.asarray(x0).reshape(-1)
        # initial guess: hold current state
        X0_guess = np.tile(x0, (N+1,1)).reshape(-1)
        U0_guess = np.zeros(N*nu)
        x_init = np.concatenate([X0_guess, U0_guess])

        lbx = [-float('inf')]*self._n_vars
        ubx = [ float('inf')]*self._n_vars

        # lock initial state X0 to x0
        for i in range(nx):
            lbx[i] = float(x0[i])
            ubx[i] = float(x0[i])

        lbg = np.array(self._g_lbg) if len(self._g_lbg)>0 else np.array([])
        ubg = np.array(self._g_ubg) if len(self._g_ubg)>0 else np.array([])

        res = self.solver(x0=x_init, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg)
        sol = res['x'].full().flatten()

        Xsol = sol[0:(N+1)*nx].reshape((N+1,nx))
        Usol = sol[(N+1)*nx:].reshape((N,nu))
        return Usol, Xsol

class Simulator:
    """
    Simulator for forward propogation of spacecraft dynamics with gaussian noise
    """
    def __init__(self, A, B, sigma=0.0):
        self.A = np.asarray(A)
        self.B = np.asarray(B)
        self.sigma = float(sigma)
        self.x_history= []
        self.u_history = []

    def step(self, x, u):
        self.u_history.append(u)
        x_next = self.A.dot(x) + self.B.dot(u)
        if self.sigma > 0:
            noise = np.random.normal(0, self.sigma, size=x.shape)
            x_next = x_next + noise
        self.x_history.append(x_next)
        return x_next
    
    def plot_history(self, mpc, obstacles=None):
        agents = mpc.agents
        history = np.array(self.x_history)
        Tplus1, nx = history.shape
        dt = agents[0].dt
        t = np.arange(Tplus1) * dt
        Nagents = len(agents)

        positions = []
        for j in range(Nagents):
            idx = j*agents[j].nx
            positions.append(history[:, idx:idx+3])  # (T+1,3)

        plt.figure(figsize=(10,6))
        ax = plt.axes(projection='3d')
        for obs in mpc.obstacles:
            cx, cy, cz = obs["center"]
            r = obs["radius"]
            R_safe = r
            u, v = np.mgrid[0:2*np.pi:40j, 0:np.pi:20j]
            xs = cx + R_safe*np.cos(u)*np.sin(v)
            ys = cy + R_safe*np.sin(u)*np.sin(v)
            zs = cz + R_safe*np.cos(v)
            ax.plot_wireframe(xs, ys, zs, color='r', linewidth=0.5)
        if mpc.lead_goal is not None:
            goal = np.array(mpc.lead_goal[0:3])
            ax.scatter(goal[0], goal[1], goal[2],
                    marker='*', s=200, c='gold', edgecolors='black', linewidths=1.0,
                    label='Goal')
        for j in range(Nagents):
            pos = positions[j]
            ax.plot3D(pos[:,0], pos[:,1], pos[:,2], marker='o', linestyle='-', linewidth=0.8, markersize=2, label=f'Agent{j}')
            ax.plot3D(pos[-1,0], pos[-1,1], pos[-1,2], marker='o', color='k', markersize=5)
        ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)'); ax.set_zlabel('z (m)')
        ax.legend()
        ax.set_title('Agent trajectories (positions)')

        # last-window trajectories
        window = 15
        plt.figure(figsize=(10,6))
        ax = plt.axes(projection='3d')
        for j in range(Nagents):
            pos = positions[j]
            pos_win = pos[-window:]
            ax.plot3D(pos_win[:,0], pos_win[:,1], pos_win[:,2], marker='o', linestyle='-', linewidth=0.8, markersize=2, label=f'Agent{j}')
            ax.plot3D(pos[-1,0], pos[-1,1], pos[-1,2], marker='o', color='k', markersize=5)
        ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)'); ax.set_zlabel('z (m)')
        ax.legend()
        ax.set_title('Agent trajectories (last steps)')

        # plot distance of each follower to leader
        plt.figure()
        for j in range(1,Nagents):
            rel = positions[j] - positions[0]
            plt.plot(t, np.linalg.norm(rel,axis=1), label=f'Agent{j}-Leader')
            if j < Nagents-1:
                rel1 = positions[j] - positions[j+1]
                plt.plot(t, np.linalg.norm(rel1,axis=1), label=f'Agent{j}-Agent{j+1}')
        try:
            if np.size(mpc.r_ref_state) > 1:
                goal_line = mpc.r_ref_state[0] * np.ones(len(rel))
            else:
                goal_line = mpc.r_ref_state * np.ones(len(rel))
            plt.plot(t, goal_line, '--g', label=f"Goal = {goal_line[0]}")
        except Exception:
            pass
        plt.xlabel('time (s)'); plt.ylabel('||p_i - p_j|| (m)')
        plt.title('Relative Position Norm')
        plt.legend()
        u_history = np.array(self.u_history)
        # plot control for each agent
        if len(u_history) > 0:
            u = u_history
            for j in range(Nagents):
                uj = u[:, j*agents[j].nu:(j+1)*agents[j].nu]
                plt.figure()
                for k in range(uj.shape[1]):
                    plt.plot(uj[:,k], label=f'u{j}_{k}')
                plt.title(f'Controls for agent {j}')
                plt.xlabel("Step Number (k)")
                plt.legend()

        plt.show()

    def animate_history(self, mpc, interval=200):
        history = np.array(self.x_history)
        Tplus1, nx_total = history.shape
        Nagents = len(mpc.agents)
        nx_i = mpc.agents[0].nx

        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        # Plot obstacles once
        for obs in mpc.obstacles:
            cx, cy, cz = obs["center"]
            r = obs["radius"]
            u = np.linspace(0, 2*np.pi, 30)
            v = np.linspace(0, np.pi, 30)
            x = cx + r * np.outer(np.cos(u), np.sin(v))
            y = cy + r * np.outer(np.sin(u), np.sin(v))
            z = cz + r * np.outer(np.ones_like(u), np.cos(v))
            ax.plot_surface(x, y, z, alpha=0.15, color='r')

        for j in range(Nagents):
            start = j * nx_i
            xs = history[:, start]
            ys = history[:, start+1]
            zs = history[:, start+2]
            ax.plot(xs, ys, zs, linewidth=1.5, alpha=0.4)

        scatters = [ax.plot([], [], [], 'o', markersize=8)[0] for _ in range(Nagents)]

        ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")

        def update(frame):
            for j in range(Nagents):
                start = j * nx_i
                p = history[frame, start:start+3]
                scatters[j].set_data([p[0]], [p[1]])
                scatters[j].set_3d_properties([p[2]])
            ax.set_title(f"t = {frame*0.5:.2f} s")
            return scatters

        anim = FuncAnimation(fig, update, frames=Tplus1, interval=interval, blit=False)
        plt.show()
        return anim
    def print_summary(self,mpc):
        history = np.array(self.x_history)
        final_rel_norms = []
        M = len(mpc.agents)
        try:
            for j in range(1, M-1):
                Cj = mpc.C_pairs_followers[j-1]
                final_rel = Cj.dot(history[-1])
                final_rel_norms.append(np.linalg.norm(final_rel[0:3]))
        except:
            pass
        if final_rel_norms == []:
            final_rel_norms.append(np.linalg.norm((mpc.C @ history[-1])[0:3]))

        total_force_all = 0.0

        u_hist = np.array(self.u_history)

        print("\n================ CONTROL EFFORT SUMMARY ================")
        for i in range(M):
            u_i = u_hist[:, i*3:(i+1)*3]   # (T,3)
            if u_i.size == 0:
                total_F_i = 0.0
            else:
                F_i = np.linalg.norm(u_i[:, 0:3], axis=1)   # force magnitude per timestep
                total_F_i = np.sum(F_i)

            total_force_all += total_F_i
            print(f"Agent {i} Total Force Effort  Σ||F||      = {total_F_i:.3f} N")
            print("--------------------------------------------------------")

        print(f"TEAM  Total Force Effort    Σ||F||      = {total_force_all:.3f} N")
        print("========================================================\n")
        print("Final follower position norms to leader:", final_rel_norms)
