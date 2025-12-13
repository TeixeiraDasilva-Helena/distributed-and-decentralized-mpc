import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from src.DistributedMPC import AgentModel, Simulator, DistributedMPC, Two_Agent_DistMPC
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D



def two_agent_example(agents, obstacles, Q, R, lead_goal = None, dist_goal = 1.0, 
                      u_lim = np.array([100.0, 100.0, 100.0]),noise_sigma = 0.0,agent_radius = 3.0,
                      N = 25, plot=True, anim=True):
    """
    Run a two-agent distributed MPC simulation.

    Inputs:
      agents        list of AgentModel objects
      obstacles     list of obstacle dicts {center, radius}
      Q, R          MPC weighting matrices
      lead_goal     6D goal for agent0 (optional)
      dist_goal     inter-agent distance goal
      u_lim         symmetric input limits
      noise_sigma   noise standard dev
      agent_radius  safety radius
      N             MPC horizon
      plot, anim    enable plotting/animation
    """
    umax = u_lim
    umin = -umax

    mpc = Two_Agent_DistMPC(agents, horizon=N, r_ref=dist_goal, Q_rel=Q, R=R,
                     u_min=umin, u_max=umax, obstacles=obstacles, agent_radius=agent_radius, lead_goal=lead_goal)

    sim = Simulator(mpc.A, mpc.B, noise_sigma)

    # initial states
    x1 = np.zeros(6)
    x1[0:3] = np.array([0.0, 0.0, 0.0])
    x1[3:6] = np.zeros(3)

    x2 = np.zeros(6)
    x2[0:3] = np.array([100.0, 100.0, 100.0])
    x2[3:6] = np.zeros(3)

    x = np.concatenate([x1, x2])

    Tsim = 50
    history = [x.copy()]
    u_history = []
    for t in range(Tsim):
        Uopt, Xpred = mpc.solve(x)
        u_apply = Uopt[0,:]
        x = sim.step(x, u_apply)
        rel = mpc.C.dot(x)
        rel_pos_norm = np.linalg.norm(rel[0:3])
    x_history = np.array(sim.x_history)
    u_history = np.array(sim.u_history)

    if plot:
        sim.plot_history(mpc, obstacles)

    anim_obj = None
    if anim:
        anim_obj = sim.animate_history(mpc)
        try:
            out_dir = ROOT / "figures" / "distributed"
            out_dir.mkdir(parents=True, exist_ok=True)

            gif_path = out_dir / "distributed_mpc_sim.gif"
            anim_obj.save(gif_path, writer='pillow')
            print("Saved animation to distributed_mpc_sim.gif")
        except Exception as e:
            print("Could not save animation:", e)
    sim.print_summary(mpc)

    return 

def multi_agent_example_no_obst(agents, x0, Q, R, lead_goal = None, dist_goal = np.hstack((np.ones(3), np.zeros(3))), 
                      u_lim = np.array([100.0, 100.0, 100.0]), sigma = 0.0,
                      N = 25, plot=True, anim=True):
    """
    Run a multi-agent distributed MPC simulation without obstacles.

    Inputs:
      agents        list of AgentModel objects
      x0            initial stacked state
      Q, R          MPC weighting matrices
      lead_goal     6D goal for agent0 (optional)
      dist_goal     inter-agent distance goal
      u_lim         symmetric input limits
      noise_sigma   noise standard dev
      agent_radius  safety radius
      N             MPC horizon
      plot, anim    enable plotting/animation
    """


    umax = u_lim
    umin = -umax

    mpc = DistributedMPC(agents, horizon=N, lead_goal= lead_goal, leader_idx=0, r_ref_state=dist_goal,
                     Q_rel=Q, R=R, u_min=umin, u_max=umax)



    sim = Simulator(mpc.A, mpc.B, sigma=0.0)

    Tsim = 50
    x = x0
    for tstep in range(Tsim):
        Uopt, Xpred = mpc.solve(x)
        u_apply = Uopt[0,:]  # first step of the optimal input sequence
        x = sim.step(x, u_apply)

    if plot:
        sim.plot_history(mpc, agents)
    if anim:
        a = sim.animate_history(mpc)
        try:
            out_dir = ROOT / "figures" / "distributed"
            out_dir.mkdir(parents=True, exist_ok=True)

            gif_path = out_dir / "distributed_mpc_sim.gif"
            a.save(gif_path, writer='pillow')
            print("Saved animation to distributed_mpc_sim.gif")
        except Exception as e:
            print("Could not save animation:", e)
    sim.print_summary(mpc)
    return

def case_1():
    '''
    Runs Case 1 as referenced in the paper.
    '''
    dt = 0.5
    M = 2
    agents = []
    for i in range(M):
        agents.append(AgentModel(mass=50.0, dt=dt))
    obstacles = [ {'center': [20,20,20], 'radius': 5},
                {'center': [60,60,20], 'radius': 5},
                {'center': [80,80,80], 'radius': 5}]
    Q = np.zeros((6,6))
    Q[0:3,0:3] = 10.0 * np.eye(3)   # position
    Q[3:6,3:6] = 10.0 * np.eye(3)    # velocity

    R = 0.01 * np.eye(3)

    two_agent_example(agents, obstacles, Q, R, lead_goal=[50,50,50,0,0,0], plot=True, anim=True)
    return

def case_2():
    '''
    Runs Case 2 as referenced in the paper.
    '''
    dt = 0.5
    Nagents = 3
    agents = []
    # create agents (leader + followers)
    for i in range(Nagents):
        agents.append(AgentModel(mass=50.0, dt=dt))

    Q_pos = 10*np.eye(3)
    Q_vel = 10*np.eye(3)
    Q = np.zeros((6,6))
    Q[0:3,0:3] = Q_pos
    Q[3:6,3:6] = Q_vel

    R = 0.01 * np.eye(3)
    x0 = np.zeros(Nagents * agents[0].nx)
    x0[agents[1].nx:agents[1].nx+3]= [100,100,100]
    x0[2*agents[2].nx:2*agents[2].nx+3]= [50,50,100]
    
    multi_agent_example_no_obst(agents,x0, Q, R, lead_goal = [0,0,0,0,0,0])
    return

def case_3():
    '''
    Runs Case 3 as referenced in the paper.
    '''
    dt = 0.5
    M = 2
    agents = []
    for i in range(M):
        agents.append(AgentModel(mass=50.0, dt=dt))
    obstacles = [ {'center': [20,20,20], 'radius': 5},
                {'center': [60,60,20], 'radius': 5},
                {'center': [80,80,80], 'radius': 5} ]
    Q = np.zeros((6,6))
    Q[0:3,0:3] = 10.0 * np.eye(3)   # position
    Q[3:6,3:6] = 10.0 * np.eye(3)    # velocity

    R = 0.01 * np.eye(3)

    two_agent_example(agents, obstacles, Q, R, plot=True, anim=True)
    return

def twenty_agent_case_3():
    '''
    Runs Case 3 for 20 agents as referenced in the paper.
    '''
    dt = 0.5
    Nagents = 20
    agents = []
    # create agents (leader + followers)
    for i in range(Nagents):
        agents.append(AgentModel(mass=50.0, dt=dt))

    Q_pos = 10*np.eye(3)
    Q_vel = 10*np.eye(3)
    Q = np.zeros((6,6))
    Q[0:3,0:3] = Q_pos
    Q[3:6,3:6] = Q_vel

    R = 0.01 * np.eye(3)
    x0 = np.zeros(Nagents * agents[0].nx)
    # initial states: leader at origin, followers in a circle
    Rcircle = 50.0
    z0 = 20.0
    for j in range(1, Nagents):
        idx = j * agents[j].nx
        theta = 2 * np.pi * (j-1) / (Nagents-1)
        x_pos = Rcircle * np.cos(theta)
        y_pos = Rcircle * np.sin(theta)
        x0[idx: idx + 3] = np.array([x_pos, y_pos, z0])
        # velocities zero by default
    
    multi_agent_example_no_obst(agents,x0, Q, R)

if __name__ == "__main__":

    print("\nSelect example to run:")
    print("  0 – Two-agent demo")
    print("  1 – Paper Case 1")
    print("  2 – Paper Case 2")
    print("  3 – Paper Case 3")
    print("  4 – 20-agent Case 3")

    choice = input("Enter choice (0–4): ").strip()

    if choice == "0":
        dt = 1
        noise = 0.01
        n_O = 6

        agents = [AgentModel(mass=50.0, dt=dt) for _ in range(2)]

        centers = np.random.uniform(20, 80, size=(n_O, 3))
        radii = np.random.uniform(5, 10, size=n_O)
        obstacles = [
            {"center": centers[i].tolist(), "radius": float(radii[i])}
            for i in range(n_O)
        ]

        Q = np.zeros((6,6))
        Q[0:3,0:3] = 10.0 * np.eye(3)
        Q[3:6,3:6] = 10.0 * np.eye(3)
        R = 0.01 * np.eye(3)

        two_agent_example(
            agents,
            obstacles,
            Q,
            R,
            noise_sigma=noise,
            plot=True,
            anim=True
        )

    elif choice == "1":
        case_1()

    elif choice == "2":
        case_2()

    elif choice == "3":
        case_3()

    elif choice == "4":
        twenty_agent_case_3()

    else:
        print("Invalid choice. Exiting.")
