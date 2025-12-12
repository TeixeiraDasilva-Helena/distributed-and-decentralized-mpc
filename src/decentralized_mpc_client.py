import numpy as np
import casadi as ca
from utils.plot import *

def dmpc_decentralized_client(T, M, d_min, dt, N, nx, nu, U_lim, x0_val, xf_val_client, f, f_np, sigma, obs, Q, R, H, term, mode, dyn):

    # helpers
    def shift_pred(X):
        return np.hstack([X[:, 1:], X[:, -1:]])

    def sphere_target(x_self, x_other, radius):
        # compute closest point on sphere of radius d_min around x_other to x_self
        diff = x_other - x_self
        dist_sq = ca.dot(diff, diff) + 1e-6  # squared distance with epsilon
        dist = ca.sqrt(dist_sq)  # smooth sqrt of non-zero value
        return x_other - radius * diff / dist

    def set_xt_others(m):
        i = 0
        for j in range(M):
            if j == m:
                continue
            agents[m]["opti"].set_value(agents[m]["XYZ_others"][i], pred_X[j][0:3, :])
            i += 1
            
    def set_xf_others(xt_val_client):
        for m in range(1, M):
            agents[m]["opti"].set_value(agents[m]["xf"], xt_val_client)
    
    assert mode in ("gauss-seidel", "jacobi"), f"Invalid mode: {mode}"

    t_max = T * dt

    # disturbances, per agent
    w = [np.random.multivariate_normal(np.zeros(nx), np.diag([sigma] * nx), T) for _ in range(M)]

    pred_X = np.zeros((M, nx, N + 1))
    pred_U = np.zeros((M, nu, N))

    # build a local OCP for one agent, with other agents' XYZ as parameters
    def build_agent_opti(m, xf_val):
        opti = ca.Opti()
        X = opti.variable(nx, N + 1)
        U = opti.variable(nu, N)
        x0 = opti.parameter(nx, 1)
        xf = opti.parameter(nx, 1)

        # set final state of leader
        if m == 0:
            opti.set_value(xf, xf_val.reshape((nx, 1)))
        
        # control bounds and initial condition constraint
        opti.subject_to(X[:, 0] == x0)
        for i in range(nu):
            opti.subject_to(opti.bounded(U_lim[i][0], U[i, :], U_lim[i][1]))

        # obstacle constraint, center (xo,yo,zo), radius ro
        for o in obs:
            xo, yo, zo, ro = o
            opti.subject_to((X[0, :] - xo) ** 2 + (X[1, :] - yo) ** 2 + (X[2, :] - zo) ** 2 >= ro ** 2)

        # other agents' predicted positions over horizon
        XYZ_others = [opti.parameter(3, N + 1) for _ in range(M - 1)]
        
        # build objective function
        J = 0
        for k in range(N):
            xk = X[:, k]
            uk = U[:, k]
            
            if m == 0:
                # leader targets exact goal position
                J += ca.mtimes([(xk - xf).T, Q, (xk - xf)]) + ca.mtimes([uk.T, R, uk])
            else:
                # clients target sphere surface around leader
                xk_target = ca.vertcat(sphere_target(xk[0:3], xf[0:3], d_min), xf[3:])
                J += ca.mtimes([(xk - xk_target).T, Q, (xk - xk_target)]) + ca.mtimes([uk.T, R, uk])

            # forward Euler
            x_next = xk + dt * f(xk, uk)
            opti.subject_to(X[:, k + 1] == x_next)

            # collision avoidance with other agents' broadcast predictions
            for XYZ_m in XYZ_others:
                opti.subject_to(ca.sumsqr(X[0:3, k] - XYZ_m[:, k]) >= d_min ** 2)

        # terminal cost
        xN = X[:, N]
        if m == 0:
            # leader targets exact goal position
            J += ca.mtimes([(xN - xf).T, H, (xN - xf)])
            if term:
                opti.subject_to(xN == xf) # terminal constraint, xf
        else:
            # clients target sphere surface around leader
            xN_target = ca.vertcat(sphere_target(xN[0:3], xf[0:3], d_min), xf[3:])
            J += ca.mtimes([(xN - xN_target).T, H, (xN - xN_target)])
            if term:
                # be at distance d_min from leader
                opti.subject_to(ca.sumsqr(xN[0:3] - xf[0:3]) == d_min ** 2) # terminal constraint

        # push initial interpolated predictions for warm-starting
        x0_m = x0_val[m, :].reshape(nx, 1)
        xf_m = xf_val.reshape(nx, 1)
        pred_X[m] = np.hstack([x0_m + (k / float(N)) * (xf_m - x0_m) for k in range(N + 1)])

        opti.minimize(J)
        opts = {
            "ipopt.print_level" : 0
        }
        opti.solver("ipopt", opts)
        return {"opti": opti, "X": X, "U": U, "x0": x0, "xf": xf, "XYZ_others": XYZ_others, "J" : J}

    # build agents and set goals
    x0_val_client = x0_val[0, :] # store client's current state
    agents = [build_agent_opti(m, x0_val_client) for m in range(1, M)]
    agents.insert(0, build_agent_opti(0, xf_val_client))
    
    # logs for plotting
    x_cl = np.zeros((M, nx, T + 1), dtype=float)
    x_cl[:, :, 0] = x0_val.copy()
    u_cl = np.zeros((M, nu, T), dtype=float)
    J_cl = np.zeros((M, T))

    Xk = x0_val.copy()
    
    # store current position of client
    xt_val_client = x0_val_client

    # receding-horizon loop
    for k in range(T):

        if mode == "jacobi":
            for m in range(M):
                set_xt_others(m)

        set_xf_others(xt_val_client)

        for m in range(M):
            
            if mode == "gauss-seidel":
                set_xt_others(m)
                
            # set initial-state parameters
            opti = agents[m]["opti"]
            X = agents[m]["X"]
            U = agents[m]["U"]
            J = agents[m]["J"]
            
            xk = Xk[m].reshape(nx, 1)
            opti.set_value(agents[m]["x0"], xk)
            opti.set_initial(X, pred_X[m]) # warm start
            opti.set_initial(U, pred_U[m]) # warm start
            
            sol = opti.solve()
            X_opt = sol.value(X)
            U_opt = sol.value(U)
            
            pred_X[m] = shift_pred(X_opt)  # update shared predictions
            pred_U[m] = shift_pred(U_opt)  # update shared predictions


            uk = U_opt[:, 0].reshape((nu, 1))

            # apply first control, advance true states, shift warm starts, log
            xk_1 = xk + dt * f_np(xk, uk) #+ w[m][k, :].reshape(nx, 1)

            x_cl[m, :, k + 1] = xk_1.flatten()
            u_cl[m, :, k] = uk.flatten()
            
            Xk[m] = xk_1.flatten()
            
            J_cl[m, k] = sol.value(J)
            
            if m == 0:
                xt_val_client = Xk[0]

            
    # plot
    J_cl_avg = np.mean(J_cl)
    plot_t(t_max, T, M, x_cl, u_cl, J_cl_avg, f"{dyn}_decentralized_client", mode)
    plot_xyz(M, x_cl, x0_val, xf_val_client, J_cl_avg, obs, f"{dyn}_decentralized_client", u_cl, mode)
    animate_xyz_gif(M, x_cl, x0_val, xf_val_client, J_cl_avg, obs, f"{dyn}_decentralized_client", u_cl, mode)