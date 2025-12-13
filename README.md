# distributed-and-decentralized-mpc

Implementation and simulation of **distributed and decentralized model predictive control (MPC)** algorithms for multi-agent applications of RPO.

---

## Files
- `DistributedMPC.py`: Core of the distributed MPC algorithm, defines Agent, MPC and Simulation objects.
- `distributedMPC_examples.py`: Example simulations and experiments

---

## Environment Setup
Create and activate the Conda environment with:

```bash
conda env create -f environment.yml
conda activate dmpc 
```

## Distributed MPC

### How to Run 
```bash
python distributedMPC_examples.py
```
The command line will prompt you to choose to run one of the cases represented in the paper or a new example case.

### Output
State and control trajectories for each agent, with optional plots and animations of the multi-agent system.


## Authors 
Helena Teixeira-Dasilva, Derek Chibuzor, Adarsh Rajguru