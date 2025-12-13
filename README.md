# distributed-and-decentralized-mpc

Implementation and simulation of **distributed and decentralized model predictive control (MPC)** algorithms for multi-agent applications of RPO.

---

## Files
### Distributed MPC
- `DistributedMPC.py`: Core of the distributed MPC algorithm, defines Agent, MPC and Simulation objects.
- `distributedMPC_examples.py`: Example simulations and experiments
### Decentralized MPC
- `src/decentralized_mpc.py`, `src/decentralized_mpc_client.py`, `src/decentralized_mpc_rendezvous.py`: Core decentralized MPC algorithm variants.
- `scripts/decentralized_case1.py`, `scripts/decentralized_case2.py`, `scripts/decentralized_case3.py`: Example decentralized MPC cases.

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
cd scripts
python distributedMPC_examples.py
```
The command line will prompt you to choose to run one of the cases represented in the paper or a new example case.

### Output
State and control trajectories for each agent, with optional plots and animations of the multi-agent system.

---

## Decentralized MPC

### How to Run
```bash
# run from the project root directory
python -m scripts.decentralized_case1
python -m scripts.decentralized_case2
python -m scripts.decentralized_case3
```
Each script runs a different decentralized MPC scenario as described in the paper.

### Output
State and control trajectories for each agent, with plots and animations of the multi-agent system.

---

## Authors 
Helena Teixeira-Dasilva, Derek Chibuzor, Adarsh Rajguru
