# Single-chain simulations

This directory contains the workflow for building, simulating, and analysing individual polymer chains in vacuum. The scripts are based on [BIO-SUSHY](https://github.com/daimoners/BIO-SUSHY-tutorials).

## Simulation workflow

- [`simulate_polymer.py`](./simulate_polymer.py): builds a polymer chain, generates the force field, runs the vacuum MD simulation, and stores the workflow state and results.
- [`create_Rg_jobs.py`](./create_Rg_jobs.py): reads polymers from MongoDB and submits one simulation job per polymer.
- [`Rg_job_template.sbatch`](./Rg_job_template.sbatch): SLURM template executed for each simulation job.

## Trajectory analysis

- [`bondsList.py`](./bondsList.py): identifies the polymer backbone and generates the bond and dihedral index files.
- [`rotacf_utils.py`](./rotacf_utils.py): shared utilities for trajectory conversion and rotational autocorrelation analysis.
- [`run_one_rotacf.py`](./run_one_rotacf.py): runs rotational autocorrelation analysis for one completed polymer simulation.
- [`run_one_analysis.py`](./run_one_analysis.py): runs rotational autocorrelation and dihedral angle distribution analysis for one completed polymer simulation.
- [`create_rotacf_jobs.py`](./create_rotacf_jobs.py): submits analysis jobs for completed simulations.
- [`rotacf_job_template.sbatch`](./rotacf_job_template.sbatch): SLURM template for trajectory analysis.
- [`dummy.mdp`](./dummy.mdp): minimal GROMACS input used to generate the topology required by the analysis workflow.

## Dataset preparation

- [`make_dataset.py`](./make_dataset.py): collects the descriptors extracted from the simulation results and generates `final_dataset.csv`.

The resulting descriptors include radius of gyration, rotational autocorrelation time, and statistical descriptors of the dihedral angle distribution.

## Environment and configuration

- [`environment.yml`](./environment.yml): Conda environment used for the single-chain workflow.
- `BIO-SUSHY-tutorials/`: local checkout of the BIO-SUSHY dependency, ignored by Git.
- `mongo.env`: local MongoDB configuration. It contains credentials/configuration and must remain untracked.

Simulation outputs are stored in the `results/` directory.

## Running

Create the local environment:

```bash
conda env create -f environment.yml
conda activate simulation
```

Run one simulation from this directory:

```bash
python simulate_polymer.py --name polyethylene --smiles "[*]CC[*]"
```

Submit simulation jobs on the cluster:

```bash
python create_Rg_jobs.py
```

After the simulations have completed, submit the trajectory analysis jobs:

```bash
python create_rotacf_jobs.py
```

Generate the descriptor dataset after the analysis jobs have completed:

```bash
python make_dataset.py
```

The SLURM templates use the `sim` Conda environment configured on the cluster.