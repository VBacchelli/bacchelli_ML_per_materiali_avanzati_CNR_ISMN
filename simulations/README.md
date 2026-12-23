This folder contains workflows to build and run molecular dynamics simulations of polymer systems.

The workflows are grouped by system type:

- `single_chain/`: workflows for building, simulating, and analysing individual polymer chains.
- `bulk/`: workflows for bulk simulations.

More detailed file-by-file descriptions are available in the workflow documentation:

- [`single_chain/README.md`](./single_chain/README.md)
- [`bulk/README.md`](./bulk/README.md)

The workflows were built for running on CNR's Ariadne cluster and are intentionally kept close to their original cluster layout. The scripts use their respective directories as working directories and refer to local files such as `mongo.env`, the `.sbatch` templates, and `results/`.

The workflows are based on tools developed within the [BIO-SUSHY project](https://github.com/daimoners/BIO-SUSHY-tutorials) (CNR Daimon team) for polymer construction, force-field generation, and simulation setup.

These scripts are used to obtain chain-level and bulk properties, which are then collected as molecular descriptors for predictive models of polymer properties.

## Environment

The scripts are intended to be run on Linux or WSL2. This avoids file-locking issues that can occur on native Windows systems when handling temporary files during the simulation workflow.