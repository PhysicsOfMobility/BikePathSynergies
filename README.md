# BikePathSynergies

This project is designed to compute the importance of individual segments and higher-order interactions between different segments in bike path networks.

## Setup
The setup is written for Linux/macOS systems. For Windows systems, some commands might be slightly different, but the general setup structure stays the same.
You need Python compatible with version 3.12 and Julia compatible with version 1.12 installed.

1. Install julia packages via the julia REPL (in Julia REPL press <kbd>]</kbd>)
   ```julia
   pkg> add DrWatson
   pkg> activate path/to/this/project
   pkg> instantiate
   ```
   This should take 2-3 minutes.
2. Create a Python virtual environment (named venv from here on) and add all packages from the `requirements.txt`.
   ```bash
   python3 -m venv /path/for/venv
   source /path/to/venv/activate
   pip install -r requirements.txt
   ```
   This should take about 1-2 minutes.
   
## Running the Calculations

All commands assume you are in the project folder.
0. If you want to use any other data than present in this project (or see how the data used here was created), please generate it with the same structure as used by the [BikePathNet](https://github.com/PhysicsOfMobility/BikePathNet) package.
1. Run the simulations for the small example network (example)
   ```bash
   julia scripts/example.jl
   ```
   If you want to make use of parallelizing parts of the calculations, specify the number of threads (e.g. 8) available to julia.
   ```bash
   julia --threads 8 scripts/example.jl
   ```
   During the run, logs on the process of the simulation will be displayed in the terminal, as well as saved to the `data/logs` folder. The output files are saved to the `data/output` folder.
3. Figures and other evaluations can now be generated in the Jupyter notebook `result_plots_example.ipynb` in the `notebooks` folder. The Jupyter server should be started from inside the Python venv. The plots will be saved in the `plots` folder.

### DrWatson
You may notice that the julia script starts with the commands:
```julia
using DrWatson
@quickactivate "BikePathSynergies"
```
which auto-activate the project and enable local path handling from [DrWatson](https://juliadynamics.github.io/DrWatson.jl/stable/).

### Software Versions Used
1. Python 3.12.3
2. Julia 1.12.1
3. Python packages and dependencies: See requirements.txt
4. Julia packages and dependencies: See Project.toml

### Reproducibility
To reproduce the results of the paper "Higher-order interactions reveal synergistic backbones of cycling infrastructure networks" by C. Steinacker, H. Wolf, M. Timme, and M. Schröder follow these steps:
1. Run the following scripts located in the `scripts` folder: `example.jl`, `hh.jl` and `ny.jl`. Parallelization is highly recommended.
2. Execute the `bb_prep_hh_ny.ipynb` Jupyter notebook in the `notebooks` folder to generate the back bone comparison networks.
3. Run the following scripts located in the `scripts` folder: `hh_bb.jl` and `ny_bb.jl`. Parallelization is highly recommended.
4. All resulting figures and tables can then be generated with the `result_plots_all.ipynb` Jupyter notebook in the `notebooks` folder

### Simulation Times
For the example network (example) a single calculation of flow and derivatives takes a few seconds on a standard laptop (AMD Ryzen 7 PRO 250 with 32GB RAM).
For Hamburg (hh) the calculation of only the flows takes about 13 hours on a VM with 16 threads (AMD EPYC 7513 with 128GB RAM), the calculation  of flow and derivatives takes about 50 hours on the same VM.
For Manhattan (ny) the calculation of only the flows takes about 1 day on a workstation with 16/32 cores/threads (Intel Xeon w5-3435X with 256GB RAM), the calculation of flows and derivatives takes about 5 days on the same workstation.

## Data Licenses
The demand data is extracted from Kontur population data sets for [Germany](https://data.humdata.org/dataset/kontur-population-germany) and the [USA](https://data.humdata.org/dataset/kontur-population-united-states-of-america), distributed under [Creative Commons Attribution International (CC BY) license](https://creativecommons.org/licenses/by/4.0).
The graphs are heavily based on OpenStreetMap (OSM) data distributed under [Open Data Commons Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1.0/).