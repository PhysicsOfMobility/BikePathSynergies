# BikePathSynergies

This project is designed to compute the importance of individual segments and higher-order interactions between different segments in bike path networks.

## Setup
The setup is written for Linux/macOS systems. For Windows systems some commands might be slightly different, but the general setup structure stays the same.
You need Python compatible to version 3.12 and Julia compatible to version 1.10 installed.

0. You need the [BikePathNet](https://github.com/PhysicsOfMobility/BikePathNet) package in the same parent folder as this package.
1. Install julia packages via the julia REPL (in Julia REPL press <kbd>]</kbd>)
   ```julia
   pkg> add DrWatson
   pkg> activate path/to/this/project
   pkg> instantiate
   ```
2. Create a Python virtual environment (named venv from here on) and add all packages from the `requirements.txt`.
   ```bash
   python3 -m venv /path/for/venv
   source /path/to/venv/activate
   pip install -r requirements.txt
   ```
   
## Running the calculations

All commands assume you are in the project folder.
0. If you want to use any other data than present in this project (or see how the data used here was created), please generate it with the [BikePathNet](https://github.com/PhysicsOfMobility/BikePathNet) package and then copy it to the input folder in the data directory.
1. Run the simulations for the small example network (example), Hamburg (hh) and Manhattan (ny)
   ```bash
   julia scripts/example.jl
   julia scripts/hh.jl
   julia scripts/ny.jl
   ```
   If you want to make use of parallelizing parts of the calculations, specify the number of threads (e.g. 8) available to julia.
   ```bash
   julia --threads 8 scripts/hh.jl
   ```
   The calculations for Hamburg and Manhattan can take several hours and benefit from multithreading.
3. Figures and other evaluation can now be generated in the Jupyter notebook `plots_and_evaluation.ipynb` in the `notebooks` folder. The Jupyter server should be started from inside the python vev. The plots will be saved in the `plots` folder.

The notebooks for Copenhagen cannot be executed as most of the data is not publicly accessible. 

### DrWatson
You may notice that the julia script start with the commands:
```julia
using DrWatson
@quickactivate "BikePathSynergies"
```
which auto-activate the project and enable local path handling from [DrWatson](https://juliadynamics.github.io/DrWatson.jl/stable/).


### Software Versions Used
1. Python 3.12.3
2. Julia 1.12.1
3. Python packages and dependencies: See requirements.txt
4. Julia packages and dependencies: See Mainfest.toml


## Data Licenses
The demand data is extracted from Kontur population data sets for [Germany](https://data.humdata.org/dataset/kontur-population-germany) and the [USA](https://data.humdata.org/dataset/kontur-population-united-states-of-america), distributed under [Creative Commons Attribution International (CC BY) license](https://creativecommons.org/licenses/by/4.0).
The graphs are heavily based on OpenStreetMap (OSM) data distributed under [Open Data Commons Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1.0/).