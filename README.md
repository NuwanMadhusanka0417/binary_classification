# gvfa

conformalprediction.pdf - description of conformal prediction and where hyper-parameter optimization sits. 

GVFApytoncode.zip - python code for the 3 versions of GVFA and environment.yml file for building the conda repo. 

3 dataset files with defined training and test sets

HTSFP10.tar.gz 

mscnew.tar.gz 

tox21.data.tar.gz 

Some include prc-files (xxx.prc) which shows the syntax for the python codes when running and experiment. 

src.tar.gz - src-folder with util programs (including your utils Nuwan): 

folder structure: 

optimization/ 

python files 

optimization/src (folder with src programs) 

python -m pip install numpy==1.24.4 pandas==2.0.3 scipy scikit-learn==1.3.2 xgboost==2.1.4 optuna==3.6.1 rdkit==2024.3.2 networkx==2.8.8 deepchem torch-geometric==2.6.1 matplotlib torch==2.4.1 --extra-index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)

python run_local.py --groups ED tox21 HTSFP10 --only-known --tune-trials 50 --features concat --node-features 18 --balance 0 --dims 100 500 1000 --workers 8 --n-jobs 1 --keep-going



cd /scratch/jq77/nk8155/Binary_classification/binary_classification
module load python3/3.8.5
. /scratch/jq77/nk8155/env2/bin/activate