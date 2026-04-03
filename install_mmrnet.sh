
# This is a known good way to install without conda -- depending on your setup you might have to go ==2.0.1
python -m pip install numpy<2
python -m pip install torch==2.0.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu117
python -m pip install toml optuna pytorch-lightning==2.0.0
python -m pip install torch_geometric 
python -m pip install opencv-python
python -m pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.0.0+cu117.html
# The above steps will force a Nympy>=2 install bc of opencv, but for running milipoint you'll need <2 anyway
python -m pip install numpy<2
