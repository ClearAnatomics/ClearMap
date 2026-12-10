#!/bin/bash

clearmap_egg_path=$1
env_name=$2  # The conda environment ClearMap is installed in: install_gui.sh writes it in the menu entry

#config_folder="$HOME/.clearmap"

log_path=/tmp/clearmap_startup.log

rm "$log_path"
echo 'Starting' >> "$log_path"

if [ -z "$env_name" ]; then
  echo 'No conda environment given: this menu entry comes from an older install, run install_gui.sh again' >> "$log_path"
  exit 1
fi

source "$clearmap_egg_path/conda_init.sh"  # Required to activate conda envs
echo 'Conda initialised' >> "$log_path"

if ! conda env list | awk '{print $1}' | grep -qxF -- "$env_name"; then
  echo "No conda environment named $env_name" >> "$log_path"
  exit 1
fi
conda activate "$env_name"
echo 'Conda Activated' >> "$log_path"

clearmap-ui
echo 'UI started' >> "$log_path"

conda deactivate
echo "Process finished" >> "$log_path"
