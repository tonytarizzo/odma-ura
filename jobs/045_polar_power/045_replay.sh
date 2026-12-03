#!/bin/bash
#PBS -N ura045_replay
#PBS -l walltime=12:00:00
#PBS -l select=1:ncpus=1:mem=12gb
#PBS -j oe
source "${PBS_O_WORKDIR:?Submit from the repository root}/jobs/045_polar_power/045_power.sh" replay
