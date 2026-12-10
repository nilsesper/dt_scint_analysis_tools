# dt_scint_analysis_tools
Standalone python code to analyze DT chamber testpulse and cosmics data recorded triggerless with Phase-2 electronics
(OBDT phi and theta boards, slow control and timing box / HTG-940 box, .txt dumpfile format).  
Developed for [Nils' Master's thesis](https://github.com/nilsesper/masters-thesis), extended during [Justus' Bachelor's thesis](https://github.com/JustusT04/Bachelorarbeit), and now merged by Nils with the help of AI tools.  
Integrates the CMS DT MB1 chamber geometry with a simplified triggerless track reconstruction algorithm.  
(The SiPM scintillator analysis and combination of DT tracks and scintillator hits, which was used in Nils' Master's thesis is not part of the current version repository, and may be added in the future.)  

## Workflow

## Setup

- miniconda environment: `conda_env.yml` (`update_conda_env.sh`, `export_conda_env.sh`)
- `source env.sh` activates the environment and puts the repository on the `PYTHONPATH` (or `export PYTHONPATH=$PWD` in the repository directory)

## Structure


