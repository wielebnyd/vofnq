@echo off
rem Runs the validation and GPU scaling experiments. Log: experiments\results_gpu\run.log
cd /d "%~dp0.."
if not exist experiments\results_gpu mkdir experiments\results_gpu
set LOG=experiments\results_gpu\run.log
echo ==== %DATE% %TIME% > "%LOG%"
call .venv\Scripts\activate.bat
echo ---- mc_validation trap (cuda) >> "%LOG%"
python experiments\mc_validation.py --shape trap --device cuda --out experiments\results_gpu >> "%LOG%" 2>&1
echo ---- mc_validation tri (cuda) >> "%LOG%"
python experiments\mc_validation.py --shape tri --device cuda --out experiments\results_gpu >> "%LOG%" 2>&1
echo ---- gpu_scaling >> "%LOG%"
python experiments\gpu_scaling.py --out experiments\results_gpu >> "%LOG%" 2>&1
echo ==== DONE >> "%LOG%"
