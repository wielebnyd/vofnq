@echo off
rem GPU scaling only. Log: experiments\results_gpu\scaling.log
cd /d "%~dp0.."
if not exist experiments\results_gpu mkdir experiments\results_gpu
call .venv\Scripts\activate.bat
python experiments\gpu_scaling.py --out experiments\results_gpu > experiments\results_gpu\scaling.log 2>&1
echo ==== DONE >> experiments\results_gpu\scaling.log
