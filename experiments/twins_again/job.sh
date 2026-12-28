# The job on the rented card (image pytorch/pytorch:2.10.0-cuda12.6-cudnn9-runtime, one H100). Fetches the model, tries every stage small, writes the log, trains three times, packs what goes home.
# A second start goes on with the first training that is not finished. Whatever breaks, the finished trainings are packed. in/life: seconds after which the machine is deleted, counted from the moment at which it was ready.
# run.py, net.py, pack.py and topics.txt are those of ../twins, unchanged
set -e
export PIP_BREAK_SYSTEM_PACKAGES=1
cd /workspace/in
grep -qxE '[0-9]{4,5}' life || { echo "in/life is missing or is not a whole number of seconds"; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
pip install -q --root-user-action=ignore transformers==5.2.0 huggingface_hub==1.33.0 accelerate==1.16.0 safetensors==0.8.0 tokenizers==0.22.2
pip freeze > /workspace/out/versions.txt
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_capability()); assert torch.__version__.startswith('2.10') and torch.cuda.get_device_capability()[0] >= 9"
date -u
python - <<'E'
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3-30B-A3B-Instruct-2507", revision="0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe", local_dir="/workspace/model", allow_patterns=["*.safetensors", "*.json", "*.txt"], max_workers=8)
E
date -u
if [ ! -f /workspace/out/tried ]; then rm -rf /workspace/smoke; python run.py smoke.json /workspace/smoke; touch /workspace/out/tried; fi
date -u
left=$(( $(stat -c %Y /workspace/out/ready) + $(cat life) - 480 - $(date +%s) ))          # 8 minutes before the end the training is stopped and what is finished is packed
[ $left -gt 60 ] || left=60
echo "seconds for the trainings: $left"
timeout --signal=INT --kill-after=60 $left python run.py settings.json /workspace/runs || bad=1
date -u
python pack.py /workspace/runs /workspace/out
date -u
exit ${bad:-0}
