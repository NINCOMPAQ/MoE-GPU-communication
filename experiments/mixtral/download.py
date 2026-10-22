import json
from pathlib import Path
from huggingface_hub import HfApi,snapshot_download
repo='mistralai/Mixtral-8x7B-v0.1'
revision='fc7ac94680e38d7348cfa806e51218e6273104b0'
info=HfApi().model_info(repo,revision=revision)
assert info.sha==revision
out=Path('experiments/results/mixtral');out.mkdir(exist_ok=True)
(out/'checkpoint.json').write_text(json.dumps(dict(repo_id=repo,revision=revision,status='downloading'),indent=2)+'\n')
print('Pinned revision:',revision,flush=True)
path=snapshot_download(repo,revision=revision,allow_patterns=['*.json','*.safetensors','tokenizer.model','README.md'],max_workers=4)
(out/'checkpoint.json').write_text(json.dumps(dict(repo_id=repo,revision=revision,path=path,status='downloaded'),indent=2)+'\n')
print('Downloaded checkpoint:',path,flush=True)
