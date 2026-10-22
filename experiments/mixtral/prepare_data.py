import hashlib
import json
from pathlib import Path
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
repo='mistralai/Mixtral-8x7B-v0.1';revision='fc7ac94680e38d7348cfa806e51218e6273104b0'
tok=AutoTokenizer.from_pretrained(repo,revision=revision)
data=load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='test')
text='\n\n'.join(row['text'] for row in data if row['text'].strip())
tokens=tok.encode(text,add_special_tokens=False)
out=Path('experiments/results/mixtral')
(out/'input-tokens.json').write_text(json.dumps(dict(dataset='Salesforce/wikitext',config='wikitext-2-raw-v1',split='test',text_sha256=hashlib.sha256(text.encode()).hexdigest(),dataset_fingerprint=data._fingerprint,tokenizer_revision=revision,tokens=tokens)))
(out/'prompts.json').write_text(json.dumps(['The capital of France is','The purpose of a scientific experiment is','In computer science, a mixture of experts model','The solar system contains'],indent=2)+'\n')
print(f'Saved {len(tokens)} actual WikiText test tokens.',flush=True)
