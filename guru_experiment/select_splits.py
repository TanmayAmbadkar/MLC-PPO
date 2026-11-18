"""Reconstruct the recorded filtered GURU splits after running prepare.py."""
import json
from pathlib import Path
root=Path('runs/guru_1p5b/prepared')
ids=json.loads(Path('guru_experiment/split_ids.json').read_text())
for split in ('train','validation','test'):
 rows=[json.loads(line) for line in (root/f'{split}.jsonl').open()]
 name='train_noscience' if split=='train' else f'{split}_4k'
 allowed=set(ids[name]); selected=[row for row in rows if row['id'] in allowed]
 if {row['id'] for row in selected}!=allowed:
  raise ValueError(f'{name}: prepared data do not match recorded IDs')
 target=Path('runs/guru_4b/train_noscience.jsonl') if split=='train' else root/f'{split}_4k.jsonl'
 target.parent.mkdir(parents=True,exist_ok=True)
 target.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in selected))
 print(name,len(selected),target)
