import json
from pathlib import Path
path = Path('main.ipynb')
nb = json.loads(path.read_text(encoding='utf-8'))
for idx, cell in enumerate(nb['cells']):
    if cell.get('cell_type') != 'code':
        continue
    source = ''.join(cell.get('source', []))
    if 'sns.heatmap' in source:
        print('CELL', idx)
        print(source)
        print('---repr---')
        print(repr(source))
        break
else:
    print('No heatmap cell found')
