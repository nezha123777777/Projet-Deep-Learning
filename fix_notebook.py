import json
from pathlib import Path
path = Path('main.ipynb')
nb = json.loads(path.read_text(encoding='utf-8'))
changed = False
for cell in nb['cells']:
    if cell.get('cell_type') != 'code':
        continue
    source = ''.join(cell.get('source', []))
    if 'print("\n--- Évaluation du Modèle ---")' in source:
        continue
    if '--- Évaluation du Modèle ---' in source and 'print("' in source:
        # Find and fix broken print statement across lines
        fixed = source.replace('print("\n--- Évaluation du Modèle ---")', 'print("\\n--- Évaluation du Modèle ---")')
        if fixed != source:
            cell['source'] = [fixed]
            changed = True
        else:
            # Also repair if split on actual newline
            broken = 'print("\n--- Évaluation du Modèle ---")'
            if broken in source:
                cell['source'] = [source.replace(broken, 'print("\\n--- Évaluation du Modèle ---")')]
                changed = True

if changed:
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding='utf-8')
    print('Notebook fixed')
else:
    print('No changes made')
