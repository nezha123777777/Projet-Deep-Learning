import json
from pathlib import Path

path = Path('main.ipynb')
nb = json.loads(path.read_text(encoding='utf-8'))
changed = False
for cell in nb['cells']:
    if cell.get('cell_type') != 'code':
        continue
    source = ''.join(cell.get('source', []))
    if 'sns.heatmap(corr_matrix, annot=True' in source:
        new_source = source.replace(
            "# Heatmap\nplt.figure(figsize=(12, 8))\nsns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=\".2f\", linewidths=0.5)\nplt.title('Heatmap de Corrélation')\nplt.show()",
            "# Heatmap\nplt.figure(figsize=(14, 10))\nsns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=\".2f\", linewidths=0.5)\nplt.title('Heatmap de Corrélation')\nplt.tight_layout()\nplt.show()"
        )
        if new_source != source:
            cell['source'] = [new_source]
            changed = True
            break

if changed:
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding='utf-8')
    print('Notebook heatmap updated')
else:
    print('No matching heatmap cell found')
