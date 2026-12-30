"""Check the public snapshot with Python's standard library."""
import csv, json, hashlib, re
from pathlib import Path
root = Path(__file__).resolve().parents[1]
def check(test, name):
    if not test:
        raise ValueError(name)
def read(name):
    with (root/'results'/name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))
def total(name, field):
    return sum(int(x[field].replace(',', '')) for x in read(name+'.csv'))
for line in (root/'SHA256SUMS').read_text().splitlines():
    digest, name = line.split('  ', 1)
    check(hashlib.sha256((root/name).read_bytes()).hexdigest()==digest, name)
for item in read('index.csv'):
    rows = read(item['File'])
    check(len(rows)==int(item['Rows']) and all(None not in x and None not in x.values() for x in rows),item['File'])
for name, field, n in [('annual_overview','Publications',117449),('annual_assignment','Total_documents',113737),
                       ('annual_assignment','Outlier_documents',33939),('annual_assignment','Assigned_documents',79798),
                       ('clusters','Documents',79798),('S11_topics','Documents',79798)]:
    check(total(name,field)==n,name)
topics = read('S11_topics.csv')
check({x['Topic ID'] for x in topics}=={f'T{i}' for i in range(77)},'topic IDs')
check(sum(x['Review flag']=='Yes' for x in topics)==9,'flags')
for cell in json.loads((root/'notebooks/analysis.ipynb').read_text(encoding='utf8'))['cells']:
    if cell['cell_type']=='code':
        check(not cell['outputs'],'private outputs')
        compile(re.sub('^%.*','',''.join(cell['source']),flags=re.M),cell['id'],'exec')
print('PASS | snapshot integrity, CSV dimensions, counts, topic IDs, flags and Python syntax')
