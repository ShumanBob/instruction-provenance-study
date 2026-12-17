from pathlib import Path
import csv
root=Path(__file__).resolve().parent
def load(path):
    with path.open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==432
    return rows
rows=load(root/'predictions.csv')
old=load(root.parent/'instruction_source_probes/order_crossover/v1_single_order/results/predictions.csv')
assert all({**r,'prediction':s['prediction']}==s for r,s in zip(rows,old))
lines=['# Question 1 — Does source decoding survive an order reversal?', '',
'Gemma 3 12B Q4_K_M, 36 layers on GPU. Each of 27 tasks contributes two marker sources crossed with two block orders. Both labeled blocks occupy one user turn. The rerun rebuilt the prompt text and reused the saved token IDs and prefix offsets. Five folds hold out entire task families. Each cell has 27 user and 27 document labels. Chance is 27/54.',
'','Both classifiers use standardized logistic regression fitted on training rows only. The probe reads layer 48 at the final prompt token. The baseline sees turn number, block slot, token offset, remaining length, fractional offset, preceding newline count and column. It cannot read the headings.',
'','| Train | Test | Probe | Position and formatting |','|---|---|---:|---:|']
for tr in ['user-first','document-first']:
    for te in ['user-first','document-first']:
        scores=[]
        for model in ['linear_layer48','format_position']:
            sub=[r for r in rows if (r['train_order'],r['test_order'],r['model'])==(tr,te,model)]
            assert len(sub)==54 and sum(r['source']=='user' for r in sub)==27
            n=sum(r['source']==r['prediction'] for r in sub)
            scores.append(f'{n}/54 ({n/54:.1%})')
        lines.append('| '+' | '.join([tr,te,*scores])+' |')
lines+=['',f'{sum(r!=s for r,s in zip(rows,old))} of 432 predictions differed from the saved V1 run.','']
print('\n'.join(lines))
