"""Fix the challenged word, pattern, variance and list width; intervene on restoration only."""

import argparse
from collections import Counter
import json
from pathlib import Path

from bank_challenge import BASE, SEEDS, PolarCode, CountBank, digest, geometry, input_snapshot, make_frame, score, support_completion


def run(source,out):
    records, changed, rawtotal, signedtotal=[],0,Counter(),Counter()
    for seed in SEEDS:
        name=f'frame_{seed}.json'
        saved=json.loads((source/name).read_bytes())
        signedtotal.update(saved['signed'])
        if not saved['eligible']:
            rawtotal.update(saved['signed'])
            continue
        base=json.loads((BASE/'count_growth/main'/name).read_bytes())
        original=base['arms']['count_growth']
        mag=json.loads((BASE/'algebra/folded_terminal/main'/name).read_bytes())['arms']['magnitude']['trace']
        model,_=geometry(seed)
        scenario,labels=make_frame(model,seed,0)
        assert labels==base['labels'] and input_snapshot(scenario)==base['input_snapshot']
        fit=Counter(dict(mag['cancellation']))
        bank=CountBank(scenario,set(original['bank']).union(mag['query_ids']))
        initial=set(bank.words)
        res=scenario.y-bank.matrix@bank.vector(fit)
        q=saved['queries']['signed']
        w,p=q['word'],q['pattern']
        assert w in fit and p==model.split(w)[0]
        local=res[model.positions[p]]
        v=scenario.noise_var+(scenario.k-fit.total())/model.n
        code=PolarCode(model.b,model.code.n,model.code.crc_bits,4096)
        lists=[]
        for z in (local+model.symbols(w)[1],local):
            payloads,_=code.decode_list(2*model.amplitudes[p]*z/v)
            lists.append([model.word(p,row) for row in payloads])
        corrected,bare=lists
        assert corrected==q['query_ids']
        fresh,_=bank.extend(bare)
        action,info=bank.refit(fit) if fresh else (fit,None)
        assert info is None or info['converged']
        final,_=support_completion(scenario,action,bank.words)
        truth=Counter(labels)
        raw=score(final,bank.words,truth)
        rawtotal.update(raw)
        changed+=(bare!=corrected)
        ct,bt=[sorted(set(items).difference(initial).intersection(truth)) for items in (corrected,bare)]
        records.append(dict(seed=seed,restored_new_true=ct,raw_new_true=bt,restored=corrected,raw=bare,
                            restored_counts=saved['signed'],raw_counts=raw))
    result=dict(records=records,restored_totals=signedtotal,raw_totals=rawtotal,changed_lists=changed,
                eligible=len(records),source_sha256=digest(Path(__file__)))
    with out.open('x') as f: json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='records'}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path); parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    run(args.source,args.out)
