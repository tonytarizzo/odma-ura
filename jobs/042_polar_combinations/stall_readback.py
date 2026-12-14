"""Post-hoc native-round attribution for the largest observed crossed-receiver disagreements."""
from collections import Counter
import copy
import numpy as np

from frames import OUT,frame,write
from framework.polar_conditional_serial import native as conditional
from framework.polar_held_interference import native as held
from framework.polar_serial_repair import native as serial
from framework.polar_repetition_scl import RepetitionPolarCode
from framework.polar_tractable import PolarScenario


if __name__=='__main__':
    results={}
    for seed,db in ((984022,.5),(989224,.25),(989322,.25)):
        original,labels,_=frame(seed,db);m=copy.copy(original.model);code=m.code
        m.code=RepetitionPolarCode(code.payload_bits,code.n,code.crc_bits,128)
        s=PolarScenario(m,original.y,original.k,original.noise_var);by={}
        for name,fn in [('held',held),('serial',serial),('conditional',conditional)]:
            a,meta=fn(s);rounds=[]
            for step,added in enumerate(meta['rounds']):
                ids=[w for w,i in a.items() if i==step];assert len(ids)==added
                rounds.append([added,len(set(ids)-set(labels))])
            by[name]=dict(rounds=rounds,calls=meta['calls'],final_true=len(set(a)&set(labels)),final_false=len(set(a)-set(labels)))
        results[seed]=by;print(seed,by,flush=True)
    write(OUT/'stall_readback.json',results)
