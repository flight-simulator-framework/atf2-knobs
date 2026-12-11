"""Build the local uncoupled transport calibration from the archived MAD-X TWISS table.

Usage: python qmod_reference.py ATF_DR_twiss_file.tws output.json
"""
import hashlib
import json
import re
from pathlib import Path
import numpy as np

PRESETS = {'QM3R.2': (1.19, 4.19), 'QM4R.2': (-4., -1.2),
           'QM5R.2': (-4.5, -1.7), 'QM6R.2': (.55, 3.75), 'QM7R.2': (.53, 3.73)}
FAMILY_TARGETS = {
    'qf1': tuple(f'QF1R.{i}' for i in range(1,29)),
    'qf2': tuple(f'QF2R.{i}' for i in range(1,27)),
    'qm1': tuple(f'QM{i}R.1' for i in range(1,24)),
    'qm2': tuple(f'QM{i}R.2' for i in range(1,24)),
}
BATCH_TARGETS = tuple(n for group in FAMILY_TARGETS.values() for n in group)
REFERENCE = Path(__file__).with_name('reference_rings')/'qmod_xsr_transport.json'


def build_reference(path, *, tbt=False):
    rows=[]
    for line in path.read_text().splitlines():
        if line.startswith('*'):columns=line.split()[1:]
        elif line.lstrip().startswith('"'):
            fields=line.split()
            rows.append({k:fields[columns.index(k)].strip('"') for k in
                         ('NAME','S','L','K1L','ANGLE','BETX','BETY','ALFX','ALFY','MUX','MUY')})
    indices={r['NAME']:i for i,r in enumerate(rows)}
    source=f'MAD-X {path.name} (archived reference optics)'
    result=dict(source=source,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),planes={})
    targets=BATCH_TARGETS
    if tbt:
        targets=[n for n in indices if re.fullmatch(r'(?:QM\d+R\.[12]|QF[12]R\.\d+)',n)]
        bpm_indices=[i for i,r in enumerate(rows) if re.fullmatch(r'MB\d+R',r['NAME'])]
        neighbors={}
        for n in targets:
            i=int(np.searchsorted(bpm_indices,indices[n]))
            neighbors[n]=[rows[bpm_indices[j%len(bpm_indices)]]['NAME'] for j in (i-1,i)]
        result['neighbors']=neighbors
    for axis in ('x','y'):
        b,a,mu=[k+axis.upper() for k in ('BET','ALF','MU')]
        ref=rows[indices['QM3R.2']-1]
        def position(r):
            phase=2*np.pi*(float(r[mu])-float(ref[mu]))
            br,bt=float(ref[b]),float(r[b])
            return np.array([np.sqrt(bt/br)*(np.cos(phase)+float(ref[a])*np.sin(phase)),
                             np.sqrt(bt*br)*np.sin(phase)])
        magnets=[];monitors=[]
        for name in (*targets,'BH1R.27'):
            i=indices[name];r=rows[i];length=float(r['L'])
            if abs(float(r['S'])-float(rows[i-1]['S'])-length)>1.e-5:raise ValueError('Bad entrance for '+name)
            k=float(r['K1L'])/length
            k=k+(float(r['ANGLE'])/length)**2 if axis=='x' else -k
            def sine(s):
                if abs(k)<1.e-14:return s
                root=np.sqrt(abs(k))
                return (np.sin if k>0 else np.sinh)(root*s)/root
            def inside(fraction):
                # Position is continuous through each thin edge. Solve the constant
                # focusing body with its two known endpoint position rows.
                return (sine(length*(1-fraction))*position(rows[i-1])+sine(length*fraction)*position(r))/sine(length)
            if name in targets:
                nodes,weights=np.polynomial.legendre.leggauss(5)
                first,second=inside((nodes[:,None]+1)/2).T
                basis=np.array([first**2,-2*first*second,second**2])@(weights/2)
                br, at = float(ref[b]), float(ref[a])
                reference_beta = basis @ [br, at, (1+at**2)/br]
                magnets.append(dict(name=name,beta_transport=basis.tolist(),reference_beta_m=float(reference_beta)))
            else:
                for label,f in [('SR',.27),('SR2',.9)]:
                    m,n=inside(f);monitors.append(dict(name=label,r11=m,r12_m=n,fraction=f))
        if tbt:
            monitors=[]
            for i in bpm_indices:
                m,n=position(rows[i])
                monitors.append(dict(name=rows[i]['NAME'],r11=m,r12_m=n))
        result['planes'][axis]=dict(schema='dr-sr-beta-1',source=source,bpms=magnets,monitors=monitors)
    return result


if __name__=='__main__':
    import sys
    Path(sys.argv[2]).write_text(json.dumps(build_reference(Path(sys.argv[1]),tbt='--tbt' in sys.argv[3:]),indent=2)+'\n')
