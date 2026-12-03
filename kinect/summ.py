"""mean +- std accuracy per (tag, dataset, model) from results/<tag>/*.npz"""
import glob, os, sys, collections, numpy as np
R = collections.defaultdict(list)
for f in sorted(glob.glob('results/*/*.npz')):
    tag = f.split('/')[1]; d, m, run = os.path.basename(f)[:-4].split('_')
    z = np.load(f); R[(tag, d, m)].append(100 * float((z['P'].argmax(1) == z['y']).mean()))
for k in sorted(R):
    if len(sys.argv) > 1 and not any(a in k[0] for a in sys.argv[1:]):
        continue
    v = np.array(R[k]); print(f'{k[0]:12s} {k[1]:9s} {k[2]:12s} n={len(v)}  {v.mean():6.2f} +- {v.std():5.2f}')
