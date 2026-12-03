import numpy as np, glob, collections
R = collections.defaultdict(list)
for f in sorted(glob.glob('results/dev_*/*.npz')):
    tag = f.split('/')[1]; ds = f.split('/')[2].split('_')[0]; d = np.load(f)
    R[(ds, tag)].append(100 * float((d['P'].argmax(1) == d['y']).mean()))
for k in sorted(R):
    print(k, len(R[k]), round(np.mean(R[k]), 2), [round(x, 1) for x in R[k]])
