import pickle, numpy as np, scipy.io as sio
import os
HERE = os.path.dirname(os.path.abspath(__file__))
SPL = os.path.join(HERE, '..', 'data', 'raw', 'CV_Action_Recognition_2015-master', 'data', '{}', 'tr_te_splits.mat')


def load(name, dev=False):
    """returns X(list of (T,J,3)), y, subject, body, names, runs[(tag, seed, train_mask)]"""
    if name == 'utk':   # Vemulapalli segments at their native (~15 fps) rate; the earlier ::2 subsampling is dropped
        d = pickle.load(open(os.path.join(HERE, 'data/utk.pkl'), 'rb'))
        X, y, sub = d['X'], np.asarray(d['y']), np.asarray(d['subject'])
        t = sio.loadmat(SPL.format('UTKinect'), squeeze_me=True)
        runs = [(f'split{k}', k, np.isin(sub, t['tr_subjects'][k])) for k in (range(5, 10) if dev else range(5))]
        return X, y, sub, d['body'], d['names'], runs
    d = pickle.load(open(os.path.join(HERE, f'data/{name}.pkl'), 'rb'))
    X, y, sub = d['X'], np.asarray(d['y']), np.asarray(d['subject'])
    if name == 'msr':
        runs = [(f'seed{s}', s, np.isin(sub, [1, 3, 5, 7, 9])) for s in (0, 1, 2)]
        if dev:   # inner validation inside the training subjects: train 1,3,5 / validate 7,9
            keep = np.isin(sub, [1, 3, 5, 7, 9])
            X = [x for x, k in zip(X, keep) if k]; y, sub = y[keep], sub[keep]
            runs = [(f'seed{s}', s, np.isin(sub, [1, 3, 5])) for s in (0, 1, 2, 3, 4)]
    else:
        t = sio.loadmat(SPL.format('Florence3D'), squeeze_me=True)
        runs = [(f'split{k}', k, np.isin(sub, t['tr_subjects'][k])) for k in (range(5, 10) if dev else range(5))]
    return X, y, sub, d['body'], d['names'], runs
