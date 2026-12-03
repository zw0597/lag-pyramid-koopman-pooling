"""Build msr.pkl / florence.pkl / utk.pkl from the public Vemulapalli et al. (CVPR 2014) release
(CV_Action_Recognition_2015/data/*/skeletal_data.mat, raw 'original_skeletal_data', y axis vertical)."""
import os, pickle, numpy as np, scipy.io as sio
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'raw', 'CV_Action_Recognition_2015-master', 'data')
os.makedirs('data', exist_ok=True)
for name, ds in [('msr', 'MSRAction3D'), ('florence', 'Florence3D'), ('utk', 'UTKinect')]:
    bm = sio.loadmat(f'{R}/{ds}/body_model.mat', squeeze_me=True, struct_as_record=False)['body_model']
    body = dict(n_joints=int(bm.n_joints), hip=int(bm.hip_center_index) - 1, lhip=int(bm.left_hip_index) - 1,
                rhip=int(bm.right_hip_index) - 1, bones=(np.asarray(bm.bones) - 1).tolist())
    names = [str(s) for s in sio.loadmat(f'{R}/{ds}/action_names.mat', squeeze_me=True)['action_names']]
    m = sio.loadmat(f'{R}/{ds}/skeletal_data.mat', squeeze_me=True, struct_as_record=False)
    sk = m['skeletal_data']; X, y, sub = [], [], []
    if name == 'florence':
        for s in sk:
            X.append(np.asarray(s.original_skeletal_data, np.float32).transpose(2, 1, 0)); y.append(int(s.action) - 1); sub.append(int(s.subject))
    else:
        val = m['skeletal_data_validity']
        for idx in np.ndindex(*sk.shape):              # (action, subject, instance)
            if not val[idx]:
                continue
            s = sk[idx]
            X.append(np.asarray(s.original_skeletal_data, np.float32).transpose(2, 1, 0)); y.append(idx[0]); sub.append(idx[1] + 1)
    # the release is z-up (head z>0, feet z<0); the pipeline (normalize_skeleton, augment) assumes y-up.
    # Proper rotation (x, y, z) -> (x, z, -y), det = +1.
    X = [np.stack([x[..., 0], x[..., 2], -x[..., 1]], -1).astype(np.float32) for x in X]
    L = [len(x) for x in X]
    print(name, len(X), 'classes', len(set(y)), 'len', min(L), int(np.median(L)), max(L), 'J', X[0].shape[1])
    pickle.dump(dict(X=X, y=y, subject=sub, body=body, names=names), open(f'data/{name}.pkl', 'wb'))
