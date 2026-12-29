"""Summary of the Transformer optimizer sweep (tune_tf.sh) -> analysis/tf_tune.json.
Validation accuracy is measured on 4 held-out training subjects (seed 0); the test set is used once per run."""
import glob, json, os
H = os.path.dirname(os.path.abspath(__file__))
out = {}
for f in sorted(glob.glob(os.path.join(H, 'runs', 'spatial', 'ntu60_xsub_j_*_tk1_s1_adamw_*', 'final.json'))):
    j = json.load(open(f)); a = j['args']
    ep, v = max(j['vhist'], key=lambda t: t[1]) if j['vhist'] else (None, None)   # vhist entries are (epoch, val_acc)
    out[os.path.basename(os.path.dirname(f))] = dict(head=a['head'], scope=a['opt_scope'], lr=a['lr'], wd=a['wd'],
                                                     val_acc=100 * v if v is not None else None, val_epoch=ep,
                                                     test_acc_at_selected_epoch=100 * j['final'], hours=j['hours'])
    print(f"{a['head']:4s} {a['opt_scope']:4s} lr {a['lr']:<6g} val {100 * v:5.2f} (ep {ep})  test {100 * j['final']:5.2f}")
os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'analysis'), exist_ok=True)
json.dump(out, open(os.path.join(H, 'analysis', 'tf_tune.json'), 'w'), indent=1)
