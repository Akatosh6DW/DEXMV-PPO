"""Replay frozen GPU reset functions independently of new held-out outcomes."""
import argparse
import json
from pathlib import Path
from hashlib import sha256

import jax
import jax.numpy as jnp
import numpy as np
from orca_cylinder_s02_env import OrcaCylinderS02Grasp
from orca_s07_env import OrcaS07Grasp
from orca_s08_env import OrcaS08Grasp

repo = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
out = parser.parse_args().output
out.mkdir(exist_ok=True, parents=True)
jax.config.update('jax_pmap_shmap_merge', False)
jax.config.update('jax_default_matmul_precision', 'highest')
if jax.default_backend() != 'gpu':
    raise RuntimeError('Frozen GPU resets require the GPU backend')
def digest(path):
    return sha256(path.read_bytes()).hexdigest()

for task in ('cylinder_s02', 'S07', 'S08'):
    arch = repo / ('artifacts/orca_cylinder_s02' if task == 'cylinder_s02' else 'artifacts/orca_benchmark_suite/'+task)
    spec = json.loads((arch/'protocol.json').read_bytes())
    bench = spec['benchmark_names'] if task == 'cylinder_s02' else spec['benchmarks']
    dst = out / task
    dst.mkdir(exist_ok=True)
    manifest = {}
    for bmark in bench:
        cfg_path = arch/'eval'/bmark/('ppo_s1001' if task == 'cylinder_s02' else 'reference')/'run_config.json'
        cfg = json.loads(cfg_path.read_bytes())
        model, ref = Path(cfg['model']), Path(cfg['reference'])
        assert digest(model)==cfg['model_sha256'] and digest(ref)==cfg['reference_sha256']
        source = {k:v for k,v in cfg['source_sha256'].items() if k.endswith('_env.py') or k=='orca_native_physics.py'}
        for name, wanted in source.items():
            assert digest(repo/'scripts'/name) == wanted, name
        if task == 'cylinder_s02':
            raw = arch/'inputs/unrefined.npz'
            assert digest(raw) == cfg['raw_reference_sha256']
            env = OrcaCylinderS02Grasp(model,'pure',ref,benchmark=bmark,variant='video',raw_reference=raw,
                                       audit=True,residual_gain=1.)
        else:
            cls = OrcaS07Grasp if task=='S07' else OrcaS08Grasp
            env = cls(model,'pure',ref,benchmark=bmark,residual_bound=.08,residual_gain=1.,
                      pad_shaping=cfg['pad_shaping'],height_weight=cfg['height_weight'])
        ids = np.arange(cfg['eval_start'],cfg['eval_start']+cfg['eval_count'])
        def batch(seeds):
            return jax.vmap(lambda key: env.reset(key).data.qpos)(jax.vmap(jax.random.PRNGKey)(seeds))
        qpos = np.asarray(jax.jit(batch)(jnp.asarray(ids,jnp.int32)))
        assert qpos.shape == (len(ids),24) and np.isfinite(qpos).all()
        path = dst/(bmark+'.npz')
        if path.exists():
            with np.load(path) as saved:
                np.testing.assert_array_equal(saved['qpos'],qpos)
                np.testing.assert_array_equal(saved['seeds'],ids)
        else:
            np.savez_compressed(path,qpos=qpos,seeds=ids)
        manifest[bmark] = dict(seeds=[int(ids[0]),int(ids[-1])],n=len(ids),sha256=digest(path),
                               historical_config=str(cfg_path.relative_to(repo)),config_sha256=digest(cfg_path),
                               physics_sources=source)
        print(task,bmark,len(ids),flush=True)
    (dst/'receipt.json').write_text(json.dumps(dict(kind='new GPU reset reproduction',panels=manifest),indent=2)+'\n')
