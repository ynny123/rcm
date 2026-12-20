#!/usr/bin/env python3
"""Single-node Wan2.1-T2V-1.3B sCM distillation and VBench in NVlabs/rcm.

python run_wan1p3.py ./datasets --gpus 1 --stage train  (weights in rcm_ckpt beside this script)
python run_wan1p3.py TEACHER DATA [EVAL_DIR] --gpus 8 [--stage train|all|eval|sample|score]
See WAN1P3.md. Derived from NVlabs/rcm (Apache-2.0), in particular
rcm/models/t2v_model_distill_rcm.py, revision ed3cb14.
"""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tarfile
import time
from datetime import timedelta

ROOT = Path(__file__).resolve().parent
SUITE = ROOT / "evaluation/vbench_text2video"
FRAMES = 20
LOG_MEAN = -0.8 + math.log(FRAMES) / 2
LOG_STD = 1.6
DIMS = ("subject_consistency background_consistency temporal_flickering "
        "motion_smoothness dynamic_degree aesthetic_quality imaging_quality "
        "object_class multiple_objects human_action color spatial_relationship "
        "scene appearance_style overall_consistency temporal_style").split()


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", metavar="PATH",
                   help="DATA or TEACHER DATA [EVAL_DIR]. DATA is a shard directory or one .tar file.")
    p.add_argument("--gpus", type=int, metavar="N",
                   help="单节点使用的 GPU 数量，例如 --gpus 1 或 --gpus 8。旧版位置参数仍可用。")
    p.add_argument("--stage", choices=("all", "train", "eval", "sample", "score"), default="all",
                   help="all = train and run VBench. eval = sample and score existing EMA")
    p.add_argument("--out", type=Path, default=Path("outputs/wan1p3_scm"), help="run directory")
    p.add_argument("--steps", type=int, default=20000, help="total student updates including warmup (Fig. 9)")
    p.add_argument("--global-batch", type=int, default=256, help="microbatch 1, automatic accumulation")
    p.add_argument("--warmup", type=int, default=1000, help="tangent warmup updates")
    p.add_argument("--time-weight", choices=("original", "cos", "fm"), default="original",
                   help="outer sCM multiplier only. Linearized target after warmup: "
                        "cos(t) in angle time, or 2*(1-u) in native FM coordinates")
    p.add_argument("--lr", type=float, default=2e-6, help="constant AdamW LR")
    p.add_argument("--cfg", type=float, default=5., help="teacher guidance")
    p.add_argument("--seed", type=int, default=42, help="training seed")
    p.add_argument("--save-every", type=int, default=500, help="refresh latest.pt atomically")
    p.add_argument("--resume", action="store_true",
                   help="从 --out 下的 latest.pt 续训，--steps 为目标总步数。加 --check 可先检查断点。")
    p.add_argument("--vae", type=Path, help="override VAE checkpoint")
    p.add_argument("--negative", type=Path, help="override negative prompt embedding")
    p.add_argument("--t5", type=Path, help="override umT5 checkpoint")
    p.add_argument("--prompts", type=Path, help="override VBench prompts.json")
    p.add_argument("--ema", type=Path, help="standalone EMA weights for eval or sample")
    p.add_argument("--sigma-max", type=float, default=1600., help="VBench initial noise ratio (Table 4)")
    p.add_argument("--vbench-cache", type=Path, help="directory containing VBench metric weights")
    p.add_argument("--check", action="store_true", help="check paths, batch arithmetic and first data pair, no training")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_intermixed_args(argv)
    paths = vars(a).pop("inputs")
    # Legacy syntax: DATA N or TEACHER DATA N [EVAL_DIR].
    if a.gpus is None:
        try:
            a.gpus = int(paths.pop(1 if len(paths) == 2 else 2))
        except (IndexError, ValueError):
            p.error("请用 --gpus 指定单节点 GPU 数量，例如 ./datasets --gpus 1")
    elif len(paths) > 3 or (len(paths) > 1 and paths[-1].lstrip("+-").isdigit()):
        p.error("已指定 --gpus，请删除旧写法中的卡数，例如 ./datasets --gpus 1")
    if a.gpus < 1:
        p.error("--gpus 必须是正整数")
    if len(paths) not in (1, 2, 3):
        p.error("expected DATA or TEACHER DATA [EVAL_DIR]")
    a.teacher = Path(paths[0]) if len(paths) > 1 else None
    a.data = Path(paths[1] if len(paths) > 1 else paths[0])
    a.assets = Path(paths[2]) if len(paths) == 3 else None
    for k, v in vars(a).items():
        if isinstance(v, Path):
            setattr(a, k, v.expanduser().resolve())
    if min(a.steps, a.save_every) < 1 or a.warmup < 0 or a.lr <= 0 or a.sigma_max <= 0 or a.cfg < 1:
        p.error("invalid steps, save interval, warmup, learning rate, sigma or CFG")
    if a.resume and a.stage not in ("train", "all"):
        p.error("--resume requires --stage train or all")
    if a.stage in ("train", "all"):
        if a.global_batch < 1 or a.global_batch % a.gpus:
            p.error("--global-batch must be a positive multiple of --gpus")
        if a.ema:
            p.error("--ema is for independent evaluation only")
    def asset(folder, *names):
        return next((folder / s for s in names if (folder / s).is_file()), folder / names[0])
    if a.teacher is None or a.teacher.is_dir():
        a.teacher = asset(a.teacher or ROOT / "rcm_ckpt", "Wan2.1-T2V-1.3B.pth", "teacher.pth")
    if a.assets is None:
        a.assets = a.teacher.parent
    if a.assets.is_file():
        if a.assets.suffix == ".json":
            a.prompts = a.prompts or a.assets
        elif a.assets.suffix == ".pth":
            a.t5 = a.t5 or a.assets
        else:
            p.error("EVAL_DIR must be a directory, T5 .pth, or VBench .json")
        a.assets = a.assets.parent

    def companion(*names):
        found = asset(a.assets, *names)
        return found if found.exists() else asset(a.teacher.parent, *names)

    a.vae = a.vae or companion("Wan2.1_VAE.pth", "vae.pth")
    a.negative = a.negative or companion("umT5_wan_negative_emb.pt", "neg.pt")
    a.t5 = a.t5 or (a.assets / "models_t5_umt5-xxl-enc-bf16.pth")
    a.prompts = a.prompts or (a.assets if (a.assets / "prompts.json").is_file() else SUITE) / "prompts.json"
    a.ema = a.ema or a.out / "ema.pth"
    a.accum = a.global_batch // a.gpus
    return a


def shards(path):
    if path.is_file() and path.suffix == ".tar":
        return [path]
    paths = sorted(path.glob("shard*.tar"))
    if not paths:
        paths = sorted(path.glob("Wan2.1_14B_480p*/shard*.tar"))
    if not paths:
        raise FileNotFoundError(f"No shard*.tar in {path}. Supply a 480p WebDataset folder.")
    return paths


def pairs(path):
    """Index offsets within one uncompressed shard. Never unpack tar paths."""
    items = {}
    with tarfile.open(path, "r:") as archive:
        for member in archive:
            if not member.isfile():
                continue
            for suffix in (".latent.pt", ".embed.pt"):
                if member.name.endswith(suffix):
                    entry = items.setdefault(member.name[:-len(suffix)], {})
                    if suffix in entry or not 0 < member.size < 64 << 20:
                        raise ValueError(f"Invalid entry {member.name} in {path}")
                    entry[suffix] = (member.offset_data, member.size)
    if not items or any(len(v) != 2 for v in items.values()):
        raise ValueError(f"Expected complete .latent.pt + .embed.pt pairs in {path}")
    return list(items.values())


def read_pair(handle, pair):
    import torch
    def load(suffix):
        offset, size = pair[suffix]
        handle.seek(offset)
        return torch.load(io.BytesIO(handle.read(size)), map_location="cpu", weights_only=True)
    z, e = load(".latent.pt"), load(".embed.pt")
    if z.ndim != 4 or z.shape[0] != 16 or z.shape[1] < FRAMES or z.shape[2:] != (60, 104):
        raise ValueError(f"Expected 480p latent [16, >=20, 60, 104], got {z.shape}")
    if tuple(e.shape) != (512, 4096):
        raise ValueError(f"Expected umT5 [512, 4096], got {e.shape}")
    return z[None, :, :FRAMES], e[None]


class Stream:
    """Identical shuffled global ordering on all ranks. Each reads its own slot."""
    def __init__(self, paths, seed, rank, world, cursor=(0, 0, 0)):
        self.paths, self.seed, self.rank, self.world = paths, seed, rank, world
        self.epoch, self.shard, self.offset = cursor
        self.key = self.handle = None
        self.order_epoch = None

    def cursor(self):
        return self.epoch, self.shard, self.offset

    def _open(self):
        if self.order_epoch != self.epoch:
            self.order = list(self.paths)
            random.Random(self.seed + self.epoch).shuffle(self.order)
            self.order_epoch = self.epoch
        if self.key != (self.epoch, self.shard):
            if self.handle is not None:
                self.handle.close()
            path = self.order[self.shard]
            self.index = pairs(path)
            random.Random(f"{self.seed}:{self.epoch}:{self.shard}").shuffle(self.index)
            self.handle = path.open("rb")
            self.key = self.epoch, self.shard

    def take(self):
        left = self.world
        while left:
            self._open()
            count = min(left, len(self.index) - self.offset)
            slot = self.rank - (self.world - left)
            if 0 <= slot < count:
                item = read_pair(self.handle, self.index[self.offset + slot])
            self.offset += count
            left -= count
            if self.offset == len(self.index):
                self.offset = 0
                self.shard += 1
                if self.shard == len(self.paths):
                    self.shard = 0
                    self.epoch += 1
        return item


def make_net(student):
    import torch
    from rcm.configs.defaults.net import wan2pt1_1pt3B_net_args
    from rcm.networks.wan2pt1 import WanModel
    from rcm.networks.wan2pt1_jvp import WanModel_JVP
    from rcm.utils.selective_activation_checkpoint import SACConfig
    with torch.device("meta"):
        net = (WanModel_JVP if student else WanModel)(
            model_type="t2v", sac_config=SACConfig(mode="block_wise" if student else "none"),
            **wan2pt1_1pt3B_net_args)
    net.to_empty(device="cuda")
    net.init_weights()
    net.disable_context_parallel()
    return net.train(student).requires_grad_(student)


def velocity(net, x, t, cond, direction=None):
    """rCM denoise().F or its directional derivative using the native Wan JVP."""
    import torch
    from rcm.utils.denoiser_scaling import RectifiedFlow_TrigFlowWrapper
    scale = RectifiedFlow_TrigFlowWrapper(1., 1000.)
    def inputs(x, t):
        skip, out, cin, tau = scale(t)
        return x * cin, tau.view(-1, 1), skip, out

    def result(x, t, y, skip, out):
        return (t.cos() * x - (skip * x + out * y)) / t.sin()

    if direction is None:
        u, tau, skip, out = inputs(x, t)
        y = net(x_B_C_T_H_W=u.bfloat16(), timesteps_B_T=tau.bfloat16(), crossattn_emb=cond)
        return result(x, t, y.float(), skip, out)
    (u, tau, skip, out), (du, dtau, ds, do) = torch.func.jvp(inputs, (x, t), direction)
    y, dy = net(x_B_C_T_H_W=(u.bfloat16(), du.bfloat16()),
                timesteps_B_T=(tau.bfloat16(), dtau.bfloat16()), crossattn_emb=cond, withT=True)
    return torch.func.jvp(result, (x, t, y.float(), skip, out), (*direction, dy.float(), ds, do))[1]


def time_loss_weight(t, mode):
    """Per-video loss multiplier for the existing TrigFlow sCM, no resampling.

    g = cos(t) R_t after warmup, so undo only q_t, not cos(t).
    For u=sin(t)/a, a=cos(t)+sin(t), R_t=R_u/a**2, J_F=J_v/a
    and dt=a**2 du. Thus cos(t) R_t J_F dt = (1-u) R_u J_v du.
    Both modes keep the actual nonlinear L2 denominator unchanged.
    """
    import torch
    angle = t.detach().double().reshape(-1)
    if mode == "original":
        return torch.ones_like(angle)
    if mode not in ("cos", "fm"):
        raise ValueError(f"Unknown time weight: {mode}")
    # y = log(tan(t)), dy/dt = 1/(sin(t) cos(t)). Work in log space.
    log_s, log_c = angle.sin().log(), angle.cos().log()
    z = (log_s - log_c - LOG_MEAN) / LOG_STD
    log_inv_q = log_s + log_c + math.log(LOG_STD * math.sqrt(2 * math.pi)) + .5 * z.square()
    return log_inv_q.exp() * (2. if mode == "fm" else 1.)


def scm(student, teacher, x0, cond, neg, t, eps, ratio, cfg):
    """Matches _student_scm_step, including its unscaled JVP during warmup."""
    import torch
    c, s = t.cos(), t.sin()
    x = c * x0 + s * eps
    with torch.no_grad():
        v = velocity(teacher, x, t, cond)
        if cfg > 1:
            uncond = velocity(teacher, x, t, neg)
            v = uncond + cfg * (v - uncond)
        jvp = velocity(student, x, t, cond, (c*s*v, c*s))
    pred = velocity(student, x, t, cond)
    with torch.no_grad():
        g = -c * (1 - ratio**2 * s**2).sqrt() * (pred.detach() - v) - (ratio*c*s*x + jvp)
        norm = g.norm(p=2, dim=(1, 2, 3, 4), keepdim=True)
        target = g / (norm + .1)
    loss = 100 * (pred - pred.detach() - target).square().sum()
    return loss, norm.mean()


def atomic_save(state, path):
    import torch
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def apply_update(master, weights, ema, opt, beta, world):
    import torch
    import torch.distributed as dist
    if world > 1:
        # Reduce only once per optimizer update, after FP32 accumulation.
        bucket, count = [], 0
        for i, p in enumerate(master):
            bucket.append(p.grad)
            count += p.numel()
            if count >= 32 * 1024**2 or i == len(master)-1:
                packed = torch.cat([g.flatten() for g in bucket])
                dist.all_reduce(packed)
                packed.div_(world)
                torch._foreach_copy_(bucket, [s.view_as(g) for s, g in zip(
                    packed.split([g.numel() for g in bucket]), bucket)])
                bucket, count = [], 0
    total = torch.stack(torch._foreach_norm([p.grad for p in master])).norm().item()
    if not math.isfinite(total):
        raise FloatingPointError("Non-finite gradient, refusing to update")
    opt.step()
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        torch._foreach_copy_(weights, master)
        torch._foreach_lerp_(ema, master, 1 - beta)
    return total


def training_recipe(a, paths):
    signature = hashlib.sha256(json.dumps([(p.name, p.stat().st_size) for p in paths]).encode()).hexdigest()
    return dict(batch=a.global_batch, lr=a.lr, cfg=a.cfg, seed=a.seed, warmup=a.warmup,
                time_weight=a.time_weight, frames=FRAMES, log_mean=LOG_MEAN, log_std=LOG_STD,
                ema_length=.05, loss_scale=100., data=signature, gpus=a.gpus, teacher=str(a.teacher),
                vae=str(a.vae), negative=str(a.negative))


def load_resume(a, recipe):
    import torch
    latest = a.out / "latest.pt"
    if not latest.is_file():
        raise FileNotFoundError(f"No checkpoint at {latest}. Check --out or start a new run without --resume.")
    ck = torch.load(latest, map_location="cpu", mmap=True, weights_only=True)
    required = {"step", "recipe", "cursor", "names", "master", "ema", "optimizer"}
    if not isinstance(ck, dict) or not required.issubset(ck):
        raise ValueError(f"Expected a full training checkpoint at {latest}, not standalone weights")
    saved = ck["recipe"]
    saved.setdefault("time_weight", "original")  # Earlier runs predate --time-weight.
    changes = [key for key in sorted(recipe.keys() | saved.keys()) if recipe.get(key) != saved.get(key)]
    if changes:
        raise ValueError(f"Resume settings differ from {latest}: {', '.join(changes)}")
    if ck["step"] > a.steps:
        raise ValueError(f"Checkpoint step {ck['step']} exceeds --steps {a.steps} (target total)")
    return ck


def train(a):
    import numpy as np
    import torch
    import torch.distributed as dist
    rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(rank)
    if a.gpus > 1:
        dist.init_process_group("nccl", timeout=timedelta(hours=2))
        if dist.get_world_size() != a.gpus or rank != dist.get_rank():
            raise RuntimeError("Expected a single node with one worker per GPU")
    from rcm.tokenizers.wan2pt1 import Wan2pt1VAEInterface
    from rcm.utils.timestep_utils import LogNormal, rf_to_trig_time
    if "A100" in torch.cuda.get_device_name():
        # Previously benchmarked on 31,200 tokens. Avoid a slow first-run search.
        from rcm.utils.flash_attention_jvp_triton import _attn_fwd
        selected = [v for v in _attn_fwd.configs if v.kwargs == {"BLOCK_M": 128, "BLOCK_N": 32}
                    and v.num_stages == 4 and v.num_warps == 8]
        if len(selected) == 1:
            _attn_fwd.configs = selected
    paths = shards(a.data)
    recipe = training_recipe(a, paths)
    latest = a.out / "latest.pt"
    start, cursor = 0, (0, 0, 0)
    if rank == 0:
        a.out.mkdir(exist_ok=True, parents=True)
        print(json.dumps(recipe), flush=True)
    torch.manual_seed(a.seed)
    teacher = make_net(False)
    state = torch.load(a.teacher, map_location="cpu", weights_only=True, mmap=True)
    state = state.get("net", state)
    teacher.load_state_dict({k.removeprefix("net."): v for k, v in state.items()}, strict=True)
    del state
    student = make_net(True)
    student.load_state_dict(teacher.state_dict(), strict=True)
    teacher.bfloat16().eval()
    # FP32 master weights and moments. The network itself runs in BF16.
    names = list(dict(student.named_parameters()))
    weights = list(student.parameters())
    master = [p.detach().float().clone().requires_grad_(True) for p in weights]
    ema = [m.detach().clone() for m in master]
    student.bfloat16()
    weights = list(student.parameters())
    opt = torch.optim.AdamW(master, lr=a.lr, betas=(0., .999), weight_decay=.01, eps=1e-8, fused=True)
    power = float(np.roots([1, 7, 16 - .05**-2, 12 - .05**-2]).real.max()) + 1
    if a.resume:
        ck = load_resume(a, recipe)
        if ck["names"] != names:
            raise ValueError("Model parameters differ from the saved checkpoint")
        start, cursor = ck["step"], ck["cursor"]
        with torch.no_grad():
            torch._foreach_copy_(master, ck["master"])
            torch._foreach_copy_(weights, master)
            torch._foreach_copy_(ema, ck["ema"])
        opt.load_state_dict(ck["optimizer"])
        del ck
        if rank == 0:
            print(f"Restored model, AdamW, EMA and data cursor from {latest} at step {start}", flush=True)
    stream = Stream(paths, a.seed, rank, a.gpus, cursor)
    vae = Wan2pt1VAEInterface(vae_pth=str(a.vae))
    neg = torch.load(a.negative, map_location="cpu", weights_only=True).view(1, 512, 4096).cuda().bfloat16()
    sampler = LogNormal(p_mean=LOG_MEAN, p_std=LOG_STD)
    if rank == 0:
        print(f"Starting from {start}, {a.accum} microsteps/update, {len(paths)} shards", flush=True)
    for k in range(start, a.steps):
        begin = time.monotonic()
        ratio = min(1., k / a.warmup) if a.warmup else 1.
        metrics = torch.zeros(5, device="cuda", dtype=torch.float64)
        for micro in range(a.accum):
            # Fresh deterministic stream per global example, including on resume.
            sample_id = k * a.global_batch + micro * a.gpus + rank
            torch.cuda.manual_seed(a.seed + 1 + sample_id)
            z, e = stream.take()
            with torch.no_grad():
                video = vae.decode(z.cuda()).float().clamp_(-1, 1)
                x0 = vae.encode(video).float()
                del video
                t = rf_to_trig_time(sampler((1, 1), device="cuda", dtype=torch.float64)).view(1, 1, 1, 1, 1)
                noise = torch.randn(x0.shape, device="cuda")
            base_loss, norm = scm(student, teacher, x0, e.cuda().bfloat16(), neg, t, noise, ratio, a.cfg)
            # One video per microstep. Weight before backward, then average over
            # accumulation and ranks. Batch-normalizing would erase the BS=1 weight.
            weight = time_loss_weight(t, a.time_weight).reshape(())
            loss = base_loss * weight
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite sCM loss at sample {sample_id}")
            loss.backward()
            metrics += torch.stack((loss.detach(), norm, t.mean(), base_loss.detach(), weight))
            for p, m in zip(weights, master):
                if p.grad is None:
                    raise RuntimeError("Unexpected disconnected student parameter")
                if m.grad is None:
                    m.grad = p.grad.float()
                else:
                    m.grad.add_(p.grad)
                p.grad = None
            if rank == 0 and (micro+1) % 8 == 0:
                print(f"step {k+1}: micro {micro+1}/{a.accum}", flush=True)
        torch._foreach_div_([m.grad for m in master], a.accum)
        grad = apply_update(master, weights, ema, opt, (k / (k+1))**power, a.gpus)
        if a.gpus > 1:
            dist.all_reduce(metrics)
        if rank == 0:
            loss_value, tangent, angle, unweighted, avg_weight = (metrics / a.global_batch).tolist()
            row = dict(step=k+1, loss=loss_value, tangent_l2=tangent, angle=angle,
                       unweighted_loss=unweighted, mean_weight=avg_weight, time_weight=a.time_weight,
                       warmup_ratio=ratio, grad_norm=grad, seconds=round(time.monotonic()-begin, 2),
                       peak_gib=round(torch.cuda.max_memory_allocated()/2**30, 2))
            print(json.dumps(row), flush=True)
            with (a.out / "train.jsonl").open("a") as log:
                print(json.dumps(row), file=log)
        if (k+1) % a.save_every == 0 or k+1 == a.steps:
            if rank == 0:
                atomic_save(dict(step=k+1, recipe=recipe, cursor=stream.cursor(), names=names,
                                 master=[p.detach() for p in master], ema=ema, optimizer=opt.state_dict()), latest)
                print(f"Saved {latest} at step {k+1}", flush=True)
            if a.gpus > 1:
                dist.barrier()
    if rank == 0:
        # CheckpointWrapper removes this prefix in state_dict(), but not named_parameters().
        state = {name.replace("._checkpoint_wrapped_module.", "."): value
                 for name, value in zip(names, ema)}
        if state.keys() != teacher.state_dict().keys() or len(state) != len(ema):
            raise RuntimeError("EMA export does not match the bidirectional Wan model")
        atomic_save(state, a.ema)
        print(f"Saved {a.ema}", flush=True)
    if a.gpus > 1:
        dist.barrier()
        dist.destroy_process_group()


def launch(gpus, script, *args):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH")]))
    env.setdefault("OMP_NUM_THREADS", "3")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
           f"--nproc-per-node={gpus}", str(script), *map(str, args)]
    print("Launching", subprocess.list2cmdline(cmd), flush=True)
    subprocess.run(cmd, env=env, check=True)


def vbench_entry():
    import importlib.util
    pkg = importlib.util.find_spec("vbench")
    if pkg and pkg.origin:
        path = Path(pkg.origin).parent / "launch/evaluate.py"
        if path.is_file():
            return path  # torchrun directly so that metric failures propagate
    raise RuntimeError("Install vbench==0.1.5 and detectron2 in the evaluation environment.")


def preflight(a):
    import importlib.util
    import torch
    training = a.stage in ("train", "all")
    sampling = a.stage in ("all", "eval", "sample")
    scoring = a.stage in ("all", "eval", "score")
    files = []
    if training:
        print(f"Teacher: {a.teacher}\nVAE: {a.vae}\nNegative embedding: {a.negative}", flush=True)
        print(f"Training log: {a.out / 'train.jsonl'}\nCheckpoint: {a.out / 'latest.pt'} "
              f"(every {a.save_every} updates and at completion)\nFinal EMA: {a.ema}", flush=True)
        files += [a.teacher, a.negative]
        if not a.resume and not a.check and any((a.out / n).exists() for n in ("latest.pt", "ema.pth", "train.jsonl")):
            raise FileExistsError("Use --resume with a saved latest.pt or choose a fresh --out.")
    if training or sampling:
        files += [a.vae]
    if sampling:
        files += [a.t5, a.prompts, SUITE / "sample_videos.py"]
        if not training:
            files.append(a.ema)
    if scoring:
        files.append(SUITE / "cal_scores.py")
    missing = [str(f) for f in files if not f.is_file() or not f.stat().st_size]
    if missing:
        raise FileNotFoundError("Missing assets: " + ", ".join(missing) +
                                ". Use --stage train if evaluation assets are not ready.")
    if training:
        paths = shards(a.data)
        cursor = (0, 0, 0)
        if a.resume:
            ck = load_resume(a, training_recipe(a, paths))
            cursor = ck["cursor"]
            print(f"Resume: {ck['step']}/{a.steps} updates complete, {a.steps - ck['step']} remaining", flush=True)
            del ck
        stream = Stream(paths, a.seed, 0, a.gpus, cursor)
        z, e = stream.take()
        stream.handle.close()
        neg = torch.load(a.negative, map_location="cpu", weights_only=True)
        if neg.shape not in ((512, 4096), (1, 512, 4096)):
            raise ValueError(f"Unexpected negative embedding shape {neg.shape}")
        if not all(torch.isfinite(v).all() for v in (z, e, neg)):
            raise ValueError("Non-finite input in training data or conditioning")
        print(f"Pure sCM (time_weight={a.time_weight}): {len(paths)} shards, {a.steps} updates, "
              f"{a.gpus} GPUs x 1 x {a.accum} microsteps = {a.global_batch} samples/update", flush=True)
    if sampling:
        prompts = json.loads(a.prompts.read_text(encoding="utf-8"))
        if (len(prompts) != 944 or len({p["prompt"] for p in prompts}) != 944
                or not all(p.get("augmented_prompt") for p in prompts)
                or {d for p in prompts for d in p["dimensions"]} != set(DIMS)):
            raise ValueError("Expected the full augmented rCM VBench prompt set (944 prompts, 16 dimensions)")
        if not importlib.util.find_spec("transformers"):
            raise RuntimeError("Install transformers and sentencepiece for umT5 evaluation")
        print("VBench: 944 augmented prompts x 5 seeds, 4-step EMA, 480p", flush=True)
    if scoring:
        if a.stage == "score" and not (a.out / "vbench_latest.txt").is_file():
            raise FileNotFoundError("No complete sampling run found. Use --stage sample first.")
        vbench_entry()
        if not importlib.util.find_spec("detectron2"):
            raise RuntimeError("Full VBench scoring requires detectron2")
    if not a.check and (a.gpus > torch.cuda.device_count() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError(f"Need {a.gpus} visible BF16 CUDA GPU(s), found {torch.cuda.device_count()}")


def sample(a):
    # The rCM evaluation CLI expects RF time. Table 4 / Appendix D specify angles.
    mid = [math.tan(t) / (1 + math.tan(t)) for t in (1.3, 1., .6)]
    key = hashlib.sha256(a.prompts.read_bytes())
    for path in [a.ema, a.vae, a.t5]:
        key.update(str((str(path), path.stat().st_size, path.stat().st_mtime_ns)).encode())
    key.update(str((a.sigma_max, mid)).encode())
    work = a.out / ("vbench_" + key.hexdigest()[:16])
    videos = work / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    info = work / "vbench_eval_info.json"
    launch(a.gpus, SUITE / "sample_videos.py", "--arch", "bidirectional", "--distilled",
           "--model_size", "1.3B", "--dit_path", a.ema, "--prompt_json", a.prompts,
           "--vae_path", a.vae, "--text_encoder_path", a.t5, "--num_steps", 4,
           "--sigma_max", a.sigma_max, "--mid_t", *mid, "--num_samples", 5, "--seed", 0,
           "--num_frames", 81, "--fps", 16, "--resolution", "480p", "--output_dir", videos)
    # VBench 0.1.5 infers the video extension from the first directory entry.
    os.replace(videos / info.name, info)
    check_videos(work)
    (a.out / "vbench_latest.txt").write_text(work.name + "\n")
    return work


def check_videos(work):
    rows = json.loads((work / "vbench_eval_info.json").read_text(encoding="utf-8"))
    if len(rows) != 944 or len({row["prompt_en"] for row in rows}) != 944:
        raise ValueError("Incomplete VBench metadata")
    for row in rows:
        for i in range(5):
            path = work / "videos" / f"{row['prompt_en']}-{i}.mp4"
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(f"Missing or empty VBench video: {path}")


def score(a, work):
    from evaluation.vbench_text2video.cal_scores import load_scores
    check_videos(work)
    results = work / "scores"
    results.mkdir(exist_ok=True)
    local_metrics = bool(a.vbench_cache or (a.assets / "vbench").is_dir())
    if local_metrics:
        os.environ["VBENCH_CACHE_DIR"] = str(a.vbench_cache or a.assets / "vbench")
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"  # trusted VBench model files, PyTorch >= 2.6
    for dim in DIMS:
        name = dim.replace("_", " ")
        if name not in load_scores(str(results)):
            launch(a.gpus, vbench_entry(), "--videos_path", work / "videos", "--dimension", dim,
                   "--output_path", results, "--full_json_dir", work / "vbench_eval_info.json",
                   *(["--load_ckpt_from_local", "True"] if local_metrics else []))
        value = load_scores(str(results)).get(name)
        if value is None or not math.isfinite(float(value)):
            raise RuntimeError(f"Missing/invalid {dim} score. Refusing to aggregate partial results.")
    report = subprocess.check_output([sys.executable, str(SUITE / "cal_scores.py"),
                                      "--result_dir", str(results)], text=True)
    (work / "scores.txt").write_text(report, encoding="utf-8")
    print(report)


def main():
    a = options()
    if a.worker:
        train(a)
        return
    preflight(a)
    if a.check:
        print("Input check passed. No training or scoring launched.")
        return
    if a.stage in ("train", "all"):
        launch(a.gpus, Path(__file__).resolve(), *sys.argv[1:], "--worker")
    if a.stage in ("sample", "eval", "all"):
        work = sample(a)
    if a.stage == "score":
        work = a.out / (a.out / "vbench_latest.txt").read_text().strip()
    if a.stage in ("eval", "all", "score"):
        score(a, work)


if __name__ == "__main__":
    main()
