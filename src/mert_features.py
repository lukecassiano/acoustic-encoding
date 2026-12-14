"""MERT features of every stimulus, on the fMRI TR grid (benchmark only, never a CAMP band).

MERT-v1-95M (Li et al., ICLR 2024; CC-BY-NC-4.0) is used frozen. Its published settings turn
off everything its custom code adds to HuBERT, so the stock HubertModel is loaded with MERT's
weights and no remote code runs. The load fails unless every weight finds its place.

Each clip gets CAMP's stimulus preparation (fades, loudness), is resampled to 24 kHz, scaled to
zero mean and unit variance as MERT expects, and processed alone. The 13 hidden states (input to
the transformer, then its 12 layers), 75 per second, are averaged into 1.5 s bins.

Needs its own environment, see docs/rebuild.md (PyTorch, transformers). Writes
data/features/mert.npz: clip ids and (clips, 13, 10, 768) float16.

Usage:
  .venv-mert/Scripts/python -m src.mert_features
"""

import numpy as np

from . import features as F

REPO, REVISION = "m-a-p/MERT-v1-95M", "12af15fef9d0ac838c3f475bfbbf26d2060dd4f5"
MERT_SR = 24000
RATE = 75  # frames per second
TARGET = F.CACHE / "mert.npz"


def load_model():
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import HubertConfig, HubertModel
    get = lambda name: hf_hub_download(REPO, name, revision=REVISION)
    cfg = HubertConfig.from_json_file(get("config.json"))
    assert not (cfg.feature_extractor_cqt or cfg.deepnorm or cfg.do_stable_layer_norm or cfg.attention_relax > 0)
    cfg._attn_implementation = "eager"
    model = HubertModel(cfg)
    state = torch.load(get("pytorch_model.bin"), map_location="cpu", weights_only=True)
    ours = set(model.state_dict())
    rename = {"weight_g": "parametrizations.weight.original0", "weight_v": "parametrizations.weight.original1"}
    fixed = {}
    for k, v in state.items():
        for old, new in rename.items():  # weight norm, as newer PyTorch names it
            if k.endswith(old) and k not in ours:
                k = k[:-len(old)] + new
        fixed[k] = v
    model.load_state_dict(fixed, strict=True)
    return model.eval()


def to_trs(h, n_tr=10):
    """(layers, frames, 768) -> (layers, n_tr, 768), by frame centre."""
    t = (np.arange(h.shape[1]) + 0.5) / RATE
    idx = np.minimum((t // F.TR).astype(int), n_tr - 1)
    return np.stack([h[:, idx == k].mean(1) for k in range(n_tr)], 1)


def main():
    import soxr
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model().to(device)
    ev = F.all_events("001").drop_duplicates("clip_id")
    out, ids = [], list(ev.clip_id)
    for i, (g, k, s) in enumerate(zip(ev.genre, ev.track, ev.start)):
        y = soxr.resample(F.clip_audio(g, k, s), F.SR, MERT_SR).astype(np.float32)
        y = (y - y.mean()) / np.sqrt(y.var() + 1e-7)
        with torch.no_grad():
            h = model(torch.from_numpy(y)[None].to(device), output_hidden_states=True).hidden_states
        h = torch.cat(h).float().cpu().numpy()
        assert h.shape[0] == 13 and abs(h.shape[1] - F.CLIP_SEC * RATE) < 3 and np.isfinite(h).all()
        out.append(to_trs(h).astype(np.float16))
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(ids)} clips on {device}", flush=True)
    np.savez(TARGET, clip_id=ids, x=np.stack(out))
    print(TARGET.name, np.stack(out).shape)


if __name__ == "__main__":
    main()
