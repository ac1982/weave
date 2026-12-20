"""Native video or still input. Eight visual pulses, no symbolic scene descriptions."""
from dataclasses import replace

import torch
from torch.nn import functional as F
from weave.cortex import WeaveSensoryStem
from weave.stage0_sensory_ssl import validate_stage0_report


def media(batch):
    if batch is None:
        return None
    spans = [(i, 0) for i in range(len(batch))]
    # Keep precise pixel colors when resizing the synthetic scenes.
    if batch.size(1) == 1:
        im = batch[:, 0]
        return dict(has_any=True, still_spans=spans, still_periph=F.interpolate(im, size=64, mode='nearest'),
                    still_fovea=F.interpolate(im, size=128, mode='nearest'))
    frames = batch.reshape(-1, 3, 32, 32)
    frames = F.interpolate(frames, size=64, mode='nearest').reshape(len(batch), -1, 3, 64, 64)
    ix = torch.linspace(0, batch.size(1)-1, 8, device=batch.device).round().long()
    return dict(has_any=True, video_frames=frames.index_select(1, ix), video_spans=spans)


def add_eyes(model, images, seed):
    """0F from training frames alone, before supervised CE. Discard the reconstruction layer."""
    torch.manual_seed(seed + 1970)
    cfg = model.cfg = replace(model.cfg, use_sensory_stem=True)
    stem = WeaveSensoryStem(cfg.d_embed, width_mult=cfg.sensory_width_mult).cuda()
    stem.audio_enc.requires_grad_(False)
    still = images.size(1) == 1
    if still:
        stem.retina.temporal_frame_conv.requires_grad_(False)
        stem.retina.temporal_gru.requires_grad_(False)
    decoder = torch.nn.Linear(8 * cfg.d_embed, 3 * 8 * 8 * (1 if still else 3)).cuda()
    params = [p for p in (*stem.retina.parameters(), *decoder.parameters()) if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=.001)
    rep = dict(task='unlabeled_scene_reconstruction', frames=images.size(1),
               fresh_from_step0=True, steps_completed=0, log=[], width=cfg.sensory_width_mult)
    for i in range(192):
        mb = images[torch.randint(len(images), (64,), device=images.device)]
        pack = media(mb)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', torch.bfloat16):
            if still:
                raw = pack['still_periph'].float()/255
                p, q = stem.retina.encode_still(raw, pack['still_fovea'].float()/255)
            else:
                raw = pack['video_frames'].float()/255
                p, q = stem.retina.encode_video(raw)
                raw = raw[:, [0, 3, 7]].reshape(-1, 3, 64, 64)
            target = F.avg_pool2d(raw, 8).reshape(64, -1)
            pred = decoder(torch.cat([p, q], dim=1).flatten(1)).float()
            loss = F.mse_loss(pred, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        rep['steps_completed'] += 1
        if i in (0, 47, 95, 191):
            rep['log'].append([i+1, loss.item()])
    validate_stage0_report(rep, 'R197', stem)
    model.sensory_stem = stem
    return rep
