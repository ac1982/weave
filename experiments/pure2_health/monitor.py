"""Observe Pure v2's existing counters and gradients without changing model state."""
import torch


class HealthTrace:
    """One window per eval interval. No hooks, CPU copies or syncs in observe()."""

    def __init__(self, model):
        if model.use_dynamic_white_matter or model.cfg.use_threshold_ignition:
            raise ValueError("HealthTrace expects the static Pure v2 TopK control")
        self.counts = torch.zeros_like(model._homeo_acc_cnt_sum)
        self.tokens = torch.zeros_like(model._homeo_acc_tok_count)
        self.empty = torch.zeros_like(self.counts)
        self.reached = torch.zeros_like(model.edge_router_b, dtype=torch.bool)
        self.bad_steps = torch.zeros_like(self.tokens)
        self.observed = self.no_grad = 0

    @torch.no_grad()
    def observe(self, model):
        """After backward, before zero_grad/step_homeostatic_districts_/reset."""
        self.observed += 1
        counts = model._homeo_acc_cnt_sum
        self.counts.add_(counts)
        self.empty.add_(counts == 0)
        self.tokens.add_(model._homeo_acc_tok_count)
        g = model.edge_router_w.grad
        if g is None:
            self.no_grad += 1
        else:
            peak = g.detach().abs().amax(dim=1)
            finite = torch.isfinite(peak)
            self.bad_steps.add_(~finite.all())
            self.reached.logical_or_(finite & (peak > 0))

    @torch.no_grad()
    def flush(self, model):
        """All token positions including padding. Route gradients are not edge flux."""
        if not self.observed or self.tokens.item() <= 0:
            raise RuntimeError("No TopK observations. Check trace placement and training mode.")
        rates = self.counts / self.tokens
        if abs(float(rates.sum()) - model.cfg.k_active_districts) > 1e-4:
            raise RuntimeError("Inconsistent district counts or staged token count")
        norm = model.norm_w.float()
        ema = model.homeo_rate_ema
        bias = model.homeo_bias.abs()
        result = dict(
            attempted_steps=self.observed, all_position_ticks=int(self.tokens),
            district_rates=rates.tolist(), zero_selection_steps=self.empty.int().tolist(),
            zero_selection_districts=int((self.counts == 0).sum()),
            min_rate_ema=float(ema.min()), below_floor_ema=int((ema < model.cfg.homeo_min_rate).sum()),
            max_abs_bias=float(bias.max()),
            saturated_biases=int((bias >= model.cfg.homeo_bias_clamp - 1e-6).sum()),
            norm_w_mean=float(norm.mean()), norm_w_rms_from_one=float((norm - 1).square().mean().sqrt()),
            edge_router_w_missing_steps=self.no_grad, edge_router_w_nonfinite_steps=int(self.bad_steps),
            edge_router_w_slots=self.reached.numel(),
            edge_router_w_slots_with_finite_nonzero_grad=int(self.reached.sum()),
        )
        for stat in (self.counts, self.tokens, self.empty, self.reached, self.bad_steps):
            stat.zero_()
        self.observed = self.no_grad = 0
        return result
