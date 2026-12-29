"""The PVIL losses.

L = L_task + lambda_v L_view + lambda_n L_null + lambda_x L_inv(z_x) + lambda_c L_inv(z_c)
  L_task = MPC(z(x^C), psi) + beta MPC(z(x^S), psi),  z = [z_c ; z_x]
  L_view = [1 - cos(z_c^C, sg z_c^S)] + [1 - cos(z_c^S, sg z_c^C)]
  L_null = ||z_x(x^S)||^2, averaged over samples
  L_inv(z_k) = CE(D_k(GRL(z_k^C), sg psi(p)), b), where the gradient reversal layer flips the sign
  of the gradient that reaches the encoder.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from pvil.losses.contrastive import multi_positive_infonce
from pvil.losses.coral import coral_loss


VIEW_MODES = ("cos", "cnce", "nce", "cie", "ccie")
CENTER_MODES = ("global", "label", "none")
NEG_MODES = ("all", "batch")


def _center_mode(center) -> str:
    """Normalise the center argument; a bool is accepted as True = global and False = none."""
    if center is True:
        return "global"
    if center is False:
        return "none"
    if center in CENTER_MODES:
        return center
    raise ValueError(f"center {center!r}: one of {CENTER_MODES}, or a bool")


def view_consistency(zc_a: torch.Tensor, zc_b: torch.Tensor, mode: str = "cos", labels: torch.Tensor | None = None,
                     tau_view: float = 0.1, stats: dict | None = None, center: str | None = None,
                     negatives: str = "all", batch_ids: torch.Tensor | None = None) -> torch.Tensor:
    """Alignment of one component across two views of the same cell.

    cos: per-sample symmetric cosine with a stop-gradient on the opposite side. It can be satisfied
    by a shared offset.
    cnce: per-view minibatch centring followed by a label-masked symmetric InfoNCE (`view_cnce`).
    nce: the same InfoNCE without centring, used as a contrast that isolates the mechanism.
    If stats is a dict, the statistics of the usable anchors are written into it.

    For cnce, center (None = global, "label" = conditioned on the perturbation) and negatives
    ("batch" = matched imaging batch) can be chosen. cos and nce accept the defaults only, rather
    than ignoring these arguments silently."""
    if mode == "cos":
        if center is not None or negatives != "all":
            raise ValueError("view_mode cos takes neither center nor negatives")
        za, zb = zc_a.float(), zc_b.float()
        return ((1 - F.cosine_similarity(za, zb.detach(), dim=-1)) + (1 - F.cosine_similarity(zb, za.detach(), dim=-1))).mean()
    if mode not in VIEW_MODES:
        raise ValueError(f"view_mode {mode!r}")
    if labels is None:
        raise ValueError(f"view_mode {mode} needs labels")
    if mode in ("cie", "ccie"):
        if center is not None or negatives != "all":
            raise ValueError(f"view_mode {mode} takes neither center nor negatives: conditioning on the perturbation is part of its definition")
        if batch_ids is None:
            raise ValueError(f"view_mode {mode} needs batch_ids")
        if mode == "ccie":
            return view_ccie(zc_a, zc_b, labels, batch_ids, tau_view=tau_view, stats=stats)
        return view_cie(zc_a, zc_b, labels, batch_ids, stats=stats)
    if mode == "nce":
        if center not in (None, "none") or negatives != "all":
            raise ValueError("view_mode nce is the plain contrast without centring and takes no options")
        cen = "none"
    else:
        cen = "global" if center is None else center
        if cen not in ("global", "label"):
            raise ValueError(f"the center of view_mode cnce is global or label: {center!r}")
    return view_cnce(zc_a, zc_b, labels, tau_view=tau_view, center=cen, stats=stats, negatives=negatives,
                     batch_ids=batch_ids)


def view_cnce(a: torch.Tensor, b: torch.Tensor, labels: torch.Tensor, tau_view: float = 0.1, eps: float = 1e-8,
              center: bool | str = True, stats: dict | None = None, negatives: str = "all",
              batch_ids: torch.Tensor | None = None) -> torch.Tensor:
    """Centred masked InfoNCE.

    Row i holds views a and b of the same cell, so the positives are on the diagonal. The negatives
    are the other rows with a different label: rows of the same perturbation, and rows sharing a
    control label, are removed from the denominator, which also removes a cell drawn twice, since it
    carries the same label. The centring mean is taken over all samples of a view, without a
    stop-gradient. An anchor with no usable negative is left out of the mean, and if no anchor is
    usable the loss is zero while staying connected to the graph. Everything is computed in FP32.

    center="label" subtracts, per view, the mean of the rows with the same label (itself included)
    and contrasts the residuals, which makes the term invariant conditional on the perturbation: a
    difference between views that is constant within a label leaves the loss unchanged. Rows whose
    label has fewer than two rows are dropped as anchors and as negatives.
    negatives="batch" restricts the negatives to rows with the same batch_ids, which makes batch
    identity useless for the contrast."""
    if a.ndim != 2 or a.shape != b.shape:
        raise ValueError(f"shape {tuple(a.shape)} vs {tuple(b.shape)}")
    n = a.shape[0]
    if labels.ndim != 1 or labels.numel() != n:
        raise ValueError("labels has to be one-dimensional of length n")
    if n == 0:
        raise ValueError("empty paired batch")
    if not tau_view > 0:
        raise ValueError("tau_view > 0")
    cmode = _center_mode(center)
    if negatives not in NEG_MODES:
        raise ValueError(f"negatives {negatives!r}: {NEG_MODES}")
    if negatives == "batch" and (batch_ids is None or batch_ids.ndim != 1 or batch_ids.numel() != n):
        raise ValueError("negatives='batch' needs one-dimensional batch_ids of length n")
    with torch.autocast(device_type=a.device.type, enabled=False):
        x, y = a.float(), b.float()
        labels = labels.to(a.device)
        multi = None
        if cmode == "global":
            x = x - x.mean(0, keepdim=True)
            y = y - y.mean(0, keepdim=True)
        elif cmode == "label":
            _, inv = torch.unique(labels, return_inverse=True)
            cnt = torch.bincount(inv).to(x.dtype)

            def lab_center(t):
                s = torch.zeros(len(cnt), t.shape[1], device=t.device, dtype=t.dtype).index_add_(0, inv, t)
                return t - (s / cnt[:, None])[inv]

            x, y = lab_center(x), lab_center(y)
            multi = cnt[inv] >= 2
        x = F.normalize(x, p=2, dim=1, eps=eps)
        y = F.normalize(y, p=2, dim=1, eps=eps)
        logits = (x @ y.T) / tau_view
        eye = torch.eye(n, device=a.device, dtype=torch.bool)
        neg = labels[:, None].ne(labels[None, :]) & ~eye
        if negatives == "batch":
            bids = batch_ids.to(a.device)
            neg = neg & bids[:, None].eq(bids[None, :])
        if multi is not None:
            neg = neg & multi[:, None] & multi[None, :]
        valid = eye | neg
        masked = logits.masked_fill(~valid, float("-inf"))
        row_ok, col_ok = neg.any(1), neg.any(0)

        def reduce(m, ok):
            per = torch.logsumexp(m, 1) - m.diagonal()
            wgt = ok.to(per.dtype)
            return (torch.where(ok, per, torch.zeros_like(per)) * wgt).sum() / wgt.sum().clamp_min(1.0)

        loss = 0.5 * (reduce(masked, row_ok) + reduce(masked.T, col_ok))
        if not bool(row_ok.any()):
            loss = loss + 0.0 * (a.sum() + b.sum())
    if stats is not None:
        stats["valid_anchor_frac"] = row_ok.float().mean().detach()
        stats["mean_neg_per_anchor"] = neg.sum(1).float().mean().detach()
    return loss


def view_cie(a: torch.Tensor, b: torch.Tensor, labels: torch.Tensor, batch_ids: torch.Tensor, eps: float = 1e-8,
             stats: dict | None = None) -> torch.Tensor:
    """Conditional intervention-effect invariance.

    Row i holds views a and b of the same cell, before and after the intervention. Each view is
    centred by its minibatch mean and L2-normalised, and the difference d_i = x_a(i) - x_b(i) is the
    effect of the intervention: the pixels of the centre cell are identical in the two views, so d is
    the share the context contributed to the embedding. The term penalises how far the mean effect
    d_pk of imaging batch k within perturbation p is from the mean effect d_p of p:

        L = sum_(p,k) n_pk ||d_pk - d_p||^2 / sum_(p with at least 2 batches) n_p

    An effect that is constant within p, that is context which transfers across batches, is not
    penalised, and neither is the variation between cells within a (p, k) group; only an effect that
    varies with the batch within one p, that is batch-specific context, is. Unlike a contrast between
    views of the same cell, this cannot be satisfied from the pixels of the centre cell alone. Only
    labels present in at least two batches are used, and if there is none the loss is zero while
    staying connected to the graph. Everything is computed in FP32.

    stats: valid_anchor_frac is the fraction of cells used and mean_neg_per_anchor the mean number of
    batches of the labels used, written to the same columns as for cnce."""
    if a.ndim != 2 or a.shape != b.shape:
        raise ValueError(f"shape {tuple(a.shape)} vs {tuple(b.shape)}")
    n = a.shape[0]
    if labels.ndim != 1 or labels.numel() != n or batch_ids.ndim != 1 or batch_ids.numel() != n:
        raise ValueError("labels and batch_ids have to be one-dimensional of length n")
    if n == 0:
        raise ValueError("empty paired batch")
    with torch.autocast(device_type=a.device.type, enabled=False):
        x, y = a.float(), b.float()
        x = F.normalize(x - x.mean(0, keepdim=True), p=2, dim=1, eps=eps)
        y = F.normalize(y - y.mean(0, keepdim=True), p=2, dim=1, eps=eps)
        d = x - y
        lab, bid = labels.to(a.device), batch_ids.to(a.device)
        _, li = torch.unique(lab, return_inverse=True)
        _, bi = torch.unique(bid, return_inverse=True)
        nb_ids = int(bi.max()) + 1
        gk, gi = torch.unique(li * nb_ids + bi, return_inverse=True)
        g_lab = gk // nb_ids
        n_lab = int(li.max()) + 1
        cnt_g = torch.bincount(gi).to(d.dtype)
        cnt_l = torch.bincount(li, minlength=n_lab).to(d.dtype)
        m_g = torch.zeros(len(gk), d.shape[1], device=d.device, dtype=d.dtype).index_add_(0, gi, d) / cnt_g[:, None]
        m_l = torch.zeros(n_lab, d.shape[1], device=d.device, dtype=d.dtype).index_add_(0, li, d) / cnt_l.clamp_min(1)[:, None]
        nb_per_lab = torch.bincount(g_lab, minlength=n_lab)
        ok_g = nb_per_lab[g_lab] >= 2
        dev = (m_g - m_l[g_lab]).pow(2).sum(1) * cnt_g
        used = cnt_g[ok_g].sum()
        loss = (dev * ok_g.to(dev.dtype)).sum() / used.clamp_min(1.0)
        if not bool(ok_g.any()):
            loss = loss + 0.0 * (a.sum() + b.sum())
    if stats is not None:
        ok_l = nb_per_lab >= 2
        stats["valid_anchor_frac"] = (used / n).detach()
        stats["mean_neg_per_anchor"] = (nb_per_lab[ok_l].float().mean() if bool(ok_l.any())
                                        else nb_per_lab.new_zeros((), dtype=torch.float32)).detach()
    return loss


def view_ccie(a: torch.Tensor, b: torch.Tensor, labels: torch.Tensor, batch_ids: torch.Tensor, tau_view: float = 0.1,
              eps: float = 1e-8, stats: dict | None = None) -> torch.Tensor:
    """Contrastive conditional intervention-effect invariance.

    The effect d_i = x_a(i) - x_b(i) is the one of `view_cie`: the difference of the per-view
    minibatch-centred, L2-normalised embeddings. Only its direction is used, through
    e_i = normalize(d_i - mean of d over the minibatch), with s_ij = e_i . e_j / tau_view.

        positives P(i): cells of the same perturbation label in a different imaging batch
        negatives N(i): cells of a different label in the same imaging batch
        L_i = -log sum_{j in P(i)} exp(s_ij) / (sum_{j in P(i)} exp(s_ij) + sum_{m in N(i)} exp(s_im))

    which is the in-log form of the task term. The loss is small when the effect of one perturbation
    is the same across batches while the perturbations differ from each other within a batch, and
    large when the effect varies with the batch, that is when the context is batch-specific. Unlike
    the non-contrastive form, it cannot be reduced by driving the effect to zero: with e at zero,
    L_i = log((|P|+|N|)/|P|). Only anchors that have both P(i) and N(i) are averaged; if there is
    none the loss is zero while staying connected to the graph. Everything is computed in FP32.

    stats: valid_anchor_frac is the fraction of anchors used, mean_neg_per_anchor their mean |N(i)|,
    and null_base their mean log((|P(i)|+|N(i)|)/|P(i)|), the value of the loss when the direction of
    the effect carries no information, that is when every s_ij is equal. It follows from the P and N
    masks (label and batch) alone, so it is the same for every pair of a minibatch."""
    if a.ndim != 2 or a.shape != b.shape:
        raise ValueError(f"shape {tuple(a.shape)} vs {tuple(b.shape)}")
    n = a.shape[0]
    if labels.ndim != 1 or labels.numel() != n or batch_ids.ndim != 1 or batch_ids.numel() != n:
        raise ValueError("labels and batch_ids have to be one-dimensional of length n")
    if n == 0:
        raise ValueError("empty paired batch")
    if not tau_view > 0:
        raise ValueError("tau_view > 0")
    with torch.autocast(device_type=a.device.type, enabled=False):
        x, y = a.float(), b.float()
        x = F.normalize(x - x.mean(0, keepdim=True), p=2, dim=1, eps=eps)
        y = F.normalize(y - y.mean(0, keepdim=True), p=2, dim=1, eps=eps)
        d = x - y
        e = F.normalize(d - d.mean(0, keepdim=True), p=2, dim=1, eps=eps)
        logits = (e @ e.T) / tau_view
        lab, bid = labels.to(a.device), batch_ids.to(a.device)
        same_l = lab[:, None].eq(lab[None, :])
        same_b = bid[:, None].eq(bid[None, :])
        pos = same_l & ~same_b
        neg = ~same_l & same_b
        ok = pos.any(1) & neg.any(1)
        low = torch.finfo(logits.dtype).min
        lse_pos = torch.logsumexp(logits.masked_fill(~pos, low), 1)
        lse_all = torch.logsumexp(logits.masked_fill(~(pos | neg), low), 1)
        per = torch.where(ok, lse_all - lse_pos, torch.zeros_like(lse_pos))
        wgt = ok.to(per.dtype)
        loss = (per * wgt).sum() / wgt.sum().clamp_min(1.0)
        if not bool(ok.any()):
            loss = loss + 0.0 * (a.sum() + b.sum())
    if stats is not None:
        stats["valid_anchor_frac"] = ok.float().mean().detach()
        stats["mean_neg_per_anchor"] = ((neg.sum(1).float() * wgt).sum() / wgt.sum().clamp_min(1.0)).detach()
        n_pos, n_neg = pos.sum(1).float(), neg.sum(1).float()
        base = torch.log((n_pos + n_neg).clamp_min(1.0)) - torch.log(n_pos.clamp_min(1.0))
        stats["null_base"] = ((base * wgt).sum() / wgt.sum().clamp_min(1.0)).detach()
    return loss


class EvidenceGate:
    """Per-intervention evidence gate.

    A pair enters L_ccie only while there is evidence that the direction of its effect carries
    information about the perturbation. Without it, a pair whose loss sits at the no-information
    baseline throughout training keeps sending gradient and damages z_c.

        r_k = L_k / b, with b = stats["null_base"] of view_ccie
        R_k <- ema R_k + (1 - ema) r_k, started from the first value, and E_k = 1 - R_k
        g_k = 1 while step < warmup_steps, and clip(E_k / margin, 0, 1) afterwards

    gates(step) returns floats computed from R up to the previous step, so no gradient flows through
    them. A pair with no measurement yet gets 1, that is the ungated behaviour. An unusable batch, in
    which b is zero or NaN, and a loss that is not finite are skipped in the update."""

    def __init__(self, pairs, warmup_steps: int, margin: float = 0.05, ema: float = 0.98):
        pairs = tuple(pairs)
        if not pairs or len(set(pairs)) != len(pairs):
            raise ValueError(f"EvidenceGate pairs {pairs!r}: empty or with duplicates")
        if int(warmup_steps) < 0 or not margin > 0 or not 0.0 <= ema < 1.0:
            raise ValueError(f"EvidenceGate warmup_steps {warmup_steps}, margin {margin}, ema {ema}")
        self.pairs, self.warmup, self.margin, self.ema = pairs, int(warmup_steps), float(margin), float(ema)
        self.ratio: dict = {k: None for k in pairs}

    def evidence(self) -> dict:
        return {k: (float("nan") if r is None else 1.0 - r) for k, r in self.ratio.items()}

    def gates(self, step: int) -> dict:
        if step < self.warmup:
            return {k: 1.0 for k in self.pairs}
        return {k: 1.0 if r is None else min(1.0, max(0.0, (1.0 - r) / self.margin)) for k, r in self.ratio.items()}

    def update(self, losses: dict, base: float) -> None:
        if not (base > 0 and base == base and base != float("inf")):
            return
        for k in self.pairs:
            v = float(losses[k])
            if v != v or v in (float("inf"), float("-inf")):
                continue
            r = v / base
            self.ratio[k] = r if self.ratio[k] is None else self.ema * self.ratio[k] + (1.0 - self.ema) * r


def gate_keys(view_pairs_c, view_pair_n: bool = True) -> tuple:
    """The gate keys: 'c_CN', 'c_CS' and 'c_NS' for the z_c pairs, and 'n_CN' for the z_n C-to-N pair
    when view_pair_n is set."""
    return tuple(f"c_{a}{b}" for a, b in view_pairs_c) + (("n_CN",) if view_pair_n else ())


def null_context(zx_s: torch.Tensor) -> torch.Tensor:
    return zx_s.float().pow(2).sum(-1).mean()


def pvil_loss(zc_C, zx_C, zc_S, zx_S, z_pert, labels, batch_ids, tau, disc_x, disc_c, gamma: float, w: dict) -> dict:
    """Return the value of each term, for logging, and their sum as `total`;
    w = {beta, lambda_view, lambda_null, lambda_x, lambda_c}."""
    z_C = torch.cat([zc_C, zx_C], -1)
    z_S = torch.cat([zc_S, zx_S], -1)
    out = {"task_C": multi_positive_infonce(z_C, z_pert, labels, tau)}
    out["task_S"] = multi_positive_infonce(z_S, z_pert, labels, tau) if w["beta"] > 0 else z_C.new_zeros(())
    out["view"] = view_consistency(zc_C, zc_S)
    out["null"] = null_context(zx_S)
    for k, z, disc in (("x", zx_C, disc_x), ("c", zc_C, disc_c)):
        if w[f"lambda_{k}"] > 0:
            logits = disc(z, z_pert, gamma)
            out[f"inv_{k}"] = F.cross_entropy(logits, batch_ids)
            out[f"disc_acc_{k}"] = (logits.argmax(-1) == batch_ids).float().mean().detach()
        else:
            out[f"inv_{k}"] = z_C.new_zeros(())
    out["total"] = (out["task_C"] + w["beta"] * out["task_S"] + w["lambda_view"] * out["view"]
                    + w["lambda_null"] * out["null"] + w["lambda_x"] * out["inv_x"] + w["lambda_c"] * out["inv_c"])
    return out


VIEW_PAIRS_C = (("C", "N"), ("C", "S"), ("N", "S"))
NULL_TERMS = (("n", "S"), ("b", "N"), ("b", "S"))


def _null(z: dict, k: str, v: str, mode: str) -> torch.Tensor:
    sq = z[v][k].float().pow(2).sum(-1)
    if mode == "share":
        tot = torch.cat([z[v][j] for j in ("c", "n", "b")], -1).float().pow(2).sum(-1).detach()
        sq = sq / tot.clamp_min(1e-8)
    elif mode != "abs":
        raise ValueError(mode)
    return sq.mean()


def check_view_opts(view_mode: str, view_pairs_c, view_center_c: dict | None, view_center_n: str | None,
                    view_negatives: str, view_pair_n: bool = True) -> None:
    """Validate the L_view options, failing before training starts rather than later.

    With view_pair_n set to False the z_n C-to-N term is switched off, and passing view_center_n
    alongside it is a contradiction and fails."""
    if view_mode not in VIEW_MODES:
        raise ValueError(f"pvil.view_mode {view_mode!r}: {VIEW_MODES}")
    if not view_pair_n and view_center_n is not None:
        raise ValueError("pvil.view_pair_n is false, so there is no z_n pair, yet view_center_n is set")
    names = {f"{a}{b}" for a, b in view_pairs_c}
    if view_negatives not in NEG_MODES:
        raise ValueError(f"pvil.view_negatives {view_negatives!r}: {NEG_MODES}")
    if view_mode != "cnce" and (view_center_c or view_center_n is not None or view_negatives != "all"):
        raise ValueError("view_center_c, view_center_n and view_negatives are only used with view_mode cnce")
    for k, v in (view_center_c or {}).items():
        if k not in names:
            raise ValueError(f"the pvil.view_center_c key {k!r} is not in view_pairs_c {sorted(names)}")
        if v not in ("global", "label"):
            raise ValueError(f"pvil.view_center_c[{k}] = {v!r}: global|label")
    if view_center_n not in (None, "global", "label"):
        raise ValueError(f"pvil.view_center_n {view_center_n!r}: global|label")


def pvil3_loss(z: dict, z_pert, labels, batch_ids, tau, discs: dict, gamma: float, w: dict,
               null_mode: str = "abs", view_pairs_c=VIEW_PAIRS_C, view_mode: str = "cos", tau_view: float = 0.1,
               view_center_c: dict | None = None, view_center_n: str | None = None, view_negatives: str = "all",
               view_pair_n: bool = True, view_gate: dict | None = None, align_view: str = "C",
               align_comps: tuple = ("c", "n")) -> dict:
    """z[view][comp], with view in C, N, S and comp in c, n, b.

    discs = {comp: BatchDiscriminator}, needed only for the components whose lambda is positive, and
    w = {beta, lambda_view, lambda_null, lambda_b, lambda_c, lambda_n}.

    When z holds no "C" but only "M", the paired terms (task_C, task_S, view, null) and the
    adversarial terms are all set to zero and only lambda_mix task_M is used; every adversarial
    lambda then has to be zero.

    view_center_c = {"CN": "global", "CS": "label", ...}, where a pair that is absent is centred
    globally; view_center_n is the centring of the z_n C-to-N term (None = global); and
    view_negatives is "all" or "batch", the latter restricting the negatives to the same batch
    through batch_ids.

    view_gate = {key of gate_keys(...): float in [0, 1]}, from EvidenceGate.gates. When it is given,
    out["view"], the value that enters the loss, is mean_c(g L_c) + g_n L_n, while view_c_*, view_c
    and view_n keep their unweighted values for comparison. With None, nothing is gated.

    With w["lambda_align"] positive, lambda_align CORAL(e, batch_ids) is added, where e concatenates
    the align_comps components of z[align_view]; by default that is [z_c;z_n](C), the inference
    embedding. The CORAL term is the `coral_loss` of the Deep CORAL baseline."""
    if view_gate is not None and view_mode != "ccie":
        raise ValueError(f"view_gate is only used with view_mode ccie, not {view_mode!r}")
    paired = "C" in z
    if paired:
        cat = {v: torch.cat([z[v]["c"], z[v]["n"]], -1) for v in ("C", "S")}
        zero = cat["C"].new_zeros(())
        out = {"task_C": multi_positive_infonce(cat["C"], z_pert, labels, tau)}
        out["task_S"] = multi_positive_infonce(cat["S"], z_pert, labels, tau) if w["beta"] > 0 else zero
        vk = {"mode": view_mode, "labels": labels, "tau_view": tau_view}
        if view_negatives != "all":
            vk.update(negatives=view_negatives, batch_ids=batch_ids)
        if view_mode in ("cie", "ccie"):
            vk.update(batch_ids=batch_ids)
        centers = view_center_c or {}
        sts = []
        for a, b in view_pairs_c:
            st: dict = {}
            out[f"view_c_{a}{b}"] = view_consistency(z[a]["c"], z[b]["c"], **vk, stats=st, center=centers.get(f"{a}{b}"))
            sts.append(st)
        out["view_c"] = torch.stack([out[f"view_c_{a}{b}"] for a, b in view_pairs_c]).mean()
        out["view_n"] = view_consistency(z["C"]["n"], z["N"]["n"], **vk, center=view_center_n) if view_pair_n else zero
        if view_gate is None:
            out["view"] = out["view_c"] + out["view_n"]
        else:
            keys = gate_keys(view_pairs_c, view_pair_n)
            if set(view_gate) != set(keys):
                raise ValueError(f"view_gate keys {sorted(view_gate)} != {sorted(keys)}")
            g = {k: float(view_gate[k]) for k in keys}
            if any(not 0.0 <= v <= 1.0 for v in g.values()):
                raise ValueError(f"view_gate values have to lie in [0, 1]: {g}")
            gated_c = torch.stack([g[f"c_{a}{b}"] * out[f"view_c_{a}{b}"] for a, b in view_pairs_c]).mean()
            out["view"] = gated_c + (g["n_CN"] * out["view_n"] if view_pair_n else zero)
            for k, v in g.items():
                out[f"gate_{k}" if k.startswith("c_") else "gate_n"] = torch.tensor(v, dtype=torch.float32, device=zero.device)
        if sts and sts[0]:
            out["view_valid_frac"] = torch.stack([s["valid_anchor_frac"] for s in sts]).min()
            out["view_neg_per_anchor"] = torch.stack([s["mean_neg_per_anchor"] for s in sts]).min()
            if "null_base" in sts[0]:
                out["view_base"] = sts[0]["null_base"]
        for k, v in NULL_TERMS:
            out[f"null_{k}{v}"] = _null(z, k, v, null_mode)
        out["null"] = sum(out[f"null_{k}{v}"] for k, v in NULL_TERMS)
        total = (w.get("task_c_weight", 1.0) * out["task_C"] + w["beta"] * out["task_S"] + w["lambda_view"] * out["view"]
                 + w["lambda_null"] * out["null"])
    else:
        assert "M" in z and w.get("lambda_mix", 0.0) > 0, "without paired views, the mixed-view task term is required"
        assert all(w.get(f"lambda_{k}", 0.0) == 0 for k in ("b", "c", "n", "cat", "task_n", "align")), \
            "the adversarial, z_n and alignment terms need paired views"
        zero = z["M"]["c"].new_zeros(())
        out = {k: zero for k in ("task_C", "task_S", "view_c", "view_n", "view", "null")}
        out.update({f"null_{k}{v}": zero for k, v in NULL_TERMS})
        total = zero
        cat = {"C": z["M"]["c"]}
    lam_mix = w.get("lambda_mix", 0.0)
    if lam_mix > 0:
        out["task_M"] = multi_positive_infonce(torch.cat([z["M"]["c"], z["M"]["n"]], -1), z_pert, labels, tau)
        total = total + lam_mix * out["task_M"]
    else:
        out["task_M"] = cat["C"].new_zeros(())
    lam_tn = w.get("lambda_task_n", 0.0)
    if lam_tn > 0:
        dn = z["C"]["n"].shape[-1]
        out["task_n"] = multi_positive_infonce(z["C"]["n"], z_pert[:, -dn:], labels, tau)
        total = total + lam_tn * out["task_n"]
    else:
        out["task_n"] = cat["C"].new_zeros(())
    for k in ("b", "c", "n"):
        lam = w.get(f"lambda_{k}", 0.0)
        if lam > 0:
            logits = discs[k](z["C"][k], z_pert, gamma)
            out[f"inv_{k}"] = F.cross_entropy(logits, batch_ids)
            out[f"disc_acc_{k}"] = (logits.argmax(-1) == batch_ids).float().mean().detach()
            total = total + lam * out[f"inv_{k}"]
        else:
            out[f"inv_{k}"] = cat["C"].new_zeros(())
    lam_cat = w.get("lambda_cat", 0.0)
    if lam_cat > 0:
        logits = discs["cat"](cat["C"], z_pert, gamma)
        out["inv_cat"] = F.cross_entropy(logits, batch_ids)
        out["disc_acc_cat"] = (logits.argmax(-1) == batch_ids).float().mean().detach()
        total = total + lam_cat * out["inv_cat"]
    else:
        out["inv_cat"] = cat["C"].new_zeros(())
    lam_al = w.get("lambda_align", 0.0)
    if lam_al > 0:
        check_align_opts(align_view, align_comps)
        e = torch.cat([z[align_view][k] for k in align_comps], -1)
        out["align"] = coral_loss(e, batch_ids)
        total = total + lam_al * out["align"]
    else:
        out["align"] = cat["C"].new_zeros(())
    out["total"] = total
    return out


ALIGN_VIEWS = ("C", "S")
ALIGN_COMPS = (("c", "n"), ("c",))


def check_align_opts(align_view: str, align_comps) -> None:
    """Validate the options of the alignment term, failing before training starts."""
    if align_view not in ALIGN_VIEWS:
        raise ValueError(f"align_view {align_view!r}: {ALIGN_VIEWS}")
    if tuple(align_comps) not in ALIGN_COMPS:
        raise ValueError(f"align_comps {tuple(align_comps)!r}: {ALIGN_COMPS}")


B2_MIX_VIEWS = ("C", "S", "CD", "SD")
ADV_KEYS = ("lambda_b", "lambda_c", "lambda_n", "lambda_cat")


def needs_pairs(w: dict) -> bool:
    """Whether the paired C, N and S forward pass is needed: False when the only task term is the
    mixed view M and every paired and adversarial term is zero."""
    keys = ("task_c_weight", "beta", "lambda_view", "lambda_null", "lambda_task_n", "lambda_align") + ADV_KEYS
    return any(w.get(k, 1.0 if k == "task_c_weight" else 0.0) > 0 for k in keys)


def check_v4(w: dict, mix_views) -> None:
    """Validate a mixed-view config: the only task term is the mixed-view MPC of the baseline, with
    lambda_mix at 1, and there is no S-view task term (beta), no pure C task term and no adversarial
    term."""
    bad = []
    if w.get("beta", 0.0) != 0:
        bad.append("beta is not used here and has to be 0")
    if w.get("task_c_weight", 1.0) != 0:
        bad.append("task_c_weight has to be 0")
    if w.get("lambda_mix", 0.0) != 1.0:
        bad.append("lambda_mix has to be 1, which keeps the loss at the scale of the baseline")
    if tuple(mix_views) != B2_MIX_VIEWS:
        bad.append(f"mix_views has to be {B2_MIX_VIEWS}, as in the baseline")
    bad += [f"{k} has to be 0: there is no adversarial term here" for k in ADV_KEYS + ("lambda_task_n",) if w.get(k, 0.0) != 0]
    if bad:
        raise ValueError("invalid mixed-view config: " + "; ".join(bad))
