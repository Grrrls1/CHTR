"""Opt-in stroke-to-point conditioning; legacy modules and checkpoints stay intact.

The source stage has no new parameters. The point stage keeps the old masked
image, full causal history, absolute positions, heads and stopping rules.
"""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .ordered_stroke import OrderedStrokeModel
from .single_stroke import SingleStrokeModel


MODE = 'single_stroke_xy_width_bridge_v1'
VARIANTS = ('none', 'token', 'token_spatial')


@dataclass
class StrokeCondition:
    stroke_tokens: torch.Tensor
    pixel_features: torch.Tensor = None
    mask_probabilities: torch.Tensor = None

    def index_select(self, indices):
        return StrokeCondition(*(None if value is None else value.index_select(0, indices)
                                 for value in (self.stroke_tokens, self.pixel_features,
                                               self.mask_probabilities)))


class BridgeStrokeModel(OrderedStrokeModel):
    """Same state_dict as OrderedStrokeModel; expose the current causal query."""
    def heads(self, x, pixel_features):
        output = super().heads(x, pixel_features)
        output.update(stroke_tokens=self.norm(x), pixel_features=pixel_features)
        return output

    @torch.no_grad()
    def generate(self, images, max_strokes=None, threshold=.5):
        # Deliberately separate from the historical generator: do not install
        # hooks, monkey-patch the legacy model or change its return signature.
        if self.training:
            raise ValueError('call eval() before generation')
        cap = self.max_strokes if max_strokes is None else max_strokes
        if (type(cap) is not int or not 1 <= cap <= self.max_strokes
                or not 0 < threshold < 1):
            raise ValueError('invalid cap or validity threshold')
        if (images.shape[1:] != (1, 256, 256) or not torch.isfinite(images).all()
                or (images < 0).any() or (images > 1).any()):
            raise ValueError('expected finite Bx1x256x256 grayscale in [0,1]')
        visual = self.visual(images)
        live = torch.arange(len(images), device=images.device)
        history = images.new_zeros(len(images), 0, self.dim)
        collected = [dict(masks=[], boxes=[], starts=[], confidences=[], stroke_tokens=[])
                     for _ in images]
        results = [None] * len(images)
        while len(live):
            current = tuple(value.index_select(0, live) for value in visual)
            active = torch.ones(history.shape[:2], dtype=torch.bool, device=images.device)
            output = self.decode(current, history, active)
            confidence = output['valid_logits'][:, -1].sigmoid()
            masks = F.interpolate(output['mask_logits'][:, -1:], (256, 256),
                                  mode='bilinear', align_corners=False)[:, 0].sigmoid()
            keep = []
            for j, original in enumerate(live.tolist()):
                data = collected[original]
                stopped = bool(confidence[j] < threshold)
                capped = len(data['masks']) >= cap
                if stopped or capped:
                    results[original] = dict(
                        masks=torch.stack(data['masks']) if data['masks'] else images.new_zeros(0, 256, 256),
                        boxes=torch.stack(data['boxes']) if data['boxes'] else images.new_zeros(0, 4),
                        starts=torch.stack(data['starts']) if data['starts'] else images.new_zeros(0, 3),
                        confidences=torch.stack(data['confidences']) if data['confidences'] else images.new_zeros(0),
                        stroke_tokens=torch.stack(data['stroke_tokens']) if data['stroke_tokens'] else images.new_zeros(0, self.dim),
                        # One shared image feature map, not one copy per stroke.
                        pixel_features=visual[1][original],
                        terminated=stopped, truncated=not stopped,
                        stop_reason='invalid' if stopped else 'stroke_cap')
                else:
                    for key, value in (('masks', masks[j]), ('boxes', output['boxes'][j, -1]),
                                       ('starts', output['starts'][j, -1]), ('confidences', confidence[j]),
                                       ('stroke_tokens', output['stroke_tokens'][j, -1])):
                        data[key].append(value.clone())
                    keep.append(j)
            if not keep:
                break
            indices = torch.tensor(keep, device=images.device)
            feedback = self.history_encoder((masks[indices] >= .5).to(images.dtype))
            history = torch.cat([history[indices], feedback[:, None]], 1)
            live = live[indices]
        return results


class ConditionEncoder(nn.Module):
    def __init__(self, source_dim, dim, variant, spatial_grid, mask_floor):
        super().__init__()
        self.source_dim, self.variant = source_dim, variant
        self.spatial_grid, self.mask_floor = spatial_grid, mask_floor
        self.token = nn.Sequential(nn.LayerNorm(source_dim), nn.Linear(source_dim, dim),
                                   nn.GELU(), nn.Linear(dim, dim))
        if variant == 'token_spatial':
            self.spatial = nn.Sequential(nn.Linear(source_dim + 3, dim), nn.GELU(),
                                        nn.Linear(dim, dim), nn.LayerNorm(dim))

    def forward(self, condition):
        if not isinstance(condition, StrokeCondition):
            raise ValueError('enabled bridge requires explicit StrokeCondition')
        token = condition.stroke_tokens
        if (token.ndim != 2 or token.shape[1] != self.source_dim
                or not torch.isfinite(token).all()):
            raise ValueError('invalid Bxsource_dim stroke tokens')
        query = self.token(token)[:, None]
        if self.variant == 'token':
            return query
        pixels, mask = condition.pixel_features, condition.mask_probabilities
        if (pixels is None or mask is None or pixels.ndim != 4 or mask.ndim != 3
                or pixels.shape[:2] != (len(token), self.source_dim)
                or len(mask) != len(token) or min(*pixels.shape[-2:], *mask.shape[-2:]) < 1
                or not torch.isfinite(pixels).all() or not torch.isfinite(mask).all()
                or (mask < 0).any() or (mask > 1).any()):
            raise ValueError('invalid image features or soft mask probabilities')
        if any(value.device != token.device or value.dtype != token.dtype for value in (pixels, mask)):
            raise ValueError('all bridge inputs must have the same device and dtype')
        probability = F.interpolate(mask[:, None], pixels.shape[-2:], mode='bilinear', align_corners=False)
        weight = self.mask_floor + (1 - self.mask_floor) * probability
        pool = lambda value: F.adaptive_avg_pool2d(value, self.spatial_grid)
        feature = pool(pixels * weight) / pool(weight).clamp_min(self.mask_floor)
        occupancy = pool(probability)
        g = self.spatial_grid
        axis = (torch.arange(g, device=token.device, dtype=token.dtype) + .5) / g
        y, x = torch.meshgrid(axis, axis, indexing='ij')
        coordinates = torch.stack((x, y))[None].expand(len(token), -1, -1, -1)
        spatial = torch.cat((feature, coordinates, occupancy), 1).flatten(2).transpose(1, 2)
        return torch.cat((query, self.spatial(spatial)), 1)


class BridgeResidual(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, dropout=0., batch_first=True)
        self.output = nn.Linear(dim, dim)
        # Only this projection is zero. Query/key/value paths remain nonzero so
        # they receive gradients after the residual output starts learning.
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x, condition):
        update = self.attention(self.norm(x), condition, condition, need_weights=False)[0]
        return x + self.output(update)


@dataclass
class PointMemory:
    visual: list
    condition: torch.Tensor

    def index_select(self, indices):
        return PointMemory([value.index_select(0, indices) for value in self.visual],
                           None if self.condition is None else self.condition.index_select(0, indices))


class BridgePointModel(SingleStrokeModel):
    def __init__(self, *, bridge_variant='token_spatial', source_dim=64,
                 spatial_grid=4, mask_floor=.05, **model):
        super().__init__(**model)
        if (bridge_variant not in VARIANTS or type(source_dim) is not int or source_dim < 1
                or type(spatial_grid) is not int or spatial_grid < 1 or not 0 < mask_floor <= 1):
            raise ValueError('invalid bridge configuration')
        self.bridge_config = dict(bridge_variant=bridge_variant, source_dim=source_dim,
                                  spatial_grid=spatial_grid, mask_floor=mask_floor)
        self.bridge_variant = bridge_variant
        if bridge_variant != 'none':
            dim, heads = self.xy_head.in_features, self.layers[0].self_attn.num_heads
            # Common modules consume the same RNG sequence in token and
            # token_spatial pilots; the optional spatial MLP is created last.
            self.bridge_layers = nn.ModuleList([BridgeResidual(dim, heads) for _ in self.layers])
            self.bridge_encoder = ConditionEncoder(source_dim, dim, bridge_variant, spatial_grid, mask_floor)

    def initialize_base(self, state):
        # Load all legacy weights strictly; never silently accept unexpected or
        # missing base parameters and never overwrite new bridge initialization.
        own = self.state_dict()
        base = {key: value for key, value in own.items() if not key.startswith('bridge_')}
        if set(state) != set(base) or any(state[key].shape != base[key].shape for key in base):
            raise ValueError('base point checkpoint keys/shapes differ')
        own.update(state)
        self.load_state_dict(own, strict=True)

    def encode(self, images, condition=None):
        encoded = None if self.bridge_variant == 'none' else self.bridge_encoder(condition)
        if encoded is not None and len(encoded) != len(images):
            raise ValueError('condition/image batch mismatch')
        return PointMemory(self.visual(images), encoded)

    def decode(self, memory, history, active):
        if not isinstance(memory, PointMemory):
            raise ValueError('bridge decoder requires encoded PointMemory')
        if self.bridge_variant == 'none':
            return super().decode(memory.visual, history, active)
        b, n, _ = history.shape
        if (n > self.max_points or active.shape != (b, n) or n < 1
                or not bool(active[:, 0].all()) or memory.condition is None
                or len(memory.condition) != b):
            raise ValueError('invalid history, padding or bridge batch')
        x = torch.cat([self.bos.expand(b, -1, -1), self.point_embedding(history)], 1)
        x = x + self.position(torch.arange(n + 1, device=x.device))[None]
        padding = torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=x.device), ~active], 1)
        for layer, bridge in zip(self.layers, self.bridge_layers):
            x = bridge(layer(x, memory.visual, padding), memory.condition)
        x = self.norm(x[:, 1:])
        geometry = torch.cat([self.xy_head(x).sigmoid(), F.softplus(self.width_head(x)) + 1e-6], -1)
        return dict(points=geometry, valid_logits=self.valid_head(x).squeeze(-1))

    def forward(self, images, history, active, condition=None):
        return self.decode(self.encode(images, condition), history, active)

    @torch.no_grad()
    def generate(self, images, first_points, max_points=None, threshold=.5, *, condition=None):
        if self.training:
            raise ValueError('call eval() before generation')
        cap = self.max_points if max_points is None else max_points
        if type(cap) is not int or not 1 <= cap <= self.max_points or not 0 < threshold < 1:
            raise ValueError('invalid generation cap or threshold')
        if (first_points.shape != (len(images), 3) or not torch.isfinite(first_points).all()
                or (first_points[:, :2] < 0).any() or (first_points[:, :2] > 1).any()
                or (first_points[:, 2] <= 0).any()):
            raise ValueError('invalid normalized first point')
        memory = self.encode(images, condition)
        live = torch.arange(len(images), device=images.device)
        points = first_points[:, None].clone()
        results = [None] * len(images)
        while len(live):
            output = self.decode(memory.index_select(live), points,
                                 torch.ones(points.shape[:2], device=points.device, dtype=torch.bool))
            probabilities = output['valid_logits'][:, -1].sigmoid()
            stopped = probabilities < threshold
            finished = stopped | torch.full_like(stopped, points.shape[1] >= cap)
            for j in finished.nonzero(as_tuple=False).flatten().tolist():
                reason = 'invalid' if bool(stopped[j]) else 'point_cap'
                results[int(live[j])] = dict(points=points[j].clone(), stop_reason=reason,
                    terminated=reason == 'invalid', truncated=reason == 'point_cap',
                    next_validity=float(probabilities[j]))
            keep = (~finished).nonzero(as_tuple=False).flatten()
            if not len(keep):
                break
            points = torch.cat([points.index_select(0, keep), output['points'][:, -1:].index_select(0, keep)], 1)
            live = live.index_select(0, keep)
        return results


@torch.no_grad()
def recover_bridge_trajectories(stroke_model, point_model, images, max_strokes=None,
                                max_points=None, stroke_threshold=.5, point_threshold=.5,
                                point_batch_size=32):
    if stroke_model.training or point_model.training or point_batch_size < 1:
        raise ValueError('eval models and positive point batch size required')
    instances = stroke_model.generate(images, max_strokes=max_strokes, threshold=stroke_threshold)
    output = [dict(instances=result, strokes=[], terminated=result['terminated'], truncated=result['truncated'])
              for result in instances]
    owners = [(i, k) for i, result in enumerate(instances) for k in range(len(result['starts']))]
    for offset in range(0, len(owners), point_batch_size):
        group = owners[offset:offset + point_batch_size]
        inputs = torch.stack([torch.where(instances[i]['masks'][k][None] >= .5,
                                           images[i], torch.ones_like(images[i])) for i, k in group])
        starts = torch.stack([instances[i]['starts'][k] for i, k in group])
        context = None
        if point_model.bridge_variant != 'none':
            context = StrokeCondition(torch.stack([instances[i]['stroke_tokens'][k] for i, k in group]))
            if point_model.bridge_variant == 'token_spatial':
                context.pixel_features = torch.stack([instances[i]['pixel_features'] for i, _ in group])
                context.mask_probabilities = torch.stack([instances[i]['masks'][k] for i, k in group])
        paths = point_model.generate(inputs, starts, max_points=max_points,
                                     threshold=point_threshold, condition=context)
        for (i, _), path in zip(group, paths):
            output[i]['strokes'].append(path)
    return output
