import torch
torch.set_float32_matmul_precision('high')
import torch.nn as nn
import torch.nn.functional as F
import copy
import math
from dataclasses import dataclass
from torch_geometric.nn import MessagePassing, GATv2Conv, global_mean_pool, global_max_pool
import pandas as pd
import json
from tqdm import tqdm

# ============================================================================
# 1. Вспомогательные функции для Christopher's Jewel
# ============================================================================

def apply_generators(states: torch.Tensor, actions: torch.Tensor, generators: torch.Tensor) -> torch.Tensor:
    """
    Применяет генераторы (перестановки) к состояниям.
    states: (batch, N) - текущие состояния
    actions: (batch, k) - индексы применяемых генераторов (от 0 до 11)
    generators: (num_actions, N) - тензор с генераторами
    returns: (batch, k, N) - новые состояния
    """
    device = states.device
    actions = actions.to(device)
    generators = generators.to(device)
    batch, k = actions.shape
    gen_perms = generators[actions]  # (batch, k, N)
    expanded_states = states.unsqueeze(1).expand(-1, k, -1)
    return torch.gather(expanded_states, 2, gen_perms)

def as_batched_long(states: torch.Tensor, n: int = 48, device: torch.device = None, normalize: bool = False) -> torch.Tensor:
    if device is not None:
        states = states.to(device)
    return states.long()

# ============================================================================
# 2. Dual-stream GNN Encoder
# ============================================================================

class DualStreamGNNEncoder(nn.Module):
    FORWARD_EDGE = 0
    BACKWARD_EDGE = 1
    SELF_EDGE = 2

    def __init__(self, n: int, d_model: int, num_layers: int = 2, dropout: float = 0.1, validate_states: bool = False):
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError("d_model must be even for dual streams")
        self.n = n
        self.d_model = d_model
        self.stream_dim = d_model // 2
        self.validate_states = validate_states

        self.value_node_emb = nn.Sequential(
            nn.Linear(2, self.stream_dim), nn.GELU(), nn.Linear(self.stream_dim, self.stream_dim),
        )
        self.position_node_emb = nn.Sequential(
            nn.Linear(2, self.stream_dim), nn.GELU(), nn.Linear(self.stream_dim, self.stream_dim),
        )

        self.value_edge_emb = nn.Embedding(3, d_model)
        self.pos_edge_emb = nn.Embedding(3, d_model)

        self.value_convs = nn.ModuleList([
            GATv2Conv(in_channels=self.stream_dim, out_channels=self.stream_dim, edge_dim=d_model,
                      heads=4, concat=False, dropout=dropout, add_self_loops=False)
            for _ in range(num_layers)
        ])
        self.pos_convs = nn.ModuleList([
            GATv2Conv(in_channels=self.stream_dim, out_channels=self.stream_dim, edge_dim=d_model,
                      heads=4, concat=False, dropout=dropout, add_self_loops=False)
            for _ in range(num_layers)
        ])
        self.value_norms = nn.ModuleList([nn.LayerNorm(self.stream_dim) for _ in range(num_layers)])
        self.pos_norms = nn.ModuleList([nn.LayerNorm(self.stream_dim) for _ in range(num_layers)])

        self.register_buffer("value_edge_index_template", self._build_value_edges(n), persistent=False)
        self.register_buffer("value_edge_type_template", self._build_value_edge_types(n), persistent=False)
        self.register_buffer("pos_edge_type_template", self._build_position_edge_types(n), persistent=False)

        readout_dim = d_model * 6
        self.readout_proj = nn.Sequential(
            nn.Linear(readout_dim, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, d_model),
        )
        self.out_norm = nn.LayerNorm(d_model)

    def _build_value_edges(self, n: int) -> torch.Tensor:
        edges = []
        for val in range(n - 1):
            edges.append([val, val + 1])
            edges.append([val + 1, val])
        for val in range(n):
            edges.append([val, val])
        return torch.tensor(edges, dtype=torch.long).t().contiguous()

    def _build_value_edge_types(self, n: int) -> torch.Tensor:
        return torch.tensor([self.FORWARD_EDGE, self.BACKWARD_EDGE] * (n - 1) + [self.SELF_EDGE] * n, dtype=torch.long)

    def _build_position_edge_types(self, n: int) -> torch.Tensor:
        return torch.cat([
            torch.full((n - 1,), self.FORWARD_EDGE, dtype=torch.long),
            torch.full((n - 1,), self.BACKWARD_EDGE, dtype=torch.long),
            torch.full((n,), self.SELF_EDGE, dtype=torch.long),
        ])

    def _build_position_edges(self, x: torch.Tensor) -> torch.Tensor:
        batch, n = x.shape
        device = x.device
        pos_idx = torch.arange(n, device=device)
        left_pos = pos_idx[:-1].unsqueeze(0).expand(batch, -1)
        right_pos = pos_idx[1:].unsqueeze(0).expand(batch, -1)
        edges_lr = torch.stack([left_pos, right_pos], dim=-1)
        edges_rl = torch.stack([right_pos, left_pos], dim=-1)
        self_vals = torch.arange(n, device=device).view(1, n, 1).expand(batch, -1, -1)
        edges_self = torch.cat([self_vals, self_vals], dim=-1)
        edges = torch.cat([edges_lr, edges_rl, edges_self], dim=1).reshape(batch * (3 * n - 2), 2).t().contiguous()
        offsets = torch.arange(batch, device=device).repeat_interleave(3 * n - 2) * n
        return edges + offsets.unsqueeze(0)

    def _batched_value_edges(self, batch: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        edge_index = self.value_edge_index_template.to(device).repeat(1, batch)
        per_graph_edges = self.value_edge_index_template.shape[1]
        offsets = torch.arange(batch, device=device).repeat_interleave(per_graph_edges) * self.n
        edge_index = edge_index + offsets.unsqueeze(0)
        edge_type = self.value_edge_type_template.to(device).repeat(batch)
        return edge_index, edge_type

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, n = x.shape
        device = x.device

        positions = torch.empty(batch, n, device=device, dtype=torch.float32)
        pos_tensor = torch.arange(n, device=device, dtype=torch.float32).unsqueeze(0).expand(batch, -1)
        positions.scatter_(1, x, pos_tensor)
        values = torch.arange(n, device=device, dtype=torch.float32).unsqueeze(0).expand(batch, -1)

        value_feats = torch.stack([values / max(1, n - 1), positions / max(1, n - 1)], dim=-1)
        pos_feats = torch.stack([positions / max(1, n - 1), values / max(1, n - 1)], dim=-1)
        h_value = self.value_node_emb(value_feats).reshape(batch * n, self.stream_dim)
        h_pos = self.position_node_emb(pos_feats).reshape(batch * n, self.stream_dim)

        graph_batch = torch.arange(batch, device=device).repeat_interleave(n)
        value_edges, value_edge_types = self._batched_value_edges(batch, device)
        value_edge_attr = self.value_edge_emb(value_edge_types)
        pos_edges = self._build_position_edges(x)
        pos_edge_attr = self.pos_edge_emb(self.pos_edge_type_template.to(device).repeat(batch))

        for v_conv, v_norm, p_conv, p_norm in zip(self.value_convs, self.value_norms, self.pos_convs, self.pos_norms, strict=True):
            h_value = F.gelu(v_norm(v_conv(h_value, value_edges, edge_attr=value_edge_attr) + h_value))
            h_pos = F.gelu(p_norm(p_conv(h_pos, pos_edges, edge_attr=pos_edge_attr) + h_pos))

        h = torch.cat([h_value, h_pos], dim=-1)
        h_nodes = h.reshape(batch, n, self.d_model)
        top_values = x[:, 0]
        bottom_values = x[:, -1]
        batch_idx = torch.arange(batch, device=device)
        special = torch.cat([
            h_nodes[batch_idx, top_values], h_nodes[batch_idx, bottom_values],
            h_nodes[:, 0], h_nodes[:, n - 1],
        ], dim=-1)
        pooled = torch.cat([global_mean_pool(h, graph_batch), global_max_pool(h, graph_batch), special], dim=-1)
        return self.out_norm(self.readout_proj(pooled))


# ============================================================================
# 3. Multi-hop MPNN Neighbor Aggregator
# ============================================================================

@dataclass
class MPNNConfig:
    max_neighbors_per_hop: int = 12
    num_hops: int = 3
    use_stratified_sampling: bool = False
    adaptive_to_n: bool = False
    use_policy_sampling: bool = True
    policy_topk_fraction: float = 0.5
    max_frontier_states: int = 100000


class MPNNNeighborAggregator(MessagePassing):
    def __init__(self, d_model: int, num_actions: int, config: MPNNConfig, dropout: float = 0.1):
        super().__init__(aggr="mean", flow="source_to_target")
        self.config = copy.deepcopy(config)
        self.d_model = d_model
        self.num_actions = num_actions          # FIXED: сохраняем явно
        self.action_emb = nn.Embedding(num_actions, d_model)
        self.hop_emb = nn.Embedding(config.num_hops + 1, d_model)
        self.msg_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model * 3, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
            )
            for _ in range(config.num_hops)
        ])
        self.update_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
            )
            for _ in range(config.num_hops)
        ])
        self.hop_attention = nn.MultiheadAttention(d_model, num_heads=4, dropout=dropout, batch_first=True)
        self.hop_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.out_proj = nn.Linear(d_model, d_model)
        self._active_msg_mlp: nn.Module | None = None

    def _get_adaptive_k(self, n: int, hop: int) -> int:
        # FIXED: теперь максимум – число действий, а не n-1
        base_k = self.config.max_neighbors_per_hop
        if self.config.adaptive_to_n:
            base_k = min(base_k, self.num_actions)
            base_k = max(1, int(math.ceil(base_k / (hop + 1))))
        return min(max(1, base_k), self.num_actions)

    def _actions_for_frontier(self, states: torch.Tensor, k: int,
                              policy_logits: torch.Tensor | None,
                              root_ids: torch.Tensor) -> torch.Tensor:
        # FIXED: используем фиксированный список действий 0..num_actions-1
        frontier_size, n = states.shape
        device = states.device
        all_actions = torch.arange(self.num_actions, device=device)  # 0..11
        if k >= self.num_actions:
            return all_actions.view(1, -1).expand(frontier_size, -1)

        if self.config.use_policy_sampling and policy_logits is not None:
            root_policy = policy_logits.index_select(0, root_ids)   # (frontier, num_actions)
            top_count = min(k, max(1, int(round(k * self.config.policy_topk_fraction))))
            top_actions = torch.topk(root_policy, k=top_count, dim=1).indices  # без +2
            if top_count == k:
                return top_actions.sort(dim=1).values
            remaining_k = k - top_count
            probs = F.softmax(root_policy, dim=1)
            stratified = torch.multinomial(probs, num_samples=remaining_k, replacement=False)
            return torch.cat([top_actions, stratified], dim=1)[:, :k]

        # Если без политики – просто случайный выбор k действий из доступных
        perm = torch.rand(frontier_size, self.num_actions, device=device).argsort(dim=1)[:, :k]
        return perm

    def _cap_frontier(self, flat_neighbors, child_root_ids, flat_actions, batch_size):
        # ... без изменений ...
        max_total = int(self.config.max_frontier_states)
        if max_total <= 0 or flat_neighbors.shape[0] <= max_total:
            return flat_neighbors, child_root_ids, flat_actions
        per_root = max(1, math.ceil(max_total / max(1, batch_size)))
        num_items = child_root_ids.numel()
        random_tie_break = torch.rand(num_items, device=child_root_ids.device, dtype=torch.float64)
        sort_key = child_root_ids.to(torch.float64) * 2.0 + random_tie_break
        order = torch.argsort(sort_key)
        sorted_roots = child_root_ids.index_select(0, order)
        new_group = torch.ones(num_items, dtype=torch.bool, device=child_root_ids.device)
        new_group[1:] = sorted_roots[1:] != sorted_roots[:-1]
        positions = torch.arange(num_items, device=child_root_ids.device)
        group_starts = torch.where(new_group, positions, torch.zeros_like(positions))
        group_starts = torch.cummax(group_starts, dim=0).values
        rank_within_root = positions - group_starts
        keep_order = order[rank_within_root < per_root][:max_total]
        return (
            flat_neighbors.index_select(0, keep_order),
            child_root_ids.index_select(0, keep_order),
            flat_actions.index_select(0, keep_order),
        )

    def message(self, child_j: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        if self._active_msg_mlp is None:
            raise RuntimeError("MPNN message MLP was not set before propagate().")
        return self._active_msg_mlp(torch.cat([child_j, edge_attr], dim=-1))

    def forward(self, x_center, states, model, generators, policy_logits=None):
        batch, n = states.shape
        device = states.device
        center_node_count = batch
        hop_outputs = [x_center]
        frontier_states = states
        frontier_root_ids = torch.arange(batch, device=device)

        for hop_idx in range(self.config.num_hops):
            k = self._get_adaptive_k(n, hop_idx)
            actions = self._actions_for_frontier(frontier_states, k, policy_logits, frontier_root_ids)
            k_eff = actions.shape[1]
            neighbors = apply_generators(frontier_states, actions, generators)  # FIXED: передаём generators
            flat_neighbors = neighbors.reshape(-1, n)
            child_root_ids = frontier_root_ids.repeat_interleave(k_eff)
            flat_actions = actions.reshape(-1)

            flat_neighbors, child_root_ids, flat_actions = self._cap_frontier(
                flat_neighbors, child_root_ids, flat_actions, batch
            )

            total_children = flat_neighbors.shape[0]
            chunk_size = 12000
            aggregated = torch.zeros(center_node_count, self.d_model, device=device, dtype=torch.float32)
            count = torch.zeros(center_node_count, 1, device=device, dtype=torch.float32)

            for start in range(0, total_children, chunk_size):
                end = min(start + chunk_size, total_children)
                chunk_states = flat_neighbors[start:end]
                chunk_actions = flat_actions[start:end]
                chunk_roots = child_root_ids[start:end]

                child_emb = torch.utils.checkpoint.checkpoint(
                    model.encode_state, chunk_states, use_reentrant=False
                )
                act_feat = self.action_emb(chunk_actions)       # FIXED: не вычитаем 2
                hop_feat = self.hop_emb(torch.full((child_emb.shape[0],), hop_idx + 1, device=device, dtype=torch.long))
                edge_attr = torch.cat([act_feat, hop_feat], dim=-1)
                messages = self.msg_mlps[hop_idx](torch.cat([child_emb, edge_attr], dim=-1))

                aggregated.scatter_add_(0, chunk_roots.unsqueeze(1).expand_as(messages), messages.float())
                count.scatter_add_(0, chunk_roots.unsqueeze(1), torch.ones_like(messages[:, :1], dtype=torch.float32))

            aggregated = aggregated / count.clamp(min=1.0)
            # torch.cuda.empty_cache()

            updated = self.update_mlps[hop_idx](torch.cat([x_center, aggregated], dim=-1))
            hop_outputs.append(updated)

            frontier_states = flat_neighbors
            frontier_root_ids = child_root_ids

        all_hops = torch.stack(hop_outputs, dim=1)
        query = self.hop_query.expand(batch, -1, -1)
        attended, _ = self.hop_attention(query, all_hops, all_hops)
        return self.out_proj(attended.squeeze(1))


# ============================================================================
# 4. Полная модель ChristopherJewelRLModel
# ============================================================================

class ChristopherJewelRLModel(nn.Module):
    def __init__(self, n: int, num_actions: int, d_model: int, encoder_type: str,
                 mpnn_config: MPNNConfig | None = None, num_layers: int = 2,
                 dropout: float = 0.1, validate_states: bool = False):
        super().__init__()
        self.n = n
        self.num_actions = num_actions
        self.d_model = d_model
        self.encoder_type = encoder_type
        self.num_layers = num_layers
        self.dropout = dropout
        self.validate_states = validate_states

        if encoder_type == "value_graph":
            self.state_encoder = DualStreamGNNEncoder(n, d_model, num_layers, dropout, validate_states=validate_states)
        else:
            raise ValueError(f"Unknown encoder type: {encoder_type}")

        self.mpnn_config = copy.deepcopy(mpnn_config) if mpnn_config is not None else MPNNConfig()
        self.neighbor_agg = MPNNNeighborAggregator(d_model, num_actions, self.mpnn_config, dropout)

        self.value_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, 1),
        )
        self.policy_head = nn.Linear(d_model, num_actions)
        nn.init.constant_(self.value_head[-1].bias, 0.0)

    def make_target_copy(self) -> "ChristopherJewelRLModel":
        target = ChristopherJewelRLModel(
            self.n, self.num_actions, self.d_model, self.encoder_type,
            mpnn_config=copy.deepcopy(self.mpnn_config),
            num_layers=self.num_layers,
            dropout=self.dropout,
            validate_states=self.validate_states,
        )
        target.load_state_dict(self.state_dict())
        return target

    def encode_state(self, states: torch.Tensor) -> torch.Tensor:
        return self.state_encoder(states)

    def forward(self, states: torch.Tensor, generators: torch.Tensor, use_neighbors: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        states = as_batched_long(states, n=self.n)
        current = self.encode_state(states)
        logits = self.policy_head(current)
        context = self.neighbor_agg(current, states, self, generators, logits) if use_neighbors else torch.zeros_like(current)
        value = self.value_head(torch.cat([current, context], dim=-1)).squeeze(-1)
        return value, logits

    @torch.inference_mode()
    def heuristic(self, states: torch.Tensor, generators: torch.Tensor, use_neighbors: bool = False) -> torch.Tensor:
        value, _ = self.forward(states, generators, use_neighbors=use_neighbors)
        return value.clamp(min=0).float()


# ============================================================================
# 5. Bellman targets and search
# ============================================================================

def mellowmin(values: torch.Tensor, *, tau: float, dim: int = -1) -> torch.Tensor:
    if tau <= 0:
        return values.min(dim=dim).values
    n_actions = values.shape[dim]
    return -tau * (torch.logsumexp(-values / tau, dim=dim) - math.log(max(1, n_actions)))

@torch.inference_mode()
def evaluate_model_values_batched(model, states, generators, *, batch_size=512, amp=True, use_neighbors=True):
    device = next(model.parameters()).device
    x = as_batched_long(states, device=device)
    outputs = []
    enabled = bool(amp and device.type == "cuda")
    for start in range(0, x.shape[0], batch_size):
        chunk = x[start : start + batch_size]
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled):
            value = model.heuristic(chunk, generators, use_neighbors=use_neighbors)
            outputs.append(value.float().detach())
    return torch.cat(outputs, dim=0) if outputs else torch.empty(0, dtype=torch.float32, device=device)

@torch.no_grad()
def compute_bellman_batch(states, target_model, generators, central_state, *,
                          gamma=0.99, tau=0.35, policy_tau=0.45, amp=True, target_use_neighbors=False):
    device = next(target_model.parameters()).device
    states = states.to(device)
    generators = generators.to(device)
    central_state = central_state.to(device)
    x = as_batched_long(states, device=device, n=target_model.n)

    num_actions = generators.shape[0]
    actions = torch.arange(num_actions, device=device).view(1, -1).expand(x.shape[0], -1)
    neighbors = apply_generators(x, actions, generators)

    flat = neighbors.reshape(x.shape[0] * num_actions, target_model.n)
    values = evaluate_model_values_batched(
        target_model, flat, generators, batch_size=256, amp=amp, use_neighbors=target_use_neighbors,
    ).reshape(x.shape[0], num_actions)
    is_goal_neighbor = (neighbors == central_state.unsqueeze(0).unsqueeze(0)).all(dim=-1)  # (batch, num_actions)
    values = torch.where(is_goal_neighbor, torch.zeros_like(values), values)

    q = 1.0 + gamma * values
    targets = mellowmin(q, tau=tau, dim=1)
    policy = torch.softmax(-q.detach() / max(1e-6, policy_tau), dim=1)

    goal = central_state.to(device).unsqueeze(0)
    is_goal_mask = (x == goal).all(dim=-1)
    targets[is_goal_mask] = 0.0
    return targets, actions, policy


# ============================================================================
# 6. Beam Search и верификация
# ============================================================================

def batched_beam_search(init_states, model, generators, central_state, *,
                        beam_width=256, max_steps=35, action_branching=None,
                        amp=True, use_neighbors=True, eval_batch_size=2048):
    device = next(model.parameters()).device
    B = init_states.shape[0]
    n = init_states.shape[1]
    num_actions = generators.shape[0]
    A = min(num_actions, action_branching or num_actions)
    actions_tensor = torch.arange(num_actions, device=device)[:A]  # (A,)

    # Состояния: для каждого образца храним список лучей (state, seq)
    beams = [[(init_states[i], ())] for i in range(B)]
    solved = torch.zeros(B, dtype=torch.bool, device=device)
    path_length = torch.full((B,), max_steps, dtype=torch.long, device=device)
    solutions = [None] * B

    for depth in range(1, max_steps + 1):
        active_mask = ~solved
        if not active_mask.any():
            break

        # Собираем все текущие состояния нерешённых образцов
        active_indices = torch.where(active_mask)[0]
        all_candidates_states = []
        all_candidates_info = []  # (sample_idx, beam_idx, action_idx, seq)
        for i in active_indices:
            for bi, (state, seq) in enumerate(beams[i]):
                # применяем все действия к этому состоянию
                children = apply_generators(state.unsqueeze(0).expand(A, -1), 
                                            actions_tensor.unsqueeze(1).expand(A, -1), 
                                            generators).squeeze(1)  # (A, n)
                all_candidates_states.append(children)
                for a_idx in range(A):
                    all_candidates_info.append((i.item(), bi, a_idx, seq))

        if not all_candidates_states:
            break

        # Бацч кандидатов
        cand_states = torch.cat(all_candidates_states, dim=0)  # (total_candidates, n)
        # Оценка значений
        values = evaluate_model_values_batched(
            model, cand_states, generators,
            batch_size=eval_batch_size, amp=amp, use_neighbors=use_neighbors
        )  # (total_candidates,)

        # Группируем оценки обратно по исходным образцам
        candidate_offset = 0
        new_beams = []
        for i in active_indices:
            # Сколько кандидатов для этого образца: len(beams[i]) * A
            num_beam = len(beams[i])
            num_cands = num_beam * A
            cand_vals = values[candidate_offset : candidate_offset + num_cands]
            cand_info = all_candidates_info[candidate_offset : candidate_offset + num_cands]
            candidate_offset += num_cands

            # Проверяем, есть ли goal среди кандидатов
            goal_mask = (cand_states[candidate_offset - num_cands : candidate_offset] == central_state).all(dim=1)
            if goal_mask.any():
                # Нашли решение
                idx = torch.where(goal_mask)[0][0]
                seq = cand_info[idx][3] + (cand_info[idx][2],)
                solved[i] = True
                path_length[i] = depth
                solutions[i] = seq
                new_beams.append([])  # пустой луч
                continue

            # Выбираем top-k кандидатов по значению (чем меньше, тем лучше)
            _, top_indices = torch.topk(cand_vals, k=min(beam_width, num_cands), largest=False)
            # Формируем новый луч
            beam = []
            for idx in top_indices:
                info = cand_info[idx]
                _, _, a_idx, seq = info
                new_state = cand_states[candidate_offset - num_cands + idx]
                new_seq = seq + (a_idx,)
                beam.append((new_state, new_seq))
            new_beams.append(beam)

        # Обновляем лучи для нерешённых образцов
        for idx, i in enumerate(active_indices):
            if not solved[i]:
                beams[i] = new_beams[idx]

    # Возвращаем результаты в виде списков
    return solved.cpu(), path_length.cpu(), solutions


def verify_solution(initial_state, action_sequence, generators, central_state):
    state = initial_state.clone()
    for action_idx in action_sequence:
        gen = generators[action_idx]
        state = state[gen]
    return torch.equal(state, central_state)


# ============================================================================
# 7. Конфигурации
# ============================================================================

@dataclass
class ModelConfig:
    n: int = 48
    num_actions: int = 12
    d_model: int = 256
    encoder_type: str = "value_graph"
    num_layers: int = 3
    dropout: float = 0.1
    validate_states: bool = False
    mpnn_max_neighbors_per_hop: int = 12
    mpnn_num_hops: int = 3
    mpnn_use_policy_sampling: bool = True

@dataclass
class TrainConfig:
    epochs: int = 500
    batch_size: int = 2048
    lr: float = 1e-4
    weight_decay: float = 1e-5
    gamma: float = 0.99
    tau: float = 0.35
    policy_tau: float = 0.45
    target_update_freq: int = 10
    beam_width: int = 512
    max_steps_extra: int = 40
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    amp: bool = True
    use_neighbors: bool = True
    test_batch_size: int = 10
    # НОВЫЕ ПАРАМЕТРЫ ДЛЯ ОТСЛЕЖИВАНИЯ УСПЕШНОСТИ
    val_check_interval: int = 500          # каждые сколько эпох проверять success rate
    num_val_states: int = 15              # размер валидационной выборки
    val_beam_width: int = 256              # ширина луча для валидации (можно меньше)


# ============================================================================
# 8. Функции обучения и тестирования
# ============================================================================

def generate_valid_states_via_random_walk(batch_size, n, num_actions, generators, central_state,
                                          max_walk_length=50, device=None):
    generators = generators.to(device)
    central_state = central_state.to(device)
    states = central_state.unsqueeze(0).expand(batch_size, -1).clone()
    lengths = torch.randint(1, max_walk_length + 1, (batch_size,), device=device)
    max_steps = lengths.max().item()
    for step in range(max_steps):
        active_mask = step < lengths
        if not active_mask.any():
            break
        active_states = states[active_mask]
        active_count = active_states.shape[0]
        rand_actions = torch.randint(0, num_actions, (active_count,), device=device)
        gen_perms = generators[rand_actions]
        states[active_mask] = active_states.gather(1, gen_perms)
    return states

def get_model_device(model):
    devices = {p.device for p in model.parameters()}
    if len(devices) > 1:
        raise RuntimeError(f"Модель содержит параметры на разных устройствах: {devices}")
    if not devices:
        devices = {b.device for b in model.buffers()}
        if len(devices) != 1:
            raise RuntimeError("Не удалось определить единственное устройство модели")
    return devices.pop()

def check_same_device(tensors, expected_device):
    for name, t in tensors.items():
        if t.device != expected_device:
            raise RuntimeError(f"Тензор '{name}' на устройстве {t.device}, ожидалось {expected_device}")

def validate_setup(model, target_model, generators, central_state):
    model_device = get_model_device(model)
    print(f"Устройство модели: {model_device}")
    if target_model is not None:
        target_device = get_model_device(target_model)
        if target_device != model_device:
            raise RuntimeError(f"target_model на {target_device}, а model на {model_device}")
        print("target_model на том же устройстве.")
    check_same_device({"generators": generators, "central_state": central_state}, model_device)
    print("Все тензоры (generators, central_state) на нужном устройстве.\n")

def train_step(model, target_model, optimizer, states, generators, central_state, config):
    device = next(model.parameters()).device
    states = states.to(device)
    generators = generators.to(device)
    central_state = central_state.to(device)

    model.train()
    optimizer.zero_grad()

    targets, actions, policy_targets = compute_bellman_batch(
        states, target_model, generators, central_state,
        gamma=config.gamma, tau=config.tau, policy_tau=config.policy_tau,
        amp=config.amp, target_use_neighbors=config.use_neighbors
    )

    values, logits = model(states, generators, use_neighbors=config.use_neighbors)

    value_loss = F.mse_loss(values, targets)
    log_probs = F.log_softmax(logits, dim=-1)
    policy_loss = F.kl_div(log_probs, policy_targets, reduction="batchmean")
    loss = value_loss + policy_loss
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    return {"loss": loss.item(), "value_loss": value_loss.item(), "policy_loss": policy_loss.item()}

def evaluate_success_rate_batched(model, val_states, generators, central_state, config):
    """
    Батательная версия: все val_states одновременно.
    Возвращает количество решённых и тензор длин.
    """
    model.eval()
    init_states = torch.stack([s for s in val_states])  # (B, n)
    solved, path_length, _ = batched_beam_search(
        init_states, model, generators, central_state,
        beam_width=config.val_beam_width,
        max_steps=config.max_steps_extra,
        amp=config.amp,
        use_neighbors=config.use_neighbors,
        eval_batch_size=2048  # можно увеличить до 4096
    )
    found = solved.sum().item()
    return found, path_length.float()

def train_model(generators, central_state, model_config, train_config):
    device = torch.device(train_config.device)
    generators = generators.to(device)
    central_state = central_state.to(device)

    # Создание фиксированной валидационной выборки
    print(f"Генерация {train_config.num_val_states} валидационных состояний...")
    val_states = generate_valid_states_via_random_walk(
        train_config.num_val_states,
        model_config.n,
        model_config.num_actions,
        generators,
        central_state,
        max_walk_length=40,
        device=device
    )

    model = ChristopherJewelRLModel(
        n=model_config.n,
        num_actions=model_config.num_actions,
        d_model=model_config.d_model,
        encoder_type=model_config.encoder_type,
        mpnn_config=MPNNConfig(
            max_neighbors_per_hop=model_config.mpnn_max_neighbors_per_hop,
            num_hops=model_config.mpnn_num_hops,
            use_policy_sampling=model_config.mpnn_use_policy_sampling,
            max_frontier_states=100000
        ),
        num_layers=model_config.num_layers,
        dropout=model_config.dropout,
        validate_states=model_config.validate_states
    ).to(device)

    target_model = model.make_target_copy().to(device)
    target_model.eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_config.lr, weight_decay=train_config.weight_decay)

    print(f"Starting training on {device}...")
    for epoch in range(train_config.epochs):
        states = generate_valid_states_via_random_walk(
            batch_size=train_config.batch_size,
            n=model_config.n,
            num_actions=model_config.num_actions,
            generators=generators,
            central_state=central_state,
            max_walk_length=40,
            device=device
        )
        metrics = train_step(model, target_model, optimizer, states, generators, central_state, train_config)

        if (epoch + 1) % train_config.target_update_freq == 0:
            target_model.load_state_dict(model.state_dict())

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{train_config.epochs} | "
                  f"Loss: {metrics['loss']:.4f} | "
                  f"Value Loss: {metrics['value_loss']:.4f} | "
                  f"Policy Loss: {metrics['policy_loss']:.4f}")

        # Проверка success rate каждые val_check_interval эпох
        if (epoch + 1) % train_config.val_check_interval == 0:
            model.eval()
            solved, lengths = evaluate_success_rate_batched(model, val_states, generators, central_state, train_config)
            model.train()
            success_rate = solved / len(val_states) * 100
            avg_len = lengths.mean().item() if solved > 0 else float('nan')
            print(f"=== Validation @ epoch {epoch+1} ===")
            print(f"Success rate: {solved}/{len(val_states)} ({success_rate:.1f}%)")
            print(f"Average solution length: {avg_len:.2f}")

    return model

def test_model(model, test_df, generators, central_state, train_config, gen_names):
    device = torch.device(train_config.device)
    model = model.to(device).eval()
    generators = generators.to(device)
    central_state = central_state.to(device)

    initial_states_list = []
    for state_str in test_df['initial_state']:
        state = [int(x) for x in state_str.split(',')]
        initial_states_list.append(torch.tensor(state, dtype=torch.long, device=device))

    total = len(initial_states_list)
    print(f"Testing on {total} states with streaming beam search (beam_width={train_config.beam_width}, max_steps={train_config.max_steps_extra})…")
    print(f"MPNN neighbors: {'ON' if train_config.use_neighbors else 'OFF'}")

    path_found = torch.zeros(total, dtype=torch.bool)
    path_length = torch.zeros(total, dtype=torch.long)
    action_sequences = [None] * total

    init_states_tensor = torch.stack(initial_states_list)
    solved, path_length, action_sequences = batched_beam_search(
        init_states_tensor, model, generators, central_state,
        beam_width=train_config.beam_width,
        max_steps=train_config.max_steps_extra,
        amp=train_config.amp,
        use_neighbors=train_config.use_neighbors,
        eval_batch_size=2048
    )
    # path_found, path_length уже тензоры
    path_found = solved

    solved = path_found
    total_solved = solved.sum().item()
    print(f"\nРешено: {total_solved}/{total}")
    if total_solved > 0:
        avg_len = path_length[solved].float().mean().item()
        print(f"Средняя длина решения: {avg_len:.2f}")

    verified = 0
    submission_rows = []
    for idx in range(total):
        state = initial_states_list[idx]
        path = action_sequences[idx]
        if path is not None:
            is_valid = verify_solution(state.cpu(), path, generators.cpu(), central_state.cpu())
            if is_valid:
                verified += 1
                move_names = []
                for action_idx in path:
                    name = gen_names[action_idx]
                    if name.endswith("'"):
                        name = "-" + name[:-1]
                    move_names.append(name)
                path_str = ".".join(move_names)
            else:
                path_str = ""
        else:
            path_str = ""
        submission_rows.append({'initial_state_id': idx, 'path': path_str})

    print(f"Верифицировано решений: {verified}/{total_solved}")
    submission_df = pd.DataFrame(submission_rows)
    submission_df.to_csv('submission.csv', index=False)
    print("Submission сохранён в submission.csv")
    return submission_df, {"path_found": path_found, "path_length": path_length, "action_sequences": action_sequences}


# ----------------------------------------------------------------
# Точка входа: загрузка данных, обучение и тестирование
# ----------------------------------------------------------------
with open('/marimo/Ch_jewel_puzzle_info.json', 'r') as f:
    json_task = json.load(f)

actions = []
names = []
for name, gen in json_task['generators'].items():
    actions.append(gen)
    if name.startswith("-"):
        name = name[1:] + "'"
    names.append(name)

test_df = pd.read_csv('/marimo/Ch_jewel_test.csv')

model_config = ModelConfig()
train_config = TrainConfig(epochs=1500, batch_size=1024, beam_width=512)

device = torch.device(train_config.device)
generators = torch.tensor(actions, dtype=torch.long, device=device)
central_state = torch.tensor(json_task['central_state'], dtype=torch.long, device=device)

trained_model = train_model(generators, central_state, model_config, train_config)

# Сохранение модели перед тестированием
torch.save(trained_model.state_dict(), "christopher_jewel_model.pt")
print("Модель сохранена в christopher_jewel_model.pt")

validate_setup(trained_model, None, generators, central_state)

# Тестируем только на первых 50 состояниях
test_subset = test_df.head(50)
submission_df, results = test_model(
    trained_model, test_subset, generators, central_state, train_config, names
)
