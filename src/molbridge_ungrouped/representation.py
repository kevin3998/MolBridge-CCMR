"""Promoted Ungrouped seed-42 representation; preserves trained tensor names."""
import torch
from torch import nn
from safetensors.torch import load_file
from .runtime import ROOT, config, sha
from ._stage1.stage1b_v2_factory import build_stage1b_v2_model_from_config
from ._stage1.stage1b_v2_model import _pad_packed
from ._stage1.graph_builder import build_molecular_graph
from ._stage1.hierarchical_motif_builder import build_hierarchical_motifs, collate_hierarchical_graphs
from ._stage1.stage1b_v2_motif_relations import build_packed_motif_relations


class UngroupedBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_norm = nn.LayerNorm(768)
        self.self_attention = nn.MultiheadAttention(768, 12, dropout=.1, batch_first=True)
        self.cross_norm = nn.LayerNorm(768)
        self.cross_attention = nn.MultiheadAttention(768, 12, dropout=.1, batch_first=True)
        self.ffn_norm = nn.LayerNorm(768)
        self.ffn = nn.Sequential(nn.Linear(768,6144), nn.GELU(), nn.Dropout(.1), nn.Linear(6144,768), nn.Dropout(.1))

    def forward(self, q, m, valid):
        n = self.self_norm(q)
        q = q + self.self_attention(n,n,n,need_weights=False)[0]
        q = q + self.cross_attention(self.cross_norm(q),m,m,key_padding_mask=~valid,need_weights=False)[0]
        return q + self.ffn(self.ffn_norm(q))


class UngroupedQueries(nn.Module):
    def __init__(self):
        super().__init__()
        self.queries = nn.Parameter(torch.empty(1,16,768))
        nn.init.normal_(self.queries, std=.02)
        self.blocks = nn.ModuleList([UngroupedBlock() for _ in range(3)])
        self.output_norm = nn.LayerNorm(768)

    def forward(self, memory, motifs):
        a,av = _pad_packed(memory.atom_memory,memory.atom_ptr)
        m,mv = _pad_packed(motifs,memory.motif_ptr)
        g = memory.global_memory
        valid = torch.cat([av,mv,torch.ones(g.shape[:2],device=g.device,dtype=torch.bool)],1)
        all_memory = torch.cat([a,m,g],1)
        q = self.queries.expand(g.shape[0],-1,-1)
        for block in self.blocks:
            q = block(q,all_memory,valid)
        return self.output_norm(q), None


class UngroupedRepresentation(nn.Module):
    def __init__(self, stage1_config):
        super().__init__()
        self.token_model = build_stage1b_v2_model_from_config(stage1_config)
        self.token_model.bridge.local_queries = UngroupedQueries()

    def encode_tokens(self, hierarchy, relations):
        if tuple(hierarchy.molecule_ids) != tuple(relations.molecule_ids):
            raise ValueError('Hierarchy/relation identity order mismatch')
        t = self.token_model
        memory = t.fusion(t.encode_graph(hierarchy), hierarchy)
        motifs = memory.motif_memory
        for layer in t.bridge.relation_blocks:
            motifs = layer(motifs, relations)
        tokens, _ = t.bridge.local_queries(memory, motifs)
        return t.bridge.cross_level(tokens)

    def packet(self, batch):
        return self.encode_tokens(batch.hierarchy, batch.relations)

    def encode_graphs(self, graphs, device):
        motifs = [build_hierarchical_motifs(graph) for graph in graphs]
        if any(not item.ok for item in motifs):
            raise ValueError('Motif construction failed; no silent molecule exclusion')
        hierarchy = collate_hierarchical_graphs(motifs).to(device)
        relations = build_packed_motif_relations(hierarchy).to(device)
        return self.encode_tokens(hierarchy, relations)


def load_representation(c=None, device='cpu'):
    c = c or config()
    weights = ROOT / c['representation']['weights']
    if sha(weights) != c['representation']['weights_sha256']:
        raise ValueError('Representation weight hash mismatch')
    model = UngroupedRepresentation(c['representation']['architecture_config'])
    model.load_state_dict(load_file(str(weights)), strict=True)
    return model.to(device).eval().requires_grad_(False)


def graph_from_smiles(smiles, identity):
    r = build_molecular_graph(smiles, molecule_id=identity, max_atoms=256)
    if not r.ok or r.graph is None or r.graph.canonical_smiles != smiles:
        raise ValueError('Canonical molecular graph mismatch: ' + identity)
    return r.graph
