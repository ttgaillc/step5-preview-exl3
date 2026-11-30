"""Stage routed experts from file-backed safetensors on hosts with limited RAM."""

from safetensors import safe_open

from step5_vllm.banks import PIECES, PROJECTIONS, ExpertLayer, ProjectionBank, inspect_linear


class MappedProjection:
    def __init__(self, handle, prefixes, shape):
        self.handle = handle
        self.prefixes = prefixes
        self.inputs, self.outputs = shape
        self.count = len(prefixes)
        self.rates = tuple(inspect_linear(handle, prefix, shape, (2, 3, 4, 5))[2]
                           for prefix in prefixes)

    def stage(self, selected, device):
        bank = ProjectionBank(self.inputs, self.outputs, [self.rates[e] for e in selected], device)
        bank.fill(self.handle, [self.prefixes[e] for e in selected])
        return bank


def load_mapped_layer(path, layer_id, count, hidden, intermediate, clamp):
    # Keep one shared mapping per layer. The kernel can reclaim clean pages
    # under memory pressure. Only the current router selections are copied.
    handle = safe_open(str(path), framework="pt", device="cpu")
    if len(handle.keys()) != count * len(PROJECTIONS) * len(PIECES):
        raise ValueError(f"Incomplete mapped expert shard {path.name}")
    shapes = ((hidden, intermediate), (hidden, intermediate), (intermediate, hidden))
    banks = []
    for name, shape in zip(PROJECTIONS, shapes, strict=True):
        prefixes = [f"model.layers.{layer_id}.moe.experts.{expert}.{name}" for expert in range(count)]
        bank = MappedProjection(handle, prefixes, shape)
        if banks and bank.rates != banks[0].rates:
            raise ValueError(f"Inconsistent expert bit allocation at layer {layer_id}")
        banks.append(bank)
    return ExpertLayer(banks, True, clamp)
