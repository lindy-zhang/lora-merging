import torch
import torch.nn as nn

from merging.lora import LoRALinear, add_lora, lora_parameters, set_delta, task_vector, zero_delta

torch.manual_seed(0)
D_IN, D_OUT, R, ALPHA = 12, 8, 4, 8


def make_layer():
    return LoRALinear(nn.Linear(D_IN, D_OUT), R, ALPHA)


def randomize_B(layer):
    with torch.no_grad():
        layer.B.normal_()          # pretend training has happened


class Toy(nn.Module):
    """Mimics a transformer block's naming: two targeted projections and one that isn't."""
    def __init__(self):
        super().__init__()
        self.q_proj, self.v_proj, self.mlp = nn.Linear(6, 6), nn.Linear(6, 6), nn.Linear(6, 3)

    def forward(self, x):
        return self.mlp(torch.relu(self.q_proj(x)) + self.v_proj(x))


# ---- TODO 1 ----
def test_shapes_and_parameter_count():
    layer = make_layer()
    assert layer.A.shape == (R, D_IN) and layer.B.shape == (D_OUT, R)
    assert isinstance(layer.A, nn.Parameter) and isinstance(layer.B, nn.Parameter)
    assert layer.A.numel() + layer.B.numel() == R * (D_IN + D_OUT)


# ---- TODO 2 + 3 ----
def test_starts_exactly_at_the_pretrained_model():
    layer, x = make_layer(), torch.randn(5, D_IN)
    assert torch.allclose(layer(x), layer.base(x))


def test_gradient_at_init():
    """At init B = 0, so dL/dA = 0 (A's output is multiplied by B) but dL/dB != 0.
    The first step moves only B; after that both move. If A were also 0, neither would ever move."""
    layer = make_layer()
    layer.base.requires_grad_(False)
    layer(torch.randn(5, D_IN)).pow(2).sum().backward()
    assert torch.all(layer.A.grad == 0)
    assert layer.B.grad.abs().sum() > 0


def test_lora_off_ignores_adapter():
    layer, x = make_layer(), torch.randn(5, D_IN)
    randomize_B(layer)
    layer.lora_on = False
    assert torch.allclose(layer(x), layer.base(x))


# ---- TODO 4 ----
def test_delta_is_scaled_low_rank_product():
    layer = make_layer()
    randomize_B(layer)
    d = layer.delta()
    assert d.shape == (D_OUT, D_IN) and d.dtype == torch.float32 and not d.requires_grad
    assert torch.allclose(d, (ALPHA / R) * layer.B @ layer.A)
    assert torch.linalg.matrix_rank(d) <= R


def test_forward_equals_linear_with_W0_plus_delta():
    """The LoRA path and the dense matrix W0 + delta must compute the same function."""
    layer, x = make_layer(), torch.randn(5, D_IN)
    randomize_B(layer)
    dense = x @ (layer.W0 + layer.delta()).T + layer.base.bias
    assert torch.allclose(layer(x), dense, atol=1e-5)


# ---- TODO 5 (and add_lora) ----
def test_add_lora_wraps_only_targets_and_freezes_the_rest():
    model = Toy()
    loras = add_lora(model, ("q_proj", "v_proj"), R, ALPHA)
    assert set(loras) == {"q_proj", "v_proj"}
    assert isinstance(model.mlp, nn.Linear)
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    assert trainable == {id(p) for p in lora_parameters(loras)}


def test_set_delta_reproduces_the_fine_tuned_model():
    model, x = Toy(), torch.randn(5, 6)
    base_out = model(x).detach()
    loras = add_lora(model, ("q_proj", "v_proj"), R, ALPHA)
    for layer in loras.values():
        randomize_B(layer)
    finetuned_out = model(x).detach()            # LoRA path on
    tau = task_vector(loras)

    set_delta(loras, tau)                        # dense W0 + tau, LoRA path off
    assert torch.allclose(model(x), finetuned_out, atol=1e-5)

    set_delta(loras, zero_delta(loras))          # base model
    assert torch.allclose(model(x), base_out, atol=1e-6)

    set_delta(loras, None)                       # back to training mode
    assert all(l.lora_on for l in loras.values())
    assert all(torch.equal(l.base.weight, l.W0) for l in loras.values())
    assert torch.allclose(model(x), finetuned_out, atol=1e-6)
