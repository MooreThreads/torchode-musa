import os
import pytest
import torch
import torch.nn as nn

import torchode as to


def _get_gpu_device() -> torch.device:
    if hasattr(torch, "musa") and torch.musa.is_available():
        return torch.device("musa")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if os.environ.get("MUSA_ALLOW_CPU_FALLBACK") == "1":
        return torch.device("cpu")
    pytest.fail("No GPU device (musa or cuda) is available")


class LinearODEFunc(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Tanh(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.net(y)


@pytest.mark.parametrize(
    "method_cls",
    [to.Euler, to.Heun, to.Bosh3, to.Dopri5, to.Tsit5],
)
def test_gpu_forward_fixed_and_adaptive(method_cls):
    device = _get_gpu_device()
    torch.manual_seed(0)

    batch_size, dim = 8, 4
    y0 = torch.randn(batch_size, dim, device=device, dtype=torch.float32)
    t_eval = torch.linspace(0.0, 1.0, 5, device=device, dtype=torch.float32).expand(
        batch_size, -1
    )

    term = to.ODETerm(lambda t, y: -0.5 * y)
    problem = to.InitialValueProblem(y0=y0, t_eval=t_eval)
    method = method_cls(term=term)

    if method_cls in (to.Euler, to.Heun):
        controller = to.FixedStepController()
        solver = to.AutoDiffAdjoint(method, controller)
        sol = solver.solve(problem, dt0=torch.full((batch_size,), 0.05, device=device))
    else:
        controller = to.IntegralController(atol=1e-5, rtol=1e-4, term=term)
        solver = to.AutoDiffAdjoint(method, controller)
        sol = solver.solve(problem)

    assert sol.ys.device.type == device.type
    assert sol.ys.shape == (batch_size, 5, dim)
    assert (sol.status == to.status_codes.SUCCESS).all()

    exact = y0[:, None, :] * torch.exp(-0.5 * t_eval[:, :, None])
    atol = 5e-2 if method_cls is to.Euler else 5e-3
    torch.testing.assert_close(sol.ys, exact, atol=atol, rtol=1e-2)


@pytest.mark.parametrize(
    "adjoint_cls",
    [to.AutoDiffAdjoint, to.BacksolveAdjoint, to.JointBacksolveAdjoint],
)
def test_gpu_neural_ode_forward_and_backward(adjoint_cls):
    device = _get_gpu_device()
    torch.manual_seed(42)

    batch_size, dim = 6, 4
    func = LinearODEFunc(dim).to(device=device, dtype=torch.float32)
    y0 = torch.randn(
        batch_size, dim, device=device, dtype=torch.float32, requires_grad=True
    )
    t_eval = torch.linspace(0.0, 0.5, 4, device=device, dtype=torch.float32).expand(
        batch_size, -1
    )

    term = to.ODETerm(func)
    method = to.Dopri5(term=term)
    controller = to.PIDController(
        atol=1e-5, rtol=1e-4, pcoeff=0.2, icoeff=0.5, dcoeff=0.0, term=term
    )
    if adjoint_cls is to.AutoDiffAdjoint:
        solver = adjoint_cls(method, controller)
    else:
        solver = adjoint_cls(term, method, controller)

    problem = to.InitialValueProblem(y0=y0, t_eval=t_eval)
    sol = solver.solve(problem)

    assert sol.ys.device.type == device.type
    assert (sol.status == to.status_codes.SUCCESS).all()
    assert torch.isfinite(sol.ys).all()

    loss = (sol.ys[:, -1] ** 2).mean()
    loss.backward()

    assert y0.grad is not None
    assert y0.grad.device.type == device.type
    assert torch.isfinite(y0.grad).all()
    assert y0.grad.abs().sum() > 0

    for name, p in func.named_parameters():
        assert p.grad is not None, f"Missing gradient for {name}"
        assert p.grad.device.type == device.type
        assert torch.isfinite(p.grad).all()
        assert p.grad.abs().sum() > 0


def test_gpu_batch_independent_time_horizons():
    device = _get_gpu_device()
    torch.manual_seed(7)

    y0 = torch.tensor([[1.0, 2.0], [3.0, -1.0], [0.5, 0.5]], device=device)
    t_eval = torch.tensor(
        [
            [0.0, 0.2, 0.5],
            [0.0, 0.5, 1.5],
            [1.0, 0.5, 0.0],
        ],
        device=device,
    )
    term = to.ODETerm(lambda t, y: 0.25 * y)
    method = to.Tsit5(term=term)
    controller = to.IntegralController(atol=1e-6, rtol=1e-5, term=term)
    solver = to.AutoDiffAdjoint(method, controller)

    sol = solver.solve(to.InitialValueProblem(y0=y0, t_eval=t_eval))

    assert sol.ys.device.type == device.type
    assert (sol.status == to.status_codes.SUCCESS).all()
    exact = y0[:, None, :] * torch.exp(0.25 * (t_eval - t_eval[:, :1])[:, :, None])
    torch.testing.assert_close(sol.ys, exact, atol=1e-4, rtol=1e-4)
