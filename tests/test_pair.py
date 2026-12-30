import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from scipy.io import savemat

from pair.data import STATS, Windows, generate_demo, rd_ids
from pair.metrics import rollout
from pair.model import UNet, fourier_lift
from pair.run import candidate, lr_at
from tools.generate_ns import write_part

torch.set_num_threads(2)


@pytest.mark.parametrize(
    "task,inputs,outputs", [("ns", 2, 2), ("rd", 2, 2), ("acoustic", 5, 3)]
)
def test_sum_gradients_and_matched_initialization(task, inputs, outputs):
    torch.manual_seed(42)
    net = UNet(task, True, size=32, width=4).eval()
    torch.manual_seed(42)
    base = UNet(task, False, size=32, width=4).eval()
    x = torch.randn(2, inputs, 32, 32)
    final, extra = net(x, parts=True)
    assert final.shape == (2, outputs, 32, 32)
    torch.testing.assert_close(base(x), final)
    torch.testing.assert_close(net(x), final + extra)
    (final + extra).square().mean().backward()
    for w in (net.readout.weight, net.out_conv.weight, net.enc["32x32_conv"].weight):
        assert w.grad.isfinite().all() and w.grad.abs().sum() > 0


def test_native_sizes():
    for task, delta in [("ns", 1154), ("rd", 578), ("acoustic", 1731)]:
        net = UNet(task)
        assert net.tap == 64
        assert sum(x.numel() for x in net.readout.parameters()) == delta
        assert sum(x.numel() for x in net.parameters()) - delta == (
            8914243 if task == "acoustic" else 8913666
        )


def test_fourier_modes():
    def signal(n):
        x = 2 * torch.pi * torch.arange(n) / n
        return (1 + x.cos()[:, None] + (2 * x).sin()[None, :])[None, None]

    torch.testing.assert_close(
        fourier_lift(signal(16), 64), signal(64), atol=2e-6, rtol=1e-5
    )


def test_reference_range_includes_initial_and_both_channels():
    x = torch.tensor([[[[4.0]], [[0.0]]], [[[2.0]], [[0.0]]]])
    y = torch.ones(2, 2, 2, 1, 1)
    values = rollout(torch.zeros_like, "ns", x, y)
    torch.testing.assert_close(values, torch.tensor([[1 / 16, 1 / 16], [1 / 4, 1 / 4]]))


def test_acoustic_medium_is_fixed():
    x = torch.randn(1, 5, 2, 2)

    def previous(state):
        torch.testing.assert_close(state[:, 3:], x[:, 3:])
        return state[:, :3]

    torch.testing.assert_close(
        rollout(previous, "acoustic", x, x[:, None, :3].expand(-1, 3, -1, -1, -1)),
        torch.zeros(1, 3),
    )


def test_rd_protocol():
    ids = [rd_ids(k) for k in ("train", "valid", "test")]
    assert list(map(len, ids)) == [800, 100, 100]
    np.testing.assert_array_equal(np.sort(np.concatenate(ids)), np.arange(1000))
    err = rollout(
        torch.zeros_like, "rd", torch.zeros(1, 2, 2, 2), torch.ones(1, 3, 2, 2, 2)
    )
    assert err.mean().item() == pytest.approx(np.mean(np.square(STATS["rd"]["std"])))


def test_demo_generator(tmp_path):
    path = tmp_path / "demo.h5"
    generate_demo(path)
    d = Windows("demo", path, "test")
    assert len(d) == 5
    assert d[4][1].shape == (4, 2, 32, 32)
    d.close()
    with pytest.raises(FileExistsError):
        generate_demo(path)


def test_mat_conversion(tmp_path):
    x = np.arange(32) * 2 * np.pi / 32
    w = np.tile(np.cos(x), (32, 1))
    savemat(tmp_path / "1.mat", {"Omega": w, "time": 0.05})
    path = tmp_path / "part.h5"
    write_part(tmp_path, path, range(1, 2), 16)
    with h5py.File(path) as f:
        np.testing.assert_allclose(f["u"][0, 0, :, 1], np.sin(x[::2]), atol=1e-12)
        assert f["timestamp"][0] == 0.05
    with pytest.raises(FileExistsError):
        write_part(tmp_path, path, range(1, 2), 16)


def test_schedule():
    assert [i for i in range(1, 201) if candidate("rd", i, 200)] == [10, 50, 100, 200]
    assert [i for i in range(1, 101) if candidate("acoustic", i, 100)] == [
        10,
        25,
        50,
        75,
        100,
    ]
    assert lr_at("ns", 10, 1000) == 5e-5 and lr_at("ns", 999, 1000) < 1e-9


def test_reference_table():
    rows = json.loads((Path(__file__).parents[1] / "results/table1.json").read_text())
    for task, percent in [("ns", 72.8), ("rd", 87.5), ("acoustic", 72.6)]:

        def endpoint(key, task=task):
            return np.mean(np.asarray(rows[task][key])[:, -1])

        assert round((1 - endpoint("pair") / endpoint("unet")) * 100, 1) == percent
