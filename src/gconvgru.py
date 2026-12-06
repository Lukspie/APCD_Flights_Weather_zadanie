"""GConvGRU (osoba B) – rekurentná bunka GRU s Chebyshevovou grafovou konvolúciou.

Záložný postup z promptu B: torch_geometric_temporal sa na stroji B nedá importovať (Smart App Control blokuje
torch_sparse, zápisník sekcia B), preto je bunka napísaná ručne cez torch_geometric.nn.ChebConv s rovnakými
rovnicami ako torch_geometric_temporal.nn.recurrent.GConvGRU (Seo et al. 2018):

    Z  = sigmoid(ChebConv_xz(X) + ChebConv_hz(H))
    R  = sigmoid(ChebConv_xr(X) + ChebConv_hr(H))
    H~ = tanh(ChebConv_xh(X) + ChebConv_hh(H * R))
    H' = Z * H + (1 - Z) * H~

ChebConv(K) s normalizáciou "sym" (ako v PyG Temporal): K = 1 iba samotný uzol, K = 2 priami susedia, K = 3 dvaja.

    python src/gconvgru.py        # samotest: tvary, backward, maska, dosah K, nezávislosť vzoriek v dávke, preučenie
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

import warnings
warnings.filterwarnings("ignore", message=r"An issue occurred while importing 'torch-(scatter|sparse)'")
from torch_geometric.nn import ChebConv  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402


class GConvGRUCell(nn.Module):
    """Jeden krok GConvGRU na (disjunktnom) grafe: x [N, in], h [N, out] -> h' [N, out]."""

    def __init__(self, in_channels: int, out_channels: int, K: int):
        super().__init__()
        self.out_channels = out_channels

        def cheb(i: int) -> ChebConv:
            return ChebConv(i, out_channels, K=K, normalization="sym", bias=True)

        self.conv_x_z, self.conv_h_z = cheb(in_channels), cheb(out_channels)
        self.conv_x_r, self.conv_h_r = cheb(in_channels), cheb(out_channels)
        self.conv_x_h, self.conv_h_h = cheb(in_channels), cheb(out_channels)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor,
                h: torch.Tensor | None = None) -> torch.Tensor:
        if h is None:
            h = x.new_zeros(x.shape[0], self.out_channels)
        z = torch.sigmoid(self.conv_x_z(x, edge_index, edge_weight) + self.conv_h_z(h, edge_index, edge_weight))
        r = torch.sigmoid(self.conv_x_r(x, edge_index, edge_weight) + self.conv_h_r(h, edge_index, edge_weight))
        h_tilde = torch.tanh(self.conv_x_h(x, edge_index, edge_weight) + self.conv_h_h(h * r, edge_index, edge_weight))
        return z * h + (1 - z) * h_tilde


class GConvGRU(nn.Module):
    """[batch, 12, 6, F] -> [batch, 6] (normalizované y v t+1).

    12 časových krokov s prenášaným skrytým stavom, `layers` buniek nad sebou (dropout medzi vrstvami a pred hlavou),
    na konci Linear(hidden -> 1) pre každý uzol. Dávka = disjunktný graf s batch*6 uzlami (posunutý edge_index).
    """

    def __init__(self, n_features: int, hidden: int, K: int, layers: int, dropout: float,
                 edge_index: torch.Tensor, edge_weight: torch.Tensor):
        super().__init__()
        self.cells = nn.ModuleList(
            [GConvGRUCell(n_features if i == 0 else hidden, hidden, K) for i in range(layers)])
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)
        self.n_nodes = int(edge_index.max()) + 1
        self.register_buffer("edge_index", edge_index.long(), persistent=False)
        self.register_buffer("edge_weight", edge_weight.float(), persistent=False)
        self._cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def batched_graph(self, batch: int) -> tuple[torch.Tensor, torch.Tensor]:
        """edge_index/edge_weight pre disjunktný graf z `batch` kópií (vzorka b má uzly b*6 .. b*6+5)."""
        if batch not in self._cache:
            offs = (torch.arange(batch, device=self.edge_index.device) * self.n_nodes).repeat_interleave(
                self.edge_index.shape[1])
            ei = self.edge_index.repeat(1, batch) + offs
            ew = self.edge_weight.repeat(batch)
            self._cache[batch] = (ei, ew)
        return self._cache[batch]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, N, F = x.shape
        assert N == self.n_nodes, f"čakám {self.n_nodes} uzlov, prišlo {N}"
        ei, ew = self.batched_graph(B)
        hs: list[torch.Tensor | None] = [None] * len(self.cells)
        for t in range(T):
            inp = x[:, t].reshape(B * N, F)
            for li, cell in enumerate(self.cells):
                hs[li] = cell(inp, ei, ew, hs[li])
                inp = self.dropout(hs[li]) if li < len(self.cells) - 1 else hs[li]
        out = self.head(self.dropout(hs[-1]))          # [B*N, 1]
        return out.view(B, N)


def masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """L1 iba na cieľoch s y_mask = 1 (pravidlo 11); model predpovedá všetkých 6 uzlov."""
    m = mask.to(pred.dtype)
    return (torch.abs(pred - target) * m).sum() / m.sum().clamp_min(1.0)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def route_graph(edge_weight: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Graf trasy z config.build_graph() (rovnaký ako edge_index/edge_weight v meta.json); edge_weight=False -> váhy 1."""
    ei, ew = C.build_graph()
    ei, ew = torch.tensor(ei, dtype=torch.long), torch.tensor(ew, dtype=torch.float32)
    return ei, (ew if edge_weight else torch.ones_like(ew))


# --- samotest na náhodných dátach --------------------------------------------------------------------------
def _selftest() -> None:
    torch.manual_seed(C.SEED)
    F, B = len(C.FEATURES), 8
    ei, ew = route_graph()
    x = torch.randn(B, C.WINDOW, C.N_NODES, F)

    # 1) tvary a backward pre všetky kombinácie architektúry z mriežky
    for hidden in (32, 64, 128):
        for K in (1, 2, 3):
            for layers in (1, 2):
                m = GConvGRU(F, hidden, K, layers, 0.2, ei, ew)
                out = m(x)
                assert out.shape == (B, C.N_NODES), out.shape
                out.sum().backward()
                assert all(p.grad is not None for p in m.parameters()), "parameter bez gradientu"
    print("OK tvary + backward: [8, 12, 6, 13] -> [8, 6] pre 18 kombinácií hidden x K x layers")

    # 2) maska: cieľ s y_mask = 0 nemení loss ani gradient
    m = GConvGRU(F, 32, 2, 1, 0.0, ei, ew)
    y, mask = torch.randn(B, C.N_NODES), torch.ones(B, C.N_NODES)
    mask[:, 0] = 0
    l1 = masked_l1(m(x), y, mask)
    y2 = y.clone()
    y2[:, 0] += 1000
    l2 = masked_l1(m(x), y2, mask)
    assert torch.allclose(l1, l2), "maskovaný cieľ ovplyvnil loss"
    print("OK maska: zmena cieľa s y_mask = 0 nemení loss")

    # 3) dosah K: 1 časový krok, zmena vstupu na ORD (uzol 0)
    for K, reach in ((1, {0}), (2, {0, 1}), (3, {0, 1, 2})):
        torch.manual_seed(0)
        m = GConvGRU(F, 16, K, 1, 0.0, ei, ew).eval()
        x1 = torch.randn(1, 1, C.N_NODES, F)
        x2 = x1.clone()
        x2[0, 0, 0] += 5.0
        diff = (m(x1) - m(x2)).abs()[0]
        changed = {i for i in range(C.N_NODES) if diff[i] > 1e-6}
        assert changed == reach, (K, changed)
    print("OK dosah: K=1 iba ORD, K=2 ORD+DTW, K=3 ORD+DTW+CLE (1 krok)")

    # 4) disjunktný graf: vzorky v dávke sa navzájom neovplyvňujú
    m = GConvGRU(F, 32, 3, 2, 0.0, ei, ew).eval()
    xb = x.clone()
    xb[1:] = torch.randn_like(xb[1:])
    assert torch.allclose(m(x)[0], m(xb)[0], atol=1e-6), "vzorky v dávke sa ovplyvňujú"
    assert torch.allclose(m(x)[:1], m(x[:1]), atol=1e-5), "výsledok závisí od veľkosti dávky"
    print("OK dávka: vzorka 0 nezávisí od ostatných vzoriek ani od veľkosti dávky")

    # 5) preučenie malej vzorky
    torch.manual_seed(C.SEED)
    m = GConvGRU(F, 64, 2, 1, 0.0, ei, ew)
    xs, ys, ms = torch.randn(16, C.WINDOW, C.N_NODES, F), torch.randn(16, C.N_NODES), torch.ones(16, C.N_NODES)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    first = None
    for _ in range(300):
        opt.zero_grad()
        loss = masked_l1(m(xs), ys, ms)
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
    assert loss.item() < 0.1 * first, (first, loss.item())
    print(f"OK preučenie 16 okien: L1 {first:.3f} -> {loss.item():.3f}")
    print(f"parametre (hidden 64, K 2, 1 vrstva, F 13): {count_params(m)}")


if __name__ == "__main__":
    _selftest()
