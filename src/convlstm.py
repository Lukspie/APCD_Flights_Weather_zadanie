"""ConvLSTM pre predikciu meškania odletov na mriežke 1x6 letísk (osoba C).

Vstup:  [batch, T=12, F, 1, 6]  (kanály = príznaky, výška 1, šírka 6 v poradí config.AIRPORTS)
Výstup: [batch, 6]              (normalizované y v čase t+1; do minút prevádza train_convlstm.py)

Samotest na náhodných dátach: python src/convlstm.py
"""
from __future__ import annotations

import torch
from torch import nn


class ConvLSTMCell(nn.Module):
    """Jedna ConvLSTM bunka. Brány i, f, o, g cez jednu Conv2d na spojení [x, h].

    Kernel (1, k) s paddingom (0, k//2) konvolvuje iba pozdĺž trasy (šírka 6 ostáva 6).
    Okrajové letiská (ORD, BOS) majú zero padding, teda iba jedného suseda.
    """

    def __init__(self, in_channels: int, hidden: int, kernel_width: int = 3):
        super().__init__()
        if kernel_width % 2 != 1:
            raise ValueError("kernel_width musí byť nepárny, aby šírka ostala 6")
        self.hidden = hidden
        self.conv = nn.Conv2d(in_channels + hidden, 4 * hidden,
                              kernel_size=(1, kernel_width), padding=(0, kernel_width // 2))

    def forward(self, x: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]):
        h, c = state                                    # [B, hidden, 1, W]
        gates = self.conv(torch.cat([x, h], dim=1))     # [B, 4*hidden, 1, W]
        i, f, o, g = torch.chunk(gates, 4, dim=1)
        i, f, o, g = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o), torch.tanh(g)
        c = f * c + i * g
        h = o * torch.tanh(c)
        return h, c

    def init_state(self, batch: int, height: int, width: int, device, dtype):
        z = torch.zeros(batch, self.hidden, height, width, device=device, dtype=dtype)
        return z, z.clone()


class ConvLSTM(nn.Module):
    """1–2 vrstvy ConvLSTM -> posledný skrytý stav poslednej vrstvy -> Conv2d 1x1 -> [batch, 6]."""

    def __init__(self, in_channels: int, hidden: int = 32, kernel_width: int = 3,
                 layers: int = 1, dropout: float = 0.0):
        super().__init__()
        if layers not in (1, 2):
            raise ValueError("layers musí byť 1 alebo 2 (prompt C, bod 2)")
        self.cells = nn.ModuleList(
            [ConvLSTMCell(in_channels if l == 0 else hidden, hidden, kernel_width) for l in range(layers)]
        )
        self.dropout = nn.Dropout(dropout)   # medzi vrstvami a pred hlavou
        self.head = nn.Conv2d(hidden, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 5:
            raise ValueError(f"očakávam [batch, T, F, 1, 6], dostal som {tuple(x.shape)}")
        b, t_len, _, height, width = x.shape
        seq = x
        for l, cell in enumerate(self.cells):
            h, c = cell.init_state(b, height, width, x.device, x.dtype)
            outs = []
            for t in range(t_len):
                h, c = cell(seq[:, t], (h, c))
                outs.append(h)
            seq = torch.stack(outs, dim=1)              # [B, T, hidden, 1, W]
            if l < len(self.cells) - 1:
                seq = self.dropout(seq)
        last = self.dropout(seq[:, -1])                 # [B, hidden, 1, W]
        return self.head(last)[:, 0, 0, :]              # [B, W]


def masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """L1 iba na cieľoch s y_mask = 1 (pravidlo 11). Priemer cez platné ciele, nie cez všetky."""
    m = mask.to(pred.dtype)
    return (torch.abs(pred - target) * m).sum() / m.sum().clamp_min(1.0)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --- Samotest na náhodných dátach (prompt C, bod 3) --------------------------------------------------
def _selftest() -> None:
    import itertools

    torch.manual_seed(42)
    B, T, F, H, W = 8, 12, 13, 1, 6

    # 1) tvary a forward/backward pre všetky kombinácie z mriežky ladenia (bez lr)
    for hidden, k, layers, drop in itertools.product([16, 32, 64], [3, 5], [1, 2], [0.0, 0.2]):
        m = ConvLSTM(F, hidden, k, layers, drop)
        x = torch.randn(B, T, F, H, W)
        y = m(x)
        assert y.shape == (B, W), y.shape
        loss = masked_l1(y, torch.randn(B, W), torch.ones(B, W))
        loss.backward()
        for name, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
    print("[OK] tvary [8,12,13,1,6] -> [8,6] a backward pre 24 kombinácií (hidden x k x vrstvy x dropout)")

    # 2) maska: ciele s y_mask = 0 nemajú vplyv na loss ani gradient
    m = ConvLSTM(F, 16, 3, 1)
    x, tgt = torch.randn(B, T, F, H, W), torch.randn(B, W)
    mask = torch.ones(B, W)
    mask[:, 2] = 0
    pred = m(x)
    pred.retain_grad()
    l1 = masked_l1(pred, tgt, mask)
    tgt2 = tgt.clone()
    tgt2[:, 2] += 1000.0
    l2 = masked_l1(pred, tgt2, mask)
    l1.backward()
    assert torch.isclose(l1, l2), (l1, l2)
    assert torch.all(pred.grad[:, 2] == 0)
    print("[OK] maskovaný L1: zmena cieľa s y_mask = 0 nemení loss, gradient na ňom = 0")

    # 3) priestor: jeden krok, jedna vrstva, k = 3 -> zmena vstupu ORD (0) ovplyvní iba ORD a DTW (0, 1)
    m = ConvLSTM(F, 16, 3, 1).eval()
    x = torch.randn(1, 1, F, H, W)
    x2 = x.clone()
    x2[0, 0, :, 0, 0] += 5.0
    diff = (m(x2) - m(x)).abs()[0]
    changed = (diff > 1e-7).nonzero().flatten().tolist()
    assert changed == [0, 1], changed
    print(f"[OK] priestor: k=3, 1 krok -> zmena na ORD zmení iba uzly {changed} (ORD má jedného suseda)")

    # 4) preučenie na malej vzorke (16 okien) – loss musí klesnúť takmer na nulu
    torch.manual_seed(42)
    x = torch.randn(16, T, F, H, W)
    tgt = torch.randn(16, W)
    mask = (torch.rand(16, W) > 0.2).float()
    m = ConvLSTM(F, 32, 3, 1)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    first = None
    for step in range(500):
        opt.zero_grad()
        loss = masked_l1(m(x), tgt, mask)
        loss.backward()
        opt.step()
        if first is None:
            first = loss.item()
    assert loss.item() < 0.05 * first, (first, loss.item())
    print(f"[OK] preučenie na 16 oknách: masked L1 {first:.3f} -> {loss.item():.4f} (500 krokov Adam)")

    print("Počty parametrov (F=13):")
    for hidden, k, layers in [(16, 3, 1), (32, 3, 1), (64, 5, 2)]:
        print(f"  hidden={hidden:<3} k={k} vrstvy={layers}: {count_params(ConvLSTM(F, hidden, k, layers)):>7}")


if __name__ == "__main__":
    _selftest()
