"""Notebook cells: wavelet theory/visualisation, the proposed architecture, training engine."""

MD_WAVELET = r"""## 3. Wavelet decomposition — motivation and visualisation

*(Deliverable 13: Wavelet Decomposition Visualization)*

A 2-D discrete wavelet transform splits an image into four sub-bands per level:

- **LL** — low-frequency approximation (coarse anatomy: mediastinum, diaphragm, gross opacity)
- **LH / HL** — horizontal / vertical detail (rib edges, vessel margins, fissures)
- **HH** — diagonal detail (fine texture, noise, reticular patterns)

**Why this is a defensible design choice, not decoration.** Consolidation and interstitial infiltrate
are *textural* findings that live in mid-frequency detail sub-bands, whereas several documented CXR
shortcuts — burned-in text markers, laterality tokens, collimation borders — are high-contrast,
sharp-edged, and spatially peripheral. Giving the network an explicit frequency-selective pathway,
with learned per-sub-band gating, lets it weight diagnostic texture over marker edges. That is a
testable claim, and Sections 13 (external validation) and 14 (robustness) test it.

The DWT below is implemented as fixed convolution filters in PyTorch, so it is differentiable and
runs on GPU — not a NumPy pre-processing step.
"""

CODE_DWT = r"""#@title Differentiable 2-D DWT as fixed conv filters
import torch, torch.nn as nn, torch.nn.functional as F
import pywt

class DWT2D(nn.Module):
    '''One level of 2-D DWT via fixed, non-learnable strided convolutions.

    Returns (LL, LH, HL, HH), each at half resolution. Filters come from PyWavelets so the
    transform is a true DWT, not an ad-hoc high/low-pass pair.
    '''

    def __init__(self, wave="db2", channels=1):
        super().__init__()
        w = pywt.Wavelet(wave)
        lo = torch.tensor(w.dec_lo[::-1].copy(), dtype=torch.float32)
        hi = torch.tensor(w.dec_hi[::-1].copy(), dtype=torch.float32)
        # separable 2-D filters via outer products
        filt = torch.stack([
            torch.outer(lo, lo),   # LL
            torch.outer(hi, lo),   # LH
            torch.outer(lo, hi),   # HL
            torch.outer(hi, hi),   # HH
        ])                                              # (4, k, k)
        self.channels = channels
        self.k = filt.shape[-1]
        weight = filt.unsqueeze(1).repeat(channels, 1, 1, 1)   # (4*C, 1, k, k)
        self.register_buffer("weight", weight)

    def forward(self, x):
        pad = self.k - 2
        x = F.pad(x, (pad // 2, pad - pad // 2) * 2, mode="reflect")
        out = F.conv2d(x, self.weight, stride=2, groups=self.channels)
        B, _, H, W = out.shape
        out = out.view(B, self.channels, 4, H, W)
        return out[:, :, 0], out[:, :, 1], out[:, :, 2], out[:, :, 3]


class MultiLevelDWT(nn.Module):
    '''Cascaded DWT. Level n operates on the LL of level n-1.

    Returns the final LL plus every detail sub-band, each resized to a common resolution so they
    can be stacked as channels.
    '''

    def __init__(self, wave="db2", levels=2, channels=1, out_size=56):
        super().__init__()
        self.levels = levels
        self.out_size = out_size
        self.dwts = nn.ModuleList([DWT2D(wave, channels) for _ in range(levels)])

    def forward(self, x):
        bands, cur = [], x
        for dwt in self.dwts:
            ll, lh, hl, hh = dwt(cur)
            bands += [lh, hl, hh]
            cur = ll
        bands.append(cur)                       # final LL
        s = self.out_size
        bands = [F.interpolate(b, size=(s, s), mode="bilinear", align_corners=False)
                 for b in bands]
        return torch.cat(bands, dim=1), bands   # (B, 3*levels+1, s, s), list

print("DWT modules defined.")
_d = MultiLevelDWT(CFG.wavelet, CFG.wavelet_levels, channels=1, out_size=56)
_x = torch.randn(2, 1, 224, 224)
_stack, _bands = _d(_x)
print("stacked sub-bands:", tuple(_stack.shape), "| n sub-bands:", len(_bands))
"""

CODE_WAVELET_FIG = r"""#@title FIGURE: wavelet decomposition of a real radiograph (Deliverable 13)
import matplotlib.pyplot as plt

def figure_wavelet_decomposition(index, save=True):
    # Only choose exemplars whose file is actually on disk. The gate above should guarantee
    # this, but a figure is a poor place to discover otherwise.
    avail = index[(index.split == 'test') & index['path'].map(os.path.exists)]
    if avail.empty:
        print('no test images available on disk -- skipping figure'); return
    ex = avail.groupby('label').head(1)
    fig, axes = plt.subplots(len(ex), 8, figsize=(20, 5 * len(ex)))
    axes = np.atleast_2d(axes)
    names = ['Original', 'L1-LH', 'L1-HL', 'L1-HH', 'L2-LH', 'L2-HL', 'L2-HH', 'L2-LL']

    dwt = MultiLevelDWT(CFG.wavelet, 2, channels=1, out_size=112)
    for r, (_, row) in enumerate(ex.iterrows()):
        img = Image.open(row['path']).convert('L').resize((224, 224))
        t = torch.from_numpy(np.asarray(img, np.float32) / 255.)[None, None]
        _, bands = dwt(t)
        panels = [np.asarray(img)] + [b[0, 0].numpy() for b in bands]
        for c, (p, n) in enumerate(zip(panels, names)):
            axes[r, c].imshow(p, cmap='gray'); axes[r, c].axis('off')
            if r == 0:
                axes[r, c].set_title(n, fontsize=11)
        axes[r, 0].set_ylabel(['NORMAL', 'PNEUMONIA'][int(row['label'])])
        axes[r, 0].axis('on'); axes[r, 0].set_xticks([]); axes[r, 0].set_yticks([])

    plt.suptitle('2-D DWT sub-band decomposition (db2, 2 levels)', fontsize=14)
    plt.tight_layout()
    if save:
        plt.savefig(FIG_DIR / 'fig13_wavelet_decomposition.png', dpi=200, bbox_inches='tight')
    plt.show()

figure_wavelet_decomposition(index)
"""

MD_ARCH = r"""## 4. Proposed architecture — WSF-Net (Wavelet–Spatial Fusion Network)

*(Deliverable 11: Model Architecture Diagram)*

```
                    Chest radiograph (1 x 224 x 224)
                                 |
              +------------------+------------------+
              |                                     |
      SPATIAL BRANCH                         WAVELET BRANCH
   (EfficientNet-B0 backbone)          MultiLevelDWT(db2, 2 levels)
              |                                     |
       spatial features                   7 sub-bands -> stacked
          f_s (1280-d)                              |
              |                            sub-band encoder (CNN)
              |                          per-sub-band tokens z_1..z_7
              |                                     |
              +-------------> FAA <-----------------+
                    Frequency-Aware Attention
              f_s is the query; sub-band tokens are keys/values.
              Attention weights alpha_i say which frequency bands
              matter for THIS image; they are logged and plotted.
                                 |
                        f_w = sum_i alpha_i * z_i
                                 |
                     concat(f_s, f_w) -> MLP -> logit
```

**The ablation ladder (Deliverables 4 and 19)** isolates each component:

| Variant | Spatial | Wavelet | Band embed + value proj. | Attention |
|---|---|---|---|---|
| `spatial_only` | yes | — | — | — |
| `wavelet_only` | — | yes | — | — |
| `concat_no_faa` | yes | yes | — | mean-pool raw tokens |
| `faa_uniform` | yes | yes | **yes** | **frozen at 1/N** |
| `wsfnet_full` | yes | yes | yes | **learned** |

The valid pairwise reads:

| Comparison | Isolates |
|---|---|
| `concat_no_faa − spatial_only` | the wavelet branch |
| `faa_uniform − concat_no_faa` | added **capacity** (embeddings + value projection) |
| `wsfnet_full − faa_uniform` | **attention selectivity** — the actual FAA claim |

`faa_uniform` exists because `wsfnet_full` vs `concat_no_faa` does **not** isolate attention: it
also adds a value projection, per-band embeddings and two LayerNorms. A gain there could be extra
capacity rather than frequency selectivity. Without this control, a reviewer can reasonably reject
the FAA claim on the grounds that the ablation does not test it — and they would be right.
"""

CODE_MODEL = r"""#@title WSF-Net
import timm

class SubBandEncoder(nn.Module):
    '''Shared lightweight CNN applied to each sub-band independently.

    Weight sharing is deliberate: it keeps the branch small and forces the FAA weights, rather than
    per-band parameter count, to carry the information about which band matters.
    '''

    def __init__(self, out_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, 2, 1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class FrequencyAwareAttention(nn.Module):
    '''Single-head cross-attention: spatial feature queries the sub-band tokens.

    Returns the fused vector and the attention weights, retained for Figure 7b.

    THREE FIXES over the first version, each addressing a measured failure. In the first
    smoke run the attention came out uniform at 1/7 = 0.143 for every band, which makes this
    module mathematically identical to the mean-pooling ablation it is supposed to beat --
    and indeed wsfnet_full - concat_no_faa was +0.0028 AUC at p=0.91.

    1. BAND IDENTITY. The sub-band encoder is weight-shared, so tokens differed only by
       content. There was no way for the model to learn "L1-HH matters for consolidation"
       as a band-specific prior. A learnable per-band embedding supplies that identity.
    2. LAYERNORM ON q AND k. Without it, logits at init had tiny variance across bands, so
       the softmax started uniform and 2 epochs of gradient could not escape it. With unit-
       variance q and k, the dot product over `hidden` dims has std ~sqrt(hidden), which the
       1/sqrt(hidden) scale returns to ~1 -- the variance scaled attention actually assumes.
    3. LEARNABLE TEMPERATURE. Lets the model sharpen or flatten the distribution as the data
       warrants, instead of being pinned to one fixed sharpness.

    If attention still comes out uniform after these, that is a real finding about the data
    (all sub-bands equally informative), not an artefact of initialisation -- and the paper
    should say so. `attention_entropy` below is what distinguishes the two cases.
    '''

    def __init__(self, spatial_dim, band_dim, n_bands, hidden=256, uniform=False):
        super().__init__()
        self.uniform = uniform          # True = ablation control, see WSFNet docstring
        self.band_embed = nn.Parameter(torch.randn(n_bands, band_dim) * 0.02)
        self.q = nn.Linear(spatial_dim, hidden)
        self.k = nn.Linear(band_dim, hidden)
        self.v = nn.Linear(band_dim, band_dim)
        self.q_norm = nn.LayerNorm(hidden)
        self.k_norm = nn.LayerNorm(hidden)
        self.log_temp = nn.Parameter(torch.zeros(1))
        self.scale = hidden ** -0.5

    def forward(self, f_s, tokens):
        tokens = tokens + self.band_embed                # (B, N, d) + (N, d) broadcast
        if self.uniform:
            # Attention frozen at 1/N. Everything else -- band embeddings, value projection,
            # LayerNorms -- is retained, so this isolates SELECTIVITY from CAPACITY.
            B, N = tokens.shape[0], tokens.shape[1]
            attn = torch.full((B, 1, N), 1.0 / N, device=tokens.device, dtype=tokens.dtype)
        else:
            q = self.q_norm(self.q(f_s)).unsqueeze(1)    # (B, 1, h)
            k = self.k_norm(self.k(tokens))              # (B, N, h)
            logits = (q @ k.transpose(1, 2)) * self.scale * self.log_temp.exp()
            attn = torch.softmax(logits, dim=-1)         # (B, 1, N)
        fused = (attn @ self.v(tokens)).squeeze(1)       # (B, band_dim)
        return fused, attn.squeeze(1)


def attention_entropy(attn):
    '''Normalised entropy of the attention distribution, in [0, 1].

    1.0 means perfectly uniform -- the attention is inert and the module has collapsed to
    mean-pooling. Near 0 means it concentrates on one band. Report this: "we used attention"
    is not a claim, "attention was non-uniform with entropy X" is.
    '''
    a = attn.clamp_min(1e-9)
    h = -(a * a.log()).sum(-1)
    return (h / np.log(a.shape[-1])).mean().item()


class WSFNet(nn.Module):
    '''Wavelet-Spatial Fusion Network.

    ABLATION LADDER — each rung isolates exactly one thing:

        spatial_only    backbone only
        wavelet_only    wavelet branch only
        concat_no_faa   both branches, sub-band tokens mean-pooled raw
        faa_uniform     + band embeddings + value projection, attention FROZEN at 1/N
        wsfnet_full     + LEARNED attention

    `faa_uniform` exists because `wsfnet_full` vs `concat_no_faa` does not isolate attention:
    it also adds band embeddings, a value projection and two LayerNorms. An AUC gain there
    could be extra capacity rather than frequency selectivity, and a reviewer will say so.
    The valid readings are:

        concat_no_faa - spatial_only  ->  the wavelet branch
        faa_uniform   - concat_no_faa ->  added capacity (embeddings + value projection)
        wsfnet_full   - faa_uniform   ->  ATTENTION SELECTIVITY, the actual FAA claim
    '''

    VARIANTS = ("spatial_only", "wavelet_only", "concat_no_faa", "faa_uniform", "wsfnet_full")

    def __init__(self, variant="wsfnet_full", backbone=None,
                 wave="db2", levels=2, band_dim=256, n_classes=2, pretrained=True):
        super().__init__()
        assert variant in WSFNet.VARIANTS, f"unknown variant {variant!r}"
        self.variant = variant
        self.use_spatial = variant != "wavelet_only"
        self.use_wavelet = variant != "spatial_only"
        self.use_faa = variant in ("wsfnet_full", "faa_uniform")

        feat_dim = 0
        if self.use_spatial:
            backbone = backbone or CFG.backbone
            try:
                self.spatial = timm.create_model(backbone, pretrained=pretrained,
                                                 num_classes=0, in_chans=3,
                                                 img_size=CFG.img_size)
            except TypeError:
                self.spatial = timm.create_model(backbone, pretrained=pretrained,
                                                 num_classes=0, in_chans=3)
            # Measured, not read off .num_features: in timm >= 1.0 that attribute is the
            # feature-map channel count, which differs from the pooled output width for
            # several architectures (mobilenetv3: 960 vs 1280).
            _was = self.spatial.training
            self.spatial.eval()
            with torch.no_grad():
                self.spatial_dim = int(
                    self.spatial(torch.zeros(1, 3, CFG.img_size, CFG.img_size)).shape[1])
            self.spatial.train(_was)
            feat_dim += self.spatial_dim
        if self.use_wavelet:
            self.dwt = MultiLevelDWT(wave, levels, channels=1, out_size=56)
            self.n_bands = 3 * levels + 1
            self.band_enc = SubBandEncoder(band_dim)
            feat_dim += band_dim
            if self.use_faa:
                self.faa = FrequencyAwareAttention(
                    self.spatial_dim, band_dim, self.n_bands,
                    uniform=(variant == "faa_uniform"))

        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim), nn.Dropout(0.3),
            nn.Linear(feat_dim, 256), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(256, n_classes),
        )
        self.last_attn = None      # populated on forward, read by the FAA figure

    def forward(self, x3, x1):
        feats = []
        f_s = None
        if self.use_spatial:
            f_s = self.spatial(x3)
            feats.append(f_s)
        if self.use_wavelet:
            _, bands = self.dwt(x1)
            # All sub-bands in ONE forward pass. Looping issued 7 sequential launches of a tiny
            # network and was launch-latency bound: measured 3.70 ms looped vs 1.25 ms batched,
            # a 66% saving on this branch. Numerically identical (max abs diff ~9e-8, i.e. float32
            # rounding), because band_enc is shared and applied per-band either way.
            #
            # This does NOT by itself make the model faster than ResNet18. Profiling shows the
            # EfficientNet-B0 spatial backbone costs ~19.7 ms, dominating both branches: its
            # depthwise-separable convolutions have low FLOPs but poor GPU utilisation, whereas
            # ResNet18's dense convolutions map far better to tensor cores. See the efficiency
            # section for what that means for any "efficient" claim.
            B, N = x1.shape[0], len(bands)
            flat = torch.cat(bands, dim=0)                      # (N*B, 1, H, W)
            tokens = self.band_enc(flat).view(N, B, -1).permute(1, 0, 2).contiguous()
            if self.use_faa and f_s is not None:
                f_w, attn = self.faa(f_s, tokens)
                self.last_attn = attn.detach()
            else:
                f_w = tokens.mean(dim=1)
                self.last_attn = None
            feats.append(f_w)
        return self.head(torch.cat(feats, dim=1))


def count_params(m, trainable_only=False):
    '''All parameters by default. A frozen encoder + linear probe still runs every encoder
    weight at inference, so trainable-only counts (0.002M) would misreport its size.'''
    return sum(p.numel() for p in m.parameters() if p.requires_grad or not trainable_only)

for v in WSFNet.VARIANTS:
    m = WSFNet(variant=v, pretrained=False)
    out = m(torch.randn(2, 3, 224, 224), torch.randn(2, 1, 224, 224))
    extra = ""
    if m.last_attn is not None:
        extra = f"  attn_entropy={attention_entropy(m.last_attn):.3f} (1.0 = uniform/inert)"
    print(f"{v:<16} params={count_params(m)/1e6:6.2f}M  out={tuple(out.shape)}{extra}")
del m
"""

MD_DATALOADER = r"""## 5. Data pipeline

*(Deliverable 12: Data Processing Pipeline)*

```
raw JPEG/PNG
   -> grayscale (radiographs are single-channel; RGB would fake information)
   -> resize 224x224
   -> [train only] RandomResizedCrop(0.85-1.0) + rotation(+/-7 deg) + brightness/contrast jitter
   -> ToTensor
   -> two views emitted:  x3 = 3-channel replicated (ImageNet backbones expect 3 channels)
                          x1 = 1-channel (DWT input; replication would waste compute)
   -> normalise with ImageNet statistics
```

Augmentation is intentionally conservative. Horizontal flip is **excluded**: it mirrors cardiac
silhouette and gastric bubble, producing anatomically impossible radiographs and teaching the model
that laterality is meaningless — which matters when laterality markers are a known shortcut.

**The identical pipeline is used for every model**, proposed and baseline. Giving the proposed model
better augmentation than the baselines is the most common way benchmark comparisons are quietly
rigged, and it is the first thing a reviewer checks.
"""

CODE_DATASET = r"""#@title Dataset and transforms
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

def build_transforms(train: bool, size=224):
    if train:
        return T.Compose([
            T.Grayscale(num_output_channels=1),
            T.RandomResizedCrop(size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
            T.RandomRotation(7),
            T.ColorJitter(brightness=0.15, contrast=0.15),
            T.ToTensor(),
        ])
    return T.Compose([
        T.Grayscale(num_output_channels=1),
        T.Resize((size, size)),
        T.ToTensor(),
    ])


class CXRDataset(Dataset):
    '''Emits (x3, x1, label). x3 feeds ImageNet backbones, x1 feeds the DWT.'''

    def __init__(self, df, train=False, size=224, corruption=None):
        self.df = df.reset_index(drop=True)
        self.tf = build_transforms(train, size)
        self.corruption = corruption          # callable(PIL)->PIL, used in Section 12
        self.norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(r["path"]).convert("L")
        if self.corruption is not None:
            img = self.corruption(img)
        x1 = self.tf(img)                     # (1, H, W) in [0,1]
        x3 = self.norm(x1.repeat(3, 1, 1))    # (3, H, W) normalised
        return x3, x1, int(r["label"])


def make_loader(df, train=False, bs=None, corruption=None, seed=None):
    '''Build a loader. `seed` fixes the shuffle order INDEPENDENTLY of training order.

    Why this matters: a single shared training loader keeps one sampler generator, and that
    generator advances every epoch. Every model trained after it therefore sees a different
    data order, so simply INSERTING a model into the loop silently changes the results of all
    models after it.

    That is not hypothetical. Adding `faa_uniform` to the ladder left every model before it
    bit-identical (delta AUC exactly 0.0000) while models after it moved by up to 0.0488 AUC --
    as large as every effect being measured. Seeding per model makes each run reproducible
    regardless of what else is in the loop.
    '''
    g = None
    if train:
        g = torch.Generator()
        g.manual_seed(int(seed if seed is not None else CFG.seed))
    return DataLoader(
        CXRDataset(df, train=train, size=CFG.img_size, corruption=corruption),
        batch_size=bs or CFG.batch_size, shuffle=train, generator=g,
        num_workers=CFG.num_workers, pin_memory=True, drop_last=False,
        persistent_workers=CFG.num_workers > 0,
    )


def seed_for(tag, seed_idx):
    '''Deterministic per-(model, replicate) seed, independent of training order.

    hashlib, not the builtin hash(): Python randomises string hashing per process unless
    PYTHONHASHSEED is set, so builtin hash() would hand a resumed session different seeds from
    the one that was interrupted -- silently breaking reproducibility exactly where the
    checkpointing is supposed to guarantee it.
    '''
    h = hashlib.md5(f"{tag}:{int(seed_idx)}:{CFG.seed}".encode()).hexdigest()
    return int(h[:8], 16) % (2 ** 31 - 1)

def stratified_subsample(df, n, seed=CFG.seed):
    '''Class-balanced subsample. Stratifying matters: a random draw from a 73%-positive set
    can yield a fold with too few negatives for AUC or a confusion matrix to be defined.'''
    if n is None or len(df) <= n:
        return df
    per = max(1, n // df["label"].nunique())
    parts = [g.sample(min(per, len(g)), random_state=seed) for _, g in df.groupby("label")]
    out = pd.concat(parts)
    return out.sample(frac=1, random_state=seed).reset_index(drop=True)


train_df = index[index.split == "train"]
val_df   = index[index.split == "val"]
test_df  = index[index.split == "test"]
ext_df   = index[index.split == "external"]

if SMOKE_TEST:
    train_df = stratified_subsample(train_df, SMOKE["n_train"])
    val_df   = stratified_subsample(val_df,   SMOKE["n_val"])
    test_df  = stratified_subsample(test_df,  SMOKE["n_test"])
    print("SMOKE: datasets subsampled (class-balanced).")
    for nm, d in (("train", train_df), ("val", val_df), ("test", test_df)):
        if len(d) and d["label"].nunique() < 2:
            print(f"  WARNING: {nm} has a single class — AUC and the confusion matrix "
                  "will be undefined for it.")

# Each external domain is kept SEPARATE. Pooling RSNA with NIH would average a
# radiologist-labelled adult set together with an NLP-mined one whose PPV is 10-30% below
# its documented value (Oakden-Rayner, arXiv:1907.12720), producing a number that describes
# neither domain.
EXT_DFS = {}
for ds, g in (ext_df.groupby("dataset") if len(ext_df) else []):
    g = stratified_subsample(g, SMOKE["n_external"]) if SMOKE_TEST else g
    if len(g) and g["label"].nunique() >= 2:
        EXT_DFS[ds] = g
    else:
        print(f"  skipping external '{ds}': only one class present")

# Last line of defence before training. A missing file surfaces inside a DataLoader worker
# as an opaque FileNotFoundError, and only when that split is first touched -- which for the
# external sets is AFTER training finishes. One second here beats losing a session.
_all_split_dfs = [("train", train_df), ("val", val_df), ("test", test_df)] +                  [(f"ext[{k}]", v) for k, v in EXT_DFS.items()]
_bad = {nm: int((~d["path"].map(os.path.exists)).sum()) for nm, d in _all_split_dfs if len(d)}
_bad = {k: v for k, v in _bad.items() if v}
if _bad:
    # The scope-aware gate upstream is the authority on whether missing files matter. If it
    # passed and files are missing here, something changed in between -- that IS an error.
    # If it already flagged them as non-blocking, repeating a hard failure here would undo
    # the whole point of scoping.
    if IMAGES_AVAILABLE:
        raise FileNotFoundError(
            f"Missing image files per split: {_bad}, but the integrity gate reported all files "
            "present. Something removed them mid-run. Re-run from the index cell.")
    print(f"NOTE: missing image files per split: {_bad}")
    print("The integrity gate judged these non-blocking for this session. Cells that read them")
    print("will skip and say so; cached predictions and checkpoints are unaffected.")
else:
    print("File integrity verified across all splits.")

print(f"train={len(train_df)}  val={len(val_df)}  test={len(test_df)}")
for ds, g in EXT_DFS.items():
    pos = int((g["label"] == 1).sum())
    print(f"  external[{ds}]={len(g)}  positives={pos}"
          + ("   <-- too few for a tight AUC CI" if pos < 200 else ""))
# Pipeline sanity check on a real batch -- but only from images that are actually on disk.
# Reading val unconditionally crashed resumed sessions whose training images were wiped
# (and not needed, since training was already complete).
_probe = next((d[d["path"].map(os.path.exists)].head(8)
               for d in [val_df, test_df] + list(EXT_DFS.values())
               if len(d) and d["path"].map(os.path.exists).any()), None)
if _probe is not None and len(_probe):
    _x3, _x1, _y = next(iter(make_loader(_probe, bs=len(_probe))))
    print("batch shapes:", tuple(_x3.shape), tuple(_x1.shape), tuple(_y.shape))
else:
    print("batch-shape probe skipped: no images on disk this session")
"""

MD_TRAIN = r"""## 6. Training engine with Drive-backed resume

**This is the section that makes free-tier Colab survivable.**

- A checkpoint is written **after every epoch** to Drive: model, optimizer, scheduler, AMP scaler,
  epoch counter, best score, full history, and Python/NumPy/Torch RNG states.
- Writes are **atomic** (`.tmp` then `os.replace`). A session killed mid-write leaves the previous
  checkpoint intact rather than a truncated file that fails to load.
- On start, `train_model` looks for a checkpoint and resumes from the next epoch. Re-running the
  notebook after a disconnect costs only the download and setup cells.
- Restoring RNG state matters: without it, resumed runs see a different augmentation stream and the
  run is no longer reproducible from its seed.
"""

CODE_TRAINER = r"""#@title Checkpointing trainer
from sklearn.metrics import roc_auc_score, accuracy_score, roc_curve
import numpy as np

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE, "|", torch.cuda.get_device_name(0) if DEVICE == "cuda" else "")

def _rng_state():
    return {"python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}

def _set_rng_state(s):
    try:
        random.setstate(s["python"]); np.random.set_state(s["numpy"])
        torch.set_rng_state(s["torch"].cpu() if hasattr(s["torch"], "cpu") else s["torch"])
        if s.get("cuda") and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([t.cpu() for t in s["cuda"]])
    except Exception as e:
        print(f"  (RNG restore failed: {e} -- run remains valid but is not bit-reproducible)")

def save_checkpoint(path, **payload):
    tmp = Path(str(path) + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)      # atomic on the same filesystem

def load_checkpoint(path):
    if not Path(path).exists():
        return None
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:
        print(f"  checkpoint unreadable ({e}); starting fresh.")
        return None


def build_optimizer(model, lr, wd):
    '''Separate learning rates for pretrained and randomly-initialised parameters.

    WSF-Net mixes an ImageNet-pretrained backbone with a from-scratch wavelet branch, FAA and
    head. At one shared learning rate the pretrained branch, already near a good solution,
    dominates while the scratch branch is still far from one -- which is consistent with what
    the smoke runs showed: wsfnet_full landing exactly on spatial_only (delta AUC 0.0000).

    The same rule is applied to EVERY model, baselines included (their timm backbone is
    pretrained, their linear head is not). Giving the proposed model a tuning advantage the
    baselines do not get would invalidate the comparison.
    '''
    pretrained, scratch = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (pretrained if n.startswith(("spatial.", "backbone.", "enc.")) else scratch).append(p)

    groups = []
    if pretrained:
        groups.append({"params": pretrained, "lr": lr})
    if scratch:
        groups.append({"params": scratch, "lr": lr * CFG.scratch_lr_mult})
    return torch.optim.AdamW(groups or model.parameters(), lr=lr, weight_decay=wd)


def youden_threshold(labels, probs):
    '''Threshold maximising Youden's J (sensitivity + specificity - 1) on VALIDATION data.'''
    fpr, tpr, thr = roc_curve(np.asarray(labels).astype(int), np.asarray(probs, float))
    j = tpr - fpr
    t = float(thr[int(np.argmax(j))])
    return float(np.clip(t, 1e-6, 1 - 1e-6))


@torch.no_grad()
def evaluate(model, loader, needs_wavelet=True):
    model.eval()
    probs, labels = [], []
    for x3, x1, y in loader:
        x3, x1 = x3.to(DEVICE, non_blocking=True), x1.to(DEVICE, non_blocking=True)
        with torch.autocast("cuda", enabled=CFG.amp and DEVICE == "cuda"):
            out = model(x3, x1) if needs_wavelet else model(x3)
        probs.append(torch.softmax(out.float(), 1)[:, 1].cpu().numpy())
        labels.append(y.numpy())
    if not probs:
        # An empty loader used to raise "need at least one array to concatenate" from deep
        # inside numpy. Return an empty, well-formed result and let the caller decide.
        return {"prob": np.array([], float), "label": np.array([], int),
                "acc": float("nan"), "auc": float("nan")}
    p, l = np.concatenate(probs), np.concatenate(labels)
    return {"prob": p, "label": l,
            "acc": accuracy_score(l, (p > 0.5).astype(int)),
            "auc": roc_auc_score(l, p) if len(np.unique(l)) > 1 else float("nan")}


def train_model(model, tag, train_loader, val_loader, needs_wavelet=True,
                epochs=None, lr=None, force_restart=False):
    '''Train with per-epoch Drive checkpointing and automatic resume.'''
    epochs = epochs or CFG.epochs
    ckpt_path = CKPT_DIR / f"{tag}.pt"
    best_path = CKPT_DIR / f"{tag}_best.pt"

    if force_restart and ckpt_path.exists():
        ckpt_path.unlink()

    model = model.to(DEVICE)
    opt = build_optimizer(model, lr or CFG.lr, CFG.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=CFG.amp and DEVICE == "cuda")
    crit = nn.CrossEntropyLoss(label_smoothing=CFG.label_smoothing)

    start_epoch, best_auc, bad_epochs = 0, -1.0, 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_auc": []}

    ck = load_checkpoint(ckpt_path)
    if ck is not None and "model" not in ck:
        # A finished run's resume checkpoint may have been shrunk to its history (Section 8
        # checkpoint audit). It cannot resume anything, so this is a fresh start.
        print(f"[{tag}] only a history-only checkpoint exists -- starting fresh")
        ck = None
    if ck is not None:
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start_epoch = ck["epoch"] + 1
        best_auc, bad_epochs = ck["best_auc"], ck.get("bad_epochs", 0)
        history = ck["history"]
        _set_rng_state(ck["rng"])
        print(f"[{tag}] RESUMED from epoch {start_epoch}/{epochs} (best AUC {best_auc:.4f})")
    else:
        print(f"[{tag}] starting fresh")

    if start_epoch >= epochs:
        print(f"[{tag}] already complete.")
        return model, history

    for epoch in range(start_epoch, epochs):
        model.train()
        tot, correct, loss_sum = 0, 0, 0.0
        t0 = time.time()
        for x3, x1, y in train_loader:
            x3, x1, y = x3.to(DEVICE, non_blocking=True), x1.to(DEVICE, non_blocking=True), y.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=CFG.amp and DEVICE == "cuda"):
                out = model(x3, x1) if needs_wavelet else model(x3)
                loss = crit(out, y)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            loss_sum += loss.item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item(); tot += y.size(0)
        sched.step()

        val = evaluate(model, val_loader, needs_wavelet)
        with torch.no_grad():
            vl = float(F.cross_entropy(
                torch.log(torch.stack([1 - torch.tensor(val["prob"]),
                                       torch.tensor(val["prob"])], 1).clamp(1e-7, 1)),
                torch.tensor(val["label"])).item())

        history["train_loss"].append(loss_sum / tot)
        history["train_acc"].append(correct / tot)
        history["val_loss"].append(vl)
        history["val_acc"].append(val["acc"])
        history["val_auc"].append(val["auc"])

        improved = val["auc"] > best_auc
        if improved:
            best_auc, bad_epochs = val["auc"], 0
            save_checkpoint(best_path, model=model.state_dict(), auc=best_auc, epoch=epoch)
        else:
            bad_epochs += 1

        if CFG.save_every_epoch:
            save_checkpoint(ckpt_path, model=model.state_dict(), opt=opt.state_dict(),
                            sched=sched.state_dict(), scaler=scaler.state_dict(),
                            epoch=epoch, best_auc=best_auc, bad_epochs=bad_epochs,
                            history=history, rng=_rng_state())

        print(f"[{tag}] ep {epoch+1:>2}/{epochs} "
              f"loss {history['train_loss'][-1]:.4f} "
              f"val_acc {val['acc']:.4f} val_auc {val['auc']:.4f} "
              f"{'*' if improved else ' '} ({time.time()-t0:.0f}s)")

        if bad_epochs >= CFG.patience:
            print(f"[{tag}] early stop at epoch {epoch+1}")
            break

    bc = load_checkpoint(best_path)
    if bc:
        model.load_state_dict(bc["model"])
        print(f"[{tag}] restored best weights (val AUC {bc['auc']:.4f})")
    return model, history
"""
