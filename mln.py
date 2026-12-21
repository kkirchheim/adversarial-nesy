import functools

import torch
import torch.nn as nn
from torch import Tensor


def class_rules(expected: dict[int, dict[int, int]]) -> list:
    """One rule per class ``c`` (sorted): ``x[:, 0] != c`` OR ``x[:, col] == v`` for every
    ``(col, v)`` in ``expected[c]``. ``x`` is a batch of (label, attribute...) tuples; each
    rule returns a [batch, 1] float tensor of 0/1."""
    def rule(cid, cols):
        def f(x):
            ok = torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
            for col, v in cols.items():
                ok = torch.logical_and(ok, x[:, col].long() == v)
            return torch.logical_or(x[:, 0].long() != cid, ok).float().unsqueeze(1)
        return f
    return [rule(c, expected[c]) for c in sorted(expected)]


@functools.cache
def get_gtsrb_constraints():
    """One rule per GTSRB class: label -> expected colour AND expected shape."""
    from gtsrb import GTSRB
    d = GTSRB(train=False)
    return class_rules({c: {1: d.class_to_color[c], 2: d.class_to_shape[c]} for c in range(43)})


@functools.cache
def get_lisa_constraints():
    """One rule per LISA class: label -> expected shape."""
    from lisa import LISA
    return class_rules({c: {1: s} for c, s in LISA.class_to_shape.items()})


class MLN(nn.Module):
    """
    A simple markov logic network
    """

    def __init__(self, constraints, domain):
        super(MLN, self).__init__()
        self.constraints = constraints
        # randn is overwritten by zeros at once, but it advances the global torch
        # RNG; kept so later draws stay where they were.
        self.w = nn.Parameter(
            torch.randn(size=(len(self.constraints),), dtype=torch.double),
            requires_grad=True,
        )
        torch.nn.init.constant_(self.w.data, 0.0)
        self.domain = domain
        self.state_space = None

    def calc_z(self, device="cpu"):
        """
        Calculate value of partition function.

        Only allocate state space on demand
        """
        if self.state_space is None:
            self.state_space = torch.cartesian_prod(
                *[torch.tensor(d, dtype=torch.uint8) for d in self.domain]
            )

        self.state_space = self.state_space.to(device)

        z = self.energy(self.state_space).sum()

        return z

    def energy(self, x):
        e = torch.zeros(size=(x.shape[0], 1), device=x.device, dtype=torch.double)
        for i, f in enumerate(self.constraints):
            fx = f(x).double()
            e += fx * self.w[i]

        # Mathematically just exp(e) (there is no sum, so this is not a log-sum-exp).
        # Kept as written: the max shift changes the autograd gradient in the last
        # bits, and the MLN weight fits (kb_ablation, lisa/fit_mln.py) go through it.
        max_e = torch.max(e)
        e_stable = e - max_e
        e_exp = e_stable.exp()
        e_final = e_exp.log() + max_e
        return e_final.exp().squeeze()

    def prob(self, x) -> Tensor:
        energy = self.energy(x).double()
        z = self.calc_z(x.device).double()
        return energy / z


# The near-uniform GTSRB vector that every zero-violation fit lands on (see
# TrafficSignMLN.WEIGHTS). Shared as one literal; each backbone keeps its own key.
_UNIFORM_GTSRB = (
    5.0829618354319512,
    5.0829618354031023,
    5.082961835431953,
    5.0829618354031005,
    5.0829618354318882,
    5.0829618354319512,
    5.0829618354031334,
    5.0829618354319361,
    5.082961835431913,
    5.0829618354030588,
    5.0829618354319113,
    5.0829618354318962,
    5.0829618354318997,
    5.0829618354319539,
    5.0829618354319539,
    5.0829618354318997,
    5.0829618354319015,
    5.0829618354319033,
    5.0829618354319548,
    5.0829618354031467,
    5.0829618354319903,
    5.0829618354319477,
    5.0829618354607833,
    5.0829618354319521,
    5.0829618354320001,
    5.0829618354031316,
    5.0829618354319503,
    5.0829618354319459,
    5.0829618354319406,
    5.0829618354319104,
    5.0829618354319619,
    5.0829618354319601,
    5.0829618354319601,
    5.0829618354030872,
    5.0829618354319397,
    5.0829618354319068,
    5.0829618354319956,
    5.0829618354319539,
    5.08296183546077,
    5.0829618354319583,
    5.0829618354319637,
    5.0829618354607842,
    5.0829618354319592,
)


class TrafficSignMLN:
    """
    Wrapper for Markov Logic Networks on traffic sign datasets.
    Auto-loads constraints and weights based on backbone and dataset.
    """

    # Trained rule weights per backbone: LBFGS maximum likelihood on the argmax
    # (label, attribute) tuples of that backbone's own validation split. The LISA
    # entries can be reproduced with `lisa/fit_mln.py --check`, to a
    # relative tolerance of 1e-3.
    #
    # The fit depends on the data only through the number of knowledge-base
    # violations among the validation argmax tuples, so backbones with zero
    # violations all land on the same near-uniform vector. Weights are NOT
    # transferable between backbones -- in particular an adversarially trained
    # backbone has its own entry, because it has its own error statistics.
    # The 64x64 backbones have no "lisa" entry because no 64x64 LISA heads exist;
    # TrafficSignMLN raises on it rather than falling back to another backbone.
    WEIGHTS = {
        "resnet-18": {
            "gtsrb": _UNIFORM_GTSRB,
            "lisa": [
                2.4290133281071173,
2.7662686538848362,
2.7662686538848362,
2.7662686538848362,
2.7662686538848376,
2.7662686538848376,
2.7662686538848238,
2.7662686538848238,
2.7662686539169843,
2.7662686539169843,
2.7662686539169847,
2.7662686539169847,
2.7662686539170092,
2.76626865391701,
2.7662686539169861,
2.7662686539169847,
2.7662686538848167,
2.7662686538848353,
2.7662686538848358,
2.7662686538848353,
2.7662686538848362,
2.7662686538848362,
2.7662686538848256,
2.7662686538848256,
2.7662686539169892,
2.7662686539169892,
2.7662686539169887,
2.7662686539169887,
2.7662686539169843,
2.7662686539169843,
2.7662686539169594,
2.7662686539169834,
2.7662686538848353,
2.7662686538848353,
2.7662686538848353,
2.7662686538848353,
2.7662686538848114,
2.7662686538848114,
2.7662686538848256,
2.4290133281117146,
2.766268653916983,
2.766268653916983,
2.7662686539169834,
2.7662686539169843,
2.7662686539169843,
2.7662686539169843,
2.7662686539169767,
            ],
        },
        "resnet18-64": {
            # The 64x64 physical-attack backbone, NOT the 32x32 "resnet-18" above:
            # different checkpoints, own entry, own fit. Fitted at img_size=64 on the
            # argmax triples of the GTSRB(train=True) split [35000, 4209] (seed 123),
            # full-batch LBFGS lr=0.1 max_iter=20, 1 epoch, on mean -log p(state).
            # There are no KB violations on that split, so the likelihood is flat
            # across rules and the fit is uniform to 5.8e-11. It lands bit-identically
            # on the 32x32 "resnet-18" vector for the same reason; the entry is kept
            # separate anyway, because that coincidence is a property of these two
            # fits, not a guarantee about this backbone.
            "gtsrb": _UNIFORM_GTSRB,
        },
        "wrn40-64": {
            # Same procedure as resnet18-64 above, for the WRN-40-2 checkpoint: argmax
            # triples of GTSRB(train=True) split [35000, 4209] (seed 123), full-batch
            # LBFGS lr=0.1 max_iter=20, 1 epoch. No KB violations, so the fit is
            # uniform, and it lands bit-identically on resnet18-64's vector for the
            # same reason (the likelihood sees the data only through per-rule violation
            # counts, and both fits have zero of them).
            "gtsrb": _UNIFORM_GTSRB,
        },
        "wideresnet": {
            "gtsrb": _UNIFORM_GTSRB,
            # Fitted on the LISA val split with full-batch LBFGS, 1 epoch, lr=0.05,
            # LISA domain.
            "lisa": [
2.761931413971453,
2.761931413971426,
2.761931413971426,
2.399313003911097,
2.761931414010674,
2.7619314140106357,
2.7619314140106606,
2.7619314140106606,
2.7619314140106335,
2.7619314140106335,
2.7619314140106344,
2.761931414010634,
2.7619314140106086,
2.7619314140106086,
2.761931414010606,
2.761931414010606,
2.761931413971427,
2.761931413971427,
2.761931413971427,
2.7619314139714524,
2.761931414010635,
2.761931414010635,
2.761931414010635,
2.76193141401065,
2.7619314140106312,
2.7619314140106312,
2.7619314140106077,
2.761931414010608,
2.76193141401061,
2.76193141401061,
2.76193141401061,
2.76193141401061,
2.7619314139714346,
2.76193141397144,
2.7619314139714164,
2.761931413971417,
2.761931414010649,
2.7619314140106352,
2.7619314140106352,
2.7619314140106352,
2.7619314140106517,
2.7619314140106517,
2.7619314140106517,
2.7619314140106517,
2.7619314140106517,
2.7619314140106517,
2.7619314140106517,
            ],
        },
        "resnet-18-adv": {
            # fitted on the GTSRB val split of the adversarially trained ResNet-18
            "gtsrb": [
                5.0948376102371125,
                5.0948376102465467,
                5.0948376102371045,
                5.094837610246592,
                5.0948376102370876,
                5.0948376102371054,
                3.9962243414135705,
                5.0948376102370609,
                5.0948376102371098,
                5.0446736405737003,
                5.0948376102371187,
                4.6250776143268846,
                3.9509378596558946,
                4.1675931129984187,
                4.9963104319917608,
                5.0948376102371009,
                5.0948376102371045,
                5.0948376102371045,
                4.6616438400318172,
                5.0948376102465858,
                4.8608749094889738,
                4.8608749094966637,
                5.09483761023714,
                4.8186067801066228,
                5.0948376102370938,
                4.6616438400438911,
                4.8608749094966353,
                5.0948376102370814,
                5.0446736405555814,
                5.0446736405555397,
                4.7776262623734578,
                4.4877957708421485,
                4.7378535230917134,
                4.9963104320004641,
                4.9045174272223555,
                4.9496285504832711,
                5.0446736405555486,
                5.0948376102371444,
                3.9288507800223114,
                4.9496285504832915,
                4.8608749094890502,
                5.044673640537443,
                4.5894597104684625,
            ],
            # fitted on the LISA val split of the adversarially trained ResNet-18
            "lisa": [
                2.6126696583188131,
                2.7440616000325089,
                2.7440616000325031,
                2.7440616000325031,
                2.674592624850594,
                2.7440616000324836,
                2.7440616000324836,
                2.7440616000324836,
                2.744061600018139,
                2.744061600018139,
                2.744061600018139,
                2.744061600018139,
                2.7440616000181413,
                2.7440616000181803,
                2.7440616000181413,
                2.744061600018175,
                2.7440616000253599,
                2.7440616000325102,
                2.7440616000324791,
                2.7440616000324791,
                2.7440616000325098,
                2.7440616000325098,
                2.7440616000325098,
                2.7440616000325098,
                2.5594219182094693,
                2.7440616000181639,
                2.7440616000181639,
                2.7440616000181639,
                2.7440616000181497,
                2.7440616000181479,
                2.7440616000181581,
                2.7440616000181519,
                2.7440616000253182,
                2.744061600032488,
                2.7440616000324924,
                2.7440616000324924,
                2.744061600032508,
                2.744061600032508,
                2.744061600032508,
                2.5594219182246096,
                2.7440616000181541,
                2.7440616000181541,
                2.7440616000181541,
                2.7440616000181541,
                2.7440616000181404,
                2.7440616000181586,
                2.7440616000181399,
            ],
        },
        "wideresnet-adv": {
            # Fitted on the GTSRB val split of the adversarially trained WRN-40-2 with
            # full-batch LBFGS, 1 epoch, lr=0.1. Refitting reproduces the stored values
            # only to ~2-3 significant figures, because the GPU forward pass is not
            # bit-deterministic.
            "gtsrb": [
                5.110346787140592,
                5.11034678714854,
                5.11034678714057,
                5.110346787156339,
                5.110346787140614,
                5.1103467871405766,
                5.235525426465677,
                5.110346787140589,
                5.110346787148463,
                5.110346787140591,
                5.110346787140637,
                5.32036140018989,
                5.1034526210630435,
                5.103452621063049,
                5.110346787140594,
                5.11034678714062,
                5.110346787140635,
                5.11034678714063,
                5.235525426423562,
                5.110346787148481,
                5.235525426423694,
                5.235525426465609,
                5.110346787124831,
                5.1549001019092415,
                5.1103467871405925,
                5.39065435272292,
                5.1103467871406725,
                5.1103467871406405,
                5.110346787132756,
                5.110346787140629,
                5.103452621088518,
                5.154900101945959,
                5.23552542642365,
                5.1549001019826814,
                5.110346787140593,
                5.103452621088544,
                5.110346787140611,
                5.110346787140604,
                5.347396343205323,
                5.110346787140596,
                5.235525426423632,
                5.110346787124832,
                5.235525426423637,
            ],
            # fitted on the LISA val split of the adversarially trained WRN-40-2
            "lisa": [
                2.399313003885879,
                2.761931413973038,
                2.761931413973017,
                2.7619314139730164,
                2.761931414012257,
                2.761931414012257,
                2.7619314140122557,
                2.761931414012257,
                2.7619314140121936,
                2.7619314140121936,
                2.761931414012193,
                2.7619314140122175,
                2.7619314140122175,
                2.7619314140122175,
                2.7619314140122047,
                2.7619314140122175,
                2.7619314139730498,
                2.761931413973016,
                2.761931413973016,
                2.761931413973016,
                2.7619314140122775,
                2.7619314140122775,
                2.761931414012255,
                2.7619314140122775,
                2.7619314140122393,
                2.7619314140122393,
                2.7619314140122153,
                2.7619314140122153,
                2.76193141401224,
                2.761931414012216,
                2.76193141401224,
                2.76193141401224,
                2.7619314139730506,
                2.7619314139730506,
                2.7619314139730506,
                2.761931413973027,
                2.7619314140122575,
                2.7619314140122575,
                2.761931414012258,
                2.7619314140122575,
                2.7619314140122393,
                2.7619314140122393,
                2.761931414012215,
                2.7619314140122158,
                2.76193141401224,
                2.7619314140122144,
                2.7619314140122158,
            ],
        },
    }

    def __init__(self, backbone="resnet-18", dataset="gtsrb"):
        """
        Initialize TrafficSignMLN.

        Args:
            backbone: a key of ``WEIGHTS`` -- the *exact* backbone whose predictions
                will be scored, including the ``-adv`` suffix for the adversarially
                trained variants. Never pass a different backbone's name: the rule
                weights are a maximum-likelihood fit to this backbone's own error
                statistics, and the robust and standard variants of the same
                architecture do not share them.
            dataset: one of "gtsrb", "lisa"
        """
        if backbone not in self.WEIGHTS:
            raise ValueError(
                f"No MLN has been trained for backbone {backbone!r}. "
                f"Trained backbones: {sorted(self.WEIGHTS)}. Fit one (LISA: python -m "
                f"lisa.fit_mln <backbone>; GTSRB: the same procedure with the label, "
                f"colour and shape heads) and add the weights to "
                f"TrafficSignMLN.WEIGHTS. Do NOT fall back to another "
                f"backbone's weights -- they are fit to that backbone's error statistics."
            )
        if dataset not in ["gtsrb", "lisa"]:
            raise ValueError(f"Unknown dataset: {dataset}. Choose from ['gtsrb', 'lisa']")

        if dataset == "gtsrb":
            constraints = get_gtsrb_constraints()
            domain = [range(43), range(4), range(5)]  # label, color, shape
        else:  # lisa
            constraints = get_lisa_constraints()
            domain = [range(47), range(8)]  # label, shape

        self.mln = MLN(constraints=constraints, domain=domain)

        # Load the trained weights. A missing entry is a hard error, not a
        # fallback: leaving w at its zero initialisation would silently turn every
        # state into an equiprobable one, and substituting another backbone's entry
        # would silently report that backbone's numbers.
        weights = self.WEIGHTS[backbone].get(dataset)
        if weights is None:
            raise ValueError(
                f"No MLN has been trained for backbone {backbone!r} on dataset "
                f"{dataset!r} (TrafficSignMLN.WEIGHTS[{backbone!r}][{dataset!r}] is "
                f"missing). Fit one (LISA: python -m lisa.fit_mln <backbone>; "
                f"GTSRB: the same procedure with the label, colour and shape heads) "
                f"and add it. Do NOT substitute "
                f"another backbone's weights."
            )
        if isinstance(weights, (list, tuple)):
            weights = torch.tensor(weights, dtype=torch.double)
        self.mln.w.data = weights

    def prob(self, x):
        """
        Compute probability of states.

        Args:
            x: tensor of shape [batch_size, num_attributes] where attributes are
               [label, color, shape] for GTSRB or [label, shape] for LISA

        Returns:
            tensor of shape [batch_size] with probabilities
        """
        return self.mln.prob(x)
