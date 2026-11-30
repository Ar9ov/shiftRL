from pathlib import Path

from shiftsafe.ccac_reference_compat import (
    load_reference_ccac,
)


def test_pinned_ccac_reference_loads():

    ref = Path(
        "references/shiftsafe_v1/CCAC/OSRL"
    )

    CCAC = load_reference_ccac(ref)

    assert CCAC.__name__ == "CCAC"


def test_pinned_ccac_can_construct():

    ref = Path(
        "references/shiftsafe_v1/CCAC/OSRL"
    )

    CCAC = load_reference_ccac(ref)

    import numpy as np

    state_min = np.zeros(
        10,
        dtype=np.float32,
    )

    state_max = np.ones(
        10,
        dtype=np.float32,
    )

    model = CCAC(
        state_dim=10,
        action_dim=6,
        max_action=1.0,

        state_min=state_min,
        state_max=state_max,

        a_hidden_sizes=[32, 32],
        c_hidden_sizes=[32, 32],

        vae_hidden_sizes=32,
        vae_latent_sizes=8,

        cost_conditioned=True,

        gamma=0.99,
        tau=0.005,
        beta=0.5,

        num_q=2,
        num_qc=2,

        ood_threshold=0.5,
        max_lag=5.0,

        episode_len=288,

        device="cpu",
    )

    assert model.state_dim == 10
    assert model.action_dim == 6
    assert model.episode_len == 288
