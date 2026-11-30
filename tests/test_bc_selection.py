from shiftsafe.bc_selection import make_stratified_episode_split


def test_stratified_episode_split_is_deterministic_and_disjoint():
    rows = []
    ep = 0
    for behavior in ["a", "b"]:
        for day in [5, 20, 100, 130, 200, 230, 300, 330]:
            rows.append({
                "episode_id": str(ep),
                "day_seed": str(day),
                "behavior": behavior,
            })
            ep += 1

    a = make_stratified_episode_split(rows, validation_fraction=0.25, seed=7)
    b = make_stratified_episode_split(rows, validation_fraction=0.25, seed=7)

    assert a == b
    assert set(a.train_episode_ids).isdisjoint(a.validation_episode_ids)
    assert (
        set(a.train_episode_ids) | set(a.validation_episode_ids)
        == set(range(len(rows)))
    )
    assert len(a.validation_episode_ids) > 0
