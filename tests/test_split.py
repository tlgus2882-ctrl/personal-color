import random
from fp.split import split_images


def fake_map(n_people=3000, seed=0):
    # 사진 7000장 이상이 필요해서 사람 수를 600이 아니라 3000으로 함 (사람당 1~5장, 평균 ~9000장)
    rng = random.Random(seed)
    m, idx = {}, 0
    for p in range(n_people):
        for _ in range(rng.randint(1, 5)):
            m[idx] = p
            idx += 1
    return m


def test_split_sizes():
    m = fake_map()
    s = split_images(m)
    assert [len(s[k]) for k in ("train", "val", "test")] == [5000, 1000, 1000]
    all_ids = s["train"] + s["val"] + s["test"]
    assert len(set(all_ids)) == 7000


def test_split_no_identity_overlap():
    m = fake_map()
    s = split_images(m)
    persons = [{m[i] for i in s[k]} for k in ("train", "val", "test")]
    assert not (persons[0] & persons[1]) and not (persons[0] & persons[2]) and not (persons[1] & persons[2])


def test_split_deterministic():
    m = fake_map()
    assert split_images(m, seed=1) == split_images(m, seed=1)
