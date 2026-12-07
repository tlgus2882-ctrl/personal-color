import random
from collections import defaultdict

from fp.constants import SEED


def split_images(idx_to_person, n=(5000, 1000, 1000), seed=SEED):
    """사람 단위로 train/val/test 분할. 목표 장수를 넘는 초과 사진은 버린다."""
    by_person = defaultdict(list)
    for idx in sorted(idx_to_person):
        by_person[idx_to_person[idx]].append(idx)
    people = sorted(by_person)
    random.Random(seed).shuffle(people)

    names = ["train", "val", "test"]
    out = {k: [] for k in names}
    s = 0  # 현재 채우는 split 번호
    for p in people:
        if s == 3:
            break
        room = n[s] - len(out[names[s]])
        out[names[s]] += by_person[p][:room]
        if len(by_person[p]) >= room:  # 목표 도달 -> 다음 split
            s += 1
    return out


def load_identity_map(mapping_txt, identity_txt):
    """HQ 번호 -> person id. mapping: 'idx orig_idx orig_file'(헤더 1줄), identity: '<file> <id>'"""
    file_to_person = {}
    with open(identity_txt) as f:
        for line in f:
            if line.strip():
                name, pid = line.split()
                file_to_person[name] = int(pid)
    result = {}
    with open(mapping_txt) as f:
        next(f)
        for line in f:
            if line.strip():
                idx, _, name = line.split()
                result[int(idx)] = file_to_person[name]
    return result
