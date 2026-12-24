"""Exact minimum set cover for batches of small instances (stdlib only).

Reads the batch file from $MAKEFUN_INPUT_DIR (default /input), solves every
instance with iterative-deepening bitmask DFS over the remaining uncovered
elements, and writes one integer per instance to $MAKEFUN_OUTPUT_DIR/<id>.out.
"""
import os
import sys


def reduce_masks(masks, active):
    ms = []
    for m in masks:
        m &= active
        if m:
            ms.append(m)
    ms.sort(key=int.bit_count, reverse=True)
    kept = []
    for m in ms:
        dom = False
        for k in kept:
            if m & ~k == 0:
                dom = True
                break
        if not dom:
            kept.append(m)
    return kept


def solve_instance(u, subs):
    full0 = (1 << u) - 1
    masks = []
    union = 0
    for s in subs:
        mm = 0
        for e in s:
            mm |= 1 << e
        if mm:
            masks.append(mm)
            union |= mm
    if union != full0:
        return -1
    masks = reduce_masks(masks, full0)
    if masks[0] == full0:
        return 1

    kept = masks
    m = u
    # degrees, then relabel elements so bit index = ascending-degree rank
    deg = [0] * u
    for mm in kept:
        x = mm
        while x:
            b = x & -x
            deg[b.bit_length() - 1] += 1
            x ^= b
    elems = list(range(u))
    elems.sort(key=lambda e: deg[e])
    newpos = [0] * u
    for newi, e in enumerate(elems):
        newpos[e] = newi
    nkept = []
    for mm in kept:
        nm = 0
        x = mm
        while x:
            b = x & -x
            nm |= 1 << newpos[b.bit_length() - 1]
            x ^= b
        nkept.append(nm)
    kept = nkept
    full = (1 << m) - 1
    n = len(kept)
    nc = int.bit_count
    ms = nc(kept[0])
    dnew = [deg[e] for e in elems]

    # static candidate order: rarity-weighted element weight (inverse degree)
    w = [1.0 / d for d in dnew]
    mmap = {}
    for mm in kept:
        s = 0.0
        x = mm
        while x:
            b = x & -x
            s += w[b.bit_length() - 1]
            x ^= b
        mmap[mm] = s
    kept.sort(key=mmap.__getitem__, reverse=True)

    inc = [[] for _ in range(m)]
    for i in range(n):
        mm = kept[i]
        while mm:
            b = mm & -mm
            inc[b.bit_length() - 1].append(i)
            mm ^= b
    cands = tuple(tuple(kept[i] for i in inc[j]) for j in range(m))
    cinv = tuple(tuple(full ^ kept[i] for i in inc[j]) for j in range(m))
    pairs = tuple(tuple((kept[i], full ^ kept[i]) for i in inc[j]) for j in range(m))
    cbits = tuple(sum(1 << i for i in inc[j]) for j in range(m))

    # packing lower bound: greedy independent set of pairwise incompatible elements
    used = 0
    lb = 0
    x = full
    while x:
        b = x & -x
        cb = cbits[b.bit_length() - 1]
        if not (cb & used):
            used |= cb
            lb += 1
        x ^= b
    sb = (m + ms - 1) // ms
    if sb > lb:
        lb = sb

    # greedy upper bound
    rem = full
    ub = 0
    while rem:
        best = 0
        bi = 0
        for i in range(n):
            g = nc(kept[i] & rem)
            if g > best:
                best = g
                bi = i
        rem &= full ^ kept[bi]
        ub += 1
    if lb >= ub:
        return ub

    fail = {}
    fail_get = fail.get
    nodes = 0
    full_l = full
    kept_l = kept
    cands_l = cands
    cinv_l = cinv
    pairs_l = pairs
    ms_l = ms

    def dfs(rem, cap):
        nonlocal nodes
        nodes += 1
        fk = fail_get(rem, 0)
        if fk >= cap:
            return False
        nrem = rem.bit_count()
        if nrem > cap:
            return False
        j = (rem & -rem).bit_length() - 1
        if cap == ms_l:
            for mm in cands_l[j]:
                if (mm & rem) == rem:
                    return True
            fail[rem] = ms_l
            return False
        need = nrem - cap + ms_l
        cap2 = cap - ms_l
        if need > 1:
            for mm, nm in pairs_l[j]:
                if (mm & rem).bit_count() >= need:
                    nr = rem & nm
                    if not nr or dfs(nr, cap2):
                        return True
        else:
            rs = []
            for mm, nm in pairs_l[j]:
                r = mm & rem
                dom = False
                for rr in rs:
                    if r & ~rr == 0:
                        dom = True
                        break
                if not dom:
                    rs.append(r)
            for r in rs:
                nr = rem & ~r
                if not nr or dfs(nr, cap2):
                    return True
        fail[rem] = cap
        return False

    cap = lb * ms
    cap_end = ub * ms
    while cap < cap_end:
        if dfs(full, cap):
            return cap // ms
        cap += ms
    return ub


def parse(data):
    nums = list(map(int, data.split()))
    pos = 0
    t = nums[pos]
    pos += 1
    out = []
    for _ in range(t):
        u = nums[pos]
        m = nums[pos + 1]
        pos += 2
        subs = []
        for _ in range(m):
            k = nums[pos]
            pos += 1
            subs.append(nums[pos:pos + k])
            pos += k
        out.append(solve_instance(u, subs))
    return out


def main():
    ind = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outd = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(ind)[0]
    with open(os.path.join(ind, name), "rb") as f:
        data = f.read()
    ans = parse(data)
    stem = name.rsplit(".", 1)[0]
    with open(os.path.join(outd, stem + ".out"), "w", encoding="ascii", newline="\n") as f:
        f.write("\n".join(map(str, ans)))
        f.write("\n")


if __name__ == "__main__":
    main()
