"""Exact minimum set cover solver for batches of small instances (stdlib only).

Reads the batch file from $MAKEFUN_INPUT_DIR (default /input), solves every
instance with rarity-ordered bitmask preprocessing, packing lower bound,
greedy + beam upper bound, and packed-gain iterative-deepening DFS, and
writes one integer per instance to $MAKEFUN_OUTPUT_DIR/<id>.out.
"""
import os

POW2 = tuple(1 << i for i in range(65))


def parse_masks(data):
    nums = list(map(int, data.split()))
    pows = POW2
    pos = 0
    t = nums[pos]
    pos += 1
    out = []
    for _ in range(t):
        u = nums[pos]
        m = nums[pos + 1]
        pos += 2
        masks = []
        union = 0
        for _ in range(m):
            k = nums[pos]
            pos += 1
            mm = 0
            end = pos + k
            while pos < end:
                mm |= pows[nums[pos]]
                pos += 1
            if mm:
                masks.append(mm)
                union |= mm
        out.append((u, masks, union))
    return out


def solve_instance(u, masks, union):
    pows = POW2
    full0 = pows[u] - 1
    if union != full0:
        return -1

    nc = int.bit_count
    masks.sort(key=nc, reverse=True)
    kept = []
    for mm in masks:
        for k in kept:
            if (mm & ~k) == 0:
                break
        else:
            kept.append(mm)
    if kept[0] == full0:
        return 1

    m = u
    deg = [0] * u
    for mm in kept:
        x = mm
        while x:
            b = x & -x
            deg[b.bit_length() - 1] += 1
            x ^= b

    elems = list(range(u))
    elems.sort(key=deg.__getitem__)
    npow = [0] * u
    w_orig = [0.0] * u
    for ni, e in enumerate(elems):
        npow[e] = pows[ni]
        w_orig[e] = 1.0 / deg[e]

    nkept = []
    mmap = {}
    for mm in kept:
        nm = 0
        s = 0.0
        x = mm
        while x:
            b = x & -x
            idx = b.bit_length() - 1
            nm |= npow[idx]
            s += w_orig[idx]
            x ^= b
        nkept.append(nm)
        mmap[nm] = s
    kept = nkept
    kept.sort(key=mmap.__getitem__, reverse=True)

    full = pows[m] - 1
    n = len(kept)
    ms = max(nc(mm) for mm in kept)

    inc = [[] for _ in range(m)]
    for i in range(n):
        mm = kept[i]
        while mm:
            b = mm & -mm
            inc[b.bit_length() - 1].append(i)
            mm ^= b
    cands = tuple(tuple(inc[j]) for j in range(m))
    cbits = tuple(sum(pows[i] for i in inc[j]) for j in range(m))
    sizes = [nc(mm) for mm in kept]
    nms = [full ^ mm for mm in kept]

    # Root packing lower bound
    used = 0
    lb = 0
    for j in range(m):
        cb = cbits[j]
        if not (cb & used):
            used |= cb
            lb += 1
    sb = (m + ms - 1) // ms
    if sb > lb:
        lb = sb

    # Greedy upper bound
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
        rem &= nms[bi]
        ub += 1

    if lb >= ub:
        return ub

    # Beam search incumbent (width 48) before building DFS tables
    beam_w = 48
    states = set()
    for i in cands[0]:
        nr = nms[i]
        if not nr:
            return 1
        states.add(nr)
    beam = sorted(states, key=nc)[:beam_w]
    last_step = ub - 1
    for step in range(2, ub):
        if step == last_step:
            done = False
            for rem_s in beam:
                j = (rem_s & -rem_s).bit_length() - 1
                for i in cands[j]:
                    if not (rem_s & nms[i]):
                        ub = step
                        done = True
                        break
                if done:
                    break
            break
        nxt = set()
        done = False
        for rem_s in beam:
            j = (rem_s & -rem_s).bit_length() - 1
            for i in cands[j]:
                nr = rem_s & nms[i]
                if not nr:
                    ub = step
                    done = True
                    break
                nxt.add(nr)
            if done:
                break
        if done or not nxt:
            break
        if len(nxt) > beam_w:
            beam = sorted(nxt, key=nc)[:beam_w]
        else:
            beam = sorted(nxt)

    if lb >= ub:
        return ub

    # Packed per-candidate remaining-gain integer (one byte per candidate)
    G0 = 0
    for i in range(n):
        G0 |= sizes[i] << (8 * i)

    if ub > 3:
        pe = []
        for j in range(m):
            s = 0
            for i in cands[j]:
                s |= 1 << (8 * i)
            pe.append(s)
        chunks = []
        for base in range(0, m, 6):
            lim = min(6, m - base)
            tbl = [0] * (1 << lim)
            for v in range(1, 1 << lim):
                lsb = v & -v
                tbl[v] = tbl[v ^ lsb] + pe[base + lsb.bit_length() - 1]
            chunks.append(tuple(tbl))
        while len(chunks) < 7:
            chunks.append((0,))
        t0, t1, t2, t3, t4, t5, t6 = chunks
    else:
        t0 = t1 = t2 = t3 = t4 = t5 = t6 = (0,)

    cmasks = tuple(tuple(kept[i] for i in cands[j]) for j in range(m))
    fail = {}
    fail_get = fail.get
    n_l = n
    cands_l = cands
    cmasks_l = cmasks
    kept_l = kept
    nms_l = nms

    def dfs(rem, budget, G, hi):
        fk = fail_get(rem, 0)
        if fk >= budget:
            return False
        nrem = rem.bit_count()
        if nrem > budget * hi:
            return False
        j = (rem & -rem).bit_length() - 1
        jc = cands_l[j]
        bs = G.to_bytes(n_l, "little")

        # Top-k bound with monotonic hi and early cutoff
        kk = budget
        sk = 0
        vk = 0
        new_hi = 0
        for v in range(hi, 0, -1):
            if sk + v * kk < nrem:
                fail[rem] = budget
                return False
            c = bs.count(v)
            if c:
                if not new_hi:
                    new_hi = v
                if c >= kk:
                    sk += v * kk
                    vk = v
                    break
                sk += v * c
                kk -= c
        else:
            if sk < nrem:
                fail[rem] = budget
                return False

        if sk - vk < nrem:
            maxg = 0
            for i in jc:
                g = bs[i]
                if g > maxg:
                    maxg = g
            if sk - vk + (maxg if maxg < vk else vk) < nrem:
                fail[rem] = budget
                return False

        need = nrem - (budget - 1) * new_hi
        if budget == 2:
            for i in jc:
                g = bs[i]
                if g < need:
                    continue
                if g == nrem:
                    return True
                nr = rem & nms_l[i]
                j2 = (nr & -nr).bit_length() - 1
                for mm2 in cmasks_l[j2]:
                    if (mm2 & nr) == nr:
                        return True
            fail[rem] = 2
            return False

        b1 = budget - 1
        if need <= 1:
            rs = []
            for i in jc:
                g = bs[i]
                if g == nrem:
                    return True
                r = kept_l[i] & rem
                dom = False
                for rr in rs:
                    if (r & ~rr) == 0:
                        dom = True
                        break
                if not dom:
                    rs.append(r)
            for r in rs:
                nr = rem ^ r
                if not nr:
                    return True
                sub = (t0[r & 63] + t1[(r >> 6) & 63] + t2[(r >> 12) & 63] +
                       t3[(r >> 18) & 63] + t4[(r >> 24) & 63] +
                       t5[(r >> 30) & 63] + t6[r >> 36])
                if dfs(nr, b1, G - sub, new_hi):
                    return True
        else:
            for i in jc:
                g = bs[i]
                if g < need:
                    continue
                if g == nrem:
                    return True
                r = kept_l[i] & rem
                nr = rem ^ r
                sub = (t0[r & 63] + t1[(r >> 6) & 63] + t2[(r >> 12) & 63] +
                       t3[(r >> 18) & 63] + t4[(r >> 24) & 63] +
                       t5[(r >> 30) & 63] + t6[r >> 36])
                if dfs(nr, b1, G - sub, new_hi):
                    return True
        fail[rem] = budget
        return False

    for budget in range(lb, ub):
        if dfs(full, budget, G0, ms):
            return budget
    return ub


def solve_batch(data):
    return [solve_instance(u, masks, union) for u, masks, union in parse_masks(data)]


def main():
    ind = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outd = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(ind)[0]
    with open(os.path.join(ind, name), "rb") as f:
        data = f.read()
    ans = solve_batch(data)
    stem = name.rsplit(".", 1)[0]
    with open(os.path.join(outd, stem + ".out"), "w", encoding="ascii", newline="\n") as f:
        f.write("\n".join(map(str, ans)))
        f.write("\n")


if __name__ == "__main__":
    main()
