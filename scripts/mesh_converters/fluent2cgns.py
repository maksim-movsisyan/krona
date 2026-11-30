#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fluent2cgns.py - converter for Ansys Fluent meshes (ASCII .msh / .msh.gz) to CGNS (HDF5).

Dependencies: numpy, h5py   (pip install numpy h5py)

Usage:
    python fluent2cgns.py mesh.msh                    # -> mesh.cgns
    python fluent2cgns.py mesh.msh -o out.cgns --mode standard
    python fluent2cgns.py mesh.msh --mode ngon        # arbitrary polyhedra

Modes (--mode):
    auto      (default) standard elements if all cells are tet/pyr/prism/hex
              (2D: tri/quad), otherwise NGON_n + NFACE_n
    standard  TETRA_4 / PYRA_5 / PENTA_6 / HEXA_8 (2D: TRI_3 / QUAD_4); boundary faces
              are written as TRI_3 / QUAD_4 (2D: BAR_2)
    ngon      all faces as NGON_n, cells as NFACE_n (lossless, any polyhedra)

Fluent boundary zones -> BC_t + Family_t (zone names are kept), cell zones -> Elements_t sections.
Only the ASCII Fluent format is supported (in Fluent: File > Write > Mesh, without "Write Binary Files").
"""
import argparse
import gzip
import os
import re
import sys
import time

import numpy as np
import h5py

ET = dict(BAR_2=3, TRI_3=5, QUAD_4=7, TETRA_4=10, PYRA_5=12, PENTA_6=14,
          HEXA_8=17, NGON_n=22, NFACE_n=23)

FLUENT_BC = {2: 'interior', 3: 'wall', 4: 'pressure-inlet', 5: 'pressure-outlet',
             7: 'symmetry', 8: 'periodic-shadow', 9: 'pressure-far-field',
             10: 'velocity-inlet', 12: 'periodic', 14: 'fan', 20: 'mass-flow-inlet',
             24: 'interface', 36: 'outflow'}


BANNER = r'''
 _  __ ____   ___  _   _    _
| |/ /|  _ \ / _ \| \ | |  / \
| ' / | |_) | | | |  \| | / _ \
| . \ |  _ <| |_| | |\  |/ ___ \
|_|\_\|_| \_\\___/|_| \_/_/   \_\

 KRONA  |  Fluent .msh -> CGNS converter
'''


def log(*a):
    print(*a, file=sys.stderr, flush=True)


# =====================================================================
#  Fluent ASCII reader
# =====================================================================
class Mesh:
    pass


def read_fluent(path):
    op = gzip.open if path.lower().endswith('.gz') else open
    with op(path, 'rb') as f:
        data = f.read()
    if re.search(rb'\(\s*[23]0(?:10|12|13|18)\s*\(', data):
        raise SystemExit('File is in Fluent binary format - not supported. Save the mesh '
                         'as ASCII (File > Write > Mesh, uncheck "Write Binary Files").')

    arr = np.frombuffer(data, dtype=np.uint8)
    q = np.flatnonzero(arr == 34)  # quotes - ignore parentheses inside strings
    p = np.flatnonzero((arr == 40) | (arr == 41))
    if q.size:
        p = p[(np.searchsorted(q, p) & 1) == 0]

    # top-level sections "( idx (header) (body) )"
    sections, depth, kids, start, ks = [], 0, [], 0, 0
    for pos in p.tolist():
        if data[pos] == 40:
            depth += 1
            if depth == 1:
                start, kids = pos, []
            elif depth == 2:
                ks = pos
        else:
            if depth == 2:
                kids.append((ks, pos))
            depth -= 1
            if depth == 0:
                sections.append((start, pos, kids))
            elif depth < 0:
                depth = 0

    dim = None
    node_chunks, fzones, czones, names = [], [], [], {}
    n_nodes_decl = 0

    for start, end, kids in sections:
        first_end = kids[0][0] if kids else end
        head = data[start + 1:first_end].decode('latin1').split()
        if not head:
            continue
        try:
            idx = int(head[0])
        except ValueError:
            continue
        hdr = data[kids[0][0] + 1:kids[0][1]].decode('latin1').split() if kids else head[1:]
        body = data[kids[1][0] + 1:kids[1][1]] if len(kids) > 1 else b''

        if idx == 2 and not kids and len(head) > 1:
            dim = int(head[1])
        elif idx == 10:
            h = [int(x, 16) for x in hdr]
            zone, first, last = h[0], h[1], h[2]
            nd = h[4] if len(h) > 4 and h[4] in (2, 3) else (dim or 3)
            if zone == 0:
                n_nodes_decl = last
                if len(h) > 4 and h[4] in (2, 3):
                    dim = dim or h[4]
                continue
            a = np.array(body.decode('latin1').split(), dtype=np.float64).reshape(-1, nd)
            node_chunks.append((first, last, a))
            dim = dim or nd
        elif idx == 13:
            h = [int(x, 16) for x in hdr]
            if h[0] == 0:
                continue
            zone, first, last, bct, ft = h[0], h[1], h[2], h[3], h[4]
            vals = np.array([int(t, 16) for t in body.split()], dtype=np.int64)
            if ft in (2, 3, 4):
                a = vals.reshape(-1, ft + 2)
                cnt = np.full(len(a), ft, dtype=np.int64)
                nodes, c0, c1 = a[:, :ft].ravel(), a[:, ft], a[:, ft + 1]
            else:  # mixed / polygonal: "n n1..nn c0 c1"
                vl, i, n = vals.tolist(), 0, len(vals)
                cl, c0l, c1l, nl = [], [], [], []
                while i < n:
                    k = vl[i]
                    nl.extend(vl[i + 1:i + 1 + k])
                    c0l.append(vl[i + 1 + k])
                    c1l.append(vl[i + 2 + k])
                    cl.append(k)
                    i += k + 3
                cnt, nodes = np.array(cl, np.int64), np.array(nl, np.int64)
                c0, c1 = np.array(c0l, np.int64), np.array(c1l, np.int64)
            if len(cnt) != last - first + 1:
                raise SystemExit(f'Face zone {zone}: read {len(cnt)} faces, expected {last - first + 1}')
            fzones.append(dict(id=zone, first=first, last=last, bct=bct,
                               cnt=cnt, nodes=nodes, c0=c0, c1=c1))
        elif idx == 12:
            h = [int(x, 16) for x in hdr]
            if h[0] == 0:
                continue
            czones.append(dict(id=h[0], first=h[1], last=h[2]))
        elif idx in (39, 45) and len(hdr) >= 3:
            try:
                names[int(hdr[0])] = (hdr[1], hdr[2])
            except ValueError:
                pass

    if not node_chunks or not fzones:
        raise SystemExit('No node/face sections found - is this really a Fluent ASCII .msh?')

    M = Mesh()
    M.dim = dim or 3
    N = max(max(l for _, l, _ in node_chunks), n_nodes_decl)
    M.coords = np.zeros((N, M.dim))
    for first, last, a in node_chunks:
        M.coords[first - 1:last] = a[:, :M.dim]

    fzones.sort(key=lambda z: z['first'])
    exp = 1
    for z in fzones:
        if z['first'] != exp:
            raise SystemExit('Face numbering across zones is not contiguous - not supported')
        exp = z['last'] + 1
    M.fzones = fzones
    M.cnt = np.concatenate([z['cnt'] for z in fzones])
    M.nodes = np.concatenate([z['nodes'] for z in fzones])
    M.c0 = np.concatenate([z['c0'] for z in fzones])
    M.c1 = np.concatenate([z['c1'] for z in fzones])
    M.off = np.concatenate([[0], np.cumsum(M.cnt)])
    M.nfaces = len(M.cnt)
    czones.sort(key=lambda z: z['first'])
    M.czones = czones
    M.ncells = max(int(M.c0.max()), int(M.c1.max()),
                   max([z['last'] for z in czones], default=0))
    if not czones:
        M.czones = [dict(id=1, first=1, last=M.ncells)]
    M.names = names
    return M


def zone_type(M, z):
    if z['id'] in M.names:
        return M.names[z['id']][0].lower()
    return FLUENT_BC.get(z['bct'], f"type{z['bct']}")


def zone_name(M, z):
    if z['id'] in M.names:
        return M.names[z['id']][1]
    return f"{zone_type(M, z)}_{z['id']}"


def bc_cgns(zt):
    if zt == 'wall':
        return 'BCWall'
    if zt in ('velocity-inlet', 'mass-flow-inlet', 'pressure-inlet', 'inlet-vent', 'intake-fan'):
        return 'BCInflow'
    if zt in ('pressure-outlet', 'outflow', 'outlet-vent', 'exhaust-fan'):
        return 'BCOutflow'
    if 'symmetry' in zt:
        return 'BCSymmetryPlane'
    if 'far-field' in zt:
        return 'BCFarfield'
    return 'FamilySpecified'


# =====================================================================
#  Geometry / topology
# =====================================================================
def face_geometry(M):
    F = M.nfaces
    fc, nr = np.zeros((F, 3)), np.zeros((F, 3))
    for nn in np.unique(M.cnt):
        idx = np.flatnonzero(M.cnt == nn)
        ids = M.nodes[M.off[idx][:, None] + np.arange(nn)] - 1
        P = M.coords[ids]
        fc[idx] = P.mean(axis=1)
        nr[idx] = 0.5 * np.cross(P, np.roll(P, -1, axis=1)).sum(axis=1)
    return fc, nr


def detect_flip(M):
    """True if the face node order gives a normal pointing INTO cell c0."""
    fc, nr = face_geometry(M)
    C = M.ncells
    cc, n = np.zeros((C + 1, 3)), np.zeros(C + 1)
    for c in (M.c0, M.c1):
        m = c > 0
        for k in range(3):
            cc[:, k] += np.bincount(c[m], weights=fc[m, k], minlength=C + 1)
        n += np.bincount(c[m], minlength=C + 1)
    cc[1:] /= np.maximum(n[1:], 1)[:, None]
    m = M.c0 > 0
    s = np.einsum('ij,ij->i', nr[m], fc[m] - cc[M.c0[m]])
    return bool((s < 0).sum() > (s > 0).sum())


def cell_entries(M, flip):
    """(cell, face, whether to reverse nodes so the normal points outward) pairs, grouped by cell."""
    m0, m1 = M.c0 > 0, M.c1 > 0
    e_cell = np.concatenate([M.c0[m0], M.c1[m1]])
    e_face = np.concatenate([np.flatnonzero(m0), np.flatnonzero(m1)])
    e_rev = np.concatenate([np.full(m0.sum(), flip), np.full(m1.sum(), not flip)])
    o = np.argsort(e_cell, kind='stable')
    e_cell, e_face, e_rev = e_cell[o], e_face[o], e_rev[o]
    coff = np.concatenate([[0], np.cumsum(np.bincount(e_cell, minlength=M.ncells + 1)[1:])])
    return e_cell, e_face, e_rev, coff


# ---- building standard elements (CGNS node order) ----
def _nb_map(bottom, top, fs):
    bs, ts, nb = set(bottom), set(top), {}
    for q in fs:
        n = len(q)
        for i in range(n):
            u, v = q[i], q[(i + 1) % n]
            if u in bs and v in ts:
                nb[u] = v
            elif v in bs and u in ts:
                nb[v] = u
    return [nb[n] for n in bottom]


def b_tet(fs):
    a, b, c = fs[0]
    apex = next(n for n in fs[1] if n not in (a, b, c))
    return [a, c, b, apex]


def b_pyr(fs):
    base = next(f for f in fs if len(f) == 4)
    a, b, c, d = base
    apex = next(n for f in fs if len(f) == 3 for n in f if n not in base)
    return [a, d, c, b, apex]


def b_prism(fs):
    tris = [f for f in fs if len(f) == 3]
    a, b, c = tris[0]
    bottom = [a, c, b]
    return bottom + _nb_map(bottom, tris[1], fs)


def b_hex(fs):
    a, b, c, d = fs[0]
    bs = set(fs[0])
    top = next(f for f in fs if bs.isdisjoint(f))
    bottom = [a, d, c, b]
    return bottom + _nb_map(bottom, top, fs)


BUILD3 = {0: ('TETRA_4', b_tet), 1: ('PYRA_5', b_pyr), 2: ('PENTA_6', b_prism), 3: ('HEXA_8', b_hex)}


def classify3(M, e_cell, e_face):
    C = M.ncells
    nf = np.bincount(e_cell, minlength=C + 1)[1:]
    ec = M.cnt[e_face]
    nt = np.bincount(e_cell[ec == 3], minlength=C + 1)[1:]
    nq = np.bincount(e_cell[ec == 4], minlength=C + 1)[1:]
    kind = np.full(C, -1, dtype=np.int8)
    kind[(nf == 4) & (nt == 4)] = 0
    kind[(nf == 5) & (nt == 4) & (nq == 1)] = 1
    kind[(nf == 5) & (nt == 2) & (nq == 3)] = 2
    kind[(nf == 6) & (nq == 6)] = 3
    return kind


def uniq(used, name):
    name = name.replace('/', '_')[:32]
    base, i = name, 1
    while name in used:
        suf = f'_{i}'
        name = base[:32 - len(suf)] + suf
        i += 1
    used.add(name)
    return name


def standard_cells_3d(M, flip, e_cell, e_face, e_rev, coff, kind, used):
    nodes_l, off_l = M.nodes.tolist(), M.off.tolist()
    ef, er, cf = e_face.tolist(), e_rev.tolist(), coff.tolist()
    kl = kind.tolist()
    secs, ptr = [], 1
    for z in M.czones:
        groups = {}
        for c in range(z['first'] - 1, z['last']):
            fs = []
            for i in range(cf[c], cf[c + 1]):
                f = ef[i]
                seg = nodes_l[off_l[f]:off_l[f + 1]]
                fs.append(seg[::-1] if er[i] else seg)
            groups.setdefault(kl[c], []).extend(BUILD3[kl[c]][1](fs))
        zn = M.names.get(z['id'], ('', f"cells_{z['id']}"))[1]
        for k in sorted(groups):
            etn = BUILD3[k][0]
            conn = np.array(groups[k], dtype=np.int64)
            nper = {'TETRA_4': 4, 'PYRA_5': 5, 'PENTA_6': 6, 'HEXA_8': 8}[etn]
            n = len(conn) // nper
            nm = uniq(used, zn if len(groups) == 1 else f'{zn}_{etn}')
            secs.append(dict(name=nm, etype=ET[etn], start=ptr, end=ptr + n - 1, conn=conn))
            ptr += n
    return secs, ptr


def standard_cells_2d(M, used):
    e_cell, e_face, _, coff = cell_entries(M, False)
    nodes_l, off_l = M.nodes.tolist(), M.off.tolist()
    ef, cf = e_face.tolist(), coff.tolist()
    X, Y = M.coords[:, 0].tolist(), M.coords[:, 1].tolist()
    secs, ptr = [], 1
    for z in M.czones:
        groups = {}
        for c in range(z['first'] - 1, z['last']):
            es = [(nodes_l[off_l[f]], nodes_l[off_l[f] + 1]) for f in ef[cf[c]:cf[c + 1]]]
            adj = {}
            for a, b in es:
                adj.setdefault(a, []).append(b)
                adj.setdefault(b, []).append(a)
            prev, cur, poly = None, es[0][0], []
            for _ in range(len(es)):
                poly.append(cur)
                nx = adj[cur][0] if adj[cur][0] != prev else adj[cur][1]
                prev, cur = cur, nx
            area = sum(X[poly[i] - 1] * Y[poly[(i + 1) % len(poly)] - 1] -
                       X[poly[(i + 1) % len(poly)] - 1] * Y[poly[i] - 1] for i in range(len(poly)))
            if area < 0:
                poly.reverse()
            groups.setdefault(len(poly), []).extend(poly)
        zn = M.names.get(z['id'], ('', f"cells_{z['id']}"))[1]
        for k in sorted(groups):
            if k not in (3, 4):
                raise SystemExit('2D: only tri/quad cells are supported')
            etn = 'TRI_3' if k == 3 else 'QUAD_4'
            n = len(groups[k]) // k
            nm = uniq(used, zn if len(groups) == 1 else f'{zn}_{etn}')
            secs.append(dict(name=nm, etype=ET[etn], start=ptr, end=ptr + n - 1,
                             conn=np.array(groups[k], dtype=np.int64)))
            ptr += n
    return secs, ptr


def boundary_sections(M, ptr, flip, used):
    secs, bcs, skipped = [], [], 0
    groups = [(2, 'BAR_2')] if M.dim == 2 else [(3, 'TRI_3'), (4, 'QUAD_4')]
    maxnn = groups[-1][0]
    for z in M.fzones:
        zt = zone_type(M, z)
        if zt == 'interior' or z['bct'] == 2:
            continue
        fidx = np.arange(z['first'] - 1, z['last'])
        skipped += int((M.cnt[fidx] > maxnn).sum())
        zn = zone_name(M, z)
        start = ptr
        used_here = [g for g in groups if (M.cnt[fidx] == g[0]).any()]
        for nn, etn in used_here:
            sel = fidx[M.cnt[fidx] == nn]
            ids = M.nodes[M.off[sel][:, None] + np.arange(nn)]
            if M.dim == 3:
                rev = np.where(M.c0[sel] > 0, flip, not flip)
                ids[rev] = ids[rev][:, ::-1]
            nm = uniq(used, zn if len(used_here) == 1 else f'{zn}_{etn}')
            secs.append(dict(name=nm, etype=ET[etn], start=ptr, end=ptr + len(sel) - 1,
                             conn=ids.ravel()))
            ptr += len(sel)
        if ptr > start:
            bcs.append(dict(name=zn, bctype=bc_cgns(zt), start=start, end=ptr - 1))
    if skipped:
        log(f'WARNING: {skipped} polygonal boundary faces (>4 nodes) skipped in standard mode')
    return secs, bcs


# =====================================================================
#  CGNS/HDF5 writer
# =====================================================================
class Writer:
    def __init__(self, path, big):
        self.f = h5py.File(path, 'w')
        self.I = 'I8' if big else 'I4'
        r = self.f
        r.attrs.create('name', b'HDF5 MotherNode', dtype='S33')
        r.attrs.create('label', b'Root Node of HDF5 File', dtype='S33')
        r.attrs.create('type', b'MT', dtype='S3')
        r.create_dataset(' format', data=np.frombuffer(b'IEEE_LITTLE_END'.ljust(32, b'\0'), dtype=np.int8))
        r.create_dataset(' hdf5version',
                         data=np.frombuffer(f'HDF5 Version {h5py.version.hdf5_version}'.encode().ljust(32, b'\0')[:32],
                                            dtype=np.int8))

    def node(self, parent, name, label, ctype='MT', data=None):
        g = parent.create_group(name)
        g.attrs.create('name', name.encode(), dtype='S33')
        g.attrs.create('label', label.encode(), dtype='S33')
        g.attrs.create('type', ctype.encode(), dtype='S3')
        g.attrs.create('flags', np.array([1], dtype=np.int32))
        if data is not None:
            g.create_dataset(' data', data=data)
        return g

    def ints(self, parent, name, label, arr, shape=None):
        dt = '<i8' if self.I == 'I8' else '<i4'
        a = np.asarray(arr, dtype=dt)
        if shape:
            a = a.reshape(shape)
        return self.node(parent, name, label, self.I, a)

    def i4(self, parent, name, label, arr):
        return self.node(parent, name, label, 'I4', np.asarray(arr, dtype='<i4'))

    def string(self, parent, name, label, s):
        return self.node(parent, name, label, 'C1', np.frombuffer(s.encode('ascii', 'replace'), dtype=np.int8).copy())

    def close(self):
        self.f.close()


def write_cgns(path, M, secs, bcs, ncells, args, mode):
    N = len(M.coords)
    total = sum(len(s['conn']) for s in secs)
    big = max(N, total, M.nfaces + ncells) >= 2 ** 31 - 1
    w = Writer(path, big)
    f = w.f
    w.node(f, 'CGNSLibraryVersion', 'CGNSLibraryVersion_t', 'R4', np.array([4.1], dtype='<f4'))
    base = w.i4(f, args.base[:32], 'CGNSBase_t', [M.dim, M.dim])
    zone = w.ints(base, args.zone[:32], 'Zone_t', [N, ncells, 0], shape=(3, 1))
    w.string(zone, 'ZoneType', 'ZoneType_t', 'Unstructured')

    gc = w.node(zone, 'GridCoordinates', 'GridCoordinates_t')
    rt, rn = ('R4', '<f4') if args.single else ('R8', '<f8')
    for k, ax in enumerate('XYZ'[:M.dim]):
        w.node(gc, f'Coordinate{ax}', 'DataArray_t', rt, np.ascontiguousarray(M.coords[:, k] * args.scale, dtype=rn))

    for s in secs:
        e = w.i4(zone, s['name'], 'Elements_t', [s['etype'], 0])
        w.ints(e, 'ElementRange', 'IndexRange_t', [s['start'], s['end']])
        if s.get('offsets') is not None:
            w.ints(e, 'ElementStartOffset', 'DataArray_t', s['offsets'])
        w.ints(e, 'ElementConnectivity', 'DataArray_t', s['conn'])

    if bcs:
        zbc = w.node(zone, 'ZoneBC', 'ZoneBC_t')
        loc = 'FaceCenter' if M.dim == 3 else 'EdgeCenter'
        for b in bcs:
            bn = w.string(zbc, b['name'], 'BC_t', b['bctype'])
            w.ints(bn, 'PointRange', 'IndexRange_t', [b['start'], b['end']], shape=(2, 1))
            w.string(bn, 'GridLocation', 'GridLocation_t', loc)
            w.string(bn, 'FamilyName', 'FamilyName_t', b['name'])
            fam = w.node(base, b['name'], 'Family_t')
            w.string(fam, 'FamilyBC', 'FamilyBC_t', 'UserDefined' if b['bctype'] == 'FamilySpecified' else b['bctype'])
    w.close()


# =====================================================================
def convert(inp, out, args):
    t0 = time.time()
    M = read_fluent(inp)
    log(f'{M.dim}D: nodes {len(M.coords)}, faces {M.nfaces}, cells {M.ncells}, '
        f'face zones {len(M.fzones)}, cell zones {len(M.czones)}  ({time.time() - t0:.1f} s)')

    mode = args.mode
    used, secs, bcs = set(), [], []
    if M.dim == 2:
        if mode == 'ngon':
            log('2D: ngon mode is not used, writing standard')
        secs, ptr = standard_cells_2d(M, used)
        b_secs, bcs = boundary_sections(M, ptr, False, used)
        secs += b_secs
        ncells, mode = M.ncells, 'standard'
    else:
        flip = detect_flip(M)
        log(f'Fluent face orientation: normal points {"into" if flip else "out of"} c0 (handled)')
        ent = cell_entries(M, flip)
        e_cell, e_face, e_rev, coff = ent
        kind = classify3(M, e_cell, e_face)
        if mode in ('auto', 'standard'):
            if (kind < 0).any():
                if mode == 'standard':
                    raise SystemExit(f'{int((kind < 0).sum())} cells are not tet/pyr/prism/hex; '
                                     f'use --mode ngon')
                log(f'Found {int((kind < 0).sum())} polyhedral cells -> ngon mode')
                mode = 'ngon'
            else:
                mode = 'standard'
        if mode == 'standard':
            secs, ptr = standard_cells_3d(M, flip, e_cell, e_face, e_rev, coff, kind, used)
            b_secs, bcs = boundary_sections(M, ptr, flip, used)
            secs += b_secs
            ncells = M.ncells
        else:  # NGON_n + NFACE_n
            F = M.nfaces
            secs.append(dict(name=uniq(used, 'NGON_n'), etype=ET['NGON_n'], start=1, end=F,
                             conn=M.nodes, offsets=M.off))
            sign = np.where(e_rev, -1, 1) * (e_face + 1)
            for z in M.czones:
                a, b = coff[z['first'] - 1], coff[z['last']]
                zn = M.names.get(z['id'], ('', f"cells_{z['id']}"))[1]
                secs.append(dict(name=uniq(used, zn), etype=ET['NFACE_n'], start=F + z['first'],
                                 end=F + z['last'], conn=sign[a:b],
                                 offsets=coff[z['first'] - 1:z['last'] + 1] - a))
            for z in M.fzones:
                zt = zone_type(M, z)
                if zt == 'interior' or z['bct'] == 2:
                    continue
                bcs.append(dict(name=uniq(set(), zone_name(M, z)), bctype=bc_cgns(zt),
                                start=z['first'], end=z['last']))
            ncells = M.ncells
    write_cgns(out, M, secs, bcs, ncells, args, mode)
    log(f'Done: {out}  (mode {mode}, sections {len(secs)}, BC {len(bcs)}, {time.time() - t0:.1f} s)')


def main():
    ap = argparse.ArgumentParser(description='Fluent ASCII .msh -> CGNS (HDF5)')
    ap.add_argument('input')
    ap.add_argument('-o', '--output')
    ap.add_argument('--mode', choices=['auto', 'standard', 'ngon'], default='auto')
    ap.add_argument('--base', default='Base', help='CGNSBase name')
    ap.add_argument('--zone', default='Zone', help='Zone name')
    ap.add_argument('--scale', type=float, default=1.0, help='coordinate multiplier (e.g. 0.001 for mm->m)')
    ap.add_argument('--single', action='store_true', help='write coordinates as float32')
    args = ap.parse_args()
    log(BANNER)
    out = args.output
    if not out:
        stem = re.sub(r'\.gz$', '', args.input, flags=re.I)
        out = os.path.splitext(stem)[0] + '.cgns'
    convert(args.input, out, args)


if __name__ == '__main__':
    main()
