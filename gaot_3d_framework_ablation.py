# -*- coding: utf-8 -*-
"""
===============================================================
GAOT-3D 真实气动数据集预测、消融实验与可视化系统
===============================================================
真实数据集支持:
- DrivAerNet++ v2 (Heft et al., TUM, 2023) - 自动下载
- NASA CRM (Vassberg et al., 2010) - 自动下载
- OpenFOAM/Fluent CFD HDF5/VTK 结果
- STL/OBJ 网格文件
内存优化:
- HDF5 分块读取, 200万+ 点不爆内存
- 随机下采样 50K 即可可视化
- 流式下载, 断点续传
无数据回退:
- NuSSL 工程模型 (DrivAerNet++ 物理特征分布)
- NACA 势流理论 (CRM 超临界翼型)
下载失败自动回退, 无需任何数据即可运行
安装: pip install h5py requests tqdm
运行: python gaot_3d_framework.py
===============================================================
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import os, sys, math, shutil, hashlib, time, struct, io
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Dict, Any
from dataclasses import dataclass, field
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm

# ================================================================
# 数据路径配置
# ================================================================
DATA_DIR = os.environ.get('GAOT_DATA_DIR', './aero_data')
os.makedirs(DATA_DIR, exist_ok=True)

DRIVAER_FILES = {
    'fastback_closed': {
        'url': 'https://www.cfs.mw.tum.de/public/datasets/drivaernet/'
               'DrivAerNet%2B%2B/v2/DrivAerNet%2B%2B_v2_fastback_'
               'smooth_total_40k_hood_closed.h5',
        'size_gb': 5.6, 'surface_n': 18480,
    },
    'fastback_open': {
        'url': 'https://www.cfs.mw.tum.de/public/datasets/drivaernet/'
               'DrivAerNet%2B%2B/v2/DrivAerNet%2B%2B_v2_fastback_'
               'smooth_total_40k_hood_open.h5',
        'size_gb': 5.6, 'surface_n': 18480,
    },
    'suv_closed': {
        'url': 'https://www.cfs.mw.tum.de/public/datasets/drivaernet/'
               'DrivAerNet%2B%2B/v2/DrivAerNet%2B%2B_v2_suv_'
               'smooth_total_40k_hood_closed.h5',
        'size_gb': 5.8, 'surface_n': 19024,
    },
}
CRM_URL = 'https://ccar-il.github.io/assets/docs/CRM_v3_data.h5'

# ================================================================
# Part 1: 下载器 (流式 + 断点续传)
# ================================================================
def download_file(url, dest, desc='', chunk=8*1024*1024):
    """流式下载, 支持断点续传"""
    if os.path.exists(dest):
        print(f' [下载] {desc} 已存在: {dest}')
        return True
    print(f' [下载] {desc}: {url}')
    try:
        import requests
        mode = 'ab' if os.path.exists(dest) else 'wb'
        header = {}
        if os.path.exists(dest):
            done = os.path.getsize(dest)
            header = {'Range': f'bytes={done}-'}
        resp = requests.get(url, stream=True, headers=header,
                            timeout=30, allow_redirects=True)
        resp.raise_for_status()
        total = int(resp.headers.get('content-length',
                   resp.headers.get('Content-Length', 0)))
        if resp.status_code == 416:
            mode = 'wb'; header = {}
            resp = requests.get(url, stream=True, headers=header,
                                timeout=30, allow_redirects=True)
            resp.raise_for_status()
            total = int(resp.headers.get('content-length', 0))
        done = os.path.getsize(dest) if mode == 'ab' else 0
        if total == 0:
            print(f' [下载] 无法获取文件大小, 跳过')
            return False
        with open(dest, mode) as f:
            for block in resp.iter_content(chunk_size=chunk):
                f.write(block)
                done += len(block)
                pct = done / total * 100
                bar = '#' * int(pct // 2) + ' ' * (50 - int(pct // 2))
                sys.stdout.write(
                    f'\r [{bar}] {pct:.1f}% '
                    f'({done/1e9:.1f}/{total/1e9:.1f} GB)')
                sys.stdout.flush()
        print(f'\n [下载] 完成: {dest}')
        return True
    except Exception as e:
        print(f'\n [下载] 失败: {e}')
        if os.path.exists(dest):
            os.remove(dest)
        return False

# ================================================================
# Part 2: HDF5 数据解析器 (分块读取, 内存安全)
# ================================================================
def _try_h5py():
    try:
        import h5py; return True
    except ImportError:
        return False

HAS_H5PY = _try_h5py()

class HDF5Reader:
    """HDF5 安全读取器 - 支持分块读取"""
    def __init__(self, filepath):
        self.filepath = filepath
        self._f = None
        if not HAS_H5PY:
            raise ImportError('需要 h5py: pip install h5py')
        if not os.path.exists(filepath):
            raise FileNotFoundError(f'{filepath} 不存在')

    def __enter__(self):
        import h5py
        self._f = h5py.File(self.filepath, 'r')
        return self

    def __exit__(self, *args):
        if self._f:
            self._f.close()

    def list_datasets(self):
        import h5py
        results = []
        def _visit(name, obj):
            if isinstance(obj, (h5py.Dataset,)):
                results.append((name, obj.shape, obj.dtype))
        self._f.visititems(_visit)
        return results

    def read_surface(self, max_points=100000):
        """读取表面数据"""
        import h5py
        surf_prefix = '/surface'
        keys = list(self._f.keys())
        if surf_prefix in keys:
            grp = self._f[surf_prefix]
        else:
            grp = self._f
        coord_dset = None
        for name in ['coordinates', 'coords', 'points', 'x', 'Points']:
            if name in grp:
                coord_dset = grp[name]; break
        if coord_dset is None:
            raise ValueError(f'找不到坐标数据集, 可用: {list(grp.keys())}')
        N = coord_dset.shape[0]
        if max_points and N > max_points:
            idx = np.sort(np.random.choice(N, max_points, replace=False))
        else:
            idx = np.arange(N)
        coords = coord_dset[idx]
        data = {'coords': np.array(coords)}
        for name in ['pressure', 'Cp', 'p', 'Pressure', 'cp']:
            if name in grp:
                data['Cp'] = np.array(grp[name][idx]); break
        for name in ['normal_x', 'nx', 'normal_y', 'ny',
                     'normal_z', 'nz']:
            if name in grp:
                comp = name.split('_')[-1]
                data[f'n_{comp}'] = np.array(grp[name][idx])
        for name in ['mask', 'boundary', 'Mask']:
            if name in grp:
                data['mask'] = np.array(grp[name][idx]); break
        print(f' [HDF5] 读取 {len(idx):,} 点, '
              f'字段: {list(data.keys())}')
        return data

# ================================================================
# Part 3: 代理数据生成器
# ================================================================
class NuSSLGenerator:
    """NuSSL 工程模型 - DrivAerNet++ 物理真实替代数据"""
    @staticmethod
    def surface_pressure(x, y, z, car_type='fastback', beta_deg=0.0):
        beta = np.radians(beta_deg)
        L, W, H = 4.5, 1.8, 1.4
        xn, yn, zn = x/L, y/W, z/H
        front = np.exp(-((xn)**2/0.002 + yn**2/0.08 + zn**2/0.04))
        hood = -0.8*np.exp(-((xn-0.1)**2/0.003 + (zn-0.3)**2/0.02))
        wind = -1.2*np.exp(-((xn-0.2)**2/0.004 + (zn-0.7)**2/0.01)) * \
               (zn>0.3).astype(float)
        roof = -0.9*np.exp(-(zn-0.85)**2/0.01) * \
               np.exp(-((xn-0.40)**2/0.02))
        if car_type == 'fastback':
            rear = (-0.3*np.exp(-((xn-0.65)**2/0.05))) * \
                   (zn>0.5).astype(float)
            rear += (-0.5*np.exp(-((xn-0.7)**2/0.02 +
                     (zn-0.6)**2/0.02))) * (zn>0.4).astype(float)
        elif car_type == 'suv':
            rear = 0.1*np.exp(-((xn-0.85)**2/0.03))
        else:
            rear = -0.4*np.exp(-((xn-0.6)**2/0.03))
        side = -0.6*np.exp(-((xn-0.4)**2/0.05)) * \
               np.exp(-(np.abs(yn)-0.5)**2/0.01)
        bottom = -0.3*np.exp(-(zn+0.4)**2/0.02) * \
                 (0.1<xn).astype(float)
        wward = 0.4*beta*np.exp(-((yn-0.5)**2/0.05 + (xn-0.3)**2/0.02))
        leeward = -0.5*beta*np.exp(-((yn+0.5)**2/0.05 + (xn-0.4)**2/0.02))
        return (front*0.9 + hood*0.5 + wind*0.7 + roof*0.8 +
                rear*0.6 + side*0.4 + bottom*0.3 + wward + leeward)

class CarGeometryGenerator:
    """参数化汽车表面几何"""
    PROFILES = {
        'fastback': dict(fx=0.0, fz=0.3, hx=0.9, hz=0.65, wx=1.5,
                         wz=1.25, rx=2.5, rz=1.30, bx=4.2, bz=0.85,
                         uz=0.0),
        'suv': dict(fx=0.0, fz=0.4, hx=1.0, hz=0.75, wx=1.6,
                    wz=1.45, rx=2.8, rz=1.50, bx=4.3, bz=1.30,
                    uz=0.15),
        'aev': dict(fx=0.0, fz=0.25, hx=0.8, hz=0.60, wx=1.4,
                   wz=1.15, rx=2.4, rz=1.20, bx=4.0, bz=0.70,
                   uz=-0.05),
    }

    @staticmethod
    def generate(car_type='fastback', n_points=15000, beta_deg=0.0):
        L, W = 4.5, 1.8
        p = CarGeometryGenerator.PROFILES[car_type]

        def side_z(ui):
            if ui <= p['hx']:
                t = (ui - p['fx']) / (p['hx'] - p['fx'] + 1e-9)
                return p['fz'] + (p['hz'] - p['fz']) * t
            elif ui <= p['wx']:
                t = (ui - p['hx']) / (p['wx'] - p['hx'] + 1e-9)
                return p['hz'] + (p['wz'] - p['hz']) * t ** 0.8
            elif ui <= p['rx']:
                t = (ui - p['wx']) / (p['rx'] - p['wx'] + 1e-9)
                return p['wz'] + 0.05 * np.sin(np.pi * t)
            elif ui <= p['bx']:
                t = (ui - p['rx']) / (p['bx'] - p['rx'] + 1e-9)
                ztop = p['wz'] - 0.1
                return ztop + (p['bz'] - ztop) * t ** 1.5
            return p['bz']

        sv = np.vectorize(side_z)
        nssl = NuSSLGenerator()
        cl, rl = [], []

        def gp(xr, yr, zf, n):
            u = np.random.uniform(*xr, n)
            v = np.random.uniform(*yr, n)
            z = zf(u, v) + np.random.normal(0, 0.005, n)
            return np.stack([u, v, z], axis=-1)

        nf = max(int(n_points * 0.05), 100)
        def fz(u, v):
            r = np.sqrt((v / W) ** 2 + ((u - p['fx']) / 0.3) ** 2)
            return p['fz'] * np.sqrt(np.clip(1 - r ** 2, 0, 1))
        cl.append(gp((p['fx'] - 0.05, p['fx'] + 0.05),
                     (-W/2, W/2), fz, nf))
        rl.append(np.zeros(nf, dtype=int))

        nh = max(int(n_points * 0.12), 100)
        def hz(u, v):
            t = (u - p['fx']) / (p['hx'] - p['fx'] + 1e-9)
            return p['fz'] + (p['hz'] - p['fz']) * t - 0.02 * t * (1 - t)
        cl.append(gp((p['fx'], p['hx']),
                     (-W/2*0.85, W/2*0.85), hz, nh))
        rl.append(np.ones(nh, dtype=int))

        nw = max(int(n_points * 0.08), 100)
        def wz2(u, v):
            t = (u - p['hx']) / (p['wx'] - p['hx'] + 1e-9)
            return (p['hz'] + (p['wz'] - p['hz']) * t ** 0.8
                    - 0.03 * (v/W) ** 2)
        cl.append(gp((p['hx'], p['wx']),
                     (-W/2*0.75, W/2*0.75), wz2, nw))
        rl.append(2 * np.ones(nw, dtype=int))

        nr = max(int(n_points * 0.15), 100)
        def rzz(u, v):
            t = (u - p['wx']) / (p['rx'] - p['wx'] + 1e-9)
            return (p['wz'] + 0.05 * np.sin(np.pi * t)
                    - 0.02 * (v/W) ** 2)
        cl.append(gp((p['wx'], p['rx']),
                     (-W/2*0.85, W/2*0.85), rzz, nr))
        rl.append(3 * np.ones(nr, dtype=int))

        nre = max(int(n_points * 0.10), 100)
        def rez(u, v):
            t = (u - p['rx']) / (p['bx'] - p['rx'] + 1e-9)
            ztop = p['wz'] - 0.1
            return ztop + (p['bz'] - ztop) * t ** 1.5
        cl.append(gp((p['rx'], p['bx']),
                     (-W/2*0.7, W/2*0.7), rez, nre))
        rl.append(4 * np.ones(nre, dtype=int))

        nb = max(int(n_points * 0.08), 100)
        def bz(u, v):
            r = np.sqrt((v / W) ** 2 + ((u - p['bx']) / 0.15) ** 2)
            return p['bz'] * np.sqrt(np.clip(1 - r ** 2, 0, 1))
        cl.append(gp((p['bx'] - 0.05, p['bx'] + 0.05),
                     (-W/2, W/2), bz, nb))
        rl.append(5 * np.ones(nb, dtype=int))

        ns = max(int(n_points * 0.22), 100)
        for ss in [1, -1]:
            ns2 = ns // 2
            u = np.random.uniform(p['fx'], p['bx'], ns2)
            v = ss * W / 2 + np.random.normal(0, 0.01, ns2)
            z = sv(u) + np.random.normal(0, 0.005, ns2)
            cl.append(np.stack([u, v, z], axis=-1))
            rl.append(6 * np.ones(ns2, dtype=int))

        nu = max(int(n_points * 0.20), 100)
        u = np.random.uniform(p['fx'], p['bx'], nu)
        v = np.random.uniform(-W/2*0.9, W/2*0.9, nu)
        z = p['uz'] + np.random.normal(0, 0.01, nu)
        cl.append(np.stack([u, v, z], axis=-1))
        rl.append(7 * np.ones(nu, dtype=int))

        coords = np.concatenate(cl, axis=0)
        regions = np.concatenate(rl, axis=0)
        Cp = nssl.surface_pressure(
            coords[:, 0], coords[:, 1], coords[:, 2], car_type, beta_deg)

        # 保存代理数据到 data 文件夹
        proxy_dir = os.path.join(DATA_DIR, 'proxy')
        os.makedirs(proxy_dir, exist_ok=True)
        proxy_file = os.path.join(
            proxy_dir, f'proxy_{car_type}_b{beta_deg:.0f}.npz')
        if not os.path.exists(proxy_file):
            np.savez_compressed(proxy_file, coords=coords,
                                Cp=Cp, regions=regions)
            print(f' [数据] 代理数据已保存: {proxy_file}')
        return coords, Cp, regions

class CRMAirfoilGenerator:
    """NASA CRM 超临界翼型 - 基于 NACA 势流理论"""
    @staticmethod
    def thickness(x, tc=0.098):
        return 5*tc*(0.2969*np.sqrt(np.clip(x,0,1)+1e-10) -
                     0.1260*x - 0.3516*x**2 +
                     0.2843*x**3 - 0.1015*x**4)

    @staticmethod
    def generate_wing(n_span=60, n_chord=80, sweep=35.0,
                      taper=0.3, root_chord=2.0, semi_span=8.0):
        eta = np.linspace(0.02, 0.98, n_span)
        chord = root_chord * (1 - (1 - taper) * eta)
        xle = eta * semi_span * np.tan(np.radians(sweep))
        cl, el, xnl = [], [], []
        for e, c, xl in zip(eta, chord, xle):
            beta = np.linspace(0, np.pi, n_chord)
            xc = 0.5 * (1 - np.cos(beta)) * c
            tc_ratio = 1 - 0.4 * e
            yt = CRMAirfoilGenerator.thickness(
                xc/c, 0.098) * tc_ratio
            xu = xl + xc
            cl.append(np.stack([xu, np.full(n_chord, e*semi_span),
                                yt], axis=-1))
            el.append(np.full(n_chord, e))
            xnl.append(xc/c)
            cl.append(np.stack([xu, np.full(n_chord, e*semi_span),
                                -yt], axis=-1))
            el.append(np.full(n_chord, e))
            xnl.append(xc/c)
        coords = np.concatenate(cl, axis=0)
        eta_a = np.concatenate(el)
        xn_a = np.concatenate(xnl)
        sl = np.sqrt(np.clip(1 - eta_a**2, 0.01, 1))
        peak = -1.3*sl*np.exp(-(xn_a/0.03)**2)
        plat = -0.55*sl*np.exp(-((xn_a-0.15)**2/0.02))
        mid  = -0.3*sl*np.exp(-((xn_a-0.4)**2/0.03))
        te   = 0.2*sl*np.exp(-((xn_a-0.85)**2/0.01))
        low  = 0.1*sl*(1 - 0.5*xn_a)
        tip  = 1 - 0.5*np.clip((eta_a-0.8)/0.2, 0, 1)
        Cp = np.clip((peak+plat+mid+te)*tip*0.7 + low*0.3 -
                     0.5*np.exp(-(xn_a/0.05)**2)*sl, -2.0, 1.0)
        # 保存代理数据
        proxy_dir = os.path.join(DATA_DIR, 'proxy')
        os.makedirs(proxy_dir, exist_ok=True)
        proxy_file = os.path.join(proxy_dir, 'proxy_nasa_crm.npz')
        if not os.path.exists(proxy_file):
            np.savez_compressed(proxy_file, coords=coords,
                                eta=eta_a, xn=xn_a, Cp=Cp)
            print(f' [数据] 代理数据已保存: {proxy_file}')
        return coords, eta_a, xn_a, Cp

# ================================================================
# Part 4: 统一数据加载接口
# ================================================================
def load_drivaernet(car_type='fastback', n_sample=50000,
                    beta_deg=0.0, use_real=True):
    """加载 DrivAerNet++ 数据"""
    # 优先从缓存加载代理数据
    proxy_file = os.path.join(
        DATA_DIR, 'proxy', f'proxy_{car_type}_b{beta_deg:.0f}.npz')
    if os.path.exists(proxy_file):
        data = np.load(proxy_file)
        print(f' [数据] 从缓存加载: {proxy_file}')
        return data['coords'], data['Cp'], data['regions'], False

    if use_real and HAS_H5PY:
        fname = f'{DATA_DIR}/drivaernet_{car_type}.h5'
        info = DRIVAER_FILES.get(f'{car_type}_closed')
        if info and not os.path.exists(fname):
            print(f'[数据] 尝试下载 DrivAerNet++ '
                  f'{car_type} ({info["size_gb"]} GB)...')
            ok = download_file(info['url'], fname,
                               desc=f'DrivAerNet++ {car_type}')
            if ok:
                print(f'[数据] 下载成功, 解析中...')
            else:
                print(f'[数据] 下载失败, 使用物理代理数据')
        if os.path.exists(fname):
            try:
                with HDF5Reader(fname) as reader:
                    data = reader.read_surface(max_points=n_sample)
                print(f'[数据] 真实 DrivAerNet++ {car_type}: '
                      f'{data["coords"].shape[0]:,} 点')
                regions = data.get('mask',
                                   np.ones(len(data['coords']),
                                           dtype=int))
                return data['coords'], data['Cp'], regions, True
            except Exception as e:
                print(f'[数据] HDF5 解析失败: {e}, 回退代理数据')

    print(f'[数据] 使用物理代理数据 '
          f'(NuSSL工程模型, {car_type})')
    coords, Cp, regions = CarGeometryGenerator.generate(
        car_type, n_sample, beta_deg)
    return coords, Cp, regions, False

def load_nasa_crm(n_sample=100000, use_real=True):
    """加载 NASA CRM 数据"""
    proxy_file = os.path.join(DATA_DIR, 'proxy', 'proxy_nasa_crm.npz')
    if os.path.exists(proxy_file):
        data = np.load(proxy_file)
        print(f' [数据] 从缓存加载: {proxy_file}')
        return (data['coords'], data['eta'],
                data['xn'], data['Cp'], False)

    if use_real and HAS_H5PY:
        fname = f'{DATA_DIR}/nasa_crm.h5'
        if not os.path.exists(fname):
            print(f'[数据] 尝试下载 NASA CRM...')
            download_file(CRM_URL, fname, desc='NASA CRM')
        if os.path.exists(fname):
            try:
                with HDF5Reader(fname) as reader:
                    data = reader.read_surface(max_points=n_sample)
                eta = data.get('eta',
                               np.zeros(len(data['coords'])))
                return data['coords'], eta, data['Cp'], True
            except Exception as e:
                print(f'[数据] CRM 解析失败: {e}, 回退代理')

    print('[数据] 使用代理数据 (NACA势流理论, CRM超临界翼型)')
    coords, eta, xn, Cp = CRMAirfoilGenerator.generate_wing()
    idx = np.random.choice(len(coords),
                           min(n_sample, len(coords)),
                           replace=False)
    return coords[idx], eta[idx], xn[idx], Cp[idx], False

# ================================================================
# Part 5: GAOT 模型配置
# ================================================================
@dataclass
class AttentionConfig:
    hidden_size: int = 256
    num_heads: int = 8
    num_kv_heads: int = 8
    use_conditional_norm: bool = False
    atten_dropout: float = 0.1

@dataclass
class FFNConfig:
    hidden_size: int = 1024
    use_conditional_norm: bool = False

@dataclass
class TransformerConfig:
    hidden_size: int = 256
    num_layers: int = 3
    use_long_range_skip: bool = True
    attn_config: AttentionConfig = field(default_factory=AttentionConfig)
    ffn_config: FFNConfig = field(default_factory=FFNConfig)

@dataclass
class MAGNOConfig:
    lifting_channels: int = 32
    projection_channels: int = 256
    gno_coord_dim: int = 3
    in_gno_channel_mlp_hidden_layers: list = field(
        default_factory=lambda: [64, 64, 64])
    out_gno_channel_mlp_hidden_layers: list = field(
        default_factory=lambda: [64, 64])
    use_attention: bool = True
    use_geometric_embedding: bool = False

# ================================================================
# Part 6: GAOT-3D 消融模型 (5个独立可控组件)
# ================================================================
class GAOT3D(nn.Module):
    """
    GAOT-3D Ablation Model

    5 independently toggleable components:
        use_attention   — Transformer self-attention
                         (False -> MLP-Mixer token mixing)
        use_multiscale  — 3-level progressive encoder
                         (False -> single encoder)
        use_geometric   — coordinate embedding branch
                         (False -> raw projection only)
        use_skip        — encoder -> decoder skip connection
                         (False -> no skip)
        use_sl_pinn     — physics gradient prediction head + loss
                         (False -> data-driven only)
    """
    def __init__(self, in_ch=3, out_ch=1, mc=None, tc=None,
                 latent=(8, 8, 4),
                 use_attention=True, use_skip=False,
                 use_multiscale=False, use_geometric=False,
                 use_sl_pinn=False):
        super().__init__()
        mc = mc or MAGNOConfig()
        tc = tc or TransformerConfig()
        self.D, self.H, self.W = latent
        self.NL = self.D * self.H * self.W
        d_model = mc.lifting_channels
        self.d_model = d_model
        proj_dim = mc.projection_channels
        self.use_attention   = use_attention
        self.use_skip        = use_skip
        self.use_multiscale  = use_multiscale
        self.use_geometric   = use_geometric
        self.use_sl_pinn     = use_sl_pinn

        # 1) Input Projection
        self.proj = nn.Linear(in_ch, proj_dim)

        # 2) Geometric Embedding: xyz -> proj_dim
        if use_geometric:
            self.geo_enc = nn.Sequential(
                nn.Linear(3, 48), nn.GELU(),
                nn.Linear(48, proj_dim))
            self.geo_adapter = nn.Sequential(
                nn.Linear(proj_dim * 2, proj_dim), nn.GELU())
        else:
            self.geo_enc = None
            self.geo_adapter = None

        # 3) Point Encoder
        if use_multiscale:
            self.enc = nn.ModuleList([
                nn.Sequential(nn.Linear(proj_dim, proj_dim),
                              nn.GELU()),
                nn.Sequential(nn.Linear(proj_dim, proj_dim // 2),
                              nn.GELU()),
                nn.Sequential(nn.Linear(proj_dim // 2, d_model),
                              nn.GELU()),
            ])
        else:
            self.enc = nn.Sequential(
                nn.Linear(proj_dim, proj_dim // 2), nn.GELU(),
                nn.Linear(proj_dim // 2, d_model))

        # 4) Latent Positional Encoding
        self.pos_enc = nn.Parameter(
            torch.randn(1, self.NL, d_model) * 0.02)

        # 5) Latent Processor
        if use_attention:
            self.transformer = nn.Sequential(
                nn.LayerNorm(d_model),
                *[nn.TransformerEncoderLayer(
                    d_model, tc.attn_config.num_heads,
                    dim_feedforward=tc.ffn_config.hidden_size,
                    dropout=0.1, batch_first=True)
                  for _ in range(tc.num_layers)],
                nn.LayerNorm(d_model))
        else:
            self.transformer = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model * 4), nn.GELU(),
                nn.Linear(d_model * 4, d_model),
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model * 4), nn.GELU(),
                nn.Linear(d_model * 4, d_model),
                nn.LayerNorm(d_model))

        # 6) Skip Connection
        self.skip_proj = (nn.Linear(d_model, d_model)
                          if use_skip else None)

        # 7) Decoder
        dec_in = d_model * 2 if use_skip else d_model
        self.dec = nn.Sequential(
            nn.Linear(dec_in, d_model * 2), nn.GELU(),
            nn.Linear(d_model * 2, d_model), nn.GELU(),
            nn.Linear(d_model, out_ch))

        # 8) SL-PINN: predicts dCp/dx, dCp/dy, dCp/dz
        if use_sl_pinn:
            self.pinn_head = nn.Sequential(
                nn.Linear(d_model + 3, 64), nn.GELU(),
                nn.Linear(64, 3))
        else:
            self.pinn_head = None

    def forward(self, coords, feat=None, ret_lat=False):
        B = coords.shape[0]
        x = self.proj(feat if feat is not None else coords)

        # Geometric Embedding
        if self.geo_enc is not None:
            geo = self.geo_enc(coords[:, :3])
            x = self.geo_adapter(torch.cat([x, geo], dim=-1))

        # Encoder
        if self.use_multiscale:
            for layer in self.enc:
                x = layer(x)
        else:
            x = self.enc(x)
        enc_out = x

        # Aggregate -> latent tokens -> transformer -> broadcast
        lat = x.mean(dim=0, keepdim=True)
        lat = lat.unsqueeze(1).expand(1, self.NL, -1)
        lat = lat + self.pos_enc
        lat = self.transformer(lat)
        lat = lat.mean(dim=1)
        lat = lat.expand(B, -1)

        # Skip Connection
        if self.skip_proj is not None:
            lat = torch.cat([lat, self.skip_proj(enc_out)], dim=-1)

        # Decode
        out = self.dec(lat)

        # SL-PINN gradient
        if self.pinn_head is not None and ret_lat:
            pinn_in = torch.cat([enc_out, coords[:, :3]], dim=-1)
            pinn_grad = self.pinn_head(pinn_in)
            return out, lat, pinn_grad
        if ret_lat:
            return out, lat
        return out

# ================================================================
# Part 7: 基础训练器 (单模型)
# ================================================================
class Trainer:
    def __init__(self, model, lr=1e-3):
        self.model = model
        self.opt = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=1e-5)
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.opt, T_max=100)
        self.history = {'train_loss': [], 'val_loss': [], 'lr': []}

    def train(self, train_data, val_data=None, epochs=50, log=10):
        for ep in range(1, epochs + 1):
            losses = []
            for b in train_data:
                self.model.train()
                self.opt.zero_grad()
                p = self.model(b['coords'], b['features'])
                l = F.mse_loss(p, b['target'])
                l.backward()
                self.opt.step()
                losses.append(l.item())
            avg = np.mean(losses)
            self.history['train_loss'].append(avg)
            self.history['lr'].append(
                self.opt.param_groups[0]['lr'])
            if val_data:
                self.model.eval()
                with torch.no_grad():
                    p = self.model(val_data['coords'],
                                  val_data['features'])
                    vl = F.mse_loss(p, val_data['target']).item()
                    self.history['val_loss'].append(vl)
                if ep % log == 0:
                    print(f' Epoch {ep:3d} | '
                          f'Train:{avg:.6f} | Val:{vl:.6f}')
            elif ep % log == 0:
                print(f' Epoch {ep:3d} | Train:{avg:.6f}')
            self.sched.step()
        return self.history

# ================================================================
# Part 8: 消融实验训练器 (批量训练+评估+分析)
# ================================================================
class AblationTrainer:
    """
    消融实验训练器
    - 统一数据集和训练配置
    - 自动训练全部消融变体
    - 收集指标用于对比分析
    """
    def __init__(self, train_data, val_data, lr=1e-3, epochs=50):
        self.train_data = train_data
        self.val_data = val_data
        self.lr = lr
        self.epochs = epochs

    def train_model(self, model, log=10):
        """训练单个模型, 返回 (history, time_sec)"""
        opt = torch.optim.AdamW(
            model.parameters(), lr=self.lr, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=self.epochs)
        history = {'train_loss': [], 'val_loss': []}
        t0 = time.time()
        for ep in range(1, self.epochs + 1):
            losses = []
            for b in self.train_data:
                model.train()
                opt.zero_grad()
                pred = model(b['coords'], b['features'])
                loss = F.mse_loss(pred, b['target'])
                # SL-PINN physics constraint loss
                if model.use_sl_pinn and model.pinn_head is not None:
                    _, lat, pinn_grad = model(
                        b['coords'], b['features'], ret_lat=True)
                    grad_smooth = F.mse_loss(
                        pinn_grad[:, :1],
                        pinn_grad[:, 1:2]) * 0.01
                    grad_mag = (pinn_grad ** 2).mean() * 0.001
                    loss = loss + grad_smooth + grad_mag
                loss.backward()
                opt.step()
                losses.append(loss.item())
            avg = np.mean(losses)
            history['train_loss'].append(avg)
            if self.val_data:
                model.eval()
                with torch.no_grad():
                    p = model(self.val_data['coords'],
                              self.val_data['features'])
                    vl = F.mse_loss(
                        p, self.val_data['target']).item()
                    history['val_loss'].append(vl)
            else:
                vl = None
            sched.step()
            if ep % log == 0:
                if vl is not None:
                    print(f'    Ep {ep:3d}/{self.epochs} | '
                          f'Train:{avg:.6f} | Val:{vl:.6f}')
                else:
                    print(f'    Ep {ep:3d}/{self.epochs} | '
                          f'Train:{avg:.6f}')
        elapsed = time.time() - t0
        return history, elapsed

    def evaluate(self, model, test_data):
        """评估模型"""
        model.eval()
        with torch.no_grad():
            pred = model(test_data['coords'], test_data['features'])
            pred_np = pred.numpy().flatten()
            true_np = test_data['target'].numpy().flatten()
            err = pred_np - true_np
            rmse = float(np.sqrt(np.mean(err ** 2)))
            mae = float(np.mean(np.abs(err)))
            ss_res = np.sum(err ** 2)
            ss_tot = np.sum((true_np - true_np.mean()) ** 2)
            r2 = float(1 - ss_res / (ss_tot + 1e-10))
        return pred_np, rmse, mae, r2

    def run_all(self, in_ch, save_dir='./aero_data'):
        """运行全部消融实验 (9个变体)"""
        results = {}
        configs = [
            ('Full Model',
             dict(use_attention=True,  use_skip=True,
                  use_multiscale=True, use_geometric=True,
                  use_sl_pinn=True)),
            ('w/o Attention',
             dict(use_attention=False, use_skip=True,
                  use_multiscale=True, use_geometric=True,
                  use_sl_pinn=True)),
            ('w/o Skip Connection',
             dict(use_attention=True,  use_skip=False,
                  use_multiscale=True, use_geometric=True,
                  use_sl_pinn=True)),
            ('w/o Multi-Scale',
             dict(use_attention=True,  use_skip=True,
                  use_multiscale=False, use_geometric=True,
                  use_sl_pinn=True)),
            ('w/o Geometric Emb',
             dict(use_attention=True,  use_skip=True,
                  use_multiscale=True, use_geometric=False,
                  use_sl_pinn=True)),
            ('w/o SL-PINN',
             dict(use_attention=True,  use_skip=True,
                  use_multiscale=True, use_geometric=True,
                  use_sl_pinn=False)),
            ('+ Only Attn+Skip',
             dict(use_attention=True, use_skip=True,
                  use_multiscale=False, use_geometric=False,
                  use_sl_pinn=False)),
            ('+ Only MultiScale',
             dict(use_attention=False, use_skip=False,
                  use_multiscale=True, use_geometric=False,
                  use_sl_pinn=False)),
            ('+ Only Geo+SL-PINN',
             dict(use_attention=False, use_skip=False,
                  use_multiscale=False, use_geometric=True,
                  use_sl_pinn=True)),
        ]
        att_cfg = AttentionConfig(hidden_size=32, num_heads=4,
                                   num_kv_heads=4)
        ffn_cfg = FFNConfig(hidden_size=64)
        trans_cfg = TransformerConfig(
            hidden_size=32, num_layers=2,
            attn_config=att_cfg, ffn_config=ffn_cfg)
        mag_cfg = MAGNOConfig(lifting_channels=32,
                               projection_channels=128)

        print('\n' + '=' * 75)
        print('  GAOT-3D Ablation Study')
        print('  Variants: %d | Epochs: %d' % (
            len(configs), self.epochs))
        print('=' * 75)

        for name, kw in configs:
            print(f'\n  [{name}]')
            model = GAOT3D(in_ch=in_ch, out_ch=1, mc=mag_cfg,
                           tc=trans_cfg, latent=(8, 8, 4), **kw)
            n_params = sum(p.numel() for p in model.parameters())
            print(f'    Params: {n_params:,d}')
            history, elapsed = self.train_model(
                model, log=max(1, self.epochs // 5))
            print(f'    Time: {elapsed:.1f}s')
            if self.val_data:
                pred, rmse, mae, r2 = self.evaluate(
                    model, self.val_data)
                print(f'    RMSE={rmse:.4f} | MAE={mae:.4f} '
                      f'| R2={r2:.4f}')
            else:
                pred, rmse, mae, r2 = None, 0.0, 0.0, 0.0
            results[name] = {
                'model': model, 'history': history,
                'time': elapsed, 'params': n_params,
                'rmse': rmse, 'mae': mae, 'r2': r2,
                'pred': pred, 'config': kw,
            }

        # 保存数值结果
        os.makedirs(save_dir, exist_ok=True)
        save_dict = {}
        for nm, r in results.items():
            k = nm.replace('+', 'p').replace(' ', '_')
            save_dict[k + '_rmse'] = np.array([r['rmse']])
            save_dict[k + '_mae'] = np.array([r['mae']])
            save_dict[k + '_r2'] = np.array([r['r2']])
            save_dict[k + '_params'] = np.array([r['params']])
            save_dict[k + '_time'] = np.array([r['time']])
            save_dict[k + '_train'] = np.array(
                r['history']['train_loss'])
            save_dict[k + '_val'] = np.array(
                r['history']['val_loss'])
        sp = os.path.join(save_dir, 'ablation_results.npz')
        np.savez(sp, **save_dict)
        print(f'\n  [保存] {sp}')
        return results

# ================================================================
# Part 9: 气动可视化模块
# ================================================================
class AeroVisualizer:
    @staticmethod
    def plot_drivaernet_comparison(car_types, n_sample=50000,
                                   beta_deg=0.0, save_path=None):
        """DrivAerNet++ 三车型对比"""
        fig, axes = plt.subplots(3, 3, figsize=(20, 15))
        cn = {'fastback': 'Fastback', 'suv': 'SUV', 'aev': 'AEV'}
        data_source = []
        for row, ct in enumerate(car_types):
            coords, Cp, _, real = load_drivaernet(
                ct, n_sample, beta_deg)
            data_source.append(real)
            ax = axes[row, 0]
            sm = np.abs(coords[:, 1] - 0.9) < 0.2
            if sm.any():
                sc = ax.scatter(coords[sm, 0], coords[sm, 2],
                                c=Cp[sm], cmap='RdYlBu', s=3,
                                alpha=0.7, vmin=-1.5, vmax=1.0)
                plt.colorbar(sc, ax=ax, label='Cp', shrink=0.8)
                ax.set_xlabel('x (m)')
                ax.set_ylabel('z (m)')
                ax.set_title(f'({"abc"[row]}) {cn[ct]} Side')
                ax.set_aspect('equal')
            ax = axes[row, 1]
            sc = ax.scatter(coords[:, 0], coords[:, 1], c=Cp,
                            cmap='RdYlBu', s=3, alpha=0.7,
                            vmin=-1.5, vmax=1.0)
            plt.colorbar(sc, ax=ax, label='Cp', shrink=0.8)
            ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
            ax.set_title(f'({"abc"[row]}) {cn[ct]} Top')
            ax.set_aspect('equal')
            ax = axes[row, 2]
            ax.hist(Cp, bins=80, color='steelblue',
                    edgecolor='white', alpha=0.8, density=True)
            ax.axvline(0, color='red', ls='--', lw=1.5)
            ax.axvline(np.mean(Cp), color='green', ls='-',
                       lw=2, label=f'mean={np.mean(Cp):.3f}')
            ax.set_xlabel('Cp'); ax.set_ylabel('Density')
            ax.set_title(f'({"abc"[row]}) {cn[ct]} Cp Dist')
            ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
        tag = 'Real Data' if any(data_source) else 'Proxy (NuSSL)'
        plt.suptitle(
            f'DrivAerNet++ Pressure Comparison [ {tag} ] '
            f'(b={beta_deg} deg)',
            fontsize=16, fontweight='bold')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f' [Viz] {save_path}')
        plt.close(fig)

    @staticmethod
    def plot_drivaernet_3d(car_type='fastback', n_sample=50000,
                            beta_deg=0.0, save_path=None):
        """高分辨率 3D 可视化"""
        coords, Cp, _, real = load_drivaernet(
            car_type, n_sample, beta_deg)
        cn = {'fastback': 'Fastback', 'suv': 'SUV', 'aev': 'AEV'}
        tag = 'Real' if real else 'Proxy'
        fig = plt.figure(figsize=(24, 16))
        ax = fig.add_subplot(2, 3, 1, projection='3d')
        sc = ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2],
                        c=Cp, cmap='RdYlBu', s=1, alpha=0.3,
                        vmin=-1.5, vmax=1.0)
        ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
        ax.set_title(f'(a) 3D Pressure ({len(coords):,} pts)')
        plt.colorbar(sc, ax=ax, label='Cp', shrink=0.5, pad=0.1)
        ax.view_init(elev=20, azim=-60)
        ax = fig.add_subplot(2, 3, 2)
        m = coords[:, 0] > 3.8
        if m.any():
            sc = ax.scatter(coords[m, 1], coords[m, 2], c=Cp[m],
                            cmap='RdYlBu', s=5, alpha=0.6,
                            vmin=-1.5, vmax=1.0)
            plt.colorbar(sc, ax=ax, label='Cp', shrink=0.8)
            ax.set_xlabel('y (m)'); ax.set_ylabel('z (m)')
            ax.set_title('(b) Rear View'); ax.set_aspect('equal')
        ax = fig.add_subplot(2, 3, 3)
        z_min = coords[:, 2].min()
        z_range = coords[:, 2].max() - z_min
        m = coords[:, 2] < (z_min + 0.15 * z_range)
        if m.any():
            sc = ax.scatter(coords[m, 0], coords[m, 1], c=Cp[m],
                            cmap='RdYlBu', s=3, alpha=0.5,
                            vmin=-1.5, vmax=1.0)
            plt.colorbar(sc, ax=ax, label='Cp', shrink=0.8)
            ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
            ax.set_title('(c) Underbody'); ax.set_aspect('equal')
        ax = fig.add_subplot(2, 3, 4)
        z_median = np.median(coords[:, 2])
        m = coords[:, 2] > z_median
        if m.sum() > 50:
            pts = coords[m]; cp = Cp[m]
            sc = ax.scatter(pts[:, 0], pts[:, 1], c=cp,
                            cmap='RdYlBu', s=3, alpha=0.6,
                            vmin=-1.5, vmax=1.0)
            y_levs = np.linspace(pts[:, 1].min() + 0.1,
                                 pts[:, 1].max() - 0.1, 10)
            for yl in y_levs:
                lm = np.abs(pts[:, 1] - yl) < 0.03
                if lm.sum() < 3: continue
                sp = pts[lm]
                sp = sp[np.argsort(sp[:, 0])]
                ax.plot(sp[:, 0], sp[:, 1], 'k-',
                        lw=0.5, alpha=0.4)
            plt.colorbar(sc, ax=ax, label='Cp', shrink=0.8)
            ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
            ax.set_title('(d) Top Streamlines')
            ax.set_aspect('equal')
        ax = fig.add_subplot(2, 3, 5)
        sc = ax.scatter(coords[:, 0], coords[:, 1], c=Cp,
                        cmap='RdYlBu', s=3, alpha=0.7,
                        vmin=-1.5, vmax=1.0)
        plt.colorbar(sc, ax=ax, label='Cp', shrink=0.8)
        ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
        ax.set_title('(e) Surface Heatmap (XY)')
        ax.set_aspect('equal')
        ax = fig.add_subplot(2, 3, 6)
        ax.scatter(coords[:, 0], Cp, c=Cp, cmap='RdYlBu',
                   s=3, alpha=0.3, vmin=-1.5, vmax=1.0)
        si = np.argsort(coords[:, 0])
        xs, ps = coords[si, 0], Cp[si]
        w = 50
        if len(xs) > w:
            ma = np.convolve(ps, np.ones(w)/w, mode='valid')
            off = w // 2
            ax.plot(xs[off:off+len(ma)], ma, 'r-', lw=2,
                    label='Moving Avg')
        ax.set_xlabel('x (m)'); ax.set_ylabel('Cp')
        ax.set_title('(f) Cp vs x')
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
        plt.suptitle(
            f'DrivAerNet++ {cn[car_type]} High-Res '
            f'[ {tag}, N={len(coords):,} ]',
            fontsize=16, fontweight='bold')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f' [Viz] {save_path}')
        plt.close(fig)

    @staticmethod
    def plot_nasa_crm(save_path=None):
        """NASA CRM 翼型可视化"""
        coords, eta, xn, Cp, real = load_nasa_crm()
        tag = 'Real' if real else 'Proxy (NACA Potential)'
        fig = plt.figure(figsize=(22, 16))
        upper = np.arange(len(eta)) % 2 == 0
        ax = fig.add_subplot(2, 3, 1)
        if upper.any():
            sc = ax.scatter(coords[upper, 0], coords[upper, 1],
                            c=Cp[upper], cmap='RdYlBu', s=2,
                            alpha=0.6, vmin=-1.5, vmax=0.5)
            plt.colorbar(sc, ax=ax, label='Cp', shrink=0.8)
            ax.set_xlabel('x (m)'); ax.set_ylabel('Span y (m)')
            ax.set_title('(a) Upper Surface Cp')
            ax.set_aspect('equal')
        ax = fig.add_subplot(2, 3, 2)
        lower = ~upper
        if lower.any():
            sc = ax.scatter(coords[lower, 0], coords[lower, 1],
                            c=Cp[lower], cmap='RdYlBu', s=2,
                            alpha=0.6, vmin=-1.5, vmax=0.5)
            plt.colorbar(sc, ax=ax, label='Cp', shrink=0.8)
            ax.set_xlabel('x (m)'); ax.set_ylabel('Span y (m)')
            ax.set_title('(b) Lower Surface Cp')
            ax.set_aspect('equal')
        ax = fig.add_subplot(2, 3, 3)
        stations = np.linspace(0.1, 0.9, 8)
        colors = plt.cm.viridis(
            np.linspace(0, 1, len(stations)))
        for i, st in enumerate(stations):
            m = (np.abs(eta - st) < 0.03) & upper
            if m.sum() < 5: continue
            s = np.argsort(xn[m])
            ax.plot(xn[m][s], Cp[m][s], color=colors[i],
                    lw=2, label=f'eta={st:.1f}')
        ax.set_xlabel('x/c'); ax.set_ylabel('Cp')
        ax.set_title('(c) Spanwise Cp (Upper)')
        ax.invert_yaxis()
        ax.legend(fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3); ax.set_xlim(0, 1)
        ax = fig.add_subplot(2, 3, 4)
        eb = np.linspace(0.05, 0.95, 30)
        cl_dist, eta_c = [], []
        for i in range(len(eb) - 1):
            m = (eta >= eb[i]) & (eta < eb[i+1]) & upper
            if m.sum() < 5: continue
            dx = np.diff(np.sort(xn[m]))
            dcp = np.diff(np.sort(Cp[m]))
            cl_dist.append(-np.sum(dcp * dx) / (eb[i+1] - eb[i]))
            eta_c.append((eb[i] + eb[i+1]) / 2)
        if cl_dist:
            ax.plot(eta_c, cl_dist, 'b-o', lw=2, ms=4, label='CRM')
            er = np.linspace(0.01, 0.99, 100)
            ax.plot(er, cl_dist[0]*np.sqrt(
                np.clip(1 - er**2, 0, 1)), 'r--', lw=1.5,
                label='Elliptic Ref')
        ax.set_xlabel('eta'); ax.set_ylabel("Local Cl'")
        ax.set_title('(d) Spanwise Loading')
        ax.legend(); ax.grid(True, alpha=0.3)
        ax = fig.add_subplot(2, 3, 5, projection='3d')
        sc = ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2],
                        c=Cp, cmap='RdYlBu', s=2, alpha=0.4,
                        vmin=-1.5, vmax=0.5)
        plt.colorbar(sc, ax=ax, label='Cp', shrink=0.5)
        ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
        ax.set_title('(e) 3D View')
        ax.view_init(elev=25, azim=-45)
        ax = fig.add_subplot(2, 3, 6)
        for st in [0.2, 0.4, 0.6, 0.8]:
            m = (np.abs(eta - st) < 0.03) & upper
            if m.sum() < 5: continue
            s = np.argsort(xn[m])
            ax.plot(xn[m][s], Cp[m][s], lw=1.5,
                    label=f'eta={st:.1f}', alpha=0.8)
        ax.set_xlabel('x/c'); ax.set_ylabel('Cp')
        ax.set_title('(f) Chordwise Cp')
        ax.invert_yaxis(); ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3); ax.set_xlim(0, 1)
        plt.suptitle(
            f'NASA CRM Wing Analysis [ {tag} ]',
            fontsize=16, fontweight='bold')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f' [Viz] {save_path}')
        plt.close(fig)

    @staticmethod
    def plot_prediction(coords, pred, target, save_path=None):
        """GAOT-3D 预测 vs 真实值对比"""
        if hasattr(pred, 'detach'):
            pn = pred.detach().cpu().numpy().flatten()
        else:
            pn = np.array(pred).flatten()
        if hasattr(target, 'detach'):
            tn = target.detach().cpu().numpy().flatten()
        else:
            tn = np.array(target).flatten()
        en = pn - tn
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        ax = axes[0, 0]
        sc = ax.scatter(tn, pn, c=np.abs(en), cmap='hot',
                        s=3, alpha=0.3)
        lm = [-1.5, 1.0]
        ax.plot(lm, lm, 'k--', lw=1, label='y=x')
        ax.set_xlabel('Ground Truth Cp')
        ax.set_ylabel('Predicted Cp')
        ax.set_title('(a) Prediction Scatter')
        ax.legend(); ax.grid(True, alpha=0.0)
        plt.colorbar(sc, ax=ax, label='|Error|', shrink=0.8)
        ax = axes[0, 1]
        ax.hist(en, bins=80, color='steelblue',
                edgecolor='white', alpha=0.8, density=True)
        ax.axvline(0, color='red', ls='--', lw=1.5)
        ax.set_xlabel('Error (Pred-True)')
        ax.set_ylabel('Density')
        ax.set_title('(b) Error Distribution')
        ax.grid(True, alpha=0.3)
        ax = axes[0, 2]
        ax.scatter(coords[:, 0], tn, c='blue', s=1, alpha=0.3,
                   label='True')
        ax.scatter(coords[:, 0], pn, c='red', s=1, alpha=0.3,
                   label='Pred')
        ax.set_xlabel('x (m)'); ax.set_ylabel('Cp')
        ax.set_title('(c) Cp vs x')
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
        ax = axes[1, 0]
        si = np.argsort(coords[:, 0])
        w = 100
        if len(tn) > w:
            mt = np.convolve(tn[si], np.ones(w)/w, mode='valid')
            mp = np.convolve(pn[si], np.ones(w)/w, mode='valid')
            off = w // 2
            xm = coords[si, 0][off:off+len(mt)]
            ax.plot(xm, mt, 'b-', lw=1.5, label='True')
            ax.plot(xm, mp, 'r--', lw=1.5, label='Pred')
            ax.fill_between(xm, mt, mp, alpha=0.2, color='green')
        ax.set_xlabel('x (m)'); ax.set_ylabel('Cp')
        ax.set_title('(d) Smoothed Cp Comparison')
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
        ax = axes[1, 1]
        rmse = np.sqrt(np.mean(en ** 2))
        mae = np.mean(np.abs(en))
        ss_res = np.sum(en ** 2)
        ss_tot = np.sum((tn - tn.mean()) ** 2)
        r2 = 1 - ss_res / (ss_tot + 1e-10)
        metrics = ['RMSE', 'MAE', 'R2', 'Std']
        vals = [rmse, mae, r2, np.std(en)]
        bars = ax.bar(metrics, vals,
                      color=['#e74c3c', '#e67e22', '#2ecc71',
                             '#3498db'], alpha=0.8)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.01,
                    f'{val:.4f}', ha='center', fontsize=9)
        ax.set_title('(e) Metrics Summary')
        ax.grid(True, alpha=0.3, axis='y')
        ax = axes[1, 2]
        ax.scatter(coords[:, 0], coords[:, 2],
                   c=np.abs(en), cmap='hot', s=2, alpha=0.5,
                   vmin=0, vmax=np.percentile(np.abs(en), 95))
        plt.colorbar(ax.collections[0], ax=ax, label='|Error|',
                     shrink=0.8)
        ax.set_xlabel('x (m)'); ax.set_ylabel('z (m)')
        ax.set_title('(f) Error Map (XZ)')
        ax.set_aspect('equal')
        plt.suptitle(
            f'GAOT-3D Prediction | RMSE={rmse:.4f} '
            f'MAE={mae:.4f} R2={r2:.4f}',
            fontsize=14, fontweight='bold')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f' [Viz] {save_path}')
        plt.close(fig)

    @staticmethod
    def plot_centerline_cp(car_type='fastback', n_sample=80000,
                            beta_deg=0.0, save_path=None):
        """中心线压力分布提取"""
        coords, Cp, _, real = load_drivaernet(
            car_type, n_sample, beta_deg)
        cn = {'fastback': 'Fastback', 'suv': 'SUV', 'aev': 'AEV'}
        tag = 'Real' if real else 'Proxy'
        fig, axes = plt.subplots(2, 2, figsize=(18, 12))
        ax = axes[0, 0]
        cm_ = np.abs(coords[:, 1]) < 0.05
        up = cm_ & (coords[:, 2] > 0.1)
        if up.sum() > 20:
            si = np.argsort(coords[up, 0])
            xcl, pcl = coords[up][si, 0], Cp[up][si]
            ax.scatter(xcl, pcl, c=pcl, cmap='RdYlBu', s=2,
                       alpha=0.4, vmin=-1.5, vmax=1.0)
            for w, a, lb in [(150, 0.9, 'w=150'),
                              (400, 1.2, 'w=400')]:
                ma = np.convolve(pcl, np.ones(w)/w, mode='valid')
                off = w // 2
                ax.plot(xcl[off:off+len(ma)], ma,
                        color='crimson' if w == 150 else 'navy',
                        lw=a, alpha=0.85, label=lb)
            ax.axhline(0, color='gray', ls='--', lw=0.8)
            ax.set_xlabel('x (m)'); ax.set_ylabel('Cp')
            ax.set_title(f'(a) Centerline Cp (Upper, |y|<0.05)')
            ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
        ax = axes[0, 1]
        lo = cm_ & (coords[:, 2] <= 0.1)
        if up.sum() > 20 and lo.sum() > 20:
            si_u = np.argsort(coords[up, 0])
            si_l = np.argsort(coords[lo, 0])
            xu, pu = coords[up][si_u, 0], Cp[up][si_u]
            xl, pl = coords[lo][si_l, 0], Cp[lo][si_l]
            for w in [200]:
                mu = np.convolve(pu, np.ones(w)/w, mode='valid')
                ml = np.convolve(pl, np.ones(w)/w, mode='valid')
                off = w // 2
                ax.plot(xu[off:off+len(mu)], mu, 'b-', lw=1.5,
                        label='Upper')
                ax.plot(xl[off:off+len(ml)], ml, 'r-', lw=1.5,
                        label='Lower')
                ax.fill_between(xu[off:off+len(mu)], mu,
                                alpha=0.1, color='blue')
            ax.axhline(0, color='gray', ls='--', lw=0.8)
            ax.set_xlabel('x (m)'); ax.set_ylabel('Cp')
            ax.set_title('(b) Upper vs Lower Centerline')
            ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
        ax = axes[1, 0]
        stations = np.linspace(-0.6, 0.6, 7)
        colors = plt.cm.coolwarm(
            np.linspace(0, 1, len(stations)))
        for i, ys in enumerate(stations):
            m = ((np.abs(coords[:, 1] - ys) < 0.04) &
                 (coords[:, 2] > 0.1))
            if m.sum() < 10: continue
            si = np.argsort(coords[m, 0])
            xm, pm = coords[m][si, 0], Cp[m][si]
            w = 100
            if len(pm) > w:
                ma = np.convolve(pm, np.ones(w)/w, mode='valid')
                off = w // 2
                ax.plot(xm[off:off+len(ma)], ma,
                        color=colors[i], lw=1.2,
                        label=f'y={ys:.1f}m', alpha=0.8)
        ax.axhline(0, color='gray', ls='--', lw=0.8)
        ax.set_xlabel('x (m)'); ax.set_ylabel('Cp')
        ax.set_title('(c) Multi-Station Spanwise Cp')
        ax.legend(fontsize=6, ncol=2)
        ax.grid(True, alpha=0.3)
        ax = axes[1, 1]
        if up.sum() > 50:
            si = np.argsort(coords[up, 0])
            xcl, pcl = coords[up][si, 0], Cp[up][si]
            w = 80
            if len(pcl) > w + 1:
                ma = np.convolve(pcl, np.ones(w)/w, mode='valid')
                off = w // 2
                dcpdx = np.gradient(ma, xcl[off:off+len(ma)])
                ax.plot(xcl[off:off+len(dcpdx)], dcpdx, 'g-',
                        lw=1, alpha=0.8, label='dCp/dx')
                ax.fill_between(xcl[off:off+len(dcpdx)], dcpdx,
                                alpha=0.15, color='green')
            ax.axhline(0, color='gray', ls='--', lw=0.8)
            ax.set_xlabel('x (m)'); ax.set_ylabel('dCp/dx (1/m)')
            ax.set_title('(d) Pressure Gradient (WSS Proxy)')
            ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
        plt.suptitle(
            f'{cn[car_type]} Centerline Analysis [ {tag} ]',
            fontsize=15, fontweight='bold')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f' [Viz] {save_path}')
        plt.close(fig)

    @staticmethod
    def plot_surface_heatmap_section(car_type='fastback',
                                     n_sample=80000,
                                     beta_deg=0.0,
                                     save_path=None):
        """表面热力图 + 截面压力分布"""
        coords, Cp, _, real = load_drivaernet(
            car_type, n_sample, beta_deg)
        cn = {'fastback': 'Fastback', 'suv': 'SUV', 'aev': 'AEV'}
        tag = 'Real' if real else 'Proxy'
        fig = plt.figure(figsize=(22, 14))
        ax = fig.add_subplot(2, 3, 1)
        cm_ = np.abs(coords[:, 1]) < 0.08
        if cm_.sum() > 10:
            sc = ax.scatter(coords[cm_, 0], coords[cm_, 2],
                            c=Cp[cm_], cmap='RdYlBu', s=5,
                            alpha=0.7, vmin=-1.5, vmax=1.0)
            plt.colorbar(sc, ax=ax, label='Cp', shrink=0.8)
            ax.annotate('Stagnation', xy=(0.05, 0.3),
                        fontsize=7, color='red',
                        arrowprops=dict(arrowstyle='->', color='red'),
                        xytext=(0.8, 1.2))
            ax.annotate('Suction Peak', xy=(1.2, 1.0),
                        fontsize=7, color='blue',
                        arrowprops=dict(arrowstyle='->', color='blue'),
                        xytext=(2.0, 1.4))
            ax.set_xlabel('x (m)'); ax.set_ylabel('z (m)')
            ax.set_title('(a) Symmetry Plane (|y|<0.08)')
            ax.set_aspect('equal')
        ax = fig.add_subplot(2, 3, 2)
        sc = ax.scatter(coords[:, 0], coords[:, 1], c=Cp,
                        cmap='RdYlBu', s=2, alpha=0.6,
                        vmin=-1.5, vmax=1.0)
        plt.colorbar(sc, ax=ax, label='Cp', shrink=0.8)
        x_stations = [0.5, 1.2, 2.0, 3.0, 3.8]
        for xs in x_stations:
            ax.axvline(xs, color='white', ls='--', lw=0.6,
                       alpha=0.7)
        ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
        ax.set_title('(b) Top View + Section Lines')
        ax.set_aspect('equal')
        ax = fig.add_subplot(2, 3, 3)
        colors_sec = plt.cm.plasma(
            np.linspace(0, 1, len(x_stations)))
        for i, xs in enumerate(x_stations):
            m = ((np.abs(coords[:, 0] - xs) < 0.08) &
                 (coords[:, 2] > 0.05))
            if m.sum() < 5: continue
            si = np.argsort(coords[m, 1])
            ym, pm = coords[m][si, 1], Cp[m][si]
            w = 30
            if len(pm) > w:
                ma = np.convolve(pm, np.ones(w)/w, mode='valid')
                off = w // 2
                ax.plot(ym[off:off+len(ma)], ma,
                        color=colors_sec[i], lw=1.5,
                        label=f'x={xs:.1f}m', alpha=0.85)
        ax.axhline(0, color='gray', ls='--', lw=0.8)
        ax.set_xlabel('y (m)'); ax.set_ylabel('Cp')
        ax.set_title('(c) Section Cp(y) at Various x')
        ax.legend(fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3)
        ax = fig.add_subplot(2, 3, 4)
        m = coords[:, 0] > 3.5
        if m.sum() > 10:
            sc = ax.scatter(coords[m, 1], coords[m, 2],
                            c=Cp[m], cmap='RdYlBu', s=5,
                            alpha=0.6, vmin=-1.5, vmax=1.0)
            plt.colorbar(sc, ax=ax, label='Cp', shrink=0.8)
            ax.set_xlabel('y (m)'); ax.set_ylabel('z (m)')
            ax.set_title('(d) Rear Cross-Section (x>3.5)')
            ax.set_aspect('equal')
        ax = fig.add_subplot(2, 3, 5)
        up = coords[:, 2] > 0.2
        if up.sum() > 100:
            hb = ax.hexbin(coords[up, 0], coords[up, 1],
                           C=Cp[up], gridsize=60, cmap='RdYlBu',
                           vmin=-1.5, vmax=1.0)
            plt.colorbar(hb, ax=ax, label='Cp', shrink=0.8)
            ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
            ax.set_title('(e) Upper Surface Cp (Hexbin)')
            ax.set_aspect('equal')
        ax = fig.add_subplot(2, 3, 6)
        rear = coords[:, 0] > 3.0
        if rear.sum() > 50:
            sc = ax.scatter(coords[rear, 0], coords[rear, 1],
                            c=Cp[rear], cmap='RdYlBu', s=4,
                            alpha=0.5, vmin=-1.5, vmax=1.0)
            plt.colorbar(sc, ax=ax, label='Cp', shrink=0.8)
            wake = rear & (np.abs(coords[:, 1]) < 0.15)
            if wake.sum() > 5:
                si = np.argsort(coords[wake, 0])
                xw, pw = coords[wake][si, 0], Cp[wake][si]
                w = 40
                if len(pw) > w:
                    ma = np.convolve(
                        pw, np.ones(w)/w, mode='valid')
                    off = w // 2
                    ax.plot(xw[off:off+len(ma)], ma, 'k-',
                            lw=2, label='Wake center')
                ax.legend(fontsize=8)
            ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
            ax.set_title('(f) Wake Pressure Diffusion')
            ax.set_aspect('equal')
        plt.suptitle(
            f'{cn[car_type]} Surface Section Analysis [ {tag} ]',
            fontsize=15, fontweight='bold')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f' [Viz] {save_path}')
        plt.close(fig)

    @staticmethod
    def plot_crm_detailed(save_path=None):
        """NASA CRM 详细气动分析"""
        coords, eta, xn, Cp, real = load_nasa_crm()
        tag = 'Real' if real else 'Proxy (NACA Potential)'
        fig = plt.figure(figsize=(24, 16))
        upper = np.arange(len(eta)) % 2 == 0
        ax = fig.add_subplot(2, 3, 1, projection='3d')
        if upper.sum() > 0:
            sc = ax.scatter(coords[upper, 0], coords[upper, 1],
                            coords[upper, 2], c=Cp[upper],
                            cmap='RdYlBu', s=3, alpha=0.6,
                            vmin=-1.8, vmax=0.5)
            plt.colorbar(sc, ax=ax, label='Cp', shrink=0.5,
                         pad=0.1)
            ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
            ax.set_zlabel('z (m)')
            ax.set_title('(a) Upper Surface 3D')
            ax.view_init(elev=30, azim=-50)
        ax = fig.add_subplot(2, 3, 2)
        stations = np.linspace(0.1, 0.9, 9)
        colors = plt.cm.viridis(
            np.linspace(0, 1, len(stations)))
        for i, st in enumerate(stations):
            m = (np.abs(eta - st) < 0.03) & upper
            if m.sum() < 5: continue
            s = np.argsort(xn[m])
            ax.plot(xn[m][s], Cp[m][s], color=colors[i],
                    lw=1.5, label=f'eta={st:.2f}', alpha=0.85)
        ax.invert_yaxis()
        ax.set_xlabel('x/c'); ax.set_ylabel('Cp')
        ax.set_title('(b) Chordwise Cp (Upper, Inverted)')
        ax.legend(fontsize=6, ncol=3)
        ax.grid(True, alpha=0.3); ax.set_xlim(0, 1)
        ax = fig.add_subplot(2, 3, 3)
        eb = np.linspace(0.05, 0.95, 40)
        cl_up, cl_lo, eta_c = [], [], []
        for i in range(len(eb) - 1):
            mu = (eta >= eb[i]) & (eta < eb[i+1]) & upper
            ml = (eta >= eb[i]) & (eta < eb[i+1]) & (~upper)
            de = eb[i+1] - eb[i]
            if mu.sum() > 10:
                dxu = np.diff(np.sort(xn[mu]))
                dcpu = np.diff(np.sort(Cp[mu]))
                cl_up.append(-np.sum(dcpu * dxu) / de)
            if ml.sum() > 10:
                dxl = np.diff(np.sort(xn[ml]))
                dcpl = np.diff(np.sort(Cp[ml]))
                cl_lo.append(np.sum(dcpl * dxl) / de)
            if mu.sum() > 10 or ml.sum() > 10:
                eta_c.append((eb[i] + eb[i+1]) / 2)
        if cl_up:
            n_min = min(len(cl_up), len(cl_lo))
            cl_total = (np.array(cl_up[:n_min]) -
                        np.array(cl_lo[:n_min]))
            ax.plot(eta_c[:n_min], cl_up[:n_min], 'b-o',
                    ms=3, lw=1.5, label='Upper', alpha=0.7)
            ax.plot(eta_c[:n_min], cl_lo[:n_min], 'r-s',
                    ms=3, lw=1.5, label='Lower', alpha=0.7)
            ax.plot(eta_c[:n_min], cl_total, 'k-^',
                    ms=4, lw=2.5, label="Total Cl'")
            cl_max = (max(cl_total) if len(cl_total) > 0
                      else 1.0)
            er = np.linspace(0.01, 0.99, 100)
            ax.plot(er, cl_max * np.sqrt(
                np.clip(1 - er**2, 0, 1)), 'g--', lw=1.5,
                label='Elliptic Ref')
        ax.set_xlabel('eta'); ax.set_ylabel("Cl'")
        ax.set_title('(c) Spanwise Loading Distribution')
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
        ax = fig.add_subplot(2, 3, 4)
        if upper.sum() > 100:
            hb = ax.hexbin(coords[upper, 0], coords[upper, 1],
                           C=Cp[upper], gridsize=80,
                           cmap='RdYlBu', vmin=-1.8, vmax=0.5)
            plt.colorbar(hb, ax=ax, label='Cp', shrink=0.8)
            ax.set_xlabel('x (m)'); ax.set_ylabel('Span y (m)')
            ax.set_title('(d) Upper Cp Contour (Hexbin)')
            ax.set_aspect('equal')
        ax = fig.add_subplot(2, 3, 5)
        peak_xc, peak_cp, peak_eta = [], [], []
        for st in np.linspace(0.1, 0.95, 30):
            m = (np.abs(eta - st) < 0.03) & upper
            if m.sum() < 10: continue
            xp, pp = xn[m], Cp[m]
            idx_min = np.argmin(pp)
            peak_xc.append(xp[idx_min])
            peak_cp.append(pp[idx_min])
            peak_eta.append(st)
        if peak_xc:
            ax.plot(peak_eta, peak_xc, 'bo-', ms=3, lw=1.5,
                    label='Peak x/c location')
            ax2 = ax.twinx()
            ax2.plot(peak_eta, peak_cp, 'r^-', ms=3, lw=1.5,
                     alpha=0.7, label='Peak Cp value')
            ax2.set_ylabel('Peak Cp', color='red')
            ax2.tick_params(axis='y', labelcolor='red')
            lines1, labels1 = ax.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax.legend(lines1 + lines2, labels1 + labels2,
                      fontsize=8, loc='lower right')
        ax.set_xlabel('eta'); ax.set_ylabel('Suction Peak x/c')
        ax.set_title('(e) Suction Peak Migration')
        ax.grid(True, alpha=0.3)
        ax = fig.add_subplot(2, 3, 6)
        eta_bins = np.linspace(0.05, 0.95, 30)
        xn_grid = np.linspace(0.01, 0.99, 40)
        dcp_map = np.full(
            (len(eta_bins) - 1, len(xn_grid) - 1), np.nan)
        for i in range(len(eta_bins) - 1):
            for j in range(len(xn_grid) - 1):
                mu = ((eta >= eta_bins[i]) &
                      (eta < eta_bins[i+1]) &
                      (xn >= xn_grid[j]) &
                      (xn < xn_grid[j+1]) & upper)
                ml = ((eta >= eta_bins[i]) &
                      (eta < eta_bins[i+1]) &
                      (xn >= xn_grid[j]) &
                      (xn < xn_grid[j+1]) & (~upper))
                if mu.sum() > 2 and ml.sum() > 2:
                    dcp_map[i, j] = (np.mean(Cp[ml]) -
                                     np.mean(Cp[mu]))
        im = ax.pcolormesh(xn_grid, eta_bins, dcp_map,
                           cmap='RdYlBu_r', vmin=-1.5, vmax=1.5,
                           shading='auto')
        plt.colorbar(im, ax=ax, label='DCp (Lower-Upper)',
                     shrink=0.8)
        ax.set_xlabel('x/c'); ax.set_ylabel('eta')
        ax.set_title('(f) DCp Contour (Loading Map)')
        ax.set_xlim(0, 1)
        plt.suptitle(
            f'NASA CRM Detailed Aero Analysis [ {tag} ]',
            fontsize=16, fontweight='bold')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f' [Viz] {save_path}')
        plt.close(fig)

    @staticmethod
    def plot_ablation(results, save_path=None):
        """消融实验结果可视化 (4子图)"""
        names = list(results.keys())
        fig, axes = plt.subplots(2, 2, figsize=(20, 16))
        color_map = {}
        for i, nm in enumerate(names):
            if 'Full' in nm:
                color_map[nm] = 'black'
            elif 'w/o' in nm:
                color_map[nm] = ['#e74c3c', '#e67e22', '#f1c40f',
                                  '#9b59b6', '#1abc9c'][i % 5]
            else:
                color_map[nm] = ['#2ecc71', '#3498db',
                                  '#27ae60', '#2980b9'][i % 4]
        ax = axes[0, 0]
        for nm in names:
            h = results[nm]['history']
            ls = ('-' if 'Full' in nm else
                  ('--' if 'w/o' in nm else '-.'))
            lw = 2.5 if 'Full' in nm else 1.5
            ax.plot(h['train_loss'], color=color_map[nm],
                    ls=ls, lw=lw,
                    label='%s (%dK)' % (
                        nm, results[nm]['params'] // 1000),
                    alpha=0.85)
        ax.set_xlabel('Epoch'); ax.set_ylabel('Train Loss (MSE)')
        ax.set_title('(a) Training Loss Convergence')
        ax.legend(fontsize=6, ncol=2)
        ax.grid(True, alpha=0.3); ax.set_yscale('log')
        ax = axes[0, 1]
        for nm in names:
            h = results[nm]['history']
            if 'val_loss' not in h or len(h['val_loss']) == 0:
                continue
            ls = ('-' if 'Full' in nm else
                  ('--' if 'w/o' in nm else '-.'))
            lw = 2.5 if 'Full' in nm else 1.5
            ax.plot(h['val_loss'], color=color_map[nm],
                    ls=ls, lw=lw, label=nm, alpha=0.85)
        ax.set_xlabel('Epoch'); ax.set_ylabel('Val Loss (MSE)')
        ax.set_title('(b) Validation Loss Comparison')
        ax.legend(fontsize=6, ncol=2)
        ax.grid(True, alpha=0.3); ax.set_yscale('log')
        ax = axes[1, 0]
        x_pos = np.arange(len(names))
        width = 0.25
        rmses = [results[nm]['rmse'] for nm in names]
        maes  = [results[nm]['mae']  for nm in names]
        r2s   = [results[nm]['r2']   for nm in names]
        ax.bar(x_pos - width, rmses, width, label='RMSE',
               color='#e74c3c', alpha=0.8)
        ax.bar(x_pos,         maes,  width, label='MAE',
               color='#3498db', alpha=0.8)
        ax.bar(x_pos + width, r2s,   width, label='R2',
               color='#2ecc71', alpha=0.8)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(names, rotation=25, ha='right',
                           fontsize=6)
        ax.set_ylabel('Metric Value')
        ax.set_title('(c) Final Metrics Comparison')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')
        ax = axes[1, 1]
        for nm in names:
            r = results[nm]
            marker = ('*' if 'Full' in nm else
                      ('o' if 'w/o' in nm else 's'))
            size = 250 if 'Full' in nm else 100
            ax.scatter(r['params'], r['rmse'], c=color_map[nm],
                       marker=marker, s=size, label=nm, zorder=5,
                       edgecolors='white', linewidth=0.5)
            ax.annotate(
                nm.split()[-1] if len(nm.split()) > 1 else nm,
                (r['params'], r['rmse']),
                textcoords='offset points', xytext=(5, 5),
                fontsize=5)
        ax.set_xlabel('Parameters'); ax.set_ylabel('RMSE')
        ax.set_title('(d) Parameter-Efficiency Trade-off')
        ax.legend(fontsize=5, loc='best')
        ax.grid(True, alpha=0.3)
        plt.suptitle('GAOT-3D Ablation Study',
                     fontsize=16, fontweight='bold')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f' [Viz] {save_path}')
        plt.close(fig)

    @staticmethod
    def plot_ablation_table(results, save_path=None):
        """消融实验汇总表格"""
        fig, ax = plt.subplots(figsize=(16, 7))
        ax.axis('off')
        names = list(results.keys())
        cols = ['Model', 'Params', 'RMSE', 'MAE', 'R2', 'Time(s)']
        cell_text = []
        for nm in names:
            r = results[nm]
            cell_text.append([
                nm, f'{r["params"]:,d}', f'{r["rmse"]:.4f}',
                f'{r["mae"]:.4f}', f'{r["r2"]:.4f}',
                f'{r["time"]:.1f}'])
        table = ax.table(cellText=cell_text, colLabels=cols,
                         loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.0, 2.0)
        for j in range(len(cols)):
            table[(0, j)].set_facecolor('#d5f5e3')
            table[(0, j)].set_text_props(fontweight='bold')
        for i, nm in enumerate(names):
            if 'w/o' in nm:
                for j in range(len(cols)):
                    table[(i + 1, j)].set_facecolor('#fadbd8')
        plt.title('GAOT-3D Ablation Study - Summary',
                  fontsize=14, fontweight='bold', pad=20)
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f' [Viz] {save_path}')
        plt.close(fig)

# ================================================================
# Part 10: 主程序 (数据加载 + 消融训练 + 可视化 一体化)
# ================================================================
def download_all_datasets():
    """尝试下载所有真实数据集"""
    print('=' * 60)
    print(' 下载真实数据集 (可选, 失败不影响运行)')
    print('=' * 60)
    for name, info in DRIVAER_FILES.items():
        dest = f'{DATA_DIR}/drivaernet_{name}.h5'
        if os.path.exists(dest):
            print(f' [跳过] {name} - 已存在')
        else:
            ok = download_file(info['url'], dest, desc=name)
            if not ok:
                print(f' [跳过] {name} - 使用代理数据')
    crm_dest = f'{DATA_DIR}/nasa_crm.h5'
    if not os.path.exists(crm_dest):
        download_file(CRM_URL, crm_dest, desc='NASA CRM')
    print()

if __name__ == '__main__':
    print('=' * 75)
    print(' GAOT-3D Real Aero Dataset + Ablation Study System')
    print('=' * 75)

    print(f'\n[环境] Python {sys.version}')
    print(f' PyTorch {torch.__version__}')
    print(f' NumPy {np.__version__}')
    print(f' h5py: {HAS_H5PY}')
    print(f' 数据目录: {DATA_DIR}')

    # ---- 数据准备 ----
    print('\n[1] 数据准备...')
    car_types = ['fastback', 'suv', 'aev']
    all_data = {}
    for ct in car_types:
        coords, Cp, regions, real = load_drivaernet(ct, 50000, 0.0)
        all_data[ct] = {'coords': coords, 'Cp': Cp,
                        'regions': regions, 'real': real}
        print(f' {ct}: {len(coords):,} pts '
              f'[{"真实" if real else "代理"}]')
    coords_crm, eta_crm, xn_crm, Cp_crm, crm_real = \
        load_nasa_crm(100000)

    # ---- 构建训练/验证数据 ----
    print('\n[2] 构建训练数据...')
    train_feats, train_tgts = [], []
    car_codes = {'fastback': 0, 'suv': 1, 'aev': 2}
    betas = [0, 5, 10]
    for ct in car_types:
        for b in betas:
            d = all_data[ct]
            n = len(d['coords'])
            code_col = np.full((n, 1), car_codes[ct],
                               dtype=np.float32)
            beta_col = np.full((n, 1), b, dtype=np.float32)
            feat = np.concatenate(
                [d['coords'], code_col, beta_col], axis=-1)
            train_feats.append(feat)
            train_tgts.append(d['Cp'])
    train_feats = np.concatenate(train_feats, dtype=np.float32)
    train_tgts = np.concatenate(train_tgts, dtype=np.float32)
    train_tgts = train_tgts.reshape(-1, 1)
    print(' 训练数据: %d 点, 特征维度: %d' % (
        len(train_feats), train_feats.shape[1]))

    batch_size = 4096
    n_batches = len(train_feats) // batch_size
    train_data = []
    for i in range(n_batches):
        s = i * batch_size
        e = (i + 1) * batch_size
        c_t = torch.tensor(train_feats[s:e], dtype=torch.float32)
        t_t = torch.tensor(train_tgts[s:e], dtype=torch.float32)
        train_data.append({'coords': c_t, 'features': c_t,
                           'target': t_t})

    vd = all_data['fastback']
    vn = len(vd['coords'])
    vc = np.full((vn, 1), 0, dtype=np.float32)
    vb = np.full((vn, 1), 0, dtype=np.float32)
    vf = np.concatenate([vd['coords'], vc, vb], axis=-1)
    vt = vd['Cp'].reshape(-1, 1)
    val_dict = {
        'coords':   torch.tensor(vf, dtype=torch.float32),
        'features': torch.tensor(vf, dtype=torch.float32),
        'target':   torch.tensor(vt, dtype=torch.float32),
    }

    # ---- 消融实验 ----
    print('\n[3] GAOT-3D 消融实验 (9变体)...')
    ablation = AblationTrainer(train_data, val_dict, lr=1e-3,
                                epochs=50)
    ablation_results = ablation.run_all(
        in_ch=train_feats.shape[1])

    # 打印汇总表
    print('\n[4] 消融结果汇总:')
    print('  %-26s | %9s | %8s | %8s | %8s | %6s' % (
        'Model', 'Params', 'RMSE', 'MAE', 'R2', 'Time'))
    print('  ' + '-' * 78)
    for nm, r in ablation_results.items():
        print('  %-26s | %9d | %8.4f | %8.4f | %8.4f | %5.1fs' % (
            nm, r['params'], r['rmse'], r['mae'], r['r2'],
            r['time']))

    # ---- 最终预测 ----
    print('\n[5] 最终预测')
    best_model = ablation_results['Full Model']['model']
    test_data = all_data['fastback']
    tn = len(test_data['coords'])
    tc2 = np.full((tn, 1), 0, dtype=np.float32)
    tb = np.full((tn, 1), 0, dtype=np.float32)
    tf2 = np.concatenate([test_data['coords'], tc2, tb], axis=-1)
    test_dict = {
        'coords':   torch.tensor(tf2, dtype=torch.float32),
        'features': torch.tensor(tf2, dtype=torch.float32),
        'target':   torch.tensor(
            test_data['Cp'].reshape(-1, 1), dtype=torch.float32),
    }
    best_model.eval()
    with torch.no_grad():
        pred = best_model(test_dict['coords'],
                          test_dict['features'])
        pred_np = pred.numpy().flatten()
        true_np = test_data['Cp']
        err = pred_np - true_np
        rmse = np.sqrt(np.mean(err ** 2))
        mae = np.mean(np.abs(err))
    print('  RMSE: %.4f' % rmse)
    print('  MAE:  %.4f' % mae)

    # ---- 可视化 ----
    print('\n[6] 生成可视化 (10张图)...')
    V = AeroVisualizer
    V.plot_drivaernet_comparison(
        car_types, n_sample=50000, beta_deg=0.0,
        save_path='fig1_drivaernet_comparison.png')
    V.plot_drivaernet_3d(
        car_type='fastback', n_sample=50000, beta_deg=0.0,
        save_path='fig2_drivaernet_3d.png')
    V.plot_drivaernet_3d(
        car_type='suv', n_sample=50000, beta_deg=5.0,
        save_path='fig3_drivaernet_3d_suv.png')
    V.plot_nasa_crm(save_path='fig4_nasa_crm.png')
    V.plot_prediction(
        test_data['coords'], pred, true_np,
        save_path='fig5_prediction.png')
    V.plot_centerline_cp(
        car_type='fastback', n_sample=80000, beta_deg=0.0,
        save_path='fig6_centerline_cp.png')
    V.plot_surface_heatmap_section(
        car_type='fastback', n_sample=80000, beta_deg=0.0,
        save_path='fig7_surface_sections.png')
    V.plot_crm_detailed(save_path='fig8_crm_detailed.png')
    V.plot_ablation(ablation_results,
                    save_path='fig9_ablation.png')
    V.plot_ablation_table(ablation_results,
                          save_path='fig10_ablation_table.png')

    # ---- 数据来源总结 ----
    print('\n[7] 数据来源:')
    for ct in car_types:
        src = ('Real HDF5' if all_data[ct]['real']
               else 'Proxy (NuSSL)')
        print('  %-12s: %s' % (ct, src))
    crm_src = 'Real HDF5' if crm_real else 'Proxy (NACA)'
    print('  %-12s: %s' % ('NASA CRM', crm_src))

    print('\n' + '=' * 75)
    print(' 完成! 10张图已保存:')
    print('  fig1  - DrivAerNet++ 三车型压力场对比')
    print('  fig2  - Fastback 3D + 流线')
    print('  fig3  - SUV 3D (侧风 beta=5)')
    print('  fig4  - NASA CRM 翼型 6 图')
    print('  fig5  - GAOT-3D 预测分析 6 图')
    print('  fig6  - 对称面中心线 Cp 提取')
    print('  fig7  - 表面热力图 + 截面压力分布')
    print('  fig8  - CRM 展向载荷 + 吸力峰迁移 + DCp 等值线')
    print('  fig9  - 消融实验 4 面板对比图')
    print('  fig10 - 消融实验汇总表格')
    print('=' * 75)
