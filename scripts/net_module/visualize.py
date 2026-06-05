"""
可视化 — 功能模块分析的图表输出

产出:
  - embedding_umap.pdf:   嵌入空间 UMAP 图 (按模块着色)
  - module_network.pdf:   关键基因 ggClusterNet 风格环形网络图
  - enrichment_heatmap.pdf: 模块功能富集热图 (log2 fold-change, 0=白)
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional
import warnings
warnings.filterwarnings("ignore")


def plot_umap_embedding(
    umap_coords: np.ndarray,
    module_assignments: pd.DataFrame,
    output_path: Optional[str] = None,
):
    """绘制嵌入空间 UMAP 散点图 (按模块着色)"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = module_assignments["module"].values
    unique_mods = sorted(set(labels))
    mod_sizes = {m: int((labels == m).sum()) for m in unique_mods}
    n_mods = max(len(unique_mods), 1)
    _umap_colors = ["#4E79A7", "#F28E2B", "#59A14F", "#76B7B2",
                    "#B07AA1", "#EDC948", "#E15759", "#9C755F"]
    colors = [_umap_colors[i % len(_umap_colors)] for i in range(n_mods)]

    fig, ax = plt.subplots(figsize=(12, 10))

    for i, mod in enumerate(unique_mods):
        mask = labels == mod
        n_pts = mask.sum()
        alpha = 0.25 if mod == 0 else 0.75
        size = 4 if mod == 0 else 10
        zorder = 1 if mod == 0 else 2
        ax.scatter(
            umap_coords[mask, 0], umap_coords[mask, 1],
            c=[colors[i]], label=f"M{mod} (n={n_pts})",
            s=size, alpha=alpha, edgecolors="none", zorder=zorder,
        )
        cx, cy = umap_coords[mask, 0].mean(), umap_coords[mask, 1].mean()
        ax.annotate(f"M{mod}", (cx, cy), fontsize=9, fontweight="bold",
                   color=colors[i], ha="center", va="center",
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                            edgecolor=colors[i], alpha=0.85))

    ax.legend(loc="upper right", fontsize=8, ncol=2, markerscale=2)
    ax.set_title("Functional Module Embedding (UMAP)", fontsize=14, fontweight="bold")
    ax.set_xlabel("UMAP-1"); ax.set_ylabel("UMAP-2")
    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"[绘图] UMAP 嵌入图 → {output_path}")
    plt.close()
    return fig


def plot_keystone_subnetwork(
    module_assignments: pd.DataFrame,
    adj_matrix: np.ndarray,
    gene_names: list,
    output_path: Optional[str] = None,
    eggnog_path: Optional[str] = None,
    corr_matrix: Optional[np.ndarray] = None,
    n_per_module: int = 30,
    edge_keep_pct: float = 5.0,
    edge_keep_pct_neg: float = 5.0,
    edge_min_r: float = 0.4,
    edge_min_r_neg: float = 0.4,
    beta: Optional[int] = None,
    annotated_set: set = None,
):
    """
    ggClusterNet 风格环形网络图:
      - 每个模块选 top-30 hub (按 degree)
      - 边过滤: 正边 top edge_keep_pct% |r|, 负边 top edge_keep_pct_neg% |r|
      - 标签: eggNOG gene_name > COG_category > gene_id
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    gene_to_idx = {g: i for i, g in enumerate(gene_names)}
    assign = module_assignments.set_index("gene")

    # ── eggNOG 注释 ──
    gene_cog = {}; gene_desc = {}; gene_pname = {}
    if eggnog_path and Path(eggnog_path).exists():
        with open(eggnog_path) as f:
            i_q = i_cat = i_desc = i_pname = 0
            for line in f:
                if line.startswith("##"): continue
                if line.startswith("#query"):
                    h = line.strip().split("\t")
                    try:
                        i_q = h.index("#query"); i_cat = h.index("COG_category")
                        i_desc = h.index("Description"); i_pname = h.index("Preferred_name")
                    except ValueError: pass
                    continue
                p = line.strip().split("\t")
                gid = p[i_q]
                if len(p) > max(i_q, i_cat, i_desc, i_pname):
                    if p[i_cat].strip() not in ("", "-") and gid not in gene_cog:
                        gene_cog[gid] = p[i_cat].strip()
                    if p[i_desc].strip() not in ("", "-") and gid not in gene_desc:
                        gene_desc[gid] = p[i_desc].strip()
                    if p[i_pname].strip() not in ("", "-") and gid not in gene_pname:
                        gene_pname[gid] = p[i_pname].strip()

    # ── 每个模块选 top-N hub (按 degree) ──
    degrees = (adj_matrix != 0).sum(axis=1)
    mod_all = {}
    for k, gid in enumerate(gene_names):
        m = int(assign.loc[gid, "module"]) if gid in assign.index else -1
        mod_all.setdefault(m, []).append((k, gid, int(degrees[k])))

    _color_palette = [
        "#4E79A7", "#F28E2B", "#59A14F", "#76B7B2",
        "#B07AA1", "#EDC948", "#17BECF", "#8C564B",
    ]
    selected = []
    mod_colors_map = {}
    for mi, mod_id in enumerate(sorted(mod_all.keys())):
        genes = sorted(mod_all[mod_id], key=lambda x: -x[2])[:n_per_module]
        selected.extend(genes)
        mod_colors_map[mod_id] = _color_palette[mi % len(_color_palette)]

    N = len(selected)
    selected_idx = [s[0] for s in selected]
    selected_genes = [gene_names[i] for i in selected_idx]

    def_gray = "#aaaaaa"

    # ── 子图邻接矩阵 ──
    sub_adj = adj_matrix[np.ix_(selected_idx, selected_idx)].copy()

    # ── 边过滤: 正/负分开, 全尺度百分位 ──
    r_pos_th = r_neg_th = edge_min_r
    if corr_matrix is not None:
        n_full = corr_matrix.shape[0]
        r_pos_all, r_neg_all = [], []
        for ci in range(n_full):
            for cj in range(ci + 1, n_full):
                rv = corr_matrix[ci, cj]
                if rv > 0: r_pos_all.append(rv)
                elif rv < 0: r_neg_all.append(abs(rv))
        r_pos_all.sort(reverse=True); r_neg_all.sort(reverse=True)

        if r_pos_all:
            n_keep = max(1, int(len(r_pos_all) * edge_keep_pct / 100))
            r_pos_th = max(r_pos_all[min(n_keep-1, len(r_pos_all)-1)], edge_min_r)
        if r_neg_all:
            n_keep = max(1, int(len(r_neg_all) * edge_keep_pct_neg / 100))
            r_neg_th = max(r_neg_all[min(n_keep-1, len(r_neg_all)-1)], edge_min_r_neg)

        print(f"[Net] 正边 top {edge_keep_pct}% → |r|≥{r_pos_th:.2f}, "
              f"负边 top {edge_keep_pct_neg}% → |r|≥{r_neg_th:.2f}")

        sub_corr = corr_matrix[np.ix_(selected_idx, selected_idx)]
        for ki in range(N):
            for kj in range(ki + 1, N):
                rv = sub_corr[ki, kj]
                if (rv > 0 and rv < r_pos_th) or (rv < 0 and abs(rv) < r_neg_th):
                    sub_adj[ki, kj] = sub_adj[kj, ki] = 0

    edge_src = f"Pos |r|≥{r_pos_th:.2f}, Neg |r|≥{r_neg_th:.2f} ({int((sub_adj != 0).sum()/2)} edges)"
    print(f"[Net] {edge_src}")

    # ── 按模块分组 ──
    records = []
    for s in selected:
        records.append({"gene": s[1], "module": int(assign.loc[s[1], "module"]) if s[1] in assign.index else -1, "deg": s[2]})
    mod_groups = {}
    for rec in records:
        mod_groups.setdefault(rec["module"], []).append(rec)
    for g in mod_groups.values():
        g.sort(key=lambda x: -x["deg"])
    mod_ids_sorted = sorted(mod_groups.keys(), key=lambda m: -len(mod_groups[m]))
    n_modules = len(mod_ids_sorted)

    # ── 布局 (放大环) ──
    base_ring_radius = 4.5; ring_scale = 0.65
    module_ring_radii = {}
    for mod_id in mod_ids_sorted:
        n_nodes = len(mod_groups[mod_id])
        module_ring_radii[mod_id] = base_ring_radius + ring_scale * np.sqrt(n_nodes)

    max_mod_ring = max(module_ring_radii.values())
    polygon_radius = max_mod_ring * 3.5
    mod_centers = {}
    for i, mod_id in enumerate(mod_ids_sorted):
        angle = 2 * np.pi * i / n_modules - np.pi / 2
        mod_centers[mod_id] = np.array([polygon_radius * np.cos(angle), polygon_radius * np.sin(angle)])

    gene_pos = {}
    for mod_id in mod_ids_sorted:
        cx, cy = mod_centers[mod_id]; ring_r = module_ring_radii[mod_id]
        nodes = mod_groups[mod_id]
        for j, rec in enumerate(nodes):
            a = 2 * np.pi * j / len(nodes)
            gene_pos[rec["gene"]] = (cx + ring_r * np.cos(a), cy + ring_r * np.sin(a))

    # ── 绘布 ──
    fig, ax = plt.subplots(figsize=(24, 22))
    ax.set_aspect("equal"); ax.set_facecolor("white")

    for mod_id in mod_ids_sorted:
        cx, cy = mod_centers[mod_id]; ring_r = module_ring_radii[mod_id]
        color = mod_colors_map.get(mod_id, def_gray)
        ax.add_patch(plt.Circle((cx, cy), ring_r, fill=False, color=color,
                     linewidth=1.5, linestyle="--", alpha=0.30, zorder=0))

    # ── 边 ──
    edge_pairs = []
    for ki in range(N):
        for kj in range(ki + 1, N):
            w = sub_adj[ki, kj]
            if w != 0:
                edge_pairs.append((selected_genes[ki], selected_genes[kj], w))

    if edge_pairs:
        w_abs = [abs(e[2]) for e in edge_pairs]
        w_min, w_max = min(w_abs), max(w_abs)
        for g1, g2, w in edge_pairs:
            x1, y1 = gene_pos[g1]; x2, y2 = gene_pos[g2]
            aw = abs(w)
            lw = 0.3 + 3.0 * (aw - w_min) / max(w_max - w_min, 1e-6)
            alpha = 0.15 + 0.55 * (aw - w_min) / max(w_max - w_min, 1e-6)
            color = "#D62728" if w > 0 else "#1F77B4"
            ax.plot([x1, x2], [y1, y2], color=color, linewidth=lw, alpha=alpha, zorder=1)

    # ── 节点 (放大) ──
    all_records = [rec for g in mod_groups.values() for rec in g]
    deg_vals = np.array([rec["deg"] for rec in all_records])
    if deg_vals.max() > deg_vals.min():
        sizes = 100 + 900 * (deg_vals - deg_vals.min()) / (deg_vals.max() - deg_vals.min())
    else:
        sizes = np.full(len(all_records), 500)

    for i, rec in enumerate(all_records):
        x, y = gene_pos[rec["gene"]]
        color = mod_colors_map.get(rec["module"], def_gray)
        ax.scatter(x, y, s=sizes[i], c=color, edgecolors="black",
                   linewidths=0.5, zorder=5, alpha=0.95)

    # ── 标签: gene_name > COG > gene_id ──
    for rec in all_records:
        x, y = gene_pos[rec["gene"]]; gid = rec["gene"]
        pname = gene_pname.get(gid, "")
        desc = gene_desc.get(gid, "")
        cog = gene_cog.get(gid, "")
        if pname:
            label = pname[:20]
        elif desc:
            label = desc[:20]
        elif cog:
            label = f"COG:{cog}"
        else:
            short = gid.split("|")[-1]; parts = short.split("_", 1)
            label = parts[1] if len(parts) == 2 else short[:12]
        font_size = max(4.5, 7.5 * (rec["deg"] / max(deg_vals.max(), 1)))
        ax.annotate(label, (x, y), fontsize=font_size, ha="center", va="center",
                   color="black", fontweight="bold", zorder=6)

    # ── 模块标签 ──
    for mod_id in mod_ids_sorted:
        cx, cy = mod_centers[mod_id]; n_nodes = len(mod_groups[mod_id])
        ax.annotate(f"M{mod_id}\n({n_nodes})", (cx, cy), fontsize=10, fontweight="bold",
                   ha="center", va="center", color=mod_colors_map.get(mod_id, def_gray),
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                            edgecolor=mod_colors_map.get(mod_id, def_gray), alpha=0.88), zorder=10)

    # ── 图例 ──
    from matplotlib.lines import Line2D
    legend_items = []
    for mod_id in mod_ids_sorted:
        legend_items.append(mpatches.Patch(facecolor=mod_colors_map[mod_id],
            edgecolor="black", linewidth=0.8, label=f"M{mod_id} ({len(mod_groups[mod_id])} genes)"))
    pos_edge = int((sub_adj > 0).sum() / 2); neg_edge = int((sub_adj < 0).sum() / 2)
    legend_items.append(Line2D([0], [0], color="#D62728", linewidth=2,
                        label=f"Positive (|r|≥{r_pos_th:.2f}, n={pos_edge})"))
    legend_items.append(Line2D([0], [0], color="#1F77B4", linewidth=2,
                        label=f"Negative (|r|≥{r_neg_th:.2f}, n={neg_edge})"))
    ax.legend(handles=legend_items, loc="lower left", fontsize=8,
             title="Modules & Edges", title_fontsize=9, framealpha=0.92)

    n_edges_total = int((sub_adj != 0).sum() / 2)
    ax.set_title(
        f"Keystone Gene Co-expression Subnetwork\n"
        f"({N} genes, {n_modules} modules, {n_edges_total} edges, "
        f"soft-weighted β={beta if beta else 6})",
        fontsize=14, fontweight="bold", pad=18)
    ax.axis("off")

    plt.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.05)
    all_coords = np.array(list(gene_pos.values()))
    margin = 6.0
    ax.set_xlim(all_coords[:, 0].min() - margin, all_coords[:, 0].max() + margin)
    ax.set_ylim(all_coords[:, 1].min() - margin, all_coords[:, 1].max() + margin)

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white", edgecolor="none")
        print(f"[绘图] 关键基因网络 (ggClusterNet 风格) → {output_path}")
    plt.close()
    return fig


def _plot_heatmap_panel(data, title, output_path, sig_df=None):
    """热图: log2(FC), seaborn, vmin=-vmax 对称居中"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    if data.empty:
        return

    raw = data.values.astype(float)

    # 去掉全零行/列 (max FC < 0.01 视为无信息)
    data = data.loc[(raw > 0.01).any(axis=1), (raw > 0.01).any(axis=0)]
    raw = data.values.astype(float)
    if raw.size == 0:
        return

    # 颜色: 真实 log2(FC), FC=0 → -inf → 替换为 -10 (色阶 clip 到 -3, 最深蓝)
    with np.errstate(divide="ignore"):
        dl = np.log2(raw)
    dl[raw <= 1e-6] = -10
    vmax = 5

    # 标注: log2FC
    annot = pd.DataFrame("", index=data.index, columns=data.columns)
    for i in range(len(data.index)):
        for j in range(len(data.columns)):
            annot.iloc[i, j] = f"{dl[i, j]:.2f}"
    if sig_df is not None and not sig_df.empty:
        for _, row in sig_df.iterrows():
            if row.get("p_adj", 1.0) < 0.05:
                m, f = row.get("module"), row.get("feature")
                if m in annot.index and f in annot.columns:
                    p = row["p_adj"]
                    star = "***" if p < 0.001 else "**" if p < 0.01 else "*"
                    annot.loc[m, f] += f"\n{star}"

    fig, ax = plt.subplots(figsize=(max(10, len(data.columns)*0.55), max(5, len(data)*0.85)))
    sns.heatmap(pd.DataFrame(dl, index=data.index, columns=data.columns),
                cmap="RdBu_r", center=0, vmin=-3, vmax=vmax,
                annot=annot.values, fmt="", ax=ax,
                linewidths=0.3, linecolor="#eeeeee",
                cbar_kws={"label": "log2(Fold Change)", "shrink": 0.7},
                xticklabels=True, yticklabels=True, annot_kws={"fontsize": 6})
    ax.set_xticklabels(list(data.columns), rotation=90, fontsize=8, ha="center")
    ax.set_yticklabels(list(data.index), rotation=0, fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel(""); ax.set_ylabel("")
    plt.tight_layout(rect=[0, 0.25, 1, 1])
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"[绘图] {title} → {output_path}")
    plt.close()


def plot_enrichment_heatmap(
    enrichment_df: pd.DataFrame,
    output_path: Optional[str] = None,
    max_features: int = 30,
    sig_df: Optional[pd.DataFrame] = None,
):
    """模块功能富集热图: COG→KO→GO 和 PFAM 分开"""
    if enrichment_df.empty:
        return

    cols_all = list(enrichment_df.columns)

    # Panel 1: COG → KO → GO (严格按此顺序)
    def _sort_key(c):
        prefix = c.split("_", 1)[0] if "_" in c else c
        order = {"COG": 0, "KO": 1, "GO": 2}
        return (order.get(prefix, 99), c)

    panel1_cols = sorted(
        [c for c in cols_all if not c.startswith("PFAM_")], key=_sort_key
    )
    if panel1_cols:
        out1 = output_path.replace(".pdf", "_cog_kogo.pdf") if output_path else None
        _plot_heatmap_panel(enrichment_df[panel1_cols],
                            "Enrichment: COG + KO + GO", out1, sig_df)

    # Panel 2: Pfam
    panel2_cols = sorted([c for c in cols_all if c.startswith("PFAM_")])
    if panel2_cols:
        out2 = output_path.replace(".pdf", "_pfam.pdf") if output_path else None
        _plot_heatmap_panel(enrichment_df[panel2_cols],
                            "Enrichment: Pfam Clans", out2, sig_df)


def plot_dotplot(
    enrichment_df: pd.DataFrame,
    sig_df: pd.DataFrame,
    output_path: Optional[str] = None,
    n_features: int = 10,
):
    """气泡图: x=功能特征, y=模块, 颜色=log2FC, 大小=-log10(p_adj)"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if enrichment_df.empty or sig_df.empty:
        return

    # 每模块取 top-N 按 |log2FC|
    sig = sig_df.copy()
    sig["abs_l2fc"] = np.abs(np.log2(sig["fold_change"].clip(0.01)))
    sig = sig.sort_values(["module", "abs_l2fc"], ascending=[True, False])
    sig = sig.groupby("module").head(n_features)

    # 构建面板数据
    rows = []
    for _, r in sig.iterrows():
        mod = r["module"]
        feat = r["feature"]
        if feat in enrichment_df.columns and mod in enrichment_df.index:
            fc = enrichment_df.loc[mod, feat]
            with np.errstate(divide="ignore"):
                l2 = np.log2(fc) if fc > 1e-6 else -10
            rows.append({
                "module": f"M{mod}",
                "feature": feat,
                "log2FC": l2,
                "p_adj": r["p_adj"],
                "nlp": -np.log10(max(r["p_adj"], 1e-10)),
            })

    if not rows:
        return

    df = pd.DataFrame(rows)
    df["module"] = pd.Categorical(df["module"], sorted(df["module"].unique(), key=lambda x: int(x[1:])))
    feat_order = df.groupby("feature")["log2FC"].apply(lambda x: x.abs().max()).sort_values(ascending=False).index
    df["feature"] = pd.Categorical(df["feature"], feat_order)

    # 色阶
    v = max(df["log2FC"].abs().max(), 3)
    norm = plt.Normalize(-v, v)

    fig_w = max(10, len(feat_order) * 0.4)
    fig_h = max(5, df["module"].nunique() * 0.5)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    sc = ax.scatter(df["feature"], df["module"],
                    s=df["nlp"] * 15, c=df["log2FC"],
                    cmap="RdBu_r", norm=norm, edgecolors="grey", linewidths=0.3)

    cbar = plt.colorbar(sc, ax=ax, shrink=0.8, label="log2(Fold Change)")
    ax.set_xlabel(""); ax.set_ylabel("")
    ax.set_title("Module Functional Enrichment (Dot Plot)", fontsize=13, fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=10)
    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"[绘图] 气泡图 → {output_path}")
    plt.close()


def generate_all_figures(
    umap_coords: np.ndarray,
    module_assignments: pd.DataFrame,
    adj_matrix: np.ndarray,
    gene_names: list,
    enrichment_df: pd.DataFrame,
    output_dir: str,
    sig_df: Optional[pd.DataFrame] = None,
    eggnog_path: Optional[str] = None,
    corr_matrix: Optional[np.ndarray] = None,
    beta: Optional[int] = None,
    edge_keep_pct: float = 5.0,
    edge_keep_pct_neg: float = 5.0,
    edge_min_r: float = 0.4,
    edge_min_r_neg: float = 0.4,
    annotated_set: set = None,
):
    """生成全部图表"""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    plot_umap_embedding(umap_coords, module_assignments, output_path=str(out / "embedding_umap.pdf"))
    plot_keystone_subnetwork(module_assignments, adj_matrix, gene_names,
                             output_path=str(out / "keystone_circos_gsage.pdf"),
                             eggnog_path=eggnog_path,
                             corr_matrix=corr_matrix,
                             beta=beta,
                             edge_keep_pct=edge_keep_pct,
                             edge_keep_pct_neg=edge_keep_pct_neg,
                             edge_min_r=edge_min_r,
                             edge_min_r_neg=edge_min_r_neg,
                             annotated_set=annotated_set)
    plot_enrichment_heatmap(enrichment_df, output_path=str(out / "enrichment_heatmap.pdf"),
                            sig_df=sig_df)
    if sig_df is not None and not sig_df.empty:
        plot_dotplot(enrichment_df, sig_df, output_path=str(out / "enrichment_dotplot.pdf"))
