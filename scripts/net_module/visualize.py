"""
可视化 — 功能模块分析的图表输出

产出:
  - embedding_umap.pdf:   嵌入空间 UMAP 图 (按模块着色)
  - module_network.pdf:   关键基因 Circos 风格同心圆网络图
  - enrichment_heatmap.pdf: 模块功能富集热图 (log2 fold-change + 数值标注 + 显著性)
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

    fig, ax = plt.subplots(figsize=(12, 10))

    colors = plt.cm.tab10(np.linspace(0, 1, max(len(unique_mods), 1)))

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

    for i, mod in enumerate(unique_mods):
        mask = labels == mod
        cx, cy = umap_coords[mask, 0].mean(), umap_coords[mask, 1].mean()
        ax.annotate(
            f"M{mod}", (cx, cy),
            fontsize=9, fontweight="bold",
            color=colors[i], ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                     edgecolor=colors[i], alpha=0.85),
        )

    ax.legend(loc="upper right", fontsize=8, ncol=2, markerscale=2)
    ax.set_title("Functional Module Embedding (UMAP)", fontsize=14, fontweight="bold")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")

    diag_text = (
        f"M0 (n={mod_sizes.get(0,0)}) — largest, may contain housekeeping | "
        f"M1 (n={mod_sizes.get(1,0)}) — second largest | "
        f"M2-M5 — compact, functionally specialized\n"
        f"UMAP: n_neighbors=30, min_dist=0.3, metric=cosine"
    )
    fig.text(0.02, 0.01, diag_text, fontsize=7, family="monospace",
             va="bottom", ha="left", color="gray")

    plt.tight_layout(rect=[0, 0.04, 1, 1])

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"[绘图] UMAP 嵌入图 → {output_path}")

    plt.close()
    return fig


def _bezier_curve(ax, x1, y1, x2, y2, lw=0.5):
    """两点间二次贝塞尔曲线, 控制点从中点径向外推"""
    from matplotlib.path import Path
    import matplotlib.patches as mpatches

    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    mr = np.sqrt(mx**2 + my**2)
    if mr > 0.01:
        cx, cy = mx * 1.3, my * 1.3
    else:
        cx, cy = mx, my

    verts = [(x1, y1), (cx, cy), (x2, y2)]
    codes = [Path.MOVETO, Path.CURVE3, Path.CURVE3]
    patch = mpatches.PathPatch(Path(verts, codes), facecolor="none",
                               edgecolor="#404040", linewidth=lw, alpha=0.55)
    ax.add_patch(patch)


def plot_keystone_subnetwork(
    module_assignments: pd.DataFrame,
    adj_matrix: np.ndarray,
    gene_names: list,
    output_path: Optional[str] = None,
    eggnog_path: Optional[str] = None,
    graphsage_emb_path: Optional[str] = None,
    n_hub: int = 30,
    n_bridge: int = 30,
):
    """
    Circos 风格同心圆网络图:
      - 选 top 60 基因按 degree
      - 颜色仅由模块决定, 统一节点大小
      - 内圈高 degree, 外圈低 degree
      - 标签外置沿圆周旋转
      - 边用贝塞尔曲线弧
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    gene_to_idx = {g: i for i, g in enumerate(gene_names)}
    assign = module_assignments.set_index("gene")

    # ── COG 注释 ──
    gene_cog = {}
    if eggnog_path and Path(eggnog_path).exists():
        with open(eggnog_path) as f:
            i_q, i_c = 0, 7
            for line in f:
                if line.startswith("##"): continue
                if line.startswith("#query"):
                    h = line.strip().split("\t")
                    try: i_q = h.index("#query"); i_c = h.index("COG_category")
                    except ValueError: pass
                    continue
                p = line.strip().split("\t")
                if len(p) > max(i_q, i_c) and p[i_c].strip() not in ("", "-"):
                    gene_cog[p[i_q]] = p[i_c].strip()

    # ── 选 top 80 基因按 Spearman degree (保持基因多样性) ──
    degrees = (adj_matrix != 0).sum(axis=1)
    top_k = 80
    selected_idx = sorted(np.argsort(degrees)[::-1][:top_k])
    N = len(selected_idx)

    # ── 构建子图邻接矩阵 (优先 GraphSAGE, 失败回退 Spearman) ──
    import os
    gs_path = None
    if graphsage_emb_path:
        # 尝试多种路径解析方式
        for candidate in [graphsage_emb_path,
                         os.path.join(os.path.dirname(__file__), "..", "..", graphsage_emb_path),
                         os.path.abspath(graphsage_emb_path)]:
            if os.path.isfile(candidate):
                gs_path = candidate
                break
    if gs_path is None:
        # 最后尝试相对默认路径
        default = os.path.join(os.getcwd(), "results", "network", "graphsage_embeddings.tsv")
        if os.path.isfile(default):
            gs_path = default

    if gs_path:
        try:
            from sklearn.metrics.pairwise import cosine_similarity
            emb_df = pd.read_csv(gs_path, sep="\t", index_col=0)
            emb_all = emb_df.values.astype(np.float32)
            idx_global = [gene_to_idx[gene_names[i]] for i in selected_idx]
            sim = cosine_similarity(emb_all[idx_global])
            sub_adj = np.where(np.abs(sim) >= 0.98, np.abs(sim), 0.0)
            np.fill_diagonal(sub_adj, 0.0)
            edge_src = "GraphSAGE |cos| > 0.98"
            print(f"[Circos] GraphSAGE edges: {int((sub_adj != 0).sum()/2)} edges (loaded from {gs_path})")
        except Exception as e:
            print(f"[Circos] GraphSAGE failed: {e}, falling back to Spearman")
            sub_adj = adj_matrix[np.ix_(selected_idx, selected_idx)]
            edge_src = "Spearman |r| > 0.6"
    else:
        sub_adj = adj_matrix[np.ix_(selected_idx, selected_idx)]
        edge_src = "Spearman |r| > 0.6"
        print(f"[Circos] No GraphSAGE file found, using Spearman edges")
    selected_genes = [gene_names[i] for i in selected_idx]

    # ── 模块配色 ──
    mod_colors = {
        1: "#1f77b4",  # Module 1 = Blue
        2: "#2ca02c",  # Module 2 = Green
        3: "#ff7f0e",  # Module 3 = Orange
        4: "#d62728",  # Module 4 = Red
        5: "#17becf",  # Module 5 = Light Cyan
    }
    def_gray = "#aaaaaa"

    # ── 构建记录 ──
    records = []
    for k in range(N):
        gid = selected_genes[k]
        m = int(assign.loc[gid, "module"]) if gid in assign.index else -1
        d = int(degrees[selected_idx[k]])
        cog = gene_cog.get(gid, "")
        records.append({"gene": gid, "module": m, "deg": d, "cog": cog})

    records.sort(key=lambda x: -x["deg"])

    # ── 3 层同心圆 ──
    n_layers = 3
    layer_sz = N // n_layers
    layers = []
    for li in range(n_layers):
        s = li * layer_sz
        e = s + layer_sz if li < n_layers - 1 else N
        layer = records[s:e]
        layer.sort(key=lambda x: x["module"])
        layers.append(layer)

    R1, R2, R3 = 3.0, 5.0, 7.0
    radii = [R1, R2, R3]

    # ── 角度 ──
    gene_pos = {}
    for li, layer in enumerate(layers):
        r = radii[li]
        for j, rec in enumerate(layer):
            a = 2 * np.pi * j / len(layer)
            gene_pos[rec["gene"]] = (a, r, r * np.cos(a), r * np.sin(a))

    # ── 绘布 ──
    fig, ax = plt.subplots(figsize=(18, 16))
    ax.set_xlim(-9, 9)
    ax.set_ylim(-9, 9)
    ax.set_aspect("equal")
    ax.set_facecolor("white")

    # 同心圆参考线
    for r in radii:
        ax.add_patch(plt.Circle((0, 0), r, fill=False, color="#cccccc",
                     linewidth=0.6, linestyle="--", zorder=0))

    # ── 边 ──
    edge_pairs = []
    for ki in range(N):
        for kj in range(ki + 1, N):
            w = sub_adj[ki, kj]
            if w != 0:
                edge_pairs.append((selected_genes[ki], selected_genes[kj], abs(w)))

    if edge_pairs:
        w_all = [e[2] for e in edge_pairs]
        w_min, w_max = min(w_all), max(w_all)
        for g1, g2, w in edge_pairs:
            lw = 0.3 + 1.5 * (w - w_min) / max(w_max - w_min, 1e-6)
            _, _, x1, y1 = gene_pos[g1]
            _, _, x2, y2 = gene_pos[g2]
            _bezier_curve(ax, x1, y1, x2, y2, lw=lw)

    # ── 节点: 放大, 颜色仅按模块, 黑色细边框 ──
    for rec in records:
        _, _, x, y = gene_pos[rec["gene"]]
        color = mod_colors.get(rec["module"], def_gray)
        ax.scatter(x, y, s=600, c=color, edgecolors="black",
                  linewidths=0.8, zorder=5, alpha=0.95)

    # ── 标签: 标注在节点上 ──
    for rec in records:
        _, _, x, y = gene_pos[rec["gene"]]
        short = rec["gene"].split("|")[-1]
        parts = short.split("_", 1)
        if len(parts) == 2:
            short = parts[1]
        txt = short + (f"\n[{rec['cog']}]" if rec["cog"] else "")
        ax.annotate(txt, (x, y), fontsize=5, ha="center", va="center",
                   color="black", fontweight="bold", zorder=6)

    # ── 图例 ──
    from matplotlib.lines import Line2D
    legend_items = []
    mod_counts = {m: sum(1 for r in records if r["module"] == m) for m in sorted(mod_colors)}
    mod_counts = {m: c for m, c in mod_counts.items() if c > 0}
    for m, cnt in mod_counts.items():
        legend_items.append(mpatches.Patch(
            facecolor=mod_colors[m], edgecolor="black", linewidth=0.8,
            label=f"Module {m} ({cnt} genes)"))

    ax.legend(handles=legend_items, loc="lower left", fontsize=8,
             title="Modules", title_fontsize=9, framealpha=0.92)

    ax.set_title(
        "Keystone Gene Co-expression Subnetwork\n"
        f"(Concentric Layout — {N} genes, {len(edge_pairs)} edges\n"
        f"Edges: {edge_src}, inner=high-degree hubs, outer=peripheral)",
        fontsize=14, fontweight="bold", pad=15)
    ax.axis("off")
    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight",
                   facecolor="white", edgecolor="none")
        print(f"[绘图] Circos 关键基因网络 → {output_path}")

    plt.close()
    return fig


def plot_enrichment_heatmap(
    enrichment_df: pd.DataFrame,
    output_path: Optional[str] = None,
    max_features: int = 30,
    sig_df: Optional[pd.DataFrame] = None,
):
    """模块功能富集热图: log2 fold-change 色阶 + 数值标注 + 显著性星号"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    if enrichment_df.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No enrichment data", ha="center", va="center",
                transform=ax.transAxes, fontsize=12)
        ax.set_title("Module Functional Enrichment (N/A)")
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        return fig

    top_feats = enrichment_df.std().nlargest(max_features).index
    data = enrichment_df[top_feats].copy()

    data_log2 = data.copy()
    for col in data_log2.columns:
        data_log2[col] = np.log2(data_log2[col].clip(lower=0.001))
    vmin, vmax = -4, 8
    data_log2 = data_log2.clip(lower=vmin, upper=vmax)

    annot = pd.DataFrame("", index=data.index, columns=data.columns)
    for mod in data.index:
        for feat in data.columns:
            val = data.loc[mod, feat]
            annot.loc[mod, feat] = f"{val:.1f}"

    if sig_df is not None and not sig_df.empty:
        sig_features = set(sig_df[sig_df["p_adj"] < 0.05]["feature"])
        for mod in data.index:
            for feat in data.columns:
                if feat in sig_features:
                    match = sig_df[(sig_df["module"] == mod) & (sig_df["feature"] == feat)]
                    if not match.empty:
                        p = match["p_adj"].values[0]
                        star = "***" if p < 0.001 else "**" if p < 0.01 else "*"
                        annot.loc[mod, feat] = annot.loc[mod, feat] + f"\n{star}"

    fig, ax = plt.subplots(figsize=(16, max(4.5, len(data) * 0.55)))
    sns.heatmap(data_log2, cmap="RdBu_r", center=0, vmin=vmin, vmax=vmax,
                annot=annot, fmt="", ax=ax, linewidths=0.5, linecolor="whitesmoke",
                cbar_kws={"label": "log2 Fold Change", "shrink": 0.8},
                xticklabels=True, yticklabels=True)
    ax.set_title(
        "Module Functional Enrichment Heatmap\n"
        "(log2 fold-change in cells, stars = FDR: *<0.05 **<0.01 ***<0.001)",
        fontsize=13, fontweight="bold")
    ax.set_xlabel("Functional Feature", fontsize=10)
    ax.set_ylabel("Module", fontsize=10)

    small_mods = [m for m in data.index if m not in (0, 1)]
    if small_mods:
        mod_names = ", ".join(f"M{m}" for m in small_mods)
        ax.annotate(
            f"Caution: {mod_names} have small sample sizes\n"
            "(enrichment fold-changes may be amplified)",
            xy=(1.01, 0.02), xycoords="axes fraction",
            fontsize=8, color="darkred", fontstyle="italic", va="bottom")

    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"[绘图] 富集热图 → {output_path}")

    plt.close()
    return fig


def generate_all_figures(
    umap_coords: np.ndarray,
    module_assignments: pd.DataFrame,
    adj_matrix: np.ndarray,
    gene_names: list,
    enrichment_df: pd.DataFrame,
    output_dir: str,
    sig_df: Optional[pd.DataFrame] = None,
    eggnog_path: Optional[str] = None,
):
    """生成全部图表"""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    plot_umap_embedding(umap_coords, module_assignments,
                        output_path=str(out / "embedding_umap.pdf"))
    plot_keystone_subnetwork(module_assignments, adj_matrix, gene_names,
                             output_path=str(out / "keystone_circos_gsage.pdf"),
                             eggnog_path=eggnog_path,
                             graphsage_emb_path=str(out / "graphsage_embeddings.tsv"))
    plot_enrichment_heatmap(enrichment_df,
                            output_path=str(out / "enrichment_heatmap.pdf"),
                            sig_df=sig_df)
