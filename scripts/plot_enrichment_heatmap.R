#!/usr/bin/env Rscript
# 模块功能富集热图 — pheatmap
# 用法: Rscript plot_enrichment_heatmap.R <enrichment.tsv> <top_terms.tsv> <out_prefix>

args <- commandArgs(trailingOnly = TRUE)
enrich_path <- args[1]
sig_path    <- args[2]
out_prefix  <- args[3]

library(pheatmap)

# ── 读数据 ──
enrich <- read.table(enrich_path, header = TRUE, row.names = 1, sep = "\t", check.names = FALSE)
sig    <- read.table(sig_path, header = TRUE, sep = "\t")

# ── 拆分列 ──
cols_all <- colnames(enrich)
cols_cog_kogo <- grep("^(COG|KO|GO)_", cols_all, value = TRUE)
cols_pfam     <- grep("^PFAM_", cols_all, value = TRUE)

# COG → KO → GO 排序
sort_cog_kogo <- function(x) {
  prefix <- sub("_.*", "", x)
  order(match(prefix, c("COG", "KO", "GO")), x)
}
cols_cog_kogo <- cols_cog_kogo[sort_cog_kogo(cols_cog_kogo)]

# ── log2 变换 ──
transform_data <- function(data) {
  mat <- as.matrix(data)
  mat_log2 <- mat
  mat_log2[mat <= 1e-6] <- -10
  mat_log2[mat > 1e-6]  <- log2(mat[mat > 1e-6])
  mat_log2
}

# ── 标注矩阵 (log2FC, 两位小数) ──
make_annot <- function(mat_raw, mat_log2) {
  annot <- matrix(sprintf("%.2f", mat_log2), nrow = nrow(mat_raw))
  annot[mat_raw <= 1e-6] <- "0.00"
  # 加显著性星号
  if (nrow(sig) > 0) {
    for (k in seq_len(nrow(sig))) {
      mod <- as.character(sig[k, "module"])
      feat <- sig[k, "feature"]
      if (mod %in% rownames(mat_raw) && feat %in% colnames(mat_raw)) {
        i <- which(rownames(mat_raw) == mod)
        j <- which(colnames(mat_raw) == feat)
        p  <- sig[k, "p_adj"]
        star <- if (p < 0.001) "***" else if (p < 0.01) "**" else if (p < 0.05) "*" else ""
        if (star != "") {
          annot[i, j] <- paste0(annot[i, j], "\n", star)
        }
      }
    }
  }
  annot
}

# ── 绘图函数 ──
plot_panel <- function(data, title, outfile) {
  mat_raw   <- as.matrix(data)
  mat_log2  <- transform_data(data)
  annot_mat <- make_annot(mat_raw, mat_log2)

  # 行名 = M0, M1, ...
  rn <- paste0("M", rownames(data))

  # 色阶: 对称
  valid <- mat_log2[mat_raw > 1e-6]
  vlim  <- max(quantile(abs(valid), 0.95, na.rm = TRUE), 2)

  breaks <- seq(-vlim, vlim, length.out = 101)
  colors <- colorRampPalette(c("darkblue", "blue", "white", "red", "darkred"))(100)

  ncols <- ncol(data)
  cell_w <- max(12, ncols * 0.3)
  cell_h <- max(8, nrow(data) * 0.5)

  pdf(outfile, width = cell_w, height = cell_h)
  pheatmap(mat_log2,
           color = colors,
           breaks = breaks,
           cluster_rows = FALSE,
           cluster_cols = FALSE,
           display_numbers = annot_mat,
           number_color = "black",
           fontsize_number = 7,
           fontsize_col = 8,
           fontsize_row = 10,
           angle_col = 90,
           labels_row = rn,
           main = title,
           legend_labels = "log2(FC)",
           border_color = "#eeeeee")
  dev.off()
  cat(sprintf("[绘图] %s → %s\n", title, outfile))
}

# ── 出图 ──
if (length(cols_cog_kogo) > 0) {
  plot_panel(enrich[, cols_cog_kogo, drop = FALSE],
             "Enrichment: COG + KO + GO",
             paste0(out_prefix, "_cog_kogo.pdf"))
}

if (length(cols_pfam) > 0) {
  plot_panel(enrich[, cols_pfam, drop = FALSE],
             "Enrichment: Pfam Clans",
             paste0(out_prefix, "_pfam.pdf"))
}
