from pathlib import Path

import numpy as np

import snapatac2 as snap


def h5ad(dir=Path("./")):
    import uuid

    dir.mkdir(exist_ok=True)
    return str(dir / Path(str(uuid.uuid4()) + ".h5ad"))


def test_exclude():
    fragment_file = snap.datasets.pbmc500(downsample=True)

    data1 = snap.pp.import_fragments(
        fragment_file,
        chrom_sizes={
            chr: size
            for chr, size in snap.genome.hg38.chrom_sizes.items()
            if chr not in ["chr1", "chr10"]
        },
        sorted_by_barcode=False,
        min_num_fragments=0,
    )
    snap.pp.add_tile_matrix(data1, exclude_chroms=None)

    data2 = snap.pp.import_fragments(
        fragment_file,
        chrom_sizes=snap.genome.hg38,
        sorted_by_barcode=False,
        min_num_fragments=0,
    )
    snap.pp.add_tile_matrix(data2, exclude_chroms=["chr1", "chr10"])

    np.testing.assert_array_equal(data1.X.data, data2.X.data)
    np.testing.assert_array_equal(data1.obs_names, data2.obs_names)
    np.testing.assert_array_equal(data1.var_names, data2.var_names)


def pipeline(data, tmp_path):
    snap.metrics.frag_size_distr(data)
    snap.metrics.tsse(data, snap.genome.hg38)

    snap.pp.add_tile_matrix(data)

    snap.pp.filter_cells(data)
    snap.pp.select_features(data, whitelist=snap.datasets.cre_HEA())
    snap.pp.select_features(data, blacklist=snap.datasets.cre_HEA())
    snap.pp.select_features(data)

    snap.tl.spectral(data, sample_size=100)
    snap.tl.spectral(data)
    snap.pp.knn(data)
    snap.tl.leiden(data)

    snap.tl.macs3(data, groupby="leiden", call_broad_peaks=True)
    snap.tl.macs3(data, groupby="leiden")
    peaks = snap.tl.merge_peaks(data.uns["macs3"], snap.genome.hg38)

    snap.pp.make_gene_matrix(data, gene_anno=snap.genome.hg38)
    snap.pp.make_gene_matrix(data, use_x=True, gene_anno=snap.genome.hg38)

    snap.ex.export_coverage(data, groupby="leiden", out_dir=tmp_path)

    peak_mat = snap.pp.make_peak_matrix(data, use_rep=peaks["Peaks"])
    mask = np.random.choice(peak_mat.n_obs, 50, replace=False)
    leiden = data.obs["leiden"].to_numpy()
    leiden[mask] = None
    snap.tl.aggregate_X(peak_mat, groupby=leiden, normalize="RPKM")


def test_backed(tmp_path):
    fragment_file = snap.datasets.pbmc500(downsample=True)

    data = snap.pp.import_fragments(
        fragment_file,
        chrom_sizes=snap.genome.hg38,
        file=h5ad(tmp_path),
        sorted_by_barcode=False,
    )
    pipeline(data, tmp_path)


def test_in_memory(tmp_path):
    fragment_file = snap.datasets.pbmc500(downsample=True)

    data = snap.pp.import_fragments(
        fragment_file,
        chrom_sizes=snap.genome.hg38,
        sorted_by_barcode=False,
    )
    pipeline(data, tmp_path)
