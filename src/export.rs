use crate::utils::{AnnDataLike, parse_compression, read_genomic_ranges};
use snapatac2_core::{
    SnapData,
    export::{
        BedGraphOptions, CoverageOutputFormat, Exporter, Normalization, NormalizationOptions,
        OutputFiles,
    },
    feature_count::FragmentLengthFilter,
    utils,
};

use anndata::Backend;
use anndata_hdf5::H5;
use anyhow::{Result, ensure};
use bed_utils::bed::{BEDLike, GenomicRange, io::Reader, map::GIntervalMap};
use pyo3::{prelude::*, pybacked::PyBackedStr};
use std::ops::Deref;
use std::str::FromStr;
use std::{
    collections::{HashMap, HashSet},
    path::PathBuf,
};

#[allow(clippy::too_many_arguments, reason = "signature of a Python function")]
#[pyfunction]
#[pyo3(signature = (anndata, barcodes, group_by, dir, prefix, suffix, selections=None,
       min_frag_length=None, max_frag_length=None, compression=None, compression_level=None))]
pub fn export_fragments(
    anndata: AnnDataLike,
    barcodes: Vec<PyBackedStr>,
    group_by: Vec<PyBackedStr>,
    dir: PathBuf,
    prefix: &str,
    suffix: &str,
    selections: Option<HashSet<PyBackedStr>>,
    min_frag_length: Option<u64>,
    max_frag_length: Option<u64>,
    compression: Option<&str>,
    compression_level: Option<u32>,
) -> Result<HashMap<String, PathBuf>> {
    let barcodes = barcodes.iter().map(|x| x.as_ref()).collect();
    let group_by = group_by.iter().map(|x| x.as_ref()).collect();
    let selections = selections
        .as_ref()
        .map(|s| s.iter().map(|x| x.as_ref()).collect());
    let filter = FragmentLengthFilter {
        min: min_frag_length,
        max: max_frag_length,
    };
    let output = OutputFiles {
        dir,
        prefix,
        suffix,
        compression: parse_compression(compression, compression_level)?,
    };
    macro_rules! run {
        ($data:expr) => {
            $data.export_fragments(Some(&barcodes), &group_by, selections, filter, output)
        };
    }
    crate::with_anndata!(&anndata, run)
}

#[allow(clippy::too_many_arguments, reason = "signature of a Python function")]
#[pyfunction]
#[pyo3(signature = (anndata, group_by, resolution, dir, prefix, suffix, output_format,
       strategy, selections=None, blacklist=None, normalization=None, include_for_norm=None,
       exclude_for_norm=None, min_frag_length=None, max_frag_length=None, smooth_base=None,
       compression=None, compression_level=None, temp_dir=None, num_threads=None))]
pub fn export_coverage(
    anndata: AnnDataLike,
    group_by: Vec<PyBackedStr>,
    resolution: usize,
    dir: PathBuf,
    prefix: &str,
    suffix: &str,
    output_format: &str,
    strategy: &str,
    selections: Option<HashSet<PyBackedStr>>,
    blacklist: Option<PathBuf>,
    normalization: Option<&str>,
    include_for_norm: Option<&Bound<'_, PyAny>>,
    exclude_for_norm: Option<&Bound<'_, PyAny>>,
    min_frag_length: Option<u64>,
    max_frag_length: Option<u64>,
    smooth_base: Option<u64>,
    compression: Option<&str>,
    compression_level: Option<u32>,
    temp_dir: Option<PathBuf>,
    num_threads: Option<usize>,
) -> Result<HashMap<String, PathBuf>> {
    let group_by = group_by.iter().map(|x| x.as_ref()).collect();
    let selections = selections
        .as_ref()
        .map(|s| s.iter().map(|x| x.as_ref()).collect());
    let include_for_norm = include_for_norm.as_ref().map(|s| {
        read_genomic_ranges(s)
            .unwrap()
            .into_iter()
            .map(|x| (x, ()))
            .collect()
    });
    let exclude_for_norm = exclude_for_norm.as_ref().map(|s| {
        read_genomic_ranges(s)
            .unwrap()
            .into_iter()
            .map(|x| (x, ()))
            .collect()
    });

    let black: Option<GIntervalMap<()>> = blacklist.map(|black| {
        Reader::new(utils::open_file_for_read(black), None)
            .into_records::<GenomicRange>()
            .map(|x| (x.unwrap(), ()))
            .collect()
    });

    let normalization = match normalization {
        Some(method) => Some(NormalizationOptions {
            method: Normalization::from_str(method).map_err(anyhow::Error::msg)?,
            include: include_for_norm.as_ref(),
            exclude: exclude_for_norm.as_ref(),
        }),
        None => {
            ensure!(
                include_for_norm.is_none() && exclude_for_norm.is_none(),
                "include_for_norm and exclude_for_norm require a normalization"
            );
            None
        }
    };
    let output_format = CoverageOutputFormat::from_str(output_format).unwrap();
    let bedgraph_options = BedGraphOptions {
        bin_size: resolution as u64,
        smooth_base,
        blacklist_regions: black.as_ref(),
        normalization,
    };
    let filter = FragmentLengthFilter {
        min: min_frag_length,
        max: max_frag_length,
    };
    let output = OutputFiles {
        dir,
        prefix,
        suffix,
        compression: parse_compression(compression, compression_level)?,
    };

    macro_rules! run {
        ($data:expr) => {
            $data.export_coverage(
                &group_by,
                selections,
                bedgraph_options,
                filter,
                strategy.try_into()?,
                output,
                output_format,
                temp_dir,
                num_threads,
            )
        };
    }
    crate::with_anndata!(&anndata, run)
}

#[pyfunction]
pub fn get_coverage(
    adata: AnnDataLike,
    region: &str,
    groups: Vec<String>,
) -> Result<HashMap<String, Vec<f64>>> {
    macro_rules! run {
        ($data:expr) => {
            get_coverage_helper($data, region, &groups)
        };
    }
    crate::with_anndata!(&adata, run)
}

fn get_coverage_helper<A: SnapData>(
    adata: &A,
    region: &str,
    groups: &[String],
) -> Result<HashMap<String, Vec<f64>>> {
    ensure!(
        adata.n_obs()? == groups.len(),
        "Length of groups must match number of cells"
    );

    let region = GenomicRange::from_str(region).unwrap();
    let mut total_counts = HashMap::new();
    let mut counts = HashMap::new();
    adata
        .get_fragment_iter(1000)?
        .into_fragment_groups(|i| &groups[i])
        .try_for_each(|frags| {
            frags?.into_iter().for_each(|(k, frags)| {
                let total = total_counts.entry(k.to_string()).or_insert(0);
                let count = counts
                    .entry(k.to_string())
                    .or_insert(vec![0.0; region.len() as usize]);

                frags.iter().for_each(|(_, f)| {
                    *total += f.len();
                    let start =
                        f.start().max(region.start()).saturating_sub(region.start()) as usize;
                    let end = f.end().min(region.end()).saturating_sub(region.start()) as usize;
                    for c in &mut count[start..end] {
                        *c += 1.0;
                    }
                });
            });
            anyhow::Ok(())
        })?;

    counts.iter_mut().for_each(|(k, v)| {
        let total = *total_counts.get(k).unwrap() as f64 / 1e6;
        v.iter_mut().for_each(|x| *x /= total);
    });
    Ok(counts)
}
