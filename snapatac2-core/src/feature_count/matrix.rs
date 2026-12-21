use super::counter::{FeatureCounter, GeneCount, RegionCounter, TranscriptCount};
use super::{BaseValueSummary, FragmentCounting};
use crate::feature_count::SnapData;
use crate::genome::Promoters;

use anndata::ArrayElemOp;
use anndata::{AnnDataOp, ArrayData, data::DataFrameIndex};
use anyhow::{Result, bail};
use bed_utils::bed::{BEDLike, map::GIntervalIndexSet};
use indicatif::{ProgressIterator, ProgressStyle};
use itertools::process_results;
use polars::prelude::{Column, DataFrame};

/// What to aggregate into a feature matrix.
#[derive(Debug, Clone, Copy)]
pub enum MatrixInput<D> {
    /// The data matrix already stored in `.X`.
    X,
    /// The fragment (or base-value) data stored in the AnnData object.
    Data(D),
}

/// How to aggregate the data stored in an AnnData object:
/// `fragments` applies if it has fragment data, otherwise `base_values`.
#[derive(Debug, Clone, Copy)]
pub struct CountingOptions {
    pub fragments: FragmentCounting,
    pub base_values: BaseValueSummary,
}

/// Create cell by bin matrix.
///
/// # Arguments
///
/// * `adata` - The input anndata object.
/// * `bin_size` - The bin size.
/// * `chunk_size` - The chunk size.
/// * `exclude_chroms` - The chromosomes to exclude.
/// * `counting` - How to count fragments or summarize base values.
/// * `out` - The output anndata object.
pub fn create_tile_matrix<A, B>(
    adata: &A,
    bin_size: usize,
    chunk_size: usize,
    exclude_chroms: Option<&[&str]>,
    counting: CountingOptions,
    out: Option<&B>,
) -> Result<()>
where
    A: SnapData,
    B: AnnDataOp,
{
    let style = ProgressStyle::with_template(
        "[{elapsed}] {bar:40.cyan/blue} {pos:>7}/{len:7} (eta: {eta})",
    )
    .unwrap();

    let data_iter: Box<dyn ExactSizeIterator<Item = Result<ArrayData>>>;
    let feature_names: DataFrameIndex;

    if let Ok(mut fragments) = adata.get_fragment_iter(chunk_size) {
        fragments = fragments
            .with_resolution(bin_size)
            .with_counting(counting.fragments);

        if let Some(exclude_chroms) = exclude_chroms {
            fragments = fragments.exclude(exclude_chroms);
        }

        feature_names = fragments.get_gindex().to_index().into();
        data_iter = Box::new(
            fragments
                .into_array_iter()
                .map(|x| x.map(|x| ArrayData::from(x.0))),
        );
    } else if let Ok(mut values) = adata.get_base_iter(chunk_size) {
        values = values.with_resolution(bin_size);

        if let Some(exclude_chroms) = exclude_chroms {
            values = values.exclude(exclude_chroms);
        }

        feature_names = values.get_gindex().to_index().into();
        data_iter = Box::new(
            values
                .into_array_iter(
                    counting.base_values.value_type,
                    counting.base_values.summary_type,
                )
                .map(|x| x.map(|x| x.0)),
        );
    } else {
        bail!("No fragment or base data found in the anndata object");
    };

    let n_feat = feature_names.len();
    let data_iter = data_iter.progress_with_style(style);
    if let Some(adata_out) = out {
        adata_out.set_n_vars(n_feat)?;
        process_results(data_iter, |it| adata_out.set_x_from_iter(it))??;
        adata_out.set_obs_names(adata.obs_names()?)?;
        adata_out.set_var_names(feature_names)?;
    } else {
        adata.set_n_vars(n_feat)?;
        process_results(data_iter, |it| adata.set_x_from_iter(it))??;
        adata.set_var_names(feature_names)?;
    }
    Ok(())
}

pub fn create_peak_matrix<A, I, D, B>(
    adata: &A,
    peaks: I,
    chunk_size: usize,
    input: MatrixInput<CountingOptions>,
    out: Option<&B>,
) -> Result<()>
where
    A: SnapData,
    I: Iterator<Item = D>,
    D: BEDLike + Send + Sync + Clone,
    B: AnnDataOp,
{
    let style = ProgressStyle::with_template(
        "[{elapsed}] {bar:40.cyan/blue} {pos:>7}/{len:7} (eta: {eta})",
    )
    .unwrap();
    let regions: GIntervalIndexSet = peaks.collect();

    let data_iter: Box<dyn ExactSizeIterator<Item = Result<ArrayData>>>;
    let feature_names: Vec<String>;

    let counting = match input {
        MatrixInput::X => None,
        MatrixInput::Data(counting) => Some(counting),
    };
    if counting.is_none() {
        let is_floating = adata
            .x()?
            .dtype()
            .unwrap()
            .scalar_type()
            .unwrap()
            .is_floating();
        data_iter = if is_floating {
            let counter: RegionCounter<f64> = RegionCounter::new(&regions);
            feature_names = counter.get_feature_ids();
            Box::new(
                adata
                    .read_chrom_values(chunk_size)?
                    .aggregate_by(counter)
                    .map(|x| x.map(|x| x.0.into())),
            )
        } else {
            let counter: RegionCounter<u32> = RegionCounter::new(&regions);
            feature_names = counter.get_feature_ids();
            Box::new(
                adata
                    .read_chrom_values(chunk_size)?
                    .aggregate_by(counter)
                    .map(|x| x.map(|x| x.0.into())),
            )
        };
    } else if let Some(counting) = counting
        && let Ok(fragments) = adata.get_fragment_iter(chunk_size)
    {
        let counter = RegionCounter::new(&regions);
        feature_names = counter.get_feature_ids();
        let fragments = fragments.with_counting(counting.fragments);
        data_iter = Box::new(
            fragments
                .into_aggregated_array_iter(counter)
                .map(|x| x.map(|x| x.0.into())),
        );
    } else if let Some(counting) = counting
        && let Ok(values) = adata.get_base_iter(chunk_size)
    {
        let counter = RegionCounter::new(&regions);
        feature_names = counter.get_feature_ids();
        let BaseValueSummary {
            value_type,
            summary_type,
        } = counting.base_values;
        data_iter = Box::new(
            values
                .into_aggregated_array_iter(counter, value_type, summary_type)
                .map(|x| x.map(|x| x.0)),
        );
    } else {
        bail!("No fragment data found in the anndata object");
    }

    let n_feat = feature_names.len();
    let data_iter = data_iter.progress_with_style(style);
    if let Some(adata_out) = out {
        adata_out.set_n_vars(n_feat)?;
        process_results(data_iter, |it| adata_out.set_x_from_iter(it))??;
        adata_out.set_obs_names(adata.obs_names()?)?;
        adata_out.set_var_names(feature_names.into())?;
    } else {
        adata.set_n_vars(n_feat)?;
        process_results(data_iter, |it| adata.set_x_from_iter(it))??;
        adata.set_var_names(feature_names.into())?;
    }

    Ok(())
}

pub fn create_gene_matrix<A, B>(
    adata: &A,
    promoters: &Promoters,
    id_type: &str,
    chunk_size: usize,
    input: MatrixInput<FragmentCounting>,
    out: Option<&B>,
) -> Result<()>
where
    A: SnapData,
    B: AnnDataOp,
{
    let transcript_counter = TranscriptCount::new(promoters);
    let data: Box<dyn ExactSizeIterator<Item = Result<ArrayData>>>;
    let ids: Vec<String>;
    let gene_names: Option<Vec<String>> = if id_type == "transcript" {
        Some(transcript_counter.gene_names().to_vec())
    } else {
        None
    };

    match input {
        MatrixInput::X => match id_type {
            "transcript" => {
                ids = transcript_counter.get_feature_ids();
                data = Box::new(
                    adata
                        .read_chrom_values(chunk_size)?
                        .aggregate_by(transcript_counter)
                        .map(|x| x.map(|x| x.0.into())),
                );
            }
            "gene" => {
                let gene_counter: GeneCount<'_> = GeneCount::new(transcript_counter);
                ids = gene_counter.get_feature_ids();
                data = Box::new(
                    adata
                        .read_chrom_values(chunk_size)?
                        .aggregate_by(gene_counter)
                        .map(|x| x.map(|x| x.0.into())),
                );
            }
            _ => panic!("id_type must be 'transcript' or 'gene'"),
        },
        MatrixInput::Data(counting) => {
            let fragments = adata.get_fragment_iter(chunk_size)?.with_counting(counting);
            match id_type {
                "transcript" => {
                    ids = transcript_counter.get_feature_ids();
                    data = Box::new(
                        fragments
                            .into_aggregated_array_iter(transcript_counter)
                            .map(|x| x.map(|x| x.0.into())),
                    );
                }
                "gene" => {
                    let gene_counter: GeneCount<'_> = GeneCount::new(transcript_counter);
                    ids = gene_counter.get_feature_ids();
                    data = Box::new(
                        fragments
                            .into_aggregated_array_iter(gene_counter)
                            .map(|x| x.map(|x| x.0.into())),
                    )
                }
                _ => panic!("id_type must be 'transcript' or 'gene'"),
            }
        }
    }

    if let Some(adata_out) = out {
        process_results(data, |it| adata_out.set_x_from_iter(it))??;
        adata_out.set_obs_names(adata.obs_names()?)?;
        adata_out.set_var_names(ids.into())?;
        if let Some(gene_names) = gene_names {
            adata_out.set_var(DataFrame::new_infer_height(vec![Column::new(
                "gene_name".into(),
                gene_names,
            )])?)?;
        }
    } else {
        process_results(data, |it| adata.set_x_from_iter(it))??;
        adata.set_var_names(ids.into())?;
        if let Some(gene_names) = gene_names {
            adata.set_var(DataFrame::new_infer_height(vec![Column::new(
                "gene_name".into(),
                gene_names,
            )])?)?;
        }
    }

    Ok(())
}
