pub mod aggregator;
mod counter;
mod data_iter;
mod matrix;

use std::str::FromStr;

use anndata::{
    AnnData, AnnDataOp, AnnDataSet, ArrayElemOp, AxisArraysOp, Backend, ElemCollectionOp,
    data::DynIndSparseMatrix,
};
use anyhow::{Context, Result, bail};
use bed_utils::bed::GenomicRange;
pub use counter::{CountingStrategy, FeatureCounter};
pub use data_iter::{
    BaseData, BaseValue, BaseValueSummary, ChromValueIter, CompressedFragmentIter, ContactData,
    FragmentCounting, FragmentData, FragmentLengthFilter, ValueType,
};
pub use matrix::{
    CountingOptions, MatrixInput, create_gene_matrix, create_peak_matrix, create_tile_matrix,
};
use num::integer::div_ceil;
use polars::frame::DataFrame;

use crate::genome::ChromSizes;

/// Key for storing single-end fragment data in the `.obsm` matrix.
pub const FRAGMENT_SINGLE: &str = "fragment_single";

/// Key for storing paired-end fragment data in the `.obsm` matrix.
pub const FRAGMENT_PAIRED: &str = "fragment_paired";

/// Key for storing base values in the `.obsm` matrix.
pub const BASE_VALUE: &str = "__values__";

/// The `SnapData` trait represents an interface for reading and
/// manipulating single-cell assay data. It extends the `AnnDataOp` trait,
/// adding methods for reading chromosome sizes and genome-wide base-resolution coverage.
pub trait SnapData: AnnDataOp {
    /// Read fragment data stored in the `.obsm` matrix.
    fn get_fragment_iter(&self, chunk_size: usize) -> Result<FragmentData>;

    /// Read base values stored in the `.obsm` matrix.
    fn get_base_iter(
        &self,
        chunk_size: usize,
    ) -> Result<BaseData<impl ExactSizeIterator<Item = Result<(DynIndSparseMatrix, usize, usize)>>>>;

    /// Read counts stored in the `X` matrix.
    fn read_chrom_values(
        &self,
        chunk_size: usize,
    ) -> Result<
        ChromValueIter<impl ExactSizeIterator<Item = Result<(DynIndSparseMatrix, usize, usize)>>>,
    > {
        let regions = self
            .var_names()?
            .into_vec()
            .into_iter()
            .map(|x| GenomicRange::from_str(x.as_str()).unwrap())
            .collect();
        Ok(ChromValueIter {
            regions,
            iter: self.x()?.chunks(chunk_size)?.context("'X' is empty")?,
            length: div_ceil(self.n_obs()?, chunk_size),
        })
    }

    fn read_chrom_sizes(&self) -> Result<ChromSizes> {
        let df = self
            .uns()?
            .get_item::<DataFrame>("reference_sequences")?
            .context("key 'reference_sequences' is not present in the '.uns'")?;
        let chrs = df.column("reference_seq_name").unwrap().str()?;
        let chr_sizes = df.column("reference_seq_length").unwrap().u64()?;
        let res = chrs
            .iter()
            .flatten()
            .map(|x| x.to_string())
            .zip(chr_sizes.iter().flatten())
            .collect();
        Ok(res)
    }

    fn genome_size(&self) -> Result<u64> {
        Ok(self.read_chrom_sizes()?.total_size())
    }
}

impl<B: Backend> SnapData for AnnData<B> {
    fn get_fragment_iter(&self, chunk_size: usize) -> Result<FragmentData> {
        let obsm = self.obsm()?;
        let matrices: CompressedFragmentIter =
            if let Some(insertion) = obsm.get_item_iter(FRAGMENT_SINGLE, chunk_size)? {
                CompressedFragmentIter::FragmentSingle(Box::new(insertion))
            } else if let Some(fragment) = obsm.get_item_iter(FRAGMENT_PAIRED, chunk_size)? {
                CompressedFragmentIter::FragmentPaired(Box::new(fragment))
            } else {
                bail!(
                    "one of the following keys must be present in the '.obsm': '{}', '{}'",
                    FRAGMENT_SINGLE,
                    FRAGMENT_PAIRED
                )
            };
        Ok(FragmentData::new(self.read_chrom_sizes()?, matrices))
    }

    fn get_base_iter(
        &self,
        chunk_size: usize,
    ) -> Result<BaseData<impl ExactSizeIterator<Item = Result<(DynIndSparseMatrix, usize, usize)>>>>
    {
        let obsm = self.obsm()?;
        if let Some(data) = obsm.get_item_iter(BASE_VALUE, chunk_size)? {
            Ok(BaseData::new(self.read_chrom_sizes()?, data))
        } else {
            bail!("key '_values' is not present in the '.obsm'")
        }
    }
}

impl<B: Backend> SnapData for AnnDataSet<B> {
    fn get_fragment_iter(&self, chunk_size: usize) -> Result<FragmentData> {
        let adatas = self.adatas().inner()?;
        let obsm = adatas.get_obsm();
        let matrices: CompressedFragmentIter =
            if let Some(insertion) = obsm.get_item_iter(FRAGMENT_SINGLE, chunk_size)? {
                CompressedFragmentIter::FragmentSingle(Box::new(insertion))
            } else if let Some(fragment) = obsm.get_item_iter(FRAGMENT_PAIRED, chunk_size)? {
                CompressedFragmentIter::FragmentPaired(Box::new(fragment))
            } else {
                bail!(
                    "one of the following keys must be present in the '.obsm': '{}', '{}'",
                    FRAGMENT_SINGLE,
                    FRAGMENT_PAIRED
                )
            };
        Ok(FragmentData::new(self.read_chrom_sizes()?, matrices))
    }

    fn get_base_iter(
        &self,
        chunk_size: usize,
    ) -> Result<BaseData<impl ExactSizeIterator<Item = Result<(DynIndSparseMatrix, usize, usize)>>>>
    {
        let obsm = self.obsm()?;
        if let Some(data) = obsm.get_item_iter(BASE_VALUE, chunk_size)? {
            Ok(BaseData::new(self.read_chrom_sizes()?, data))
        } else {
            bail!("key '_values' is not present in the '.obsm'")
        }
    }
}
