use crate::feature_count::{CountingStrategy, FeatureCounter};
use crate::genome::{ChromSizes, GenomeBaseIndex};
use crate::preprocessing::{Fragment, PairRead, SingleRead, SummaryType};

use crate::utils::{CsrMatrix, csr_from_rows};
use anndata::ArrayData;
use anndata::backend::{DataType, ScalarType};
use anndata::data::{ArrayConvert, CsrNonCanonical, DynArray, DynIndSparseMatrix, Element};
use anyhow::{Result, bail};
use bed_utils::bed::{BEDLike, BedGraph, GenomicRange, Strand};
use ndarray::Array1;
use num::rational::Ratio;
use num::traits::{FromPrimitive, One, Zero};
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use std::collections::HashMap;
use std::{
    collections::{BTreeMap, HashSet},
    ops::AddAssign,
};

type BoxSizedIter<T> = Box<dyn Sync + ExactSizeIterator<Item = Result<T>>>;

/// Represents an iterator over compressed fragment data. Fragments can be either single-end or paired-end.
/// The iterator yields tuples containing a compressed sparse row matrix, a start index, and an end
/// index. The matrix contains fragment information, where the row indices correspond to different cells
/// and the column indices correspond to genomic positions.
pub enum CompressedFragmentIter {
    FragmentSingle(BoxSizedIter<(CsrNonCanonical<i32>, usize, usize)>),
    FragmentPaired(BoxSizedIter<(CsrNonCanonical<u32>, usize, usize)>),
}

/// Helper function to convert single-end fragment data to raw fragments.
fn single_to_fragments(
    index: GenomeBaseIndex,
    exclude_chroms: HashSet<String>,
    data_iter: impl ExactSizeIterator<Item = Result<(CsrNonCanonical<i32>, usize, usize)>>,
) -> impl ExactSizeIterator<Item = Result<(Vec<Vec<Fragment>>, usize, usize)>> {
    data_iter.map(move |r| {
        let (mat, a, b) = r?;
        let row_offsets = mat.row_offsets();
        let col_indices = mat.col_indices();
        let values = mat.values();
        let beds = (0..(row_offsets.len() - 1))
            .into_par_iter()
            .map(|i| {
                let row_start = row_offsets[i] as usize;
                let row_end = row_offsets[i + 1] as usize;
                (row_start..row_end)
                    .flat_map(|j| {
                        let (chrom, pos_5p) = index.get_position(col_indices[j] as usize);
                        if exclude_chroms.contains(chrom) {
                            None
                        } else {
                            let size = values[j] as i64;
                            let barcode = None;
                            let count = 1;
                            let start;
                            let end;
                            let strand;
                            if size > 0 {
                                start = pos_5p;
                                end = start.checked_add_signed(size).unwrap();
                                strand = Strand::Forward;
                            } else {
                                end = pos_5p + 1;
                                start = end.checked_add_signed(size).unwrap();
                                strand = Strand::Reverse;
                            }
                            Some(
                                SingleRead {
                                    chrom: chrom.to_string(),
                                    start,
                                    end,
                                    barcode,
                                    count,
                                    strand,
                                }
                                .into(),
                            )
                        }
                    })
                    .collect()
            })
            .collect();
        Ok((beds, a, b))
    })
}

/// Helper function to convert paired-end fragment data to raw fragments.
fn pair_to_fragments(
    index: GenomeBaseIndex,
    exclude_chroms: HashSet<String>,
    min_fragment_size: Option<u64>,
    max_fragment_size: Option<u64>,
    data_iter: impl ExactSizeIterator<Item = Result<(CsrNonCanonical<u32>, usize, usize)>>,
) -> impl ExactSizeIterator<Item = Result<(Vec<Vec<Fragment>>, usize, usize)>> {
    data_iter.map(move |r| {
        let (mat, a, b) = r?;
        let row_offsets = mat.row_offsets();
        let col_indices = mat.col_indices();
        let values = mat.values();
        let beds = (0..(row_offsets.len() - 1))
            .into_par_iter()
            .map(|i| {
                let row_start = row_offsets[i] as usize;
                let row_end = row_offsets[i + 1] as usize;
                (row_start..row_end)
                    .flat_map(|j| {
                        let size = values[j] as u64;
                        let (chrom, start) = index.get_position(col_indices[j] as usize);
                        if exclude_chroms.contains(chrom)
                            || min_fragment_size.is_some_and(|x| size < x)
                            || max_fragment_size.is_some_and(|x| size > x)
                        {
                            None
                        } else {
                            Some(
                                PairRead {
                                    chrom: chrom.to_string(),
                                    start,
                                    end: start + size,
                                    barcode: None,
                                    count: 1,
                                    strand: None,
                                }
                                .into(),
                            )
                        }
                    })
                    .collect()
            })
            .collect();
        Ok((beds, a, b))
    })
}

/// The `FragmentData` struct is used to count the number of reads that overlap
/// for a given list of genomic features (such as genes, exons, ChIP-Seq peaks, or the like).
/// It stores the counts as an iterator of tuples, each containing a
/// compressed sparse row matrix, a start index, and an end index.
/// The output count matrix can be configured to have a fixed bin size and
/// to exclude certain chromosomes.
pub struct FragmentData {
    index: GenomeBaseIndex,
    data_iter: CompressedFragmentIter,
    resolution: usize,
    exclude_chroms: HashSet<String>,
    min_fragment_size: Option<u64>,
    max_fragment_size: Option<u64>,
    counting_strategy: CountingStrategy,
}

/// Keep only fragments whose length lies within the given bounds.
#[derive(Debug, Clone, Copy, Default)]
pub struct FragmentLengthFilter {
    pub min: Option<u64>,
    pub max: Option<u64>,
}

/// How to count fragments into a feature matrix.
#[derive(Debug, Clone, Copy)]
pub struct FragmentCounting {
    pub strategy: CountingStrategy,
    pub length: FragmentLengthFilter,
}

/// How to summarize per-base values into a feature matrix.
#[derive(Debug, Clone, Copy)]
pub struct BaseValueSummary {
    pub value_type: ValueType,
    pub summary_type: SummaryType,
}

impl FragmentData {
    pub fn new(chrom_sizes: ChromSizes, data_iter: CompressedFragmentIter) -> Self {
        Self {
            index: GenomeBaseIndex::new(&chrom_sizes),
            data_iter,
            resolution: 1,
            exclude_chroms: HashSet::new(),
            min_fragment_size: None,
            max_fragment_size: None,
            counting_strategy: CountingStrategy::Insertion,
        }
    }

    pub fn into_inner(self) -> CompressedFragmentIter {
        self.data_iter
    }

    pub fn is_paired(&self) -> bool {
        matches!(self.data_iter, CompressedFragmentIter::FragmentPaired(_))
    }

    pub fn get_gindex(&self) -> GenomeBaseIndex {
        if !self.exclude_chroms.is_empty() {
            let chr_sizes: ChromSizes = self
                .index
                .chrom_sizes()
                .filter_map(|(chr, size)| {
                    if self.exclude_chroms.contains(chr) {
                        None
                    } else {
                        Some((chr.clone(), size))
                    }
                })
                .collect();
            GenomeBaseIndex::new(&chr_sizes).with_step(self.resolution)
        } else {
            self.index.with_step(self.resolution)
        }
    }

    /// Set the bin size of the output coverage.
    pub fn with_resolution(mut self, s: usize) -> Self {
        self.resolution = s;
        self
    }

    /// Exclude certain chromosomes from the output coverage.
    pub fn exclude(mut self, chroms: &[&str]) -> Self {
        self.exclude_chroms = chroms
            .iter()
            .filter(|x| self.index.chroms.contains(**x))
            .map(|x| x.to_string())
            .collect();
        self
    }

    /// Set the minimum fragment size.
    pub fn min_fragment_size(mut self, size: u64) -> Self {
        self.min_fragment_size = Some(size);
        self
    }

    /// Set the maximum fragment size.
    pub fn max_fragment_size(mut self, size: u64) -> Self {
        self.max_fragment_size = Some(size);
        self
    }

    /// Set the minimum and maximum fragment size.
    pub fn filter_length(mut self, filter: FragmentLengthFilter) -> Self {
        self.min_fragment_size = filter.min;
        self.max_fragment_size = filter.max;
        self
    }

    pub fn set_counting_strategy(mut self, counting_strategy: CountingStrategy) -> Self {
        self.counting_strategy = counting_strategy;
        self
    }

    /// Set the counting strategy and fragment size filter.
    pub fn with_counting(self, counting: FragmentCounting) -> Self {
        self.set_counting_strategy(counting.strategy)
            .filter_length(counting.length)
    }

    /// Return an iterator of raw fragments.
    pub fn into_fragments(self) -> BoxSizedIter<(Vec<Vec<Fragment>>, usize, usize)> {
        match self.data_iter {
            CompressedFragmentIter::FragmentSingle(iter) => {
                Box::new(single_to_fragments(self.index, self.exclude_chroms, iter))
            }
            CompressedFragmentIter::FragmentPaired(iter) => Box::new(pair_to_fragments(
                self.index,
                self.exclude_chroms,
                self.min_fragment_size,
                self.max_fragment_size,
                iter,
            )),
        }
    }

    /// Return an iterator of raw fragments grouped by a key function.
    /// The key function takes the index of current cell as the input and
    /// returns a key for grouping.
    pub fn into_fragment_groups<F, K>(
        self,
        key: F,
    ) -> impl ExactSizeIterator<Item = Result<HashMap<K, Vec<(usize, Fragment)>>>>
    where
        F: Fn(usize) -> K,
        K: Eq + PartialEq + std::hash::Hash,
    {
        self.into_fragments().map(move |r| {
            let (vals, start, _) = r?;
            let mut ordered = HashMap::new();
            vals.into_iter().enumerate().for_each(|(i, xs)| {
                let idx = start + i;
                ordered
                    .entry(key(idx))
                    .or_insert_with(Vec::new)
                    .extend(xs.into_iter().map(|x| (idx, x)));
            });
            Ok(ordered)
        })
    }

    /// Output the raw coverage matrix.
    pub fn into_array_iter(self) -> BoxSizedIter<(CsrMatrix<u32>, usize, usize)> {
        let index = self.get_gindex();
        let ori_index = self.index;
        match self.data_iter {
            CompressedFragmentIter::FragmentPaired(mat_iter) => Box::new(mat_iter.map(move |r| {
                let (mat, i, j) = r?;
                let new_mat = gen_mat_pair::<u32>(
                    &ori_index,
                    &index,
                    &self.exclude_chroms,
                    self.min_fragment_size,
                    self.max_fragment_size,
                    self.counting_strategy,
                    mat,
                );
                Ok((new_mat, i, j))
            })),
            CompressedFragmentIter::FragmentSingle(mat_iter) => Box::new(mat_iter.map(move |r| {
                let (mat, i, j) = r?;
                let new_mat = gen_mat_single::<u32>(&ori_index, &index, &self.exclude_chroms, mat);
                Ok((new_mat, i, j))
            })),
        }
    }

    /// Aggregate the coverage by a feature counter.
    pub fn into_aggregated_array_iter<C>(
        self,
        counter: C,
    ) -> impl ExactSizeIterator<Item = Result<(CsrMatrix<u32>, usize, usize)>>
    where
        C: FeatureCounter<Value = u32> + Clone + Sync,
    {
        let n_col = counter.num_features();
        let strategy = self.counting_strategy;
        self.into_fragments().map(move |r| {
            let (data, i, j) = r?;
            let vec = data
                .into_par_iter()
                .map(|beds| {
                    let mut coverage = counter.clone();
                    beds.into_iter().for_each(|fragment| {
                        coverage.insert_fragment(&fragment, &strategy);
                    });
                    coverage.get_values()
                })
                .collect::<Vec<_>>();
            Ok((csr_from_rows(vec, n_col), i, j))
        })
    }
}

#[inline]
fn gen_mat_single<T>(
    ori_index: &GenomeBaseIndex,
    new_index: &GenomeBaseIndex,
    exclude_chroms: &HashSet<String>,
    mat: CsrNonCanonical<i32>,
) -> CsrMatrix<T>
where
    T: Zero + One + FromPrimitive + AddAssign + Copy + Send + Sync,
{
    let row_offsets = mat.row_offsets();
    let col_indices = mat.col_indices();
    let vec = (0..mat.nrows())
        .into_par_iter()
        .map(|row| {
            let mut count: BTreeMap<usize, T> = BTreeMap::new();
            let row_start = row_offsets[row] as usize;
            let row_end = row_offsets[row + 1] as usize;

            for i in &col_indices[row_start..row_end] {
                let (chrom, pos) = ori_index.get_position(*i as usize);
                if exclude_chroms.is_empty() || !exclude_chroms.contains(chrom) {
                    let i = new_index.get_position_rev(chrom, pos);
                    let entry = count.entry(i).or_insert(Zero::zero());
                    *entry += One::one();
                }
            }
            count.into_iter().collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    csr_from_rows(vec, new_index.len())
}

#[inline]
fn gen_mat_pair<T>(
    ori_index: &GenomeBaseIndex,
    new_index: &GenomeBaseIndex,
    exclude_chroms: &HashSet<String>,
    min_fragment_size: Option<u64>,
    max_fragment_size: Option<u64>,
    counting_strategy: CountingStrategy,
    mat: CsrNonCanonical<u32>,
) -> CsrMatrix<T>
where
    T: Zero + One + FromPrimitive + AddAssign + Copy + Send + Sync,
{
    let row_offsets = mat.row_offsets();
    let col_indices = mat.col_indices();
    let values = mat.values();
    let vec = (0..mat.nrows())
        .into_par_iter()
        .map(|row| {
            let mut count: BTreeMap<usize, T> = BTreeMap::new();
            let row_start = row_offsets[row] as usize;
            let row_end = row_offsets[row + 1] as usize;
            for k in row_start..row_end {
                let (chrom, start) = ori_index.get_position(col_indices[k] as usize);
                let frag_size = values[k] as u64;
                let end = start + frag_size - 1;
                if !exclude_chroms.contains(chrom)
                    && min_fragment_size.is_none_or(|x| frag_size >= x)
                    && max_fragment_size.is_none_or(|x| frag_size <= x)
                {
                    let start_ = new_index.get_position_rev(chrom, start);
                    let end_ = new_index.get_position_rev(chrom, end);
                    match counting_strategy {
                        CountingStrategy::Insertion => {
                            [start_, end_].into_iter().for_each(|i| {
                                count
                                    .entry(i)
                                    .and_modify(|x| *x += One::one())
                                    .or_insert(One::one());
                            });
                        }
                        CountingStrategy::Fragment => {
                            (start_..=end_).into_iter().for_each(|i| {
                                count
                                    .entry(i)
                                    .and_modify(|x| *x += One::one())
                                    .or_insert(One::one());
                            });
                        }
                        CountingStrategy::PIC => {
                            count
                                .entry(start_)
                                .and_modify(|x| *x += One::one())
                                .or_insert(One::one());
                            if start_ != end_ {
                                count
                                    .entry(end_)
                                    .and_modify(|x| *x += One::one())
                                    .or_insert(One::one());
                            }
                        }
                    }
                }
            }
            count.into_iter().collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    csr_from_rows(vec, new_index.len())
}

pub struct ContactData<I> {
    index: GenomeBaseIndex,
    coverage: I,
    resolution: usize,
}

impl<I> ContactData<I>
where
    I: Iterator<Item = CsrMatrix<u32>>,
{
    pub fn new(chrom_sizes: ChromSizes, coverage: I) -> Self {
        Self {
            index: GenomeBaseIndex::new(&chrom_sizes),
            coverage,
            resolution: 1,
        }
    }

    pub fn get_gindex(&self) -> GenomeBaseIndex {
        self.index.with_step(self.resolution)
    }

    /// Set the resolution of the coverage matrix.
    pub fn with_resolution(mut self, s: usize) -> Self {
        self.resolution = s;
        self
    }

    /// Output the raw coverage matrix.
    pub fn into_values<T: Zero + FromPrimitive + AddAssign + Send>(
        self,
    ) -> impl Iterator<Item = CsrMatrix<T>> {
        let index = self.get_gindex();
        let ori_index = self.index;
        let genome_size = ori_index.len();
        let new_size = index.len();
        self.coverage.map(move |mat| {
            if self.resolution <= 1 {
                mat.map(|x| T::from_u32(*x).unwrap())
            } else {
                let n = mat.rows();
                let vec = (0..n)
                    .into_par_iter()
                    .map(|k| {
                        let row = mat.outer_view(k).unwrap();
                        let mut count: BTreeMap<usize, T> = BTreeMap::new();
                        row.iter().for_each(|(idx, val)| {
                            let ridx = idx / genome_size;
                            let cidx = idx % genome_size;
                            let locus1 = ori_index.get_region(ridx);
                            let locus2 = ori_index.get_region(cidx);
                            let i1 = index.get_position_rev(locus1.chrom(), locus1.start());
                            let i2 = index.get_position_rev(locus2.chrom(), locus2.start());
                            let i = i1 * new_size + i2;
                            let val = T::from_u32(*val).unwrap();
                            *count.entry(i).or_insert(Zero::zero()) += val;
                        });
                        count.into_iter().collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>();
                csr_from_rows(vec, new_size * new_size)
            }
        })
    }
}

#[derive(Debug, Clone)]
pub struct BaseValue {
    pub chrom: String,
    pub pos: u64,
    ratio: Option<Ratio<u16>>,
    float: f32,
}

#[derive(Debug, Copy, Clone)]
pub enum ValueType {
    Numerator,
    Denominator,
    Ratio,
}

impl TryFrom<BaseValue> for f32 {
    type Error = anyhow::Error;

    fn try_from(x: BaseValue) -> Result<Self, Self::Error> {
        Ok(x.value())
    }
}

impl TryFrom<BaseValue> for i32 {
    type Error = anyhow::Error;

    fn try_from(x: BaseValue) -> Result<Self, Self::Error> {
        x.to_i32()
            .ok_or_else(|| anyhow::anyhow!("Cannot convert to i32"))
    }
}

impl From<(&str, u64, f32)> for BaseValue {
    fn from(x: (&str, u64, f32)) -> Self {
        Self::from_float(x.0, x.1, x.2)
    }
}

impl From<(&str, u64, i32)> for BaseValue {
    fn from(x: (&str, u64, i32)) -> Self {
        Self::from_ratio_raw(x.0, x.1, x.2)
    }
}

impl BaseValue {
    pub fn from_ratio(chrom: impl Into<String>, pos: u64, ratio: Ratio<u16>) -> Self {
        let (numer, denom) = ratio.into_raw();
        let float = if numer == 0 {
            0.0
        } else if denom == 0 {
            1.0
        } else {
            numer as f32 / denom as f32
        };
        Self {
            chrom: chrom.into(),
            pos,
            ratio: Some(ratio),
            float,
        }
    }

    pub fn from_float(chrom: impl Into<String>, pos: u64, float: f32) -> Self {
        Self {
            chrom: chrom.into(),
            pos,
            ratio: None,
            float,
        }
    }

    pub fn from_ratio_raw(chrom: impl Into<String>, pos: u64, ratio: i32) -> Self {
        let ratio = i32_to_ratio(ratio);
        Self::from_ratio(chrom, pos, ratio)
    }

    pub fn numerator(&self) -> Option<u16> {
        self.ratio.as_ref().map(|x| *x.numer())
    }

    pub fn denominator(&self) -> Option<u16> {
        self.ratio.as_ref().map(|x| *x.denom())
    }

    pub fn value(&self) -> f32 {
        self.float
    }

    pub fn to_i32(&self) -> Option<i32> {
        self.ratio.map(ratio_to_i32)
    }
}

pub struct BaseData<I> {
    index: GenomeBaseIndex,
    data_iter: I,
    resolution: usize,
    exclude_chroms: HashSet<String>,
}

impl<I> BaseData<I>
where
    I: ExactSizeIterator<Item = Result<(DynIndSparseMatrix, usize, usize)>>,
{
    pub fn new(chrom_sizes: ChromSizes, data_iter: I) -> Self {
        Self {
            index: GenomeBaseIndex::new(&chrom_sizes),
            data_iter,
            resolution: 1,
            exclude_chroms: HashSet::new(),
        }
    }

    pub fn get_gindex(&self) -> GenomeBaseIndex {
        self.index.with_step(self.resolution)
    }

    /// Set the resolution of the coverage matrix.
    pub fn with_resolution(mut self, s: usize) -> Self {
        self.resolution = s;
        self
    }

    /// Exclude certain chromosomes from the output coverage.
    pub fn exclude(mut self, chroms: &[&str]) -> Self {
        self.exclude_chroms = chroms
            .iter()
            .filter(|x| self.index.chroms.contains(**x))
            .map(|x| x.to_string())
            .collect();
        self
    }

    /// Return an iterator of raw values.
    pub fn into_values(
        self,
    ) -> impl ExactSizeIterator<Item = Result<(Vec<Vec<BaseValue>>, usize, usize)>> {
        fn helper<'a, T>(
            mat: CsrMatrix<T>,
            exclude_chroms: &'a HashSet<String>,
            index: &'a GenomeBaseIndex,
        ) -> Vec<Vec<BaseValue>>
        where
            T: Copy + Send + Sync,
            BaseValue: From<(&'a str, u64, T)>,
        {
            let indptr = mat.indptr();
            let row_offsets = indptr.raw_storage();
            let col_indices = mat.indices();
            let values = mat.data();
            (0..(row_offsets.len() - 1))
                .into_par_iter()
                .map(|i| {
                    let row_start = row_offsets[i] as usize;
                    let row_end = row_offsets[i + 1] as usize;
                    (row_start..row_end)
                        .flat_map(|j| {
                            let (chrom, start) = index.get_position(col_indices[j] as usize);
                            if exclude_chroms.contains(chrom) {
                                None
                            } else {
                                let v = values[j];
                                Some(BaseValue::from((chrom, start, v)))
                            }
                        })
                        .collect()
                })
                .collect()
        }

        let exclude_chroms = self.exclude_chroms;
        let index = self.index;
        self.data_iter.map(move |r| {
            let (mat, a, b) = r?;
            let values = match mat.data_type() {
                DataType::CsrMatrix {
                    dtype: ScalarType::I32,
                    ..
                } => helper(
                    ArrayConvert::<CsrMatrix<i32>>::try_convert(mat)?,
                    &exclude_chroms,
                    &index,
                ),
                DataType::CsrMatrix {
                    dtype: ScalarType::F32,
                    ..
                } => helper(
                    ArrayConvert::<CsrMatrix<f32>>::try_convert(mat)?,
                    &exclude_chroms,
                    &index,
                ),
                ty => bail!("Unsupported data type: {ty:?}"),
            };
            Ok((values, a, b))
        })
    }

    /// Output the raw coverage matrix. Note the values belong to the same interval
    /// will be aggregated by the mean value.
    pub fn into_array_iter(
        self,
        val_ty: ValueType,
        summary_ty: SummaryType,
    ) -> impl ExactSizeIterator<Item = Result<(ArrayData, usize, usize)>> {
        fn helper<'a, T>(
            mat: CsrMatrix<T>,
            val_ty: ValueType,
            summary_ty: SummaryType,
            exclude_chroms: &'a HashSet<String>,
            ori_index: &'a GenomeBaseIndex,
            index: &'a GenomeBaseIndex,
        ) -> CsrMatrix<f32>
        where
            T: Copy + Send + Sync + ValueGetter,
        {
            let indptr = mat.indptr();
            let row_offsets = indptr.raw_storage();
            let col_indices = mat.indices();
            let values = mat.data();
            let vec = (0..mat.rows())
                .into_par_iter()
                .map(|row| {
                    let mut count: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
                    let row_start = row_offsets[row] as usize;
                    let row_end = row_offsets[row + 1] as usize;

                    for k in row_start..row_end {
                        let (chrom, pos) = ori_index.get_position(col_indices[k] as usize);
                        if exclude_chroms.is_empty() || !exclude_chroms.contains(chrom) {
                            let i = index.get_position_rev(chrom, pos);
                            let entry = count.entry(i).or_default();
                            entry.push(values[k].get_value(val_ty).unwrap());
                        }
                    }
                    count
                        .into_iter()
                        .map(|(k, v)| {
                            let r = match summary_ty {
                                SummaryType::Mean => v.iter().sum::<f32>() / v.len() as f32,
                                SummaryType::Sum => v.iter().sum(),
                                SummaryType::Count => v.len() as f32,
                            };
                            (k, r)
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            csr_from_rows(vec, index.len())
        }

        let index = self.get_gindex();
        let ori_index = self.index;

        self.data_iter.map(move |r| {
            let (mat, i, j) = r?;
            let new_mat = match mat.data_type() {
                DataType::CsrMatrix {
                    dtype: ScalarType::I32,
                    ..
                } => helper(
                    ArrayConvert::<CsrMatrix<i32>>::try_convert(mat)?,
                    val_ty,
                    summary_ty,
                    &self.exclude_chroms,
                    &ori_index,
                    &index,
                ),
                DataType::CsrMatrix {
                    dtype: ScalarType::F32,
                    ..
                } => helper(
                    ArrayConvert::<CsrMatrix<f32>>::try_convert(mat)?,
                    val_ty,
                    summary_ty,
                    &self.exclude_chroms,
                    &ori_index,
                    &index,
                ),
                ty => bail!("Unsupported data type: {ty:?}"),
            };
            Ok((new_mat.into(), i, j))
        })
    }

    /// Aggregate the coverage by a feature counter. Values belong to the same interval
    /// will be aggregated by the mean value.
    pub fn into_aggregated_array_iter<C>(
        self,
        counter: C,
        val_ty: ValueType,
        summary_ty: SummaryType,
    ) -> impl ExactSizeIterator<Item = Result<(ArrayData, usize, usize)>>
    where
        C: FeatureCounter<Value = f32> + Clone + Sync,
    {
        fn helper<'a, T, C>(
            data: CsrMatrix<T>,
            counter: C,
            val_ty: ValueType,
            summary_ty: SummaryType,
            exclude_chroms: &'a HashSet<String>,
            index: &'a GenomeBaseIndex,
        ) -> Vec<Vec<(usize, f32)>>
        where
            T: Copy + Send + Sync + ValueGetter,
            C: FeatureCounter<Value = f32> + Clone + Sync,
        {
            (0..data.rows())
                .into_par_iter()
                .map(|i| {
                    let mut coverage = counter.clone();
                    let row = data.outer_view(i).unwrap();
                    row.iter().for_each(|(idx, val)| {
                        let (chrom, pos) = index.get_position(idx);
                        if exclude_chroms.is_empty() || !exclude_chroms.contains(chrom) {
                            coverage.insert(
                                &GenomicRange::new(chrom, pos, pos + 1),
                                val.get_value(val_ty).unwrap(),
                            );
                        }
                    });
                    match summary_ty {
                        SummaryType::Mean => coverage
                            .get_values_and_counts()
                            .map(|(idx, (val, count))| (idx, val / count as f32))
                            .collect::<Vec<_>>(),
                        SummaryType::Sum => coverage.get_values(),
                        _ => unimplemented!("Unsupported summary type"),
                    }
                })
                .collect::<Vec<_>>()
        }

        let n_col = counter.num_features();
        self.data_iter.map(move |r| {
            let (data, i, j) = r?;
            let vec = match data.data_type() {
                DataType::CsrMatrix {
                    dtype: ScalarType::I32,
                    ..
                } => helper(
                    ArrayConvert::<CsrMatrix<i32>>::try_convert(data)?,
                    counter.clone(),
                    val_ty,
                    summary_ty,
                    &self.exclude_chroms,
                    &self.index,
                ),
                DataType::CsrMatrix {
                    dtype: ScalarType::F32,
                    ..
                } => helper(
                    ArrayConvert::<CsrMatrix<f32>>::try_convert(data)?,
                    counter.clone(),
                    val_ty,
                    summary_ty,
                    &self.exclude_chroms,
                    &self.index,
                ),
                ty => bail!("Unsupported data type: {ty:?}"),
            };

            Ok((csr_from_rows(vec, n_col).into(), i, j))
        })
    }
}

/// `ChromValues` is a type alias for a vector of `BedGraph<N>` objects.
/// Each `BedGraph` instance represents a genomic region along with a
/// numerical value (like coverage or score).
pub type ChromValues<N> = Vec<BedGraph<N>>;

/// `ChromValueIter` represents an iterator over the chromosome values.
/// Each item in the iterator is a tuple of a vector of `ChromValues<N>` objects,
/// a start index, and an end index.
pub struct ChromValueIter<I> {
    pub(crate) iter: I,
    pub(crate) regions: Vec<GenomicRange>,
    pub(crate) length: usize,
}

impl<I> ChromValueIter<I>
where
    I: ExactSizeIterator<Item = Result<(DynIndSparseMatrix, usize, usize)>>,
{
    /// Aggregate the values in the iterator by the given `FeatureCounter`.
    pub fn aggregate_by<C, T>(
        self,
        mut counter: C,
    ) -> impl ExactSizeIterator<Item = Result<(CsrMatrix<T>, usize, usize)>>
    where
        C: FeatureCounter<Value = T> + Clone + Sync,
        T: Copy + Sync + Send + num::ToPrimitive,
        DynArray: ArrayConvert<Array1<T>>,
    {
        let n_col = counter.num_features();
        counter.reset();
        self.iter.map(move |r| {
            let (mat, i, j) = r?;
            let mat: CsrMatrix<T> = mat.try_convert()?;
            anyhow::ensure!(mat.is_csr(), "expected a CSR matrix, got CSC");
            let n = j - i;
            let vec = (0..n)
                .into_par_iter()
                .map(|k| {
                    let row = mat.outer_view(k).unwrap();
                    let mut coverage = counter.clone();
                    row.iter().for_each(|(idx, val)| {
                        coverage.insert(&self.regions[idx], *val);
                    });
                    coverage.get_values()
                })
                .collect::<Vec<_>>();
            Ok((csr_from_rows(vec, n_col), i, j))
        })
    }
}

impl<I, T> Iterator for ChromValueIter<I>
where
    I: Iterator<Item = Result<(CsrMatrix<T>, usize, usize)>>,
    T: Copy,
{
    type Item = Result<(Vec<ChromValues<T>>, usize, usize)>;

    fn next(&mut self) -> Option<Self::Item> {
        self.iter.next().map(|r| {
            let (x, start, end) = r?;
            let values = x
                .outer_iterator()
                .map(|row| {
                    row.iter()
                        .map(|(i, v)| BedGraph::from_bed(&self.regions[i], *v))
                        .collect()
                })
                .collect();
            Ok((values, start, end))
        })
    }
}

impl<I, T> ExactSizeIterator for ChromValueIter<I>
where
    I: Iterator<Item = Result<(CsrMatrix<T>, usize, usize)>>,
    T: Copy,
{
    fn len(&self) -> usize {
        self.length
    }
}

/*
//  Helper functions for converting between Ratio<u16> and i32
 */

fn ratio_to_i32(x: Ratio<u16>) -> i32 {
    let (numer, denom) = x.into_raw();
    ((numer as i32) << 16) | (denom as i32)
}

fn i32_to_ratio(x: i32) -> Ratio<u16> {
    let numer = (x >> 16) as u16;
    let denom = (x & 0xffff) as u16;
    Ratio::new_raw(numer, denom)
}

trait ValueGetter {
    fn get_value(self, ty: ValueType) -> Option<f32>;
}

impl ValueGetter for f32 {
    fn get_value(self, ty: ValueType) -> Option<f32> {
        match ty {
            ValueType::Denominator => None,
            ValueType::Numerator => None,
            ValueType::Ratio => Some(self),
        }
    }
}

impl ValueGetter for i32 {
    fn get_value(self, ty: ValueType) -> Option<f32> {
        let numer = (self >> 16) as u16;
        let denom = (self & 0xffff) as u16;
        let r = match ty {
            ValueType::Denominator => denom as f32,
            ValueType::Numerator => numer as f32,
            ValueType::Ratio => {
                if numer == 0 {
                    0.0
                } else if denom == 0 {
                    1.0
                } else {
                    numer as f32 / denom as f32
                }
            }
        };
        Some(r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ratio_conversion() {
        fn test(numer: u16, denom: u16) {
            let x = Ratio::new_raw(numer, denom);
            let y = ratio_to_i32(x);
            let z = i32_to_ratio(y);
            assert_eq!(x, z);
        }

        test(3, 4);
        test(3, 0);
        test(0, 0);
        test(0, 4);
    }
}
