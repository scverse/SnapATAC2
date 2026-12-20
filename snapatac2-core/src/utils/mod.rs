pub mod knn;
pub mod similarity;

use anyhow::{Context, Result};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::str::FromStr;
use std::sync::mpsc::{sync_channel, Receiver};
use std::thread::JoinHandle;

use anndata::data::{ArrayConvert, DynArray, DynIndSparseMatrix};
use anyhow::ensure;
use bed_utils::bed::{BEDLike, MergeBed, NarrowPeak};
use bed_utils::extsort::ExternalSorterBuilder;
use ndarray::Array1;
use sprs::{CompressedStorage, CsMatI, SpIndex};

/// CSR matrix with `u64` indices, the index type anndata uses by default.
pub type CsrMatrix<T> = CsMatI<T, u64, u64>;

/// Convert a sparse matrix from AnnData, which can have any index type
/// (e.g. `i32` if written by Python), into a [`CsrMatrix`] with values of type `T`.
pub fn to_csr<T>(mat: DynIndSparseMatrix) -> Result<CsrMatrix<T>>
where
    DynArray: ArrayConvert<Array1<T>>,
{
    fn reindex<T, I: SpIndex>(mat: CsMatI<T, I, u64>) -> Result<CsrMatrix<T>> {
        ensure!(mat.is_csr(), "expected a CSR matrix, got CSC");
        let shape = mat.shape();
        let (indptr, indices, data) = mat.into_raw_storage();
        let indices = indices.into_iter().map(|i| i.index() as u64).collect();
        // SAFETY: only the index type changes, the structure was validated when reading
        Ok(unsafe { CsMatI::new_unchecked(CompressedStorage::CSR, shape, indptr, indices, data) })
    }
    match mat {
        DynIndSparseMatrix::U64(m) => {
            let m: CsrMatrix<T> = m.try_convert()?;
            ensure!(m.is_csr(), "expected a CSR matrix, got CSC");
            Ok(m)
        }
        DynIndSparseMatrix::I16(m) => reindex(m.try_convert()?),
        DynIndSparseMatrix::I32(m) => reindex(m.try_convert()?),
        DynIndSparseMatrix::I64(m) => reindex(m.try_convert()?),
        DynIndSparseMatrix::U16(m) => reindex(m.try_convert()?),
        DynIndSparseMatrix::U32(m) => reindex(m.try_convert()?),
    }
}

/// Build a [`CsrMatrix`] from rows of sorted, unique `(column, value)` pairs.
pub fn csr_from_rows<T>(rows: Vec<Vec<(usize, T)>>, num_cols: usize) -> CsrMatrix<T> {
    let (r, c, indptr, indices, data) = anndata::data::utils::to_csr_data(rows, num_cols);
    CsMatI::new(
        (r, c),
        indptr,
        indices.into_iter().map(|i| i as u64).collect(),
        data,
    )
}

pub fn merge_peaks<I>(peaks: I, half_window_size: u64) -> impl Iterator<Item = Vec<NarrowPeak>>
where
    I: Iterator<Item = NarrowPeak>,
{
    fn iterative_merge(mut peaks: Vec<NarrowPeak>) -> Vec<NarrowPeak> {
        let mut result = Vec::new();
        while !peaks.is_empty() {
            let best_peak = peaks
                .iter()
                .max_by(|a, b| a.p_value.partial_cmp(&b.p_value).unwrap())
                .unwrap()
                .clone();
            peaks = peaks
                .into_iter()
                .filter(|x| x.n_overlap(&best_peak) == 0)
                .collect();
            result.push(best_peak);
        }
        result
    }

    let input = peaks.map(move |mut x| {
        let summit = x.start() + x.peak;
        x.start = summit.saturating_sub(half_window_size);
        x.end = summit + half_window_size + 1;
        x.peak = summit - x.start;
        x
    });
    ExternalSorterBuilder::new()
        .with_compression(2)
        .build()
        .unwrap()
        .sort_by(input, BEDLike::compare)
        .unwrap()
        .map(|x| x.unwrap())
        .merge_sorted_bed_with(iterative_merge)
}

pub fn clip_peak(mut peak: NarrowPeak, chrom_sizes: &crate::genome::ChromSizes) -> NarrowPeak {
    let chr = peak.chrom();
    let max_len = chrom_sizes
        .get(chr)
        .expect(&format!("Size missing for chromosome: {}", chr));
    let new_start = peak.start().max(0).min(max_len);
    let new_end = peak.end().min(max_len);
    peak.set_start(new_start);
    peak.set_end(new_end);
    peak.peak = (new_start + peak.peak).min(new_end) - new_start;
    peak
}

#[derive(Debug, Clone, Copy)]
pub enum Compression {
    Gzip,
    Zstd,
}

impl FromStr for Compression {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "gzip" => Ok(Compression::Gzip),
            "zstd" | "zstandard" => Ok(Compression::Zstd),
            _ => Err(format!("unsupported compression: {}", s)),
        }
    }
}

pub fn open_file_for_write<P: AsRef<Path>>(
    filename: P,
    compression: Option<Compression>,
    compression_level: Option<u32>,
) -> Result<Box<dyn Write + Send>> {
    let buffer = BufWriter::new(
        File::create(&filename)
            .with_context(|| format!("cannot create file: {}", filename.as_ref().display()))?,
    );
    let writer: Box<dyn Write + Send> = match compression {
        None => Box::new(buffer),
        Some(Compression::Gzip) => Box::new(flate2::write::GzEncoder::new(
            buffer,
            flate2::Compression::new(compression_level.unwrap_or(6)),
        )),
        Some(Compression::Zstd) => {
            let mut zstd =
                zstd::stream::Encoder::new(buffer, compression_level.unwrap_or(3) as i32)?;
            zstd.multithread(8)?;
            Box::new(zstd.auto_finish())
        }
    };
    Ok(writer)
}

/// Open a file, possibly compressed. Supports gzip and zstd.
pub fn open_file_for_read<P: AsRef<Path>>(file: P) -> Box<dyn std::io::Read> {
    match detect_compression(file.as_ref()) {
        Some(Compression::Gzip) => Box::new(flate2::read::MultiGzDecoder::new(
            File::open(file.as_ref()).unwrap(),
        )),
        Some(Compression::Zstd) => {
            let r = zstd::stream::read::Decoder::new(File::open(file.as_ref()).unwrap()).unwrap();
            Box::new(r)
        }
        None => Box::new(File::open(file.as_ref()).unwrap()),
    }
}

/// Determine the file compression type. Supports gzip and zstd.
fn detect_compression<P: AsRef<Path>>(file: P) -> Option<Compression> {
    if flate2::read::MultiGzDecoder::new(File::open(file.as_ref()).unwrap())
        .header()
        .is_some()
    {
        Some(Compression::Gzip)
    } else if let Some(ext) = file.as_ref().extension() {
        if ext == "zst" {
            Some(Compression::Zstd)
        } else {
            None
        }
    } else {
        None
    }
}

/// PrefetchIterator allows for prefetching items from an iterator into a buffer.
pub struct PrefetchIterator<T> {
    rx: Receiver<T>,
    // Keep the thread handle so we can join on Drop (nice for deterministic cleanup).
    handle: Option<JoinHandle<()>>,
}

impl<T: Send + 'static> PrefetchIterator<T> {
    pub fn new<I>(iter: I, buffer_size: usize) -> Self
    where
        I: IntoIterator<Item = T> + Send + 'static,
    {
        let (sender, receiver) = sync_channel(buffer_size);
        let handle = std::thread::spawn(move || {
            for item in iter {
                if sender.send(item).is_err() {
                    // If the receiver is dropped, we stop sending more items.
                    break;
                }
            }
        });
        Self {
            rx: receiver,
            handle: Some(handle),
        }
    }
}

impl<T: Send + 'static> Iterator for PrefetchIterator<T> {
    type Item = T;

    fn next(&mut self) -> Option<Self::Item> {
        self.rx.recv().ok()
    }
}

impl<T> Drop for PrefetchIterator<T> {
    fn drop(&mut self) {
        // Dropping rx will cause the producer to exit; join the thread to avoid detach.
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bed_utils::bed::io::Reader;

    #[test]
    fn test_merge_peaks() {
        let input = "chr1\t9977\t16487\ta\t1000\t.\t74.611\t290.442\t293.049\t189
chr1\t9977\t16487\tb\t1000\t.\t74.1871\t295.33\t290.939\t425
chr1\t9977\t16487\tb\t1000\t.\t74.1871\t295\t290.939\t425
chr1\t9977\t16487\tb\t1000\t.\t74.1871\t295\t290.939\t625
chr1\t9977\t16487\tb\t1000\t.\t74.1871\t290\t290.939\t925
chr2\t9977\t16487\tb\t1000\t.\t74.1871\t295\t290.939\t625
chr2\t9977\t16487\tb\t1000\t.\t74.1871\t290\t290.939\t325
chr2\t9977\t16487\tb\t1000\t.\t74.1871\t290\t290.939\t525
chr2\t9977\t16487\tb\t1000\t.\t74.1871\t290\t290.939\t725
chr3\t0\t1164\tb\t1000\t.\t74.1871\t290\t290.939\t100
";
        let output = "chr1\t10202\t10603\tb\t1000\t.\t74.1871\t295.33\t290.939\t200
chr1\t10702\t11103\tb\t1000\t.\t74.1871\t290\t290.939\t200
chr2\t10402\t10803\tb\t1000\t.\t74.1871\t295\t290.939\t200
chr3\t0\t301\tb\t1000\t.\t74.1871\t290\t290.939\t100
";

        let expected: Vec<NarrowPeak> = Reader::new(output.as_bytes(), None)
            .into_records()
            .map(|x| x.unwrap())
            .collect();
        let result: Vec<NarrowPeak> = merge_peaks(
            Reader::new(input.as_bytes(), None)
                .into_records()
                .map(|x| x.unwrap()),
            200,
        )
        .flatten()
        .collect();

        assert_eq!(expected, result);
    }
}
