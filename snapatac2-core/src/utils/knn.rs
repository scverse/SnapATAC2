use super::{csr_from_rows, CsrMatrix};
use hora::core::ann_index::ANNIndex;
use kdtree::distance::squared_euclidean;
use kdtree::kdtree::KdTree;
use ndarray::{AsArray, Ix2};
use rayon::{
    iter::{IndexedParallelIterator, IntoParallelIterator},
    prelude::ParallelIterator,
};
use smallvec::SmallVec;

pub fn nearest_neighbour_graph<'a, A>(points: A, k: usize) -> CsrMatrix<f64>
where
    A: AsArray<'a, f64, Ix2>,
{
    let points = points.into();
    let dimensions = points.shape()[1];
    let mut kdtree = KdTree::new(dimensions);
    points.outer_iter().enumerate().for_each(|(i, point)| {
        kdtree
            .add(
                point.into_iter().cloned().collect::<SmallVec<[f64; 64]>>(),
                i,
            )
            .unwrap();
    });

    let result = points
        .outer_iter()
        .into_par_iter()
        .enumerate()
        .map(|(i, point)| {
            let point = point.into_iter().cloned().collect::<SmallVec<[f64; 64]>>();
            kdtree
                .iter_nearest(point.as_slice(), &squared_euclidean)
                .unwrap()
                .filter_map(|(distance, index)| {
                    if *index == i {
                        None
                    } else {
                        Some((*index, distance.sqrt()))
                    }
                })
                .take(k)
                .collect()
        })
        .collect::<Vec<_>>();
    to_csr_matrix(result)
}

pub fn approximate_nearest_neighbour_graph<'a, A>(points: A, k: usize) -> CsrMatrix<f32>
where
    A: AsArray<'a, f32, Ix2>,
{
    let points = points.into();
    let shape = points.shape();
    let mut index = hora::index::hnsw_idx::HNSWIndex::<f32, usize>::new(
        shape[1],
        &hora::index::hnsw_params::HNSWParams::<f32>::default().max_item(shape[0].max(1000000)),
    );
    for (i, sample) in points.outer_iter().enumerate() {
        index.add(sample.to_vec().as_slice(), i).unwrap();
    }
    index.build(hora::core::metrics::Metric::Euclidean).unwrap();
    let result = points
        .outer_iter()
        .into_par_iter()
        .map(|row| {
            index
                .search_nodes(row.to_vec().as_slice(), k)
                .into_iter()
                .map(|(n, d)| (n.idx().unwrap(), d))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    to_csr_matrix(result)
}

fn to_csr_matrix<I, D>(iter: I) -> CsrMatrix<D>
where
    I: IntoIterator<Item = Vec<(usize, D)>>,
{
    let rows: Vec<_> = iter
        .into_iter()
        .map(|mut row| {
            row.sort_by_key(|x| x.0);
            row
        })
        .collect();
    let n = rows.len();
    csr_from_rows(rows, n)
}
