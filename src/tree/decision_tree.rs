use crate::tree::DecisionTreeParameters;
use crate::tree::decision_tree_node::DecisionTreeNode;
use crate::utils::sorted_samples;
use ndarray::{Array1, ArrayView1, ArrayView2};
use rand::SeedableRng;
use rand::rngs::StdRng;

/// A single decision tree for regression or binary classification.
///
/// Splits features greedily to minimise impurity. Useful on its own for
/// interpretable models; most users will prefer [`RandomForest`], which
/// ensembles many trees for lower variance.
///
/// ```rust
/// use biosphere::{DecisionTree, DecisionTreeParameters};
/// use ndarray::array;
///
/// let X = array![[0.0, 1.0], [1.0, 0.0]];
/// let y = array![0.0, 1.0];
///
/// let mut tree = DecisionTree::new(DecisionTreeParameters::default());
/// tree.fit_with_samples(&X.view(), &y.view(), &[0, 1]);
/// let predictions = tree.predict(&X.view());
/// ```
///
/// [`RandomForest`]: crate::RandomForest
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub struct DecisionTree {
    decision_tree_parameters: DecisionTreeParameters,
    node: DecisionTreeNode,
    /// Impurity-based feature importances (MDI).  Populated after [`fit`] or
    /// [`fit_with_samples`]; `None` before training or after deserialising a
    /// tree that was saved without importances.
    ///
    /// [`fit`]: DecisionTree::fit
    /// [`fit_with_samples`]: DecisionTree::fit_with_samples
    #[cfg_attr(feature = "serde", serde(default))]
    pub(crate) feature_importances: Option<Vec<f64>>,
}

impl Default for DecisionTree {
    fn default() -> Self {
        DecisionTree::new(DecisionTreeParameters::default())
    }
}

impl DecisionTree {
    pub fn new(decision_tree_parameters: DecisionTreeParameters) -> Self {
        DecisionTree {
            decision_tree_parameters,
            node: DecisionTreeNode::default(),
            feature_importances: None,
        }
    }

    pub fn fit_with_samples(
        &mut self,
        X: &ArrayView2<f64>,
        y: &ArrayView1<f64>,
        samples: &[usize],
    ) {
        let mut samples = sorted_samples(X, samples);
        let samples_as_slices = samples.iter_mut().map(|x| x.as_mut_slice()).collect();

        self.fit_with_sorted_samples(X, y, samples_as_slices);
    }

    pub fn fit_with_sorted_samples(
        &mut self,
        X: &ArrayView2<f64>,
        y: &ArrayView1<f64>,
        samples: Vec<&mut [usize]>,
    ) {
        let mut rng = StdRng::seed_from_u64(self.decision_tree_parameters.random_state);

        let mut sum = 0.;
        for s in samples[0].iter() {
            sum += y[*s];
        }

        let n_samples = samples[0].len();
        let mut all_false = vec![false; X.nrows()];
        let mut feature_order = Vec::with_capacity(X.ncols());
        let mut right_scratch = Vec::with_capacity(n_samples);
        let mut feature_importances = vec![0.0; X.ncols()];

        self.node.split(
            X,
            y,
            samples,
            n_samples,
            vec![false; X.ncols()],
            &mut all_false,
            &mut feature_order,
            &mut right_scratch,
            sum,
            &mut rng,
            0,
            &self.decision_tree_parameters,
            &mut feature_importances,
        );

        self.feature_importances = Some(feature_importances);
    }

    pub fn predict(&self, X: &ArrayView2<f64>) -> Array1<f64> {
        let mut predictions = Array1::<f64>::zeros(X.nrows());
        self.predict_into(X, &mut predictions);
        predictions
    }

    pub fn predict_into(&self, X: &ArrayView2<f64>, out: &mut Array1<f64>) {
        for row in 0..X.nrows() {
            out[row] = self.predict_row(&X.row(row));
        }
    }

    pub fn predict_row(&self, X: &ArrayView1<f64>) -> f64 {
        let mut node = &self.node;

        while let Some(feature_idx) = node.feature_index {
            if X[feature_idx] < node.feature_value.unwrap() {
                node = node.left_child.as_ref().unwrap();
            } else {
                node = node.right_child.as_ref().unwrap();
            }
        }
        node.label.unwrap()
    }

    /// Per-feature impurity-based importance (MDI) for this tree.
    ///
    /// Returns `None` if the tree hasn't been trained yet, or if it was
    /// deserialised from a format that predates feature-importance tracking.
    /// The returned slice has length `n_features` and each entry is the
    /// total impurity reduction attributed to that feature across all splits.
    pub fn feature_importances(&self) -> Option<&[f64]> {
        self.feature_importances.as_deref()
    }

    pub fn fit(&mut self, X: &ArrayView2<f64>, y: &ArrayView1<f64>) {
        let samples: Vec<usize> = (0..X.nrows()).collect();
        self.fit_with_samples(X, y, &samples);
    }

    pub(crate) fn root(&self) -> &DecisionTreeNode {
        &self.node
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::load_iris;
    use ndarray::s;
    use rstest::*;

    #[rstest]
    fn test_tree() {
        let data = load_iris();
        let X = data.slice(s![.., 0..4]);
        let y = data.slice(s![.., 4]);

        let mut tree = DecisionTree::default();
        tree.fit(&X, &y);
        let predictions = tree.predict(&X);

        let mse = (&predictions - &y).mapv(|x| x * x).mean().unwrap();
        assert!(mse <= 0.02, "Got mse of {}.", mse);

        let mut another_tree = DecisionTree::default();
        another_tree.fit(&X, &predictions.view());
        let another_predictions = another_tree.predict(&X);

        // predictions were created by a decision tree. We should be able to
        // perfectly replicate these with another decision tree.
        assert_eq!(predictions - another_predictions, Array1::<f64>::zeros(150));
    }

    fn leaf_of<'a>(node: &'a DecisionTreeNode, row: &ArrayView1<f64>) -> &'a DecisionTreeNode {
        match (node.feature_index, node.feature_value) {
            (Some(feature), Some(value)) => {
                let child = if row[feature] < value {
                    &node.left_child
                } else {
                    &node.right_child
                };
                leaf_of(child.as_deref().expect("a split node has both children"), row)
            }
            _ => node,
        }
    }

    #[rstest]
    #[case(1)]
    #[case(5)]
    #[case(20)]
    #[case(80)]
    fn test_every_leaf_holds_min_samples_leaf(#[case] min_samples_leaf: usize) {
        let data = load_iris();
        let X = data.slice(s![.., 0..4]);
        let y = data.slice(s![.., 4]);
        let parameters = DecisionTreeParameters::default()
            .with_max_depth(None)
            .with_min_samples_leaf(min_samples_leaf);
        let mut tree = DecisionTree::new(parameters);
        tree.fit(&X, &y);

        let mut per_leaf = std::collections::HashMap::<*const DecisionTreeNode, usize>::new();
        for row in X.rows() {
            *per_leaf.entry(leaf_of(tree.root(), &row)).or_default() += 1;
        }

        assert!(
            per_leaf.values().all(|&n| n >= min_samples_leaf),
            "leaf sizes {:?}",
            per_leaf.values().collect::<Vec<_>>()
        );
        if min_samples_leaf * 2 > X.nrows() {
            assert_eq!(per_leaf.len(), 1);
        }
    }

    #[test]
    fn test_feature_importances_none_before_fit() {
        let tree = DecisionTree::default();
        assert!(tree.feature_importances().is_none());
    }

    #[test]
    fn test_feature_importances_exist_after_fit() {
        let data = load_iris();
        let X = data.slice(s![.., 0..4]);
        let y = data.slice(s![.., 4]);

        let mut tree = DecisionTree::default();
        tree.fit(&X, &y);

        let importances = tree.feature_importances().unwrap();
        assert_eq!(importances.len(), 4);
        // At least one feature should have been used for splitting.
        assert!(importances.iter().any(|&v| v > 0.0));
    }

    #[test]
    fn test_feature_importances_length_matches_n_features() {
        let data = load_iris();
        let X = data.slice(s![.., 0..4]); // 4 features
        let y = data.slice(s![.., 4]);

        let mut tree = DecisionTree::default();
        tree.fit(&X, &y);

        let importances = tree.feature_importances().unwrap();
        assert_eq!(importances.len(), 4);
    }
}

#[cfg(test)]
mod feature_importance_tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_zero_variance_data_gives_zero_importances() {
        // All features are constant — no splits possible.
        let X = array![[1.0, 2.0], [1.0, 2.0], [1.0, 2.0], [1.0, 2.0]];
        let y = array![0.0, 1.0, 0.0, 1.0];

        let mut tree = DecisionTree::default();
        tree.fit(&X.view(), &y.view());

        let importances = tree.feature_importances().unwrap();
        assert_eq!(importances.len(), 2);
        for &v in importances {
            assert_eq!(v, 0.0);
        }
    }

    #[test]
    fn test_informative_feature_gets_high_importance() {
        // Feature 0 perfectly separates the target (threshold at 0.5).
        // Feature 1 is pure noise.
        let X = array![
            [0.0, 0.9],
            [0.0, 0.1],
            [1.0, 0.3],
            [1.0, 0.7],
            [0.0, 0.5],
            [1.0, 0.2],
        ];
        let y = array![0.0, 0.0, 1.0, 1.0, 0.0, 1.0];

        let mut tree = DecisionTree::default();
        tree.fit(&X.view(), &y.view());

        let importances = tree.feature_importances().unwrap();
        assert_eq!(importances.len(), 2);
        // Feature 0 should have positive importance.
        assert!(importances[0] > 0.0);
        // Feature 0 should be more important than feature 1.
        assert!(importances[0] > importances[1]);
    }
}

#[cfg(feature = "serde")]
#[test]
fn test_serialized_deserialized_tree_predicts_same_as_fit_tree() {
    use crate::{MaxFeatures, testing::load_iris};
    use ndarray::s;

    let data = load_iris();
    let X = data.slice(s![.., 0..4]);
    let y = data.slice(s![.., 4]);

    let parameters = DecisionTreeParameters::default()
        .with_max_depth(Some(4))
        .with_max_features(MaxFeatures::Value(2))
        .with_random_state(123);
    let mut tree = DecisionTree::new(parameters);
    tree.fit(&X, &y);
    let predictions = tree.predict(&X);

    let bytes = postcard::to_stdvec(&tree).unwrap();
    let restored_tree: DecisionTree = postcard::from_bytes(bytes.as_slice()).unwrap();

    assert_eq!(predictions, restored_tree.predict(&X));
}

#[cfg(feature = "serde")]
#[test]
fn test_serialized_deserialized_tree_preserves_importances() {
    use crate::{MaxFeatures, testing::load_iris};
    use ndarray::s;

    let data = load_iris();
    let X = data.slice(s![.., 0..4]);
    let y = data.slice(s![.., 4]);

    let parameters = DecisionTreeParameters::default()
        .with_max_depth(Some(4))
        .with_max_features(MaxFeatures::Value(2))
        .with_random_state(123);
    let mut tree = DecisionTree::new(parameters);
    tree.fit(&X, &y);

    let original = tree.feature_importances().unwrap().to_vec();

    let bytes = postcard::to_stdvec(&tree).unwrap();
    let restored: DecisionTree = postcard::from_bytes(bytes.as_slice()).unwrap();

    let roundtripped = restored.feature_importances().unwrap();
    assert_eq!(original.len(), roundtripped.len());
    for (i, (&a, &b)) in original.iter().zip(roundtripped.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-12,
            "feature {i}: original={a}, roundtripped={b}"
        );
    }
}
