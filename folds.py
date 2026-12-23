"""Read external positive splits and apply the LSNSCDA negative sampler."""
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.stats import chi2
import pandas as pd


DATA = Path(__file__).resolve().parent / "dataset"
N_DRUG, N_CIRC = 218, 271


def read_benchmark():
    def read_pairs(name):
        a = np.loadtxt(DATA / name, delimiter=",", dtype=np.int64)
        pairs = set(map(tuple, a))
        if len(pairs) != len(a):
            raise ValueError(f"Duplicate pairs in {name}")
        return a

    positive = read_pairs("AllEdge_DrCr.csv")
    unknown = read_pairs("AllNegative_DrCr.csv")
    universe = {(i, j + N_DRUG) for i in range(N_DRUG) for j in range(N_CIRC)}
    pos_set, unknown_set = set(map(tuple, positive)), set(map(tuple, unknown))
    if pos_set & unknown_set or pos_set | unknown_set != universe:
        raise ValueError("Expected complementary positive and unknown pair sets")

    def similarity(filename, n):
        matrix = np.loadtxt(DATA / filename, delimiter=",", skiprows=1,
                            usecols=range(1, n + 1), dtype=np.float32)
        if matrix.shape != (n, n) or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid similarity matrix in {filename}")
        matrix.setflags(write=False)
        return matrix

    return (positive, unknown, similarity("drug_str_sim.csv", N_DRUG),
            similarity("gene_seq_sim.csv", N_CIRC))


def interaction_matrix(train_pairs):
    matrix = np.zeros((N_DRUG, N_CIRC), dtype=np.float32)
    drugs, nodes = train_pairs[train_pairs[:, 2] == 1, :2].T
    matrix[drugs, nodes - N_DRUG] = 1
    return matrix


# Variance test and candidate selection.
alpha = 0.05


def variance_test(sample_var, pop_var, n, alpha):
    critical_value1 = chi2.ppf(1 - alpha, n - 1)
    critical_value2 = chi2.ppf(alpha, n - 1)
    if sample_var * (n-1) / pop_var > critical_value1: # or sample_var * (n-1) / pop_var < critical_value2:
        return True
    else:
        return False


def population_variance(sim_array):
    arr = sim_array
    diag_indices = np.arange(arr.shape[0])

    not_diag_indices = np.ones_like(arr, dtype=bool)
    not_diag_indices[diag_indices, diag_indices] = False

    arr_no_diag = arr[not_diag_indices].reshape(arr.shape[0], -1)

    assert arr_no_diag.shape[0] == sim_array.shape[0]
    assert arr_no_diag.shape[1] == sim_array.shape[1] - 1

    data_flattened = arr_no_diag.flatten()

    variance = np.var(data_flattened)
    return variance


def get_sample_variance(sim_array,index):
    combinations = []
    for i in range(len(index)):
        for j in range(i + 1, len(index)):
            combinations.append(sim_array[index[i], index[j]])
    assert len(combinations) == len(index) * (len(index)-1) /2
    variance = np.var(np.array(combinations))
    return variance


def get_negtive_po(min_value,min_value2,cir_sim, drug_sim, positive_pairs,numdrug,nega_threshold):
    resultt = []
    circ_num = positive_pairs['target'].unique()
    circ_vari = population_variance(cir_sim)
    drug_vari = population_variance(drug_sim)

    for i in circ_num:
        min_indexes = np.argsort(-cir_sim[i-numdrug])[:min_value]
        min_values = min_indexes.tolist()
        true = positive_pairs.loc[positive_pairs['target'] == i, 'source'].tolist()
        if len(true) <= nega_threshold:
            continue
        c2d_sample_variance = get_sample_variance(drug_sim,true)
        is_significantly_different = variance_test(c2d_sample_variance, drug_vari, len(true), alpha)
        if is_significantly_different:
            pairwise_combinations = [(y, x+numdrug) for x in min_values for y in true]
            resultt += pairwise_combinations
    drug_num = positive_pairs['source'].unique()
    for j in drug_num:
        min_indexes = np.argsort(-drug_sim[j])[:min_value2]
        min_values = min_indexes.tolist()
        true = positive_pairs.loc[positive_pairs['source'] == j, 'target'].tolist()
        if len(true) <= nega_threshold:
            continue
        d2c_sample_variance = get_sample_variance(cir_sim,[m-numdrug for m in true])
        is_significantly_different = variance_test(d2c_sample_variance, circ_vari, len(true), alpha)
        if is_significantly_different:
            pairwise_combinations = [(x, y) for x in min_values for y in true]
            resultt += pairwise_combinations

    return list(set(resultt))



def get_negtive_ne(min_value,min_value2,cir_sim, drug_sim, positive_pairs,numdrug,nega_threshold):
    resultt = []
    circ_num = positive_pairs['target'].unique()
    circ_vari = population_variance(cir_sim)
    drug_vari = population_variance(drug_sim)

    for i in circ_num:
        min_indexes = np.argsort(cir_sim[i-numdrug])[:min_value]
        min_values = min_indexes.tolist()
        true = positive_pairs.loc[positive_pairs['target'] == i, 'source'].tolist()
        if len(true) <= nega_threshold:
            continue
        c2d_sample_variance = get_sample_variance(drug_sim,true)
        is_significantly_different = variance_test(c2d_sample_variance, drug_vari, len(true), alpha)
        if is_significantly_different:
            pairwise_combinations = [(y, x+numdrug) for x in min_values for y in true]
            resultt += pairwise_combinations
    drug_num = positive_pairs['source'].unique()
    for j in drug_num:
        min_indexes = np.argsort(drug_sim[j])[:min_value2]
        min_values = min_indexes.tolist()
        true = positive_pairs.loc[positive_pairs['source'] == j, 'target'].tolist()
        if len(true) <= nega_threshold:
            continue
        d2c_sample_variance = get_sample_variance(cir_sim,[m-numdrug for m in true])
        is_significantly_different = variance_test(d2c_sample_variance, circ_vari, len(true), alpha)
        if is_significantly_different:
            pairwise_combinations = [(x, y) for x in min_values for y in true]
            resultt += pairwise_combinations
    return list(set(resultt))


def read_fold(args, fold, benchmark):
    """Use the supplied index lists in their original order. No split generation."""
    positive, unknown, drug_sim, cir_sim = benchmark
    path = args.split_dir / f"{fold}.json"
    with path.open(encoding="utf-8") as f:
        data = json.load(f)

    def positives(key):
        indices = np.asarray(data[key])
        if (indices.ndim != 2 or indices.shape[1] != 2 or not len(indices)
                or not np.issubdtype(indices.dtype, np.integer)):
            raise ValueError(f"Expected integer [circRNA, drug] pairs in {path} ({key})")
        frame = pd.DataFrame(indices, columns=["target", "source"])
        frame["target"] += N_DRUG
        return frame

    train_pos_pairs = positives("train_interact_pos")
    test_pos_pairs = positives("val_interact_pos")
    combined = pd.concat([train_pos_pairs, test_pos_pairs])[["source", "target"]].to_numpy()
    if len(combined) != len(positive) or set(map(tuple, combined)) != set(map(tuple, positive)):
        raise ValueError(f"{path} must partition all benchmark positives exactly once")

    AllNegative_all = pd.DataFrame(unknown, columns=["source", "target"])
    AllNegative_all = pd.merge(AllNegative_all, train_pos_pairs, how='left', indicator=True)
    AllNegative_all = AllNegative_all[AllNegative_all['_merge'] == 'left_only'].copy()
    AllNegative_all.drop('_merge', axis=1, inplace=True)


    train_most_sim = get_negtive_po(args.min_value_po,args.min_value_po2,cir_sim,drug_sim,train_pos_pairs,N_DRUG,args.nega_threshold)
    train_AllNegative_po = pd.DataFrame(train_most_sim, columns=['source', 'target'])
    train_not_most_sim = get_negtive_ne(args.min_value_ne,args.min_value_ne2,cir_sim,drug_sim,train_pos_pairs,N_DRUG,args.nega_threshold)
    train_AllNegative_ne = pd.DataFrame(train_not_most_sim, columns=['source', 'target'])
    train_AllNegative_ne = pd.merge(AllNegative_all, train_AllNegative_ne, on=['source', 'target'], how='inner')
    train_AllNegative_ne = train_AllNegative_ne.drop_duplicates()

    if len(train_AllNegative_ne) > len(train_pos_pairs)/2:
        train_AllNegative_ne = train_AllNegative_ne.sample(n=int(len(train_pos_pairs)/2))

    merged_df = pd.merge(AllNegative_all, train_AllNegative_po, how='left', indicator=True)
    df2_filtered = merged_df[merged_df['_merge'] == 'left_only'].copy()
    df2_filtered.drop('_merge', axis=1, inplace=True)

    merged_df2 = pd.merge(df2_filtered, train_AllNegative_ne, how='left', indicator=True)
    df2_filtered2 = merged_df2[merged_df2['_merge'] == 'left_only'].copy()
    df2_filtered2.drop('_merge', axis=1, inplace=True)
    df2_filtered2 = df2_filtered2.drop_duplicates()
    train_negative_pairs = df2_filtered2.sample(n=(len(train_pos_pairs) - len(train_AllNegative_ne)))
    train_negative_pairs = pd.concat([train_negative_pairs, train_AllNegative_ne],ignore_index=True)


    test_most_sim = get_negtive_po(args.min_value_po,args.min_value_po2,cir_sim,drug_sim,test_pos_pairs,N_DRUG,args.nega_threshold)
    test_AllNegative_po = pd.DataFrame(test_most_sim, columns=['source', 'target'])
    test_not_most_sim = get_negtive_ne(args.min_value_ne,args.min_value_ne2,cir_sim,drug_sim,train_pos_pairs,N_DRUG,args.nega_threshold)
    test_AllNegative_ne = pd.DataFrame(test_not_most_sim, columns=['source', 'target'])
    test_AllNegative_ne = pd.merge(AllNegative_all, test_AllNegative_ne, on=['source', 'target'], how='inner')
    if len(test_AllNegative_ne) > len(test_pos_pairs)/2:
        test_AllNegative_ne = test_AllNegative_ne.sample(n=int(len(test_pos_pairs)/2))

    merged_df_test = pd.merge(AllNegative_all, train_negative_pairs, how='left', indicator=True)
    df_filtered_test = merged_df_test[merged_df_test['_merge'] == 'left_only'].copy()
    df_filtered_test.drop('_merge', axis=1, inplace=True)

    merged_df_po = pd.merge(df_filtered_test, test_AllNegative_po, how='left', indicator=True)
    df_filtered_po = merged_df_po[merged_df_po['_merge'] == 'left_only'].copy()
    df_filtered_po.drop('_merge', axis=1, inplace=True)

    merged_df_ne = pd.merge(df_filtered_po, test_AllNegative_ne, how='left', indicator=True)
    df_filtered_ne = merged_df_ne[merged_df_ne['_merge'] == 'left_only'].copy()
    df_filtered_ne.drop('_merge', axis=1, inplace=True)

    test_negative_pairs = df_filtered_ne.sample(n=(len(test_pos_pairs) - len(test_AllNegative_ne)))
    test_negative_pairs = pd.concat([test_negative_pairs, test_AllNegative_ne],ignore_index=True)


    train_pos_pairs["label"] = 1
    train_negative_pairs["label"] = 0
    train_pairs = pd.concat([train_pos_pairs, train_negative_pairs], ignore_index=True)
    test_pos_pairs["label"] = 1
    test_negative_pairs["label"] = 0
    test_pairs = pd.concat([test_pos_pairs, test_negative_pairs], ignore_index=True)
    columns = ["source", "target", "label"]
    train = train_pairs[columns].to_numpy(dtype=np.int64)
    test = test_pairs[columns].to_numpy(dtype=np.int64)
    if train_pairs.duplicated(["source", "target"]).any() or test_pairs.duplicated(["source", "target"]).any():
        raise ValueError(f"Duplicate pairs within fold {fold}")
    overlap = set(map(tuple, train[:, :2])) & set(map(tuple, test[:, :2]))
    if overlap:
        warnings.warn(f"Fold {fold}: the sampler shared {len(overlap)} pairs between "
                      "training and evaluation. Metrics are not independent.", RuntimeWarning)
    return train, test
