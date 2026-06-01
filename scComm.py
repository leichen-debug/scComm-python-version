import numpy as np
import pandas as pd
import scipy.sparse as sp
import gc
import contextlib
import joblib
from collections import defaultdict
from tqdm.auto import tqdm
from joblib import Parallel, delayed
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

@contextlib.contextmanager
def tqdm_joblib(tqdm_object):
    
    class TqdmBatchCompletionCallback(joblib.parallel.BatchCompletionCallBack):
        def __call__(self, *args, **kwargs):
            tqdm_object.update(n=self.batch_size)
            return super().__call__(*args, **kwargs)

    old_batch_callback = joblib.parallel.BatchCompletionCallBack
    joblib.parallel.BatchCompletionCallBack = TqdmBatchCompletionCallback
    try:
        yield tqdm_object
    finally:
        joblib.parallel.BatchCompletionCallBack = old_batch_callback
        tqdm_object.close()
        
def compute_entropy(y):
    
    y = np.asarray(y, dtype=np.float32)
    total = np.sum(y)
    if total == 0:
        return 0.0
    p = y / total
    p = p[p > 0]
    return -np.sum(p * np.log(p))

def fast_pearson(x, y):

    if len(x) < 2:
        return 0.0
    mean_x, mean_y = np.mean(x), np.mean(y)
    diff_x, diff_y = x - mean_x, y - mean_y
    cov = np.sum(diff_x * diff_y)
    var_x = np.sum(diff_x ** 2)
    var_y = np.sum(diff_y ** 2)
    if var_x == 0 or var_y == 0:
        return 0.0
    return cov / np.sqrt(var_x * var_y)

def calc_tfcor_chunk(chunk_indices, expr_arr, tf_from_indices, tf_to_indices, anno, groups):

    G = len(groups)
    chunk_size = len(chunk_indices)
    local_tfcor = np.zeros((chunk_size, G), dtype=np.float32)
    group_masks = [anno == g for g in groups]
    
    for chunk_idx, global_idx in enumerate(chunk_indices):
        v1 = expr_arr[tf_from_indices[global_idx], :]
        v2 = expr_arr[tf_to_indices[global_idx], :]
        for k in range(G):
            mask = group_masks[k]
            if np.sum(mask) >= 2:
                local_tfcor[chunk_idx, k] = fast_pearson(v1[mask], v2[mask])
    return chunk_indices, local_tfcor

def calc_cci_chunk(chunk_indices, expr_arr, anno, fakeanno, groups, totalweight, from_indices, to_indices, n_cells, G, show_progress=False):

    local_cciscore = np.zeros((n_cells, n_cells), dtype=np.float32)
    local_sender_lr = np.zeros((len(chunk_indices), n_cells), dtype=np.float32)
    local_receptor_lr = np.zeros((len(chunk_indices), n_cells), dtype=np.float32)
    local_lrscore = np.zeros((G, G, len(chunk_indices)), dtype=np.float32)
    local_fakelrscore = np.zeros((G, G, len(chunk_indices)), dtype=np.float32)
    local_fakegroup_LR_dist = np.zeros((len(chunk_indices), 2), dtype=np.float32)
    
    group_to_idx = {g: idx for idx, g in enumerate(groups)}
    anno_idx = np.array([group_to_idx[a] for a in anno])
    fakeanno_idx = np.array([group_to_idx[a] for a in fakeanno])
    
    anno_masks = [anno == g for g in groups]
    fakeanno_masks = [fakeanno == g for g in groups]
    
    if show_progress:
        iterator = tqdm(chunk_indices, desc="Evaluating Cell-Cell Communication Score")
    else:
        iterator = chunk_indices
        
    for chunk_l, global_l in enumerate(iterator):
        from_idx = from_indices[global_l]
        to_idx = to_indices[global_l]
        
        std_from = np.std(expr_arr[from_idx, :], ddof=1)
        std_to = np.std(expr_arr[to_idx, :], ddof=1)
        thissd = np.sqrt(std_from * std_to)
        if thissd < 0.1:
            continue
            
        exprlij = np.sqrt(np.outer(expr_arr[from_idx, :], expr_arr[to_idx, :]))
        exprlij_nonzero = exprlij[exprlij > 0]
        if exprlij_nonzero.size == 0:
            continue
            
        nonzeroprop = exprlij_nonzero.size / exprlij.size
        if nonzeroprop <= 0.0001:
            continue
            
        thismean = np.mean(exprlij_nonzero) * nonzeroprop
        
        if exprlij_nonzero.size > 1:
            var_nonzero = np.var(exprlij_nonzero, ddof=1)
        else:
            var_nonzero = np.nan
            
        thissd_val = np.sqrt((var_nonzero + (1 - nonzeroprop) * np.mean(exprlij_nonzero)**2) * nonzeroprop)
        
        if np.isnan(thissd_val) or thissd_val == 0:
            continue
            
        exprlij = (exprlij - thismean) / thissd_val
        exprlij = np.clip(exprlij, 0, 5)
        
        w_mat = totalweight[anno_idx[:, np.newaxis], anno_idx[np.newaxis, :], global_l]
        fw_mat = totalweight[fakeanno_idx[:, np.newaxis], fakeanno_idx[np.newaxis, :], global_l]
        
        cciaddmat = exprlij * w_mat
        fakecciaddmat = exprlij * fw_mat
        
        local_sender_lr[chunk_l, :] = np.sum(cciaddmat, axis=1)
        local_receptor_lr[chunk_l, :] = np.sum(cciaddmat, axis=0)
        local_cciscore += cciaddmat
        
        for i in range(G):
            mask_i = anno_masks[i]
            fake_mask_i = fakeanno_masks[i]
            if not np.any(mask_i) and not np.any(fake_mask_i):
                continue
            for j in range(G):
                mask_j = anno_masks[j]
                fake_mask_j = fakeanno_masks[j]
                
                if np.any(mask_i) and np.any(mask_j):
                    sub = cciaddmat[mask_i][:, mask_j]
                    if sub.size > 0:
                        local_lrscore[i, j, chunk_l] = np.mean(sub)
                        
                if np.any(fake_mask_i) and np.any(fake_mask_j):
                    sub_fake = fakecciaddmat[fake_mask_i][:, fake_mask_j]
                    if sub_fake.size > 0:
                        local_fakelrscore[i, j, chunk_l] = np.mean(sub_fake)
                        
        nullmean = np.mean(local_fakelrscore[:, :, chunk_l])
        nullsd = np.std(local_fakelrscore[:, :, chunk_l], ddof=1) if local_fakelrscore[:, :, chunk_l].size > 1 else 0.0
        local_fakegroup_LR_dist[chunk_l, 0] = nullmean
        local_fakegroup_LR_dist[chunk_l, 1] = nullsd
        
    return {
        'cciscore': local_cciscore,
        'sender_lr': local_sender_lr,
        'receptor_lr': local_receptor_lr,
        'lrscore': local_lrscore,
        'fakegroup_LR_dist': local_fakegroup_LR_dist,
        'chunk_indices': chunk_indices
    }

def CalcGroupCCI(cciscore, groups, anno):

    N = len(anno)
    G = len(groups)
    
    M = np.zeros((N, G), dtype=np.float32)
    group_to_idx = {g: idx for idx, g in enumerate(groups)}
    anno_idx = np.array([group_to_idx[a] for a in anno])
    M[np.arange(N), anno_idx] = 1.0
    
    counts = M.sum(axis=0)
    C = counts[:, np.newaxis] * counts[np.newaxis, :]
    S = M.T @ cciscore @ M
    GroupCCC = np.divide(S, C, out=np.zeros_like(S, dtype=np.float32), where=C != 0)
    
    return GroupCCC, M, C


def perm_worker_vectorized(M, cciscore, C):

    N = M.shape[0]
    shuffled_idx = np.random.permutation(N)
    M_fake = M[shuffled_idx, :]
    
    S_fake = M_fake.T @ cciscore @ M_fake
    GroupCCC_fake = np.divide(S_fake, C, out=np.zeros_like(S_fake, dtype=np.float32), where=C != 0)
    return GroupCCC_fake.flatten()

class ScComm:
    def __init__(self, adata, obs_col, lr_database="./data/LRpairs.txt", tf_database="./dorothea.csv"):
        print("##### scCommInit: Filtering databases and caching expression values #####")
        self.adata = adata
        self.obs_col = obs_col
        
        self.lr_network = pd.read_csv(lr_database, sep="\t", header=None)
        self.lr_network.columns = ["from", "to"]
        
        self.tfs = pd.read_csv(tf_database)
        self.tfs.columns.values[2:4] = ["from", "to"]
        
        genes_in_expr = set(adata.var_names)
        
        good_lr = self.lr_network['from'].isin(genes_in_expr) & self.lr_network['to'].isin(genes_in_expr)
        self.lr_network = self.lr_network[good_lr].reset_index(drop=True)
        self.LRpairs_str = (self.lr_network['from'] + "---" + self.lr_network['to']).tolist()
        
        good_tfs = self.tfs['from'].isin(genes_in_expr) & self.tfs['to'].isin(genes_in_expr)
        self.tfs = self.tfs[good_tfs & (self.tfs['is_inhibition'] == 0)].reset_index(drop=True)
        
        self.anno = adata.obs[obs_col].astype(str).values
        groups = []
        seen = set()
        for item in self.anno:
            if item not in seen:
                seen.add(item)
                groups.append(item)
        self.groups = np.array(groups)
        
        self.cell_names = adata.obs_names.tolist()
        self.cellanno = pd.DataFrame({'cellname': self.cell_names, 'anno': self.anno})
        
        required_genes = list(set(self.lr_network['from']).union(set(self.lr_network['to'])).union(set(self.tfs['from'])).union(set(self.tfs['to'])))
        adata_sub = adata[:, required_genes]
        
        if sp.issparse(adata_sub.X):
            self.expr_arr = adata_sub.X.toarray().T.astype(np.float32)
        else:
            self.expr_arr = adata_sub.X.T.astype(np.float32)
            
        self.gene_to_idx = {gene: idx for idx, gene in enumerate(required_genes)}
        
        del adata_sub
        gc.collect()

    def CalcWeights(self, set_weight1=False, set_weight2=False, set_weight3=False, n_jobs=1):
        G = len(self.groups)
        L = len(self.lr_network)
        
        lr_from_indices = np.array([self.gene_to_idx[g] for g in self.lr_network['from']])
        lr_to_indices = np.array([self.gene_to_idx[g] for g in self.lr_network['to']])
        
        meanexpr = np.zeros((self.expr_arr.shape[0], G), dtype=np.float32)
        for k, g in enumerate(self.groups):
            mask = (self.anno == g)
            sub_expr = self.expr_arr[:, mask]
            if sub_expr.shape[1] >= 2:
                meanexpr[:, k] = np.mean(sub_expr, axis=1)
            elif sub_expr.shape[1] == 1:
                meanexpr[:, k] = sub_expr[:, 0]
            else:
                meanexpr[:, k] = 0.0
                
        weight1 = np.ones(L, dtype=np.float32)
        weight2 = np.ones((G, G, L), dtype=np.float32)
        weight3 = np.ones((G, G, L), dtype=np.float32)
        totalweight = np.ones((G, G, L), dtype=np.float32)
        
        if not set_weight1:
            print("##### Calculating Weight 1")
            for l in tqdm(range(L), desc="Weight 1"):
                from_idx = lr_from_indices[l]
                to_idx = lr_to_indices[l]
                
                groupexpr_l = meanexpr[from_idx, :].copy() + 0.001
                groupexpr_r = meanexpr[to_idx, :].copy() + 0.001
                
                groupexpr_l[np.isnan(groupexpr_l)] = 0.001
                groupexpr_r[np.isnan(groupexpr_r)] = 0.001
                
                ent_l = compute_entropy(groupexpr_l)
                ent_r = compute_entropy(groupexpr_r)
                
                weight1[l] = 1.0 / (1.0 + ent_l + ent_r)
                totalweight[:, :, l] = weight1[l]
                
            weight1[np.isnan(weight1)] = 0
            weight1 = np.clip(weight1, 0, 1)
            median_w1 = np.median(weight1)
            if median_w1 > 0:
                weight1 = weight1 / median_w1 * 0.5
                
        if not set_weight2:
            print("##### Calculating Weight 2")
            eta = 0.1
            to_groups = defaultdict(list)
            from_groups = defaultdict(list)
            for idx in range(L):
                to_groups[lr_to_indices[idx]].append(idx)
                from_groups[lr_from_indices[idx]].append(idx)
                
            for l in tqdm(range(L), desc="Weight 2"):
                from_idx = lr_from_indices[l]
                to_idx = lr_to_indices[l]
                
                alll = to_groups[to_idx]
                allr = from_groups[from_idx]
                
                w1mat = np.zeros((G, G), dtype=np.float32)
                w2mat = np.zeros((G, G), dtype=np.float32)
                
                from_of_alll_idx = lr_from_indices[alll]
                to_of_allr_idx = lr_to_indices[allr]
                
                for i in range(G):
                    maxl = np.max(meanexpr[from_of_alll_idx, i]) if len(from_of_alll_idx) > 0 else 0.0
                    val_l = meanexpr[from_idx, i]
                    denom1 = np.exp(eta * maxl) - 1.0
                    w1mat[i, :] = 0.0 if denom1 == 0 else (np.exp(eta * val_l) - 1.0) / denom1
                        
                    maxr = np.max(meanexpr[to_of_allr_idx, i]) if len(to_of_allr_idx) > 0 else 0.0
                    val_r = meanexpr[to_idx, i]
                    denom2 = np.exp(eta * maxr) - 1.0
                    w2mat[:, i] = 0.0 if denom2 == 0 else (np.exp(eta * val_r) - 1.0) / denom2
                        
                weight2[:, :, l] = np.sqrt(w1mat**2 + w2mat**2) / np.sqrt(2)
                
            weight2[np.isnan(weight2)] = 0
            totalweight = totalweight * weight2
            totalweight[np.isnan(totalweight)] = 0
            
        if not set_weight3:
            print("##### Calculating Weight 3")
            n_tfs = len(self.tfs)
            tf_from_indices = np.array([self.gene_to_idx[g] for g in self.tfs['from']])
            tf_to_indices = np.array([self.gene_to_idx[g] for g in self.tfs['to']])
            
            if n_jobs > 1:
                chunks = np.array_split(np.arange(n_tfs), n_jobs)
                results_tf = Parallel(n_jobs=n_jobs, prefer="threads")(
                    delayed(calc_tfcor_chunk)(chunk, self.expr_arr, tf_from_indices, tf_to_indices, self.anno, self.groups)
                    for chunk in chunks
                )
                tfcor = np.zeros((n_tfs, G), dtype=np.float32)
                for chunk_idx, local_tfcor in results_tf:
                    tfcor[chunk_idx, :] = local_tfcor
            else:
                tfcor = np.zeros((n_tfs, G), dtype=np.float32)
                group_masks = [self.anno == g for g in self.groups]
                for l in tqdm(range(n_tfs), desc="TF Correlations"):
                    v1 = self.expr_arr[tf_from_indices[l], :]
                    v2 = self.expr_arr[tf_to_indices[l], :]
                    for k in range(G):
                        mask = group_masks[k]
                        if np.sum(mask) >= 2:
                            tfcor[l, k] = fast_pearson(v1[mask], v2[mask])
                            
            tfs_to_genes = self.tfs['to'].values
            tfs_to_map = defaultdict(list)
            for idx, g in enumerate(tfs_to_genes):
                tfs_to_map[g].append(idx)
                
            for l in tqdm(range(L), desc="Weight 3 Mapping"):
                from_gene = self.lr_network['from'].iloc[l]
                to_gene = self.lr_network['to'].iloc[l]
                
                idx_from = tfs_to_map[from_gene]
                idx_to = tfs_to_map[to_gene]
                
                lcor = np.zeros(G, dtype=np.float32)
                rcor = np.zeros(G, dtype=np.float32)
                
                for k in range(G):
                    lcor[k] = np.abs(np.mean(tfcor[idx_from, k])) if len(idx_from) > 0 else 0.0
                    rcor[k] = np.abs(np.mean(tfcor[idx_to, k])) if len(idx_to) > 0 else 0.0
                
                weight3[:, :, l] = (lcor[:, np.newaxis] + rcor[np.newaxis, :]) / 2.0
                
            weight3 = 1.0 / (1.0 + np.exp(-10.0 * weight3))
            totalweight = totalweight * weight3
            
        return {
            'totalweight': totalweight,
            'weight1': weight1,
            'weight2': weight2,
            'weight3': weight3
        }

    def CalcCCI(self, weights, n_jobs=1):
        fakeanno = np.random.permutation(self.anno)
        
        G = len(self.groups)
        L = len(self.lr_network)
        n_cells = self.expr_arr.shape[1]
        
        from_indices = np.array([self.gene_to_idx[g] for g in self.lr_network['from']])
        to_indices = np.array([self.gene_to_idx[g] for g in self.lr_network['to']])
        
        totalweight = weights['totalweight']
        
        if n_jobs > 1:
            chunks = np.array_split(np.arange(L), min(L, max(n_jobs * 4, 100)))
            
            with tqdm_joblib(tqdm(desc="Evaluating Cell-Cell Communication Score", total=len(chunks))) as pb:
                results = Parallel(n_jobs=n_jobs)(
                    delayed(calc_cci_chunk)(
                        chunk, self.expr_arr, self.anno, fakeanno, self.groups, totalweight, from_indices, to_indices, n_cells, G
                    )
                    for chunk in chunks
                )
            
            cciscore = np.zeros((n_cells, n_cells), dtype=np.float32)
            sender_lr = np.zeros((L, n_cells), dtype=np.float32)
            receptor_lr = np.zeros((L, n_cells), dtype=np.float32)
            lrscore = np.zeros((G, G, L), dtype=np.float32)
            fakegroup_LR_dist = np.zeros((L, 2), dtype=np.float32)
            
            for res in results:
                cciscore += res['cciscore']
                chunk_idx = res['chunk_indices']
                sender_lr[chunk_idx, :] = res['sender_lr']
                receptor_lr[chunk_idx, :] = res['receptor_lr']
                lrscore[:, :, chunk_idx] = res['lrscore']
                fakegroup_LR_dist[chunk_idx, :] = res['fakegroup_LR_dist']
                
            del results
            gc.collect()
        else:
            res = calc_cci_chunk(np.arange(L), self.expr_arr, self.anno, fakeanno, self.groups, totalweight, from_indices, to_indices, n_cells, G, show_progress=True)
            cciscore = res['cciscore']
            sender_lr = res['sender_lr']
            receptor_lr = res['receptor_lr']
            lrscore = res['lrscore']
            fakegroup_LR_dist = res['fakegroup_LR_dist']
            
        return {
            'cciscore': cciscore,
            'lrscore': lrscore,
            'sender_lr': sender_lr,
            'receptor_lr': receptor_lr,
            'fakegroup_LR_dist': fakegroup_LR_dist
        }

def FindHighCommGroup_Permutation_Simple(anno, GroupCCC, cciscore, groups, n_jobs=1):

    _, M, C = CalcGroupCCI(cciscore, groups, anno)
    
    if n_jobs > 1:
        with tqdm_joblib(tqdm(desc="Permutation Group Test (Vectorized)", total=100)) as pb:
            nullgroupccc_list = Parallel(n_jobs=n_jobs, prefer="threads")(
                delayed(perm_worker_vectorized)(M, cciscore, C) for _ in range(100)
            )
        nullgroupccc = np.concatenate(nullgroupccc_list)
    else:
        nullgroupccc_list = []
        for _ in tqdm(range(100), desc="Permutation Group Test (Vectorized)"):
            nullgroupccc_list.append(perm_worker_vectorized(M, cciscore, C))
        nullgroupccc = np.concatenate(nullgroupccc_list)
        
    fakemean = np.mean(nullgroupccc)
    fakesd = np.std(nullgroupccc, ddof=1)
    
    if fakesd < 1e-8:
        fakesd = 1e-8
        
    GroupCCC_Zscore = (GroupCCC - fakemean) / fakesd
    GroupCCC_pv = norm.sf(GroupCCC_Zscore)
    
    p_flat = GroupCCC_pv.flatten()
    p_adj_flat = multipletests(p_flat, method='holm')[1]
    GroupCCC_padj = p_adj_flat.reshape(GroupCCC_pv.shape)
    
    g1_list, g2_list = [], []
    if not np.any(np.isnan(GroupCCC_padj)):
        for i in range(len(groups)):
            for j in range(len(groups)):
                if GroupCCC_padj[i, j] < 0.05:
                    g1_list.append(groups[i])
                    g2_list.append(groups[j])
                    
    GroupCCC_sig = pd.DataFrame({'g1': g1_list, 'g2': g2_list})
    
    return {
        'GroupCCC_sig': GroupCCC_sig,
        'GroupCCC_Zscore': GroupCCC_Zscore,
        'GroupCCC_padj': GroupCCC_padj
    }

def FindHighCommCell(cciscore, anno, cell_names, GroupCCC_sig):

    cciscore_sig = np.zeros_like(cciscore, dtype=np.float32)
    cciscore_v = cciscore.flatten()
    quant = np.quantile(cciscore_v, [0.05, 0.95])
    cciscore_sub = cciscore_v[(cciscore_v >= quant[0]) & (cciscore_v <= quant[1])]
    cciscoremean = np.mean(cciscore_sub)
    cciscoresd = np.std(cciscore_sub, ddof=1)
    
    cciscore_pv = norm.sf(cciscore, loc=cciscoremean, scale=cciscoresd)
    cciscore_padj = multipletests(cciscore_pv.flatten(), method='holm')[1].reshape(cciscore_pv.shape)
    
    for idx, row in GroupCCC_sig.iterrows():
        mask_g1 = (anno == row['g1'])
        mask_g2 = (anno == row['g2'])
        cciscore_sig[mask_g1[:, np.newaxis] & mask_g2[np.newaxis, :]] = 1.0
        
    cciscore_sig = cciscore_sig * (cciscore_padj < 0.05)
    
    df_sig = pd.DataFrame(cciscore_sig, index=cell_names, columns=cell_names)
    return df_sig

def FindHighCommLR(lr_network, groups, GroupCCC_sig, lrscore, group_LR_dist):

    g1_res, g2_res, l_res, r_res = [], [], [], []
    
    if len(GroupCCC_sig) == 0:
        return pd.DataFrame({'g1': [], 'g2': [], 'l': [], 'r': []})
        
    G = len(groups)
    L = len(lr_network)
    lrpv = np.ones((G, G, L), dtype=np.float32)
    
    for l in range(L):
        if group_LR_dist[l, 1] < 0.001:
            continue
        lrpv[:, :, l] = norm.sf(lrscore[:, :, l], loc=group_LR_dist[l, 0], scale=group_LR_dist[l, 1])
        
        p_flat = lrpv[:, :, l].flatten()
        p_adj_flat = multipletests(p_flat, method='holm')[1]
        lrpv[:, :, l] = p_adj_flat.reshape((G, G))
        
    group_to_idx = {g: idx for idx, g in enumerate(groups)}
    
    for idx, row in GroupCCC_sig.iterrows():
        g1_idx = group_to_idx[row['g1']]
        g2_idx = group_to_idx[row['g2']]
        for l in range(L):
            if lrpv[g1_idx, g2_idx, l] < 0.05:
                g1_res.append(row['g1'])
                g2_res.append(row['g2'])
                l_res.append(lr_network['from'].iloc[l])
                r_res.append(lr_network['to'].iloc[l])
                
    return pd.DataFrame({'g1': g1_res, 'g2': g2_res, 'l': l_res, 'r': r_res})

def MakeAllGroupSig(groups):
    g1_list, g2_list = [], []
    for i in groups:
        for j in groups:
            g1_list.append(i)
            g2_list.append(j)
    return pd.DataFrame({'g1': g1_list, 'g2': g2_list})

def FindLRscoreGivenCells(comm_runner, scCommRes, celllist):
    
    expr_arr = comm_runner.expr_arr
    cell_names = comm_runner.cell_names
    gene_to_idx = comm_runner.gene_to_idx
    lr_network = comm_runner.lr_network
    totalweight = scCommRes['weights']['totalweight']
    cellanno = comm_runner.cellanno
    groups = comm_runner.groups
    
    cellanno_names_set = set(cellanno['cellname'])
    celllist = celllist[celllist['CellName'].isin(cellanno_names_set)].copy()
    
    senderCells = celllist[celllist['Tag'] == 'Sender']['CellName'].unique()
    receptorCells = celllist[celllist['Tag'] == 'Receptor']['CellName'].unique()
    Groups = celllist['Group'].unique()
    
    if len(Groups) <= 1:
        print('Only One Group! Cannot compare! Exit....')
        return None
    if len(senderCells) == 0:
        print('No Sender Cells! Exit....')
        return None
    if len(receptorCells) == 0:
        print('No Receptor Cells! Exit....')
        return None
        
    L = len(lr_network)
    lrscore = np.zeros((L, len(Groups)), dtype=np.float32)
    lrscoresd = np.zeros((L, len(Groups)), dtype=np.float32)
    
    cell_name_to_idx = {name: idx for idx, name in enumerate(cell_names)}
    combined_cells = list(senderCells) + list(receptorCells)
    combined_indices = [cell_name_to_idx[c] for c in combined_cells]
    expr_sub = expr_arr[:, combined_indices]
    
    sub_cell_to_idx = {name: idx for idx, name in enumerate(combined_cells)}
    
    cellanno_dict = dict(zip(cellanno['cellname'], cellanno['anno']))
    annorow = [cellanno_dict[c] for c in senderCells]
    annocol = [cellanno_dict[c] for c in receptorCells]
    
    group_to_idx = {g: idx for idx, g in enumerate(groups)}
    annorow_idx = np.array([group_to_idx[a] for a in annorow])
    annocol_idx = np.array([group_to_idx[a] for a in annocol])
    
    for l in tqdm(range(L), desc="Find LR Score Given Cells"):
        from_idx = gene_to_idx[lr_network['from'].iloc[l]]
        to_idx = gene_to_idx[lr_network['to'].iloc[l]]
        
        v_from = expr_sub[from_idx, :]
        v_to = expr_sub[to_idx, :]
        
        exprlij = np.sqrt(np.outer(v_from, v_to))
        exprlij_nonzero = exprlij[exprlij > 0]
        if exprlij_nonzero.size == 0:
            continue
            
        nonzeroprop = exprlij_nonzero.size / exprlij.size
        thismean = np.mean(exprlij_nonzero) * nonzeroprop
        sd_nonzero = np.std(exprlij_nonzero, ddof=1) if exprlij_nonzero.size > 1 else 0.0
        thissd = np.sqrt((sd_nonzero**2 + (1 - nonzeroprop) * np.mean(exprlij_nonzero)**2) * nonzeroprop)
        if thissd == 0:
            continue
            
        exprlij = (exprlij - thismean) / thissd
        exprlij = np.clip(exprlij, 0, 5)
        
        combined_anno_idx = np.concatenate([annorow_idx, annocol_idx])
        w_mat = totalweight[combined_anno_idx[:, np.newaxis], combined_anno_idx[np.newaxis, :], l]
        exprlij = exprlij * w_mat
        
        for g_idx, g in enumerate(Groups):
            thisSender = celllist[(celllist['Group'] == g) & (celllist['Tag'] == 'Sender')]['CellName'].values
            thisReceptor = celllist[(celllist['Group'] == g) & (celllist['Tag'] == 'Receptor')]['CellName'].values
            if len(thisSender) == 0 or len(thisReceptor) == 0:
                continue
            
            sender_sub_indices = [sub_cell_to_idx[c] for c in thisSender]
            receptor_sub_indices = [sub_cell_to_idx[c] for c in thisReceptor]
            
            subexprlij = exprlij[sender_sub_indices][:, receptor_sub_indices]
            lrscore[l, g_idx] = np.mean(subexprlij)
            lrscoresd[l, g_idx] = np.std(subexprlij, ddof=1) if subexprlij.size > 1 else 0.0
            
    lr_str = [f"{f}---{t}" for f, t in zip(lr_network['from'], lr_network['to'])]
    lrscore_df = pd.DataFrame(lrscore, index=lr_str, columns=Groups)
    lrscoresd_df = pd.DataFrame(lrscoresd, index=lr_str, columns=Groups)
    return {'lrscore': lrscore_df, 'lrscoresd': lrscoresd_df}

def MakeAugmentedData(comm_runner, scCommRes, prop=0.05):
    
    expr_arr = comm_runner.expr_arr
    cell_names = comm_runner.cell_names
    gene_to_idx = comm_runner.gene_to_idx
    lr_network = comm_runner.lr_network
    totalweight = scCommRes['weights']['totalweight']
    cellanno = comm_runner.cellanno
    groups = comm_runner.groups
    
    L = len(lr_network)
    pairs_str = [f"{g1}---{g2}" for g1 in groups for g2 in groups]
    lr_str = [f"{f}---{t}" for f, t in zip(lr_network['from'], lr_network['to'])]
    
    Fulldata = pd.DataFrame(0.0, index=pairs_str, columns=lr_str)
    group_to_idx = {g: idx for idx, g in enumerate(groups)}
    
    for i, pair in enumerate(pairs_str):
        g1, g2 = pair.split('---')
        g1_idx = group_to_idx[g1]
        g2_idx = group_to_idx[g2]
        Fulldata.iloc[i, :] = scCommRes['ccires']['lrscore'][g1_idx, g2_idx, :]
        
    rs = Fulldata.sum(axis=1)
    highcut = np.quantile(rs, 1.0 - prop)
    PositiveData_df = Fulldata[rs > highcut].copy()
    PositiveData_values = PositiveData_df.values
    
    AugmentedData_values = np.zeros((1000, PositiveData_values.shape[1]), dtype=np.float32)
    for i in range(1000):
        thisrow_idx = np.random.randint(0, PositiveData_values.shape[0])
        runif_1 = np.random.uniform(0.0, 0.5, PositiveData_values.shape[1])
        runif_2 = np.random.uniform(0.1, 0.55, PositiveData_values.shape[1])
        reducefactor = runif_1 * np.round(runif_2)
        AugmentedData_values[i, :] = PositiveData_values[thisrow_idx, :] * (1.0 - reducefactor)
        
    augmented_indices = [f"Augmented_{i+1}" for i in range(1000)]
    AugmentedData_df = pd.DataFrame(AugmentedData_values, index=augmented_indices, columns=lr_str)
    
    PositiveData_combined_df = pd.concat([AugmentedData_df, PositiveData_df], axis=0)
    PositiveData_final_df = PositiveData_combined_df.drop_duplicates()
    
    NegativeData = np.zeros((2000, L), dtype=np.float32)
    cellanno_indexed = cellanno.set_index('cellname')
    cell_name_to_idx = {name: idx for idx, name in enumerate(cell_names)}
    
    for l in tqdm(range(L), desc="Negative Data Augmentation"):
        from_gene = lr_network['from'].iloc[l]
        to_gene = lr_network['to'].iloc[l]
        
        from_gene_idx = gene_to_idx[from_gene]
        to_gene_idx = gene_to_idx[to_gene]
        
        SampledSender = np.random.choice(cell_names, 50, replace=False)
        SampledReceptor = np.random.choice(cell_names, 50, replace=False)
        
        Senderanno = cellanno_indexed.loc[SampledSender, 'anno'].values
        Receptoranno = cellanno_indexed.loc[SampledReceptor, 'anno'].values
        
        Senderanno_idx = np.array([group_to_idx[a] for a in Senderanno])
        Receptoranno_idx = np.array([group_to_idx[a] for a in Receptoranno])
        
        sampled_sender_cells_idx = [cell_name_to_idx[c] for c in SampledSender]
        sampled_receptor_cells_idx = [cell_name_to_idx[c] for c in SampledReceptor]
        
        expr_from = expr_arr[from_gene_idx, sampled_sender_cells_idx]
        expr_to = expr_arr[to_gene_idx, sampled_receptor_cells_idx]
        
        thissd = np.sqrt(np.std(expr_from, ddof=1) * np.std(expr_to, ddof=1))
        if thissd < 0.1:
            continue
            
        exprlij = np.sqrt(np.outer(expr_from, expr_to))
        exprlij_nonzero = exprlij[exprlij > 0]
        nonzeroprop = exprlij_nonzero.size / exprlij.size
        if nonzeroprop <= 0.001:
            continue
            
        thismean = np.mean(exprlij_nonzero) * nonzeroprop
        sd_nonzero = np.std(exprlij_nonzero, ddof=1) if exprlij_nonzero.size > 1 else 0.0
        thissd_val = np.sqrt((sd_nonzero**2 + (1 - nonzeroprop) * np.mean(exprlij_nonzero)**2) * nonzeroprop)
        if thissd_val == 0:
            continue
            
        exprlij = (exprlij - thismean) / thissd_val
        exprlij = np.clip(exprlij, 0, 5)
        
        w_mat = totalweight[Senderanno_idx[:, np.newaxis], Receptoranno_idx[np.newaxis, :], l]
        cciaddmat = exprlij * w_mat
        
        flat_cci = cciaddmat.flatten()
        NegativeData[:, l] = np.random.choice(flat_cci, 2000, replace=False)
        
    NegativeData_df = pd.DataFrame(NegativeData, index=[f"Negative_{i+1}" for i in range(2000)], columns=lr_str)
    
    print("Data Augmentation Completed!")
    NegativeData_df.to_csv('./NegativeData.csv', index=True)
    PositiveData_final_df.to_csv('./PositiveData.csv', index=True)
    Fulldata.to_csv('./Fulldata.csv', index=True)
    
    return {
        'NegativeData': NegativeData_df,
        'PositiveData': PositiveData_final_df,
        'Fulldata': Fulldata
    }

def run_scComm(adata, obs_col, lr_database="./data/LRpairs.txt", tf_database="./dorothea.csv", set_weight1=False, set_weight2=False, set_weight3=False, n_jobs=1):

    print("##### Initializing scComm Module #####")
    comm = ScComm(adata, obs_col, lr_database, tf_database)
    
    print("##### Evaluating Weights #####")
    weights = comm.CalcWeights(set_weight1=set_weight1, set_weight2=set_weight2, set_weight3=set_weight3, n_jobs=n_jobs)
    
    print("##### Evaluating Cell-Cell Communication Score #####")
    ccires = comm.CalcCCI(weights, n_jobs=n_jobs)
    
    print("##### Evaluating Group Communication #####")
    GroupCCC, _, _ = CalcGroupCCI(ccires['cciscore'], comm.groups, comm.anno)
    
    GroupCCC_res = FindHighCommGroup_Permutation_Simple(comm.anno, GroupCCC, ccires['cciscore'], comm.groups, n_jobs=n_jobs)
    
    GroupCCC_all = MakeAllGroupSig(comm.groups)
    
    CCC_sig = FindHighCommCell(ccires['cciscore'], comm.anno, comm.cell_names, GroupCCC_res['GroupCCC_sig'])
    
    LR_sig = FindHighCommLR(comm.lr_network, comm.groups, GroupCCC_res['GroupCCC_sig'], ccires['lrscore'], ccires['fakegroup_LR_dist'])
    
    CCC_sig_all = FindHighCommCell(ccires['cciscore'], comm.anno, comm.cell_names, GroupCCC_all)
    
    LR_sig_all = FindHighCommLR(comm.lr_network, comm.groups, GroupCCC_all, ccires['lrscore'], ccires['fakegroup_LR_dist'])
    
    print("##### Result Saved #####")
    
    sparse_expr = sp.csr_matrix(comm.expr_arr)
    
    results = {
        'weights': weights, 
        'ccires': ccires, 
        'GroupCCC': GroupCCC, 
        'GroupCCC_res': GroupCCC_res,
        'LR_sig': LR_sig, 
        'LR_sig_all': LR_sig_all, 
        'CCC_sig': CCC_sig,
        'CCC_sig_all': CCC_sig_all, 
        'cellanno': comm.cellanno, 
        'expr': sparse_expr
    }
    
    return comm, results
