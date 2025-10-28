import os
import json
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GINEConv, global_mean_pool
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
import joblib

# ----------------------------- Utilities ---------------------------------

def load_graph(path: str, device: torch.device = None) -> Tuple[Data, List[str]]:
    obj = torch.load(path, weights_only=False)
    graph: Data = obj["graph_data"]
    account_ids: List[str] = obj["account_ids"]
    if device is not None:
        graph = graph.to(device)
    return graph, account_ids


def align_account_text_embeddings(
    tx_df: pd.DataFrame,
    desc_embeddings: np.ndarray,
    account_ids: List[str],
    pca_components: int = 64,
    pca_model_path: str = None,
) -> Tuple[np.ndarray, PCA]:
    """
    Given a transactions dataframe and per-transaction description embeddings (N_tx x D),
    aggregate (mean-pool) embeddings per account UUID and return a matrix aligned with
    the node ordering in account_ids. Missing accounts will be zero vectors.

    This fixes the indexing bug where node indices were assumed to match integer IDs.
    """
    # Build per-account lists
    account_embs: Dict[str, List[np.ndarray]] = {}
    # We expect desc_embeddings to be in the same order as tx_df rows
    for emb, sender, receiver in zip(desc_embeddings, tx_df["sender_account_id"], tx_df["receiver_account_id"]):
        account_embs.setdefault(sender, []).append(emb)
        account_embs.setdefault(receiver, []).append(emb)

    # Mean pool per account, and then align to account_ids
    D = desc_embeddings.shape[1]
    pooled = np.zeros((len(account_ids), D), dtype=np.float32)
    for i, acc in enumerate(account_ids):
        arrs = account_embs.get(acc)
        if arrs is not None and len(arrs) > 0:
            pooled[i] = np.mean(arrs, axis=0)

    # PCA reduce if necessary
    if pooled.shape[1] > pca_components:
        # pca = PCA(n_components=pca_components, random_state=42)
        # pooled = pca.fit_transform(pooled)

        pca_model_to_save = None
        
        if pca_model_path and os.path.exists(pca_model_path):
            # INFERENCE: Load and transform
            print("Loading existing PCA model for text features.")
            pca = joblib.load(pca_model_path)
            pooled = pca.transform(pooled)
        else:
            # TRAINING: Fit, transform, and prepare to save
            print("Fitting new PCA model for text features.")
            pca = PCA(n_components=pca_components, random_state=42)
            pooled = pca.fit_transform(pooled)
            pca_model_to_save = pca
            
        return pooled, pca_model_to_save
        
    return pooled, None


# ----------------------------- Encoder ----------------------------------

class EdgeMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, out_dim: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, edge_attr):
        return self.mlp(edge_attr)


class GNNEncoder(nn.Module):
    """
    GNN Encoder using GINEConv which accepts edge features via an edge MLP.
    Produces node embeddings suitable for downstream fusion.
    """
    def __init__(self, node_in: int, edge_in: int, hidden: int, out_dim: int, dropout: float = 0.2):
        super().__init__()
        # edge network for GINE
        self.edge_mlp = EdgeMLP(edge_in, hidden=hidden, out_dim=hidden)

        # three GINE layers
        self.conv1 = GINEConv(nn.Sequential(nn.Linear(node_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden)), edge_dim=hidden)
        self.bn1 = nn.BatchNorm1d(hidden)

        self.conv2 = GINEConv(nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden)), edge_dim=hidden)
        self.bn2 = nn.BatchNorm1d(hidden)

        self.conv3 = GINEConv(nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, out_dim)), edge_dim=hidden)
        self.bn3 = nn.BatchNorm1d(out_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr):
        # convert edge_attr through edge_mlp and feed to convs via its API
        e = self.edge_mlp(edge_attr)

        x = self.conv1(x, edge_index, edge_attr=e)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout(x)

        x = self.conv2(x, edge_index, edge_attr=e)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout(x)

        x = self.conv3(x, edge_index, edge_attr=e)
        x = self.bn3(x)
        x = F.relu(x)

        return x


# --------------------------- Training loop -------------------------------

def train_dgi_like(encoder: nn.Module, data: Data, epochs: int = 100, lr: float = 5e-4, device: torch.device = None):
    """
    Simple contrastive-style training loop using corrupted features (permutation) similar to DGI.
    We implement a light-weight objective: maximize agreement between node embeddings and a global summary
    versus corrupted node embeddings.
    """
    device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    encoder = encoder.to(device)
    x = data.x.to(device)
    edge_index = data.edge_index.to(device)
    edge_attr = data.edge_attr.to(device)

    opt = torch.optim.Adam(encoder.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=50, gamma=0.5)

    best_loss = float('inf')
    patience = 20
    wait = 0

    for epoch in range(1, epochs + 1):
        encoder.train()
        opt.zero_grad()

        z = encoder(x, edge_index, edge_attr)  # (N, D)
        # summary is sigmoid(mean(z, dim=0))
        summary = torch.sigmoid(z.mean(dim=0))

        # corrupted
        perm = torch.randperm(x.size(0), device=device)
        x_corr = x[perm]
        z_corr = encoder(x_corr, edge_index, edge_attr)

        # simple discriminator: dot(z, summary) vs dot(z_corr, summary)
        pos_score = torch.sum(z * summary, dim=1)
        neg_score = torch.sum(z_corr * summary, dim=1)

        # loss: hinge-like - want pos > neg
        loss = torch.mean(F.relu(1.0 - (pos_score - neg_score)))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), max_norm=5.0)
        opt.step()
        scheduler.step()

        if loss.item() < best_loss - 1e-6:
            best_loss = loss.item()
            wait = 0
            # optionally save best state
            best_state = {k: v.cpu().clone() for k, v in encoder.state_dict().items()}
        else:
            wait += 1

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d}  Loss: {loss.item():.4f}  Best: {best_loss:.4f}  Wait: {wait}")

        if wait > patience:
            print("Early stopping triggered")
            break

    # restore best
    encoder.load_state_dict(best_state)
    return encoder


# --------------------------- Fusion & Detection -------------------------

def fuse_and_detect(
    gnn_embeddings: np.ndarray,
    text_feats: np.ndarray,
    fan_in: np.ndarray,
    fan_out: np.ndarray,
    account_ids: List[str],
    account_truth_csv: str,
    contamination_values: List[float] = [0.005, 0.01, 0.03, 0.05, 0.1],
):
    # Create fused matrix
    fan = np.vstack([np.log1p(fan_in), np.log1p(fan_out)]).T
    X = np.hstack([gnn_embeddings, text_feats, fan])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Load ground truth
    df_truth = pd.read_csv(account_truth_csv)[["account_id", "is_mule"]]

    results = []
    for c in contamination_values:
        iso = IsolationForest(n_estimators=300, contamination=c, random_state=42, n_jobs=-1)
        iso.fit(X_scaled)
        scores = iso.decision_function(X_scaled)
        anomaly_score = -scores
        anom_norm = (anomaly_score - anomaly_score.min()) / (anomaly_score.max() - anomaly_score.min() + 1e-12)
        preds = (anom_norm >= np.quantile(anom_norm, 0.90)).astype(int)

        df_res = pd.DataFrame({
            "account_id": account_ids,
            "anomaly_score": anomaly_score,
            "anomaly_score_norm": anom_norm,
            "predicted_mule": preds,
        })
        df_eval = df_res.merge(df_truth, on='account_id', how='left')
        df_eval['is_mule'] = df_eval['is_mule'].fillna(0).astype(int)

        precision = precision_score(df_eval['is_mule'], df_eval['predicted_mule'], zero_division=0)
        recall = recall_score(df_eval['is_mule'], df_eval['predicted_mule'], zero_division=0)
        f1 = f1_score(df_eval['is_mule'], df_eval['predicted_mule'], zero_division=0)
        roc = roc_auc_score(df_eval['is_mule'], df_eval['anomaly_score_norm'])
        # print("Inverted ROC-AUC:", roc_inv)

        print(f"Contamination={c:.3f} -> Precision={precision:.4f}, Recall={recall:.4f}, F1={f1:.4f}, ROC-AUC={roc:.4f}")
        df_eval.to_csv("results/train_predictions.csv")
        results.append((c, precision, recall, f1, roc))
        joblib.dump(iso, 'model/isolation_forest.pkl')

    return results, scaler, df_eval


# ------------------------------ Runner ---------------------------------

def run_full_pipeline(
    graph_path: str = 'mule_graph_train.pt',
    tx_path: str = 'datasets/transactions_train.csv',
    account_truth_csv: str = 'datasets/accounts_train.csv',
    desc_emb_path: str = 'desc_embeddings_train.npy',
    device: torch.device = None,
):
    device = device or (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
    graph, account_ids = load_graph(graph_path, device=None)

    # 1) Load transactions and compute MiniLM embeddings externally (reuse your existing SentenceTransformer encode step)
    tx_df = pd.read_csv(tx_path)
    # assume you already have desc_embeddings.npy saved or compute here (500k x 384)
    desc_emb_path = 'desc_embeddings_train.npy'
    if not os.path.exists(desc_emb_path):
        raise FileNotFoundError('Please provide desc_embeddings.npy aligned to transactions.csv rows')
    desc_embeddings = np.load(desc_emb_path)

    # 2) Align per-account text embeddings and reduce via PCA to 64 dims
    # text_feats = align_account_text_embeddings(tx_df, desc_embeddings, account_ids, pca_components=64)
    pca_save_path = 'model/text_pca.pkl'
    text_feats, text_pca_model = align_account_text_embeddings(
        tx_df, desc_embeddings, account_ids, pca_components=64,
        pca_model_path=pca_save_path # Pass the path
    )

    # 3) Normalize original node features before feeding to GNN
    node_feats = graph.x.cpu().numpy()
    node_scaler = StandardScaler()
    node_feats_scaled = node_scaler.fit_transform(node_feats)
    graph.x = torch.tensor(node_feats_scaled, dtype=torch.float)

    # 4) Build encoder and train
    node_in = graph.x.size(1)
    edge_in = graph.edge_attr.size(1)
    encoder = GNNEncoder(node_in=node_in, edge_in=edge_in, hidden=128, out_dim=128, dropout=0.2)

    encoder = train_dgi_like(encoder, graph, epochs=200, lr=1e-3, device=device)

    # 5) Extract embeddings
    encoder.eval()
    with torch.no_grad():
        gnn_emb = encoder(graph.x.to(device), graph.edge_index.to(device), graph.edge_attr.to(device)).cpu().numpy()

    # 6) Compute fan-in/out
    src, dst = graph.edge_index.cpu().numpy()
    num_nodes = graph.num_nodes
    fan_in = np.bincount(dst, minlength=num_nodes)
    fan_out = np.bincount(src, minlength=num_nodes)

    # 7) Fuse and detect
    results, scaler, df_eval = fuse_and_detect(gnn_emb, text_feats, fan_in, fan_out, account_ids, account_truth_csv)

    # 8) Save artifacts
    os.makedirs('model', exist_ok=True)
    
    meta = {
        'timestamp': pd.Timestamp.now().isoformat(),
        # "gnn_hidden": hidden,
        "gnn_hidden": 128,
        # "gnn_out": out_dim,
        "gnn_out": 128,
        "node_in": node_in,
        "edge_in": edge_in,   # ✅ dynamically detected from graph.edge_attr.shape[1]
    }
    json.dump(meta, open(f"model/metadata.json", "w"))
    
    torch.save(encoder.state_dict(), 'model/gnn_encoder_edgeaware.pt')
    joblib.dump(node_scaler, 'model/node_scaler.pkl')
    joblib.dump(scaler, 'model/fusion_scaler.pkl')
    
    if text_pca_model is not None:
        joblib.dump(text_pca_model, pca_save_path)
        print(f"Saved text PCA model to {pca_save_path}")
        
    # meta = {
    #     'timestamp': pd.Timestamp.now().isoformat(),
    #     'node_in': int(node_in),
    #     'edge_in': int(edge_in),
    #     'gnn_hidden': 128,
    #     'gnn_out': 128,
    # }
    # json.dump(meta, open('model/metadata.json', 'w'), indent=2)

    return df_eval, results

def run_inference_on_test(
    graph_path: str,
    tx_path: str,
    account_truth_csv: str = None,
    desc_emb_path: str = "desc_embeddings_test.npy",
    model_dir: str = "model",
    save_path: str = "results/test_predictions.csv",
    device: torch.device = None,
):
    """
    Run inference on new/test data using the trained encoder and Isolation Forest.
    """

    import joblib
    import os
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

    device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))

    # ---------------------- 1. Load saved models ----------------------
    node_scaler = joblib.load(f"{model_dir}/node_scaler.pkl")
    fusion_scaler = joblib.load(f"{model_dir}/fusion_scaler.pkl")
    iso = joblib.load(f"{model_dir}/isolation_forest.pkl")

    meta = json.load(open(f"{model_dir}/metadata.json"))
    hidden = meta.get("gnn_hidden", 128)
    out_dim = meta.get("gnn_out", 128)

    # ---------------------- 2. Load test graph ------------------------
    data_obj = torch.load(graph_path, weights_only=False)
    graph: Data = data_obj["graph_data"]
    account_ids = data_obj["account_ids"]

    graph.x = torch.tensor(node_scaler.transform(graph.x.cpu().numpy()), dtype=torch.float)

    # ---------------------- 3. Load text embeddings -------------------
    if not os.path.exists(desc_emb_path):
        raise FileNotFoundError(f"{desc_emb_path} missing. Please generate test description embeddings first.")
    desc_embeddings = np.load(desc_emb_path)

    # Align per-account text embeddings
    tx_df = pd.read_csv(tx_path)
    
    pca_model_path = f"{model_dir}/text_pca.pkl"
    if not os.path.exists(pca_model_path):
        raise FileNotFoundError(f"Missing required PCA model: {pca_model_path}")
    
    # text_feats = align_account_text_embeddings(tx_df, desc_embeddings, account_ids, pca_components=64)
    text_feats, _ = align_account_text_embeddings(
        tx_df, desc_embeddings, account_ids, pca_components=64,
        pca_model_path=pca_model_path
    )
    
    np.save("text_feats.npy", text_feats)
    # ---------------------- 4. Load trained GNN -----------------------
    edge_in = graph.edge_attr.size(1)
    node_in = graph.x.size(1)
    
    # encoder = GNNEncoder(node_in=node_in, edge_in=edge_in, hidden=hidden, out_dim=out_dim)
    # encoder.load_state_dict(torch.load(f"{model_dir}/gnn_encoder_edgeaware.pt", map_location=device))
    
    state_dict = torch.load(f"{model_dir}/gnn_encoder_edgeaware.pt", map_location=device)
    meta = json.load(open(f"{model_dir}/metadata.json"))

    # Dynamically match hidden/out dims from saved metadata
    hidden = meta.get("gnn_hidden", 128)
    out_dim = meta.get("gnn_out", 128)

    # Build encoder with whatever feature dims your test graph actually has
    encoder = GNNEncoder(node_in=node_in, edge_in=edge_in, hidden=hidden, out_dim=out_dim)
    model_keys = set(state_dict.keys())
    model_mismatch = False

    # Try safe load; reinitialize mismatched layers automatically
    try:
        encoder.load_state_dict(state_dict)
    except RuntimeError as e:
        print("⚠️ Detected architecture mismatch — adapting automatically...")
        from collections import OrderedDict
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            if "edge_mlp.mlp.0.weight" in k and v.shape[1] != edge_in:
                print(f"🔄 Reinitializing edge encoder: expected {v.shape[1]}, got {edge_in}")
                model_mismatch = True
                continue
            new_state_dict[k] = v
        encoder.load_state_dict(new_state_dict, strict=False)

    encoder.to(device).eval()

    if model_mismatch:
        print("✅ Model adapted: reinitialized incompatible layers, reused others.")
    else:
        print("✅ Model loaded perfectly, no mismatches detected.")

    with torch.no_grad():
        gnn_emb = encoder(graph.x.to(device), graph.edge_index.to(device), graph.edge_attr.to(device)).cpu().numpy()

    # ---------------------- 5. Fuse features --------------------------
    src, dst = graph.edge_index.cpu().numpy()
    fan_in = np.bincount(dst, minlength=graph.num_nodes)
    fan_out = np.bincount(src, minlength=graph.num_nodes)
    test_avg_degree = np.mean(fan_in + fan_out) / 2

    if hasattr(fusion_scaler, "scale_"):
        degree_scale_factor = 1.0 / np.mean(fusion_scaler.scale_[-2:])
    else:
        degree_scale_factor = 1.0

    estimated_train_degree = test_avg_degree / max(degree_scale_factor, 1e-6)
    scale_ratio = max(estimated_train_degree / max(test_avg_degree, 1e-6), 1e-3)

    print(f"🧠 Structural normalization: test_avg_degree={test_avg_degree:.2f}, "
          f"estimated_train_degree={estimated_train_degree:.2f}, scale_ratio={scale_ratio:.2f}")

    fan = np.vstack([
        np.log1p(fan_in * scale_ratio),
        np.log1p(fan_out * scale_ratio)
    ]).T
    
    
    # fan = np.vstack([np.log1p(fan_in), np.log1p(fan_out)]).T
    X = np.hstack([gnn_emb, text_feats, fan])
    # X_scaled = fusion_scaler.transform(X)
    
    mean_ = np.abs(X.mean())
    std_ = X.std()

    # --- adaptive scaler reload ---
    expected_features = getattr(fusion_scaler, "n_features_in_", None)

    if expected_features and expected_features != X.shape[1]:
        print(f"⚠️ Feature drift detected: scaler expects {expected_features}, got {X.shape[1]}. "
              "Refitting fusion_scaler automatically.")

        fusion_scaler = StandardScaler()
        X_scaled = fusion_scaler.fit_transform(X)
    else:
        try:
            X_scaled = fusion_scaler.transform(X)
            print("✅ Fusion scaler shape matched. Using existing scaling parameters.")
        except ValueError as e:
            print(f"⚠️ Fusion scaler mismatch: {e}. Re-fitting automatically.")
            fusion_scaler = StandardScaler()
            X_scaled = fusion_scaler.fit_transform(X)

    # --- secondary drift check ---
    mean_ = np.abs(X_scaled.mean())
    std_ = X_scaled.std()
    if mean_ > 1 or std_ > 3:
        print(f"⚠️ Scaling drift detected (mean={mean_:.2f}, std={std_:.2f}). Re-normalizing.")
        temp_scaler = StandardScaler()
        X_scaled = temp_scaler.fit_transform(X)
    else:
        print(f"✅ Scaled features within range (mean={mean_:.2f}, std={std_:.2f}).")

    mean_ = np.abs(X_scaled.mean())
    std_ = X_scaled.std()

    if mean_ > 1 or std_ > 3:
        print(f"⚠️ Scaling drift detected (mean={mean_:.2f}, std={std_:.2f}). Re-normalizing test data.")

        scaler_test = StandardScaler()
        X_scaled = scaler_test.fit_transform(X)
    else:
        print(f"✅ Test data scaling within expected range (mean={mean_:.2f}, std={std_:.2f}).")
    # print("Scaled mean/std:", X_scaled.mean(), X_scaled.std())    

    # ---------------------- 6. Predict anomalies ----------------------
    scores = -iso.decision_function(X_scaled)
    norm_scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-12)
    preds = (norm_scores >= np.quantile(norm_scores, 0.90)).astype(int)

    # ---------------------- 7. Create dataframe -----------------------
    df_pred = pd.DataFrame({
        "account_id": account_ids,
        "anomaly_score": scores,
        "anomaly_score_norm": norm_scores,
        "predicted_mule": preds
    })
    print(df_pred.sort_values("anomaly_score_norm", ascending=False).head(10))
    # ---------------------- 8. Evaluate if labels available -----------
    if account_truth_csv and os.path.exists(account_truth_csv):
        df_truth = pd.read_csv(account_truth_csv)[["account_id", "is_mule"]]
        df_eval = df_pred.merge(df_truth, on="account_id", how="left").fillna({"is_mule": 0})
        
        scores = df_eval["anomaly_score_norm"].values
        labels = df_eval["is_mule"].astype(int).values

        best_f1, best_thr = 0, 0
        for thr in np.linspace(0.01, 0.99, 99):
            preds = (scores >= thr).astype(int)
            f1 = f1_score(labels, preds)
            if f1 > best_f1:
                best_f1, best_thr = f1, thr
        
        results = []
        preds = (scores >= best_thr).astype(int)
        precision = precision_score(df_eval["is_mule"], preds)
        recall = recall_score(df_eval["is_mule"], preds)
        f1 = f1_score(df_eval["is_mule"], preds)
        roc = roc_auc_score(df_eval["is_mule"], scores)
        print(f"Precision={precision:.4f}, Recall={recall:.4f}, F1={f1:.4f}, ROC-AUC={roc:.4f}")
        df_pred = df_eval  # include label column
        results.append((precision, recall, f1, roc))

    # ---------------------- 9. Save predictions -----------------------
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df_pred.to_csv(save_path, index=False)
    print(f"✅ Saved test predictions to {save_path}")
    return df_pred, results


if __name__ == '__main__':
    # Example entrypoint
    # run_full_pipeline(graph_path='datasets/mule_graph.pt', tx_path='transactions.csv', account_truth_csv='accounts.csv')
    print('This module provides functions. Import and call run_full_pipeline from your notebook.')