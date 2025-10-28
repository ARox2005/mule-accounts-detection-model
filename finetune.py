import torch
import joblib
import os
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler, StandardScaler, LabelEncoder
from torch_geometric.data import Data
from mule_improved_encoder import GNNEncoder, train_dgi_like, align_account_text_embeddings, run_inference_on_test
from llm_preprocessor import CATEGORY_VOCABS, one_hot_encode_stable
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Centralized Path Management ---
PATHS = {
    "model_dir": "model",
    "results_dir": "results",
    "minilm": "model/minilm",
    "edge_pca": "model/edge_attr_pca.pkl",
    "graph_finetune": "mule_graph_finetune.pt", # Use a new graph name
    "desc_emb_finetune": "desc_embeddings_finetune.npy",
    "finetune_results": "results/finetune_predictions.csv"
}

def run_the_full_finetune_job(acc_path: str, tx_path: str):
    """
    This is your main FINETUNE script.
    It preprocesses new data, fine-tunes the GNN, retrains the IF,
    and then runs inference to send results to the UI.
    """
    try:
        print("--- [STARTING] Fine-tuning Job ---")
        
        # === STAGE 1: PREPROCESSING (from test_pipeline.py) ===
        # This creates the graph file needed for fine-tuning
        
        print(f"Loading data from {acc_path} and {tx_path}...")
        df_accounts = pd.read_csv(acc_path)
        df_tx = pd.read_csv(tx_path)

        print("Preprocessing nodes...")
        account_ids = df_accounts["account_id"].unique()
        account_id_map = {acc: i for i, acc in enumerate(account_ids)}

        encoders = {}
        def encode_feature(series, name):
            le = LabelEncoder()
            encoders[name] = le
            return le.fit_transform(series)
        
        df_accounts["account_type_enc"] = encode_feature(df_accounts["account_type"], "account_type")
        df_accounts["kyc_level_enc"] = encode_feature(df_accounts["kyc_level"], "kyc_level")
        df_accounts["country_enc"] = encode_feature(df_accounts["country"], "country")
        df_accounts["status_enc"] = encode_feature(df_accounts["status"], "status")
        df_accounts["account_created_date"] = pd.to_datetime(df_accounts["account_created_date"])
        df_accounts["account_age_days"] = (pd.Timestamp("today") - df_accounts["account_created_date"]).dt.days

        x = torch.tensor(df_accounts[[
            "account_type_enc", "kyc_level_enc", "country_enc", "status_enc", "account_age_days"
        ]].values, dtype=torch.float)

        print("Preprocessing edges...")
        senders = df_tx["sender_account_id"].map(account_id_map).fillna(0)
        receivers = df_tx["receiver_account_id"].map(account_id_map).fillna(0)
        edge_index = torch.tensor([senders.values, receivers.values], dtype=torch.long)

        llm_model_edge = SentenceTransformer(PATHS["minilm"])
        df_tx["transaction_description"] = df_tx["transaction_description"].astype(str).str.lower().apply(
            lambda x: x if x in CATEGORY_VOCABS["transaction_description"] else "OTHER"
        )
        unique_descriptions = list(CATEGORY_VOCABS["transaction_description"])
        unique_emb_np = llm_model_edge.encode(unique_descriptions, show_progress_bar=False, convert_to_numpy=True)
        
        print("Loading TRAINED edge_attr PCA model...")
        pca = joblib.load(PATHS["edge_pca"]) 
        unique_emb_pca = pca.transform(unique_emb_np)
        N_COMPONENTS = pca.n_components_
        
        pca_embedding_map = dict(zip(unique_descriptions, unique_emb_pca))
        mapped_pca_embs = df_tx["transaction_description"].map(pca_embedding_map)
        emb_df = pd.DataFrame(mapped_pca_embs.tolist(), index=df_tx.index, columns=[f"emb_{i}" for i in range(N_COMPONENTS)])
        
        df_txn_final = pd.concat([df_tx, emb_df], axis=1)
        df_txn_final["amount_log"] = np.log1p(df_txn_final["amount"].astype(float))
        channel_oh = one_hot_encode_stable(df_txn_final, "channel")
        currency_oh = one_hot_encode_stable(df_txn_final, "currency")

        feature_blocks = [
            df_txn_final[["amount_log"]].values,
            channel_oh.values,
            currency_oh.values,
            emb_df.values
        ]
        edge_attr = torch.tensor(np.hstack(feature_blocks), dtype=torch.float)

        print("Building fine-tune graph...")
        graph_data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
        
        torch.save({
            "graph_data": graph_data,
            "account_ids": df_accounts["account_id"].tolist()
        }, PATHS["graph_finetune"])
        print(f"Graph saved to {PATHS['graph_finetune']}")

        print("Encoding node-level embeddings for fine-tuning...")
        llm_model_node = SentenceTransformer(PATHS["minilm"])
        desc_embeddings = llm_model_node.encode(
            df_tx["transaction_description"].astype(str).tolist(),
            show_progress_bar=True,
            convert_to_numpy=True
        )
        np.save(PATHS["desc_emb_finetune"], desc_embeddings)
        print(f"Node-level embeddings saved to {PATHS['desc_emb_finetune']}")
        
        
        # === STAGE 2: FINE-TUNING (Your logic from finetune.py) ===
        print("\n--- Starting Model Fine-tuning ---")
        
        # 1. Load the graph you just built
        data = torch.load(PATHS["graph_finetune"], weights_only=False)
        graph = data["graph_data"]
        account_ids = data["account_ids"]
        print(f"📂 Loaded fine-tune graph: {graph.num_nodes} nodes, {graph.num_edges} edges")

        # 2. Recreate encoder and load weights
        state_path = os.path.join(PATHS["model_dir"], "gnn_encoder_edgeaware.pt")
        meta_path = os.path.join(PATHS["model_dir"], "metadata.json")

        if os.path.exists(meta_path):
            meta = json.load(open(meta_path))
            hidden = meta.get("gnn_hidden", 128)
            out_dim = meta.get("gnn_out", 128)
            print(f"✅ Loaded metadata: hidden={hidden}, out_dim={out_dim}")
        else:
            hidden, out_dim = 128, 128
            print("⚠️ No metadata found, using defaults (128/128).")

        node_in = graph.x.size(1)
        edge_in = graph.edge_attr.size(1)
        encoder = GNNEncoder(node_in=node_in, edge_in=edge_in, hidden=hidden, out_dim=out_dim)

        if os.path.exists(state_path):
            state_dict = torch.load(state_path, map_location=device)
            try:
                encoder.load_state_dict(state_dict)
                print("✅ Loaded pretrained encoder weights successfully.")
            except RuntimeError as e:
                print("⚠️ Detected architecture mismatch — adapting automatically...")
                from collections import OrderedDict
                new_state_dict = OrderedDict()
                for k, v in state_dict.items():
                    if "edge_mlp.mlp.0.weight" in k and v.shape[1] != edge_in:
                        print(f"🔄 Reinitializing edge encoder: expected {v.shape[1]}, got {edge_in}")
                        continue
                    new_state_dict[k] = v
                encoder.load_state_dict(new_state_dict, strict=False)
                print("✅ Encoder adapted and partially reloaded.")
        else:
            print("⚠️ No pretrained weights found — starting fresh encoder.")

        # 3. Fine-tune encoder
        encoder = train_dgi_like(encoder, graph, epochs=50, lr=5e-4, device=device)
        print("🧠 Fine-tuned encoder on new graph.")

        # 4. Extract embeddings
        encoder.eval()
        with torch.no_grad():
            gnn_emb = encoder(
                graph.x.to(device),
                graph.edge_index.to(device),
                graph.edge_attr.to(device)
            ).cpu().numpy()

        # 5. Load previous scaler
        scaler_path = os.path.join(PATHS["model_dir"], "fusion_scaler.pkl")
        if os.path.exists(scaler_path):
            fusion_scaler = joblib.load(scaler_path)
            print("✅ Loaded previous fusion scaler.")
        else:
            fusion_scaler = RobustScaler()
            print("⚠️ No previous fusion scaler found, creating a new one.")

        # 6. Structural features & drift detection
        src, dst = graph.edge_index.cpu().numpy()
        fan_in = np.bincount(dst, minlength=graph.num_nodes)
        fan_out = np.bincount(src, minlength=graph.num_nodes)
        test_avg_degree = np.mean(fan_in + fan_out) / 2
        degree_scale_factor = 1.0
        if hasattr(fusion_scaler, "scale_") and fusion_scaler.scale_ is not None and len(fusion_scaler.scale_) > 1:
            degree_scale_factor = 1.0 / np.mean(fusion_scaler.scale_[-2:])
        estimated_train_degree = test_avg_degree / max(degree_scale_factor, 1e-6)
        scale_ratio = max(estimated_train_degree / max(test_avg_degree, 1e-6), 1e-3)
        print(f"🧩 Structural normalization: scale_ratio={scale_ratio:.2f}")
        fan = np.vstack([np.log1p(fan_in * scale_ratio), np.log1p(fan_out * scale_ratio)]).T
        
        # 7. Load text features
        print("Loading text features for fusion...")
        pca_path = f"{PATHS['model_dir']}/text_pca.pkl"
        if not os.path.exists(pca_path):
            raise FileNotFoundError(f"Missing text_pca.pkl in {PATHS['model_dir']}.")
        
        # We already loaded desc_embeddings during preprocessing
        text_feats, _ = align_account_text_embeddings(
            df_tx, desc_embeddings, account_ids, pca_components=64,
            pca_model_path=pca_path
        )
        print(f"Loaded text features with shape: {text_feats.shape}")
        
        # 8. Fuse features
        X = np.hstack([gnn_emb, text_feats, fan])
        mean_ = np.abs(X.mean())
        std_ = X.std()
        if mean_ > 1 or std_ > 3:
            print(f"⚠️ Feature drift detected (mean={mean_:.2f}, std={std_:.2f}). Re-normalizing.")
            fusion_scaler = StandardScaler() # Create a new scaler
            X_scaled = fusion_scaler.fit_transform(X)
        else:
            X_scaled = fusion_scaler.fit_transform(X) # Re-fit the scaler on new data
            print(f"✅ Feature scaling within range (mean={mean_:.2f}, std={std_:.2f}).")

        # 9. Train new Isolation Forest
        iso = IsolationForest(contamination=0.01, random_state=42)
        iso.fit(X_scaled)
        print("🌲 Re-trained Isolation Forest on new embeddings.")

        # 10. Save updated artifacts
        torch.save(encoder.state_dict(), os.path.join(PATHS["model_dir"], "gnn_encoder_edgeaware.pt"))
        joblib.dump(fusion_scaler, os.path.join(PATHS["model_dir"], "fusion_scaler.pkl"))
        joblib.dump(iso, os.path.join(PATHS["model_dir"], "isolation_forest.pkl"))
        # (Save metadata...)
        print("✅ Fine-tuning complete. All models saved.")


        # === STAGE 3: RUN INFERENCE TO GET RESULTS FOR UI ===
        print("\n--- Running inference with fine-tuned models ---")
        
        # We can re-use the inference function. It will load the models
        # we *just* saved.
        results_df, metrics_data = run_inference_on_test(
            graph_path=PATHS["graph_finetune"],
            tx_path=tx_path,
            account_truth_csv=acc_path,
            desc_emb_path=PATHS["desc_emb_finetune"],
            model_dir=PATHS["model_dir"],
            save_path=PATHS["finetune_results"]
        )
        
        # --- Package and Send Results to Frontend ---
        results_df.to_csv(PATHS["finetune_results"], index=False)
        print(f"✅ Fine-tune predictions saved to {PATHS['finetune_results']}")

        return results_df, metrics_data

    except Exception as e:
        print(f"--- [ERROR] Fine-tune Job Failed ---")
        print(str(e))