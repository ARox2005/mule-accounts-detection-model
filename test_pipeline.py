import os
import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data
import torch_geometric.data.data as tg_data
from sklearn.preprocessing import LabelEncoder, StandardScaler
from llm_preprocessor import CATEGORY_VOCABS, one_hot_encode_stable
from sklearn.decomposition import PCA
from sentence_transformers import SentenceTransformer
import joblib
from mule_improved_encoder import run_full_pipeline, run_inference_on_test

# --- Centralized Path Management ---
PATHS = {
    "model_dir": "model",
    "results_dir": "results",
    "minilm": "model/minilm",
    "edge_pca": "model/edge_attr_pca.pkl",
    "graph_test": "mule_graph_test.pt",
    "desc_emb_test": "desc_embeddings_test.npy",
    "test_results": "results/test_predictions.csv"
}

def run_the_full_test_job(acc_path: str, tx_path: str):
    """
    This is your main testing script, refactored from the notebook.
    It runs the entire preprocessing and testing pipeline.
    """
    try:
        print("--- [STARTING] Testing Job ---")
        
        # --- Ensure directories exist ---
        os.makedirs(PATHS["model_dir"], exist_ok=True)
        os.makedirs(PATHS["results_dir"], exist_ok=True)
        
        # --- [1/5] Load Data ---
        print(f"Loading data from {acc_path} and {tx_path}...")
        df_accounts = pd.read_csv(acc_path)
        df_tx = pd.read_csv(tx_path)

        # --- [2/5] Preprocess Nodes (Accounts) ---
        print("Preprocessing nodes...")
        df_accounts.drop("is_mule", axis=1, inplace=True, errors='ignore')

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

        print(f"Node feature matrix shape: {x.shape}")

        # --- [3/5] Preprocess Edges (Transactions) ---
        print("Preprocessing edges...")
        senders = df_tx["sender_account_id"].map(account_id_map).fillna(0)
        receivers = df_tx["receiver_account_id"].map(account_id_map).fillna(0)
        edge_index = torch.tensor([senders.values, receivers.values], dtype=torch.long)

        print("Loading MiniLM for edge features...")
        llm_model_edge = SentenceTransformer(PATHS["minilm"])

        df_tx["transaction_description"] = df_tx["transaction_description"].astype(str).str.lower().apply(
            lambda x: x if x in CATEGORY_VOCABS["transaction_description"] else "OTHER"
        )

        unique_descriptions = list(CATEGORY_VOCABS["transaction_description"])
        unique_emb_np = llm_model_edge.encode(unique_descriptions, show_progress_bar=True, convert_to_numpy=True)
        
        print("Loading TRAINED edge_attr PCA model...")

        pca = joblib.load("model/edge_attr_pca.pkl") 

        # unique_emb_pca = pca.transform(unique_emb.cpu().numpy())
        unique_emb_pca = pca.transform(unique_emb_np)

        N_COMPONENTS = pca.n_components_
        print(f"Transformed features into {N_COMPONENTS} dimensions.")
        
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
        print(f"Edge feature matrix shape: {edge_attr.shape}")

        # --- [4/5] Build and Save Graph ---
        print("Building graph...")
        graph_data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
        
        torch.save({
            "graph_data": graph_data,
            "account_ids": df_accounts["account_id"].tolist()
        }, PATHS["graph_test"])
        print(f"Graph saved to {PATHS['graph_test']}")

        # --- [5/5] Run Full GNN Pipeline ---
        # This is the logic that was missing from your file
        
        print("Encoding transaction descriptions (node-level) with MiniLM...")
        llm_model = SentenceTransformer(PATHS["minilm"])
        desc_embeddings = llm_model.encode(
            df_tx["transaction_description"].astype(str).tolist(),
            show_progress_bar=True,
            convert_to_numpy=True
        )
        np.save(PATHS["desc_emb_test"], desc_embeddings)
        print(f"Saved node-level embeddings to {PATHS['desc_emb_test']}")
        
        print("Starting GNN training (run_full_pipeline)...")
        
        results, metrics = run_inference_on_test(
            graph_path=PATHS["graph_test"],
            tx_path=tx_path, # Use the actual uploaded file path
            account_truth_csv=acc_path, # Use the actual uploaded file path
            desc_emb_path=PATHS["desc_emb_test"] # Tell it where to find the embeddings
        )
        
        print("--- [COMPLETE] Training Job ---")
        print(f"Training results: {results}")
        print(f"Training predictions saved to {PATHS['test_results']}")
        print(f"All models saved to {PATHS['model_dir']}")

        return results, metrics

    except Exception as e:
        print(f"--- [ERROR] Training Job Failed ---")
        print(str(e))
        # You could write this error to a log file