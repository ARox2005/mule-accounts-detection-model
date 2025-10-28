import pandas as pd
import json
import re
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch

# Canonical schemas
CANONICAL_TRANSACTION_SCHEMA = [
    "sender_account_id", "receiver_account_id", "amount", "timestamp",
    "transaction_description", "channel", "currency", "bank_id"
]

CANONICAL_ACCOUNT_SCHEMA = [
    "account_id", "user_id", "account_created_date", "account_type",
    "kyc_level", "country", "status", "bank_id", "is_mule"
]


CATEGORY_VOCABS = {
    "currency": ["USD", "EUR", "GBP", "INR", "OTHER"],
    "channel": ["online", "mobile", "POS", "ATM", "branch", "OTHER"],
    "transaction_description": [
        "salary", "shopping", "bill payment", "refund", "cash out",
        "urgent transfer", "grocery", "crypto transfer", "loan EMI",
        "gaming wallet", "misc fee", "payment test", "rent", "OTHER"
    ]
}

class LLMPreprocessor:
    def __init__(self, model_path="llms/mistral-7b-instruct"):
        # self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        # self.model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            # device_map="auto",     # spreads layers across available GPUs
            device_map={"": "cpu"},
            dtype=torch.float16,
            low_cpu_mem_usage=True
        )
        # self.pipe = pipeline("text-generation", model=self.model, tokenizer=self.tokenizer)
        self.pipe = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            # device=0,
            max_new_tokens=256,
            temperature=0.0,  # greedy
            do_sample=False
        )

    def map_schema(self, df: pd.DataFrame, schema_type: str):
        if schema_type == "transaction":
            canonical = CANONICAL_TRANSACTION_SCHEMA
        elif schema_type == "account":
            canonical = CANONICAL_ACCOUNT_SCHEMA
        else:
            raise ValueError(f"Unknown schema type: {schema_type}")

        # ✅ Fast path: if columns are already mostly aligned, skip LLM
        overlap = set(df.columns).intersection(set(canonical))
        if len(overlap) / len(canonical) > 0.7:
            return df

        # Otherwise, ask LLM
        prompt = f"""
        Map the dataframe columns {list(df.columns)}
        to the canonical schema {canonical}.

        Respond ONLY in strict JSON like:
        {{"raw_column1": "canonical_column1", "raw_column2": "canonical_column2"}}

        No explanation. No text outside JSON.
        """

        resp = self.pipe(prompt, max_new_tokens=256)[0]["generated_text"]

        # ✅ Extract JSON safely
        match = re.search(r"\{.*\}", resp, re.DOTALL)
        if not match:
            raise ValueError(f"LLM output did not contain valid JSON: {resp}")
        json_str = match.group(0)

        try:
            mapping = json.loads(json_str)
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse JSON from LLM output: {json_str}") from e

        return df.rename(columns={k: v for k, v in mapping.items() if v})

    def normalize_values(self, df: pd.DataFrame, schema_type: str):
        # if schema_type == "transaction":
        #     if "currency" in df.columns:
        #         df["currency"] = df["currency"].astype(str).str.upper().replace({
        #             "RUPEE": "INR", "₹": "INR", "DOLLAR": "USD", "$": "USD"
        #         })
        #     if "channel" in df.columns:
        #         df["channel"] = df["channel"].astype(str).str.lower().replace({
        #             "imps": "online", "neft": "online", "upi": "online",
        #             "branch": "branch", "atm": "atm"
        #         })
        if schema_type == "transaction":
            if "currency" in df.columns:
                df["currency"] = (
                    df["currency"].astype(str)
                    .str.upper()
                    .replace({"RUPEE": "INR", "₹": "INR", "DOLLAR": "USD", "$": "USD"})
                )
                df["currency"] = df["currency"].apply(
                    lambda x: x if x in CATEGORY_VOCABS["currency"] else "OTHER"
                )

            if "channel" in df.columns:
                df["channel"] = (
                    df["channel"].astype(str)
                    .str.lower()
                    .replace({"imps": "online", "neft": "online", "upi": "online"})
                )
                df["channel"] = df["channel"].apply(
                    lambda x: x if x in CATEGORY_VOCABS["channel"] else "OTHER"
                )

            if "transaction_description" in df.columns:
                df["transaction_description"] = df["transaction_description"].astype(str).str.lower()
                df["transaction_description"] = df["transaction_description"].apply(
                    lambda x: x if x in CATEGORY_VOCABS["transaction_description"] else "OTHER"
                )

            if "timestamp" in df.columns:
                df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
            if "amount" in df.columns:
                df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0)
                if "timestamp" in df.columns:
                    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
                if "amount" in df.columns:
                    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0)

        elif schema_type == "account":
            if "kyc_level" in df.columns:
                df["kyc_level"] = df["kyc_level"].astype(str).str.lower().replace({
                    "full-kyc": "full", "basic kyc": "basic"
                })
            if "account_created_date" in df.columns:
                df["account_created_date"] = pd.to_datetime(df["account_created_date"], errors="coerce")

        return df

    def preprocess(self, df: pd.DataFrame, schema_type: str, bank_id: str):
        df = self.map_schema(df, schema_type)
        df = self.normalize_values(df, schema_type)

        # Ensure all canonical columns exist
        if schema_type == "transaction":
            for col in CANONICAL_TRANSACTION_SCHEMA:
                if col not in df.columns:
                    df[col] = None
            df["bank_id"] = bank_id
            return df[CANONICAL_TRANSACTION_SCHEMA]

        elif schema_type == "account":
            for col in CANONICAL_ACCOUNT_SCHEMA:
                if col not in df.columns:
                    df[col] = None
            df["bank_id"] = bank_id
            return df[CANONICAL_ACCOUNT_SCHEMA]
    
    def get_text_embeddings(self, texts, batch_size: int = 8):
        """
        Generate text embeddings from transaction descriptions, 
        account notes, or other free-text fields using the same LLM backbone.
        """
        self.model.eval()
        embeddings = []

        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                inputs = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    return_tensors="pt"
                ).to(self.model.device)

                outputs = self.model(**inputs, output_hidden_states=True)
                hidden_states = outputs.hidden_states[-1]  # last layer
                mean_embeds = hidden_states.mean(dim=1)    # mean pooling
                embeddings.append(mean_embeds.cpu())

        return torch.cat(embeddings, dim=0)

def one_hot_encode_stable(df: pd.DataFrame, col: str):
    """
    Create consistent one-hot encoding with fixed category order and 'OTHER' fallback.
    """
    categories = CATEGORY_VOCABS[col]
    one_hot = pd.get_dummies(df[col], dtype=int)

    # Ensure all expected columns exist
    for cat in categories:
        if cat not in one_hot.columns:
            one_hot[cat] = 0

    return one_hot[categories]
    
class BankDatasetManager:
    def __init__(self, model_path="llms/mistral-7b-instruct"):
        self.preprocessor = LLMPreprocessor(model_path)

    def preprocess_bank(self, bank_id: str, tx_path: str, acc_path: str):
        df_tx = pd.read_csv(tx_path)
        df_acc = pd.read_csv(acc_path)

        df_tx = self.preprocessor.preprocess(df_tx, "transaction", bank_id)
        df_acc = self.preprocessor.preprocess(df_acc, "account", bank_id)

        return df_tx, df_acc

    def preprocess_all(self, bank_datasets: dict):
        """
        bank_datasets = {
            "bankA": {"transactions": "datasets/bankA/Transaction.csv", "accounts": "datasets/bankA/Account.csv"},
            "bankB": {"transactions": "datasets/bankB/Transaction.csv", "accounts": "datasets/bankB/Account.csv"},
        }
        """
        all_tx, all_acc = [], []
        for bank_id, paths in bank_datasets.items():
            df_tx, df_acc = self.preprocess_bank(bank_id, paths["transactions"], paths["accounts"])
            all_tx.append(df_tx)
            all_acc.append(df_acc)

        df_tx_all = pd.concat(all_tx, ignore_index=True)
        df_acc_all = pd.concat(all_acc, ignore_index=True)

        return df_tx_all, df_acc_all
