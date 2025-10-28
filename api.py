import os
import uvicorn
import sys
import asyncio
import base64
import json # Ensure json is imported
import pandas as pd # Ensure pandas is imported
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import TextIO, Any # Import Any

# --- Import all pipeline functions ---
from train_pipeline import run_the_full_training_job
from test_pipeline import run_the_full_test_job
from finetune import run_the_full_finetune_job

app = FastAPI(title="Mule Account Detection System")

# --- Add CORS Middleware ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- WebSocket Logger Class (remains the same) ---
class WebSocketLogger(TextIO):
    def __init__(self, websocket: WebSocket, loop: asyncio.AbstractEventLoop):
        self.websocket = websocket
        self.loop = loop
    def write(self, message: str) -> int:
        if message.strip():
            asyncio.run_coroutine_threadsafe(self.websocket.send_text(message), self.loop)
        return len(message)
    def flush(self): pass

# --- save_uploaded_files_from_ws (remains the same) ---
async def save_uploaded_files_from_ws(acc_file: dict, tx_file: dict) -> tuple[str, str]:
    os.makedirs("temp", exist_ok=True)
    async def save_file(file_data: dict) -> str:
        try:
            filename = file_data['name']
            content_b64 = file_data['content']
            # Add padding if needed for base64 decoding
            missing_padding = len(content_b64) % 4
            if missing_padding:
                content_b64 += '=' * (4 - missing_padding)
            content_bytes = base64.b64decode(content_b64)
            path = f"temp/{filename}"
            with open(path, "wb") as f:
                f.write(content_bytes)
            return path
        except Exception as e:
            # Add more detail to the error
            print(f"Error details during file save for {file_data.get('name')}: {e}")
            raise HTTPException(status_code=500, detail=f"Error saving file {file_data.get('name')}: {str(e)}")

    acc_path = await save_file(acc_file)
    tx_path = await save_file(tx_file)
    return acc_path, tx_path


# --- run_job_and_stream_logs (remains the same as previous correct version) ---
async def run_job_and_stream_logs(
    websocket: WebSocket,
    job_function, # Function to run (e.g., run_the_full_training_job)
    job_name: str,
    acc_path: str,
    tx_path: str
):
    """
    Runs the job, streams logs, and sends the returned DataFrame via WebSocket.
    """
    loop = asyncio.get_event_loop()
    logger = WebSocketLogger(websocket, loop)
    original_stdout = sys.stdout
    sys.stdout = logger  # REDIRECT!

    job_result: Any = None # To store the return value (DataFrame, metrics)
    metrics_data_to_send = None # Initialize metrics dict

    try:
        await websocket.send_text(f"\n--- Starting {job_name} Job ---")

        # Execute the job function and capture its return value
        # Assumes return is tuple (results_df, metrics_dict) or just results_df
        job_result = job_function(acc_path=acc_path, tx_path=tx_path)

        await websocket.send_text(f"\n--- {job_name} Job Complete ---")

    except Exception as e:
        print(f"\n--- [ERROR] {job_name} Job Failed ---")
        print(str(e)) # Error log sent via WebSocketLogger

    finally:
        # Restore stdout FIRST
        sys.stdout = original_stdout

        completion_message = {
            "type": "complete",
            "message": f"{job_name} finished.",
            "results_data": None,
            "metrics": None,
            "chart_data": None
        }

        if job_result is not None:
            results_df = None
            metrics_data = None

            if isinstance(job_result, tuple) and len(job_result) >= 1: # Allow tuple with just df, or df + metrics
                results_df = job_result[0]
                if len(job_result) > 1 and isinstance(job_result[1], dict):
                    metrics_data = job_result[1]
            elif isinstance(job_result, pd.DataFrame):
                results_df = job_result
            else:
                 print("[Warning] Job function returned unexpected type. Cannot send results.")


            if isinstance(results_df, pd.DataFrame):
                completion_message["results_data"] = results_df.to_dict(orient="records")

                try:
                    # Chart 1: Mule Accounts
                    acc_counts = results_df["predicted_mule"].value_counts()
                    chart_data_accounts = [
                        {"name": "Not Mule", "value": int(acc_counts.get(0, 0))},
                        {"name": "Mule", "value": int(acc_counts.get(1, 0))}
                    ]

                    # Chart 2: Mule Transactions
                    df_tx_viz = pd.read_csv(tx_path)
                    mule_account_ids = set(results_df[results_df["predicted_mule"] == 1]["account_id"])
                    is_mule_tx = df_tx_viz["sender_account_id"].isin(mule_account_ids) | \
                                 df_tx_viz["receiver_account_id"].isin(mule_account_ids)
                    mule_tx_counts = is_mule_tx.value_counts()
                    chart_data_txns = [
                        {"name": "Normal Txn", "value": int(mule_tx_counts.get(False, 0))},
                        {"name": "Mule Txn", "value": int(mule_tx_counts.get(True, 0))}
                    ]
                    completion_message["chart_data"] = {
                         "accounts": chart_data_accounts,
                         "transactions": chart_data_txns
                    }
                except Exception as chart_err:
                     print(f"[Warning] Failed to calculate chart data: {chart_err}")

            # Use the captured metrics_data if available
            metrics_data_to_send = metrics_data
            if isinstance(metrics_data_to_send, dict):
                 # Ensure metrics are JSON serializable
                completion_message["metrics"] = {k: float(v) if isinstance(v, (np.number, np.bool_)) else v for k, v in metrics_data_to_send.items()}
            elif metrics_data_to_send is None and isinstance(results_df, pd.DataFrame):
                 print("[Info] Metrics dict not returned by job function, calculating basic metrics if possible.")
                 # You could add a call to a basic metric calculator here if needed,
                 # using results_df, but it's better if the job function returns them.
                 # completion_message["metrics"] = calculate_metrics_basic(results_df)


        # Send the final message
        try:
            await websocket.send_json(completion_message)
        except Exception as send_err:
             print(f"[ERROR] Failed to send completion message: {send_err}")


# --- WebSocket Endpoints (/ws/train, /ws/analyse, /ws/finetune) ---
# (These remain the same - they call run_job_and_stream_logs)
@app.websocket("/ws/train")
async def ws_train_pipeline(websocket: WebSocket):
    print("[/ws/train] WebSocket connection attempt...")
    await websocket.accept()
    print("[/ws/train] WebSocket connection accepted.")
    original_stdout = sys.stdout
    try:
        print("[/ws/train] Waiting for 'start' message...")
        message = await websocket.receive_json()
        print(f"[/ws/train] Received message: {message.get('type')}")
        if message.get("type") == "start":
            acc_file_data = message.get("acc_file")
            tx_file_data = message.get("tx_file")
            if not acc_file_data or not tx_file_data:
                print("[/ws/train] ERROR: Files missing in message.")
                await websocket.send_text("ERROR: Both files are required.")
                await websocket.close(code=1008); return

            print("[/ws/train] Received file data. Attempting to save...")
            await websocket.send_text("Files received. Saving to server...")
            acc_path, tx_path = await save_uploaded_files_from_ws(acc_file_data, tx_file_data)
            print(f"[/ws/train] Files saved successfully to {acc_path} and {tx_path}")
            await websocket.send_text(f"Files saved.")

            print("[/ws/train] Starting job execution via run_job_and_stream_logs...")
            await run_job_and_stream_logs(
                websocket, run_the_full_training_job, "Training", acc_path, tx_path
            )
            print("[/ws/train] run_job_and_stream_logs finished.")
        else:
            print(f"[/ws/train] WARN: Received unexpected message type: {message.get('type')}")
            await websocket.send_text("ERROR: Expected 'start' message type.")
            await websocket.close(code=1003)
    except WebSocketDisconnect:
        print("[/ws/train] Client disconnected.")
    except Exception as e:
        error_message = f"An error occurred in /ws/train: {str(e)}"
        print(f"[/ws/train] FATAL ERROR: {error_message}")
        try: await websocket.send_text(f"\n--- [FATAL ERROR] --- \n{str(e)}")
        except Exception: print("[/ws/train] Failed to send error msg to client.")
    finally:
        sys.stdout = original_stdout
        print("[/ws/train] Connection closed.")

@app.websocket("/ws/analyse")
async def ws_analyse_pipeline(websocket: WebSocket):
    print("[/ws/analyse] WebSocket connection attempt...")
    await websocket.accept()
    print("[/ws/analyse] WebSocket connection accepted.")
    original_stdout = sys.stdout
    try:
        print("[/ws/analyse] Waiting for 'start' message...")
        message = await websocket.receive_json()
        print(f"[/ws/analyse] Received message: {message.get('type')}")
        if message.get("type") == "start":
            acc_file_data = message.get("acc_file")
            tx_file_data = message.get("tx_file")
            if not acc_file_data or not tx_file_data:
                print("[/ws/analyse] ERROR: Files missing in message.")
                await websocket.send_text("ERROR: Both files are required.")
                await websocket.close(code=1008); return

            print("[/ws/analyse] Received file data. Attempting to save...")
            await websocket.send_text("Files received. Saving to server...")
            acc_path, tx_path = await save_uploaded_files_from_ws(acc_file_data, tx_file_data)
            print(f"[/ws/analyse] Files saved successfully to {acc_path} and {tx_path}")
            await websocket.send_text(f"Files saved.")

            print("[/ws/analyse] Starting job execution via run_job_and_stream_logs...")
            await run_job_and_stream_logs(
                websocket, run_the_full_test_job, "Analysis", acc_path, tx_path
            )
            print("[/ws/analyse] run_job_and_stream_logs finished.")
        else:
            print(f"[/ws/analyse] WARN: Received unexpected message type: {message.get('type')}")
            await websocket.send_text("ERROR: Expected 'start' message type.")
            await websocket.close(code=1003)
    except WebSocketDisconnect:
        print("[/ws/analyse] Client disconnected.")
    except Exception as e:
        error_message = f"An error occurred in /ws/analyse: {str(e)}"
        print(f"[/ws/analyse] FATAL ERROR: {error_message}")
        try: await websocket.send_text(f"\n--- [FATAL ERROR] --- \n{str(e)}")
        except Exception: print("[/ws/analyse] Failed to send error msg to client.")
    finally:
        sys.stdout = original_stdout
        print("[/ws/analyse] Connection closed.")

@app.websocket("/ws/finetune")
async def ws_finetune_pipeline(websocket: WebSocket):
    print("[/ws/finetune] WebSocket connection attempt...")
    await websocket.accept()
    print("[/ws/finetune] WebSocket connection accepted.")
    original_stdout = sys.stdout
    try:
        print("[/ws/finetune] Waiting for 'start' message...")
        message = await websocket.receive_json()
        print(f"[/ws/finetune] Received message: {message.get('type')}")
        if message.get("type") == "start":
            acc_file_data = message.get("acc_file")
            tx_file_data = message.get("tx_file")
            if not acc_file_data or not tx_file_data:
                print("[/ws/finetune] ERROR: Files missing in message.")
                await websocket.send_text("ERROR: Both files are required.")
                await websocket.close(code=1008); return

            print("[/ws/finetune] Received file data. Attempting to save...")
            await websocket.send_text("Files received. Saving to server...")
            acc_path, tx_path = await save_uploaded_files_from_ws(acc_file_data, tx_file_data)
            print(f"[/ws/finetune] Files saved successfully to {acc_path} and {tx_path}")
            await websocket.send_text(f"Files saved.")

            print("[/ws/finetune] Starting job execution via run_job_and_stream_logs...")
            await run_job_and_stream_logs(
                websocket, run_the_full_finetune_job, "Fine-tuning", acc_path, tx_path
            )
            print("[/ws/finetune] run_job_and_stream_logs finished.")
        else:
            print(f"[/ws/finetune] WARN: Received unexpected message type: {message.get('type')}")
            await websocket.send_text("ERROR: Expected 'start' message type.")
            await websocket.close(code=1003)
    except WebSocketDisconnect:
        print("[/ws/finetune] Client disconnected.")
    except Exception as e:
        error_message = f"An error occurred in /ws/finetune: {str(e)}"
        print(f"[/ws/finetune] FATAL ERROR: {error_message}")
        try: await websocket.send_text(f"\n--- [FATAL ERROR] --- \n{str(e)}")
        except Exception: print("[/ws/finetune] Failed to send error msg to client.")
    finally:
        sys.stdout = original_stdout
        print("[/ws/finetune] Connection closed.")


if __name__ == "__main__":
    # Needed for numpy float conversion in metrics
    import numpy as np
    # --- [FIX] Increase WebSocket max message size ---
    # Default is 1MB, files encoded in base64 are ~33% larger
    # Set to 100MB, adjust as needed based on your typical file sizes
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        ws_max_size=1000 * 1024 * 1024 # 100 MB limit
    )

