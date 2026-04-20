import streamlit as st
import pandas as pd
import numpy as np
import pickle
import torch
from pathlib import Path
import sys

sys.path.insert(0, str(Path(r"c:\Users\rames\Desktop\Productivity\My_Projects\market-gnn-lstm")))

try:
    from src.models.hybrid_model import HybridModel
    from src.train import build_sequences, build_graph_tensors, FEATURES, SEQ_LEN, COMPANIES
    from sklearn.preprocessing import MinMaxScaler
    import warnings
    warnings.filterwarnings('ignore')

    DATA_DIR = Path('data/processed')
    model_path = DATA_DIR / "hybrid_model.pt"
    graph_path = DATA_DIR / "stock_graph.gpickle"
    stock_path = DATA_DIR / "stock_processed.csv"

    device = torch.device("cpu")

    df = pd.read_csv(stock_path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date")

    scale_feats = [f for f in FEATURES if f in df.columns]

    with open(DATA_DIR / "scalers.pkl", "rb") as f:
        scalers = pickle.load(f)
        
    for company in df["company"].unique():
        mask = df["company"] == company
        scaler = scalers[company]
        df.loc[mask, scale_feats] = scaler.transform(df.loc[mask, scale_feats])

    X, y = build_sequences(df, SEQ_LEN)
    edge_index, edge_attr = build_graph_tensors(graph_path)
    edge_index = edge_index.to(device)
    edge_attr = edge_attr.to(device)

    model = HybridModel(
        num_companies=len(COMPANIES),
        input_size=len(FEATURES),
        edge_attr_dim=edge_attr.shape[1],
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    last_input = torch.from_numpy(X[-1:]).to(device)
    with torch.no_grad():
        pred = model(last_input, edge_index, edge_attr).squeeze(-1).cpu().numpy()[0]

    last_date = df["Date"].max()
    actual_last = y[-1]

    close_idx = scale_feats.index("Close")
    
    def invert_price(comp_idx, val):
        scaler = scalers[COMPANIES[comp_idx]]
        dummy = np.zeros((1, len(scale_feats)))
        dummy[0, close_idx] = val
        return scaler.inverse_transform(dummy)[0, close_idx]

    pred_usd = [invert_price(i, pred[i]) for i in range(len(COMPANIES))]
    print("SUCCESS: prediction ran without errors:", pred_usd)
except Exception as e:
    print("ERROR CAUGHT:")
    import traceback
    traceback.print_exc()

