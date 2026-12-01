import sys, numpy, pandas, sklearn, matplotlib, scapy, shap, streamlit, torch

print("Python  :", sys.version.split()[0])
print("NumPy   :", numpy.__version__)
print("Pandas  :", pandas.__version__)
print("sklearn :", sklearn.__version__)
print("PyTorch :", torch.__version__)
print("GPU available:", torch.cuda.is_available())
print("Setup OK")