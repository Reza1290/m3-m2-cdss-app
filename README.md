# M3–M2 Clinical Decision Support System (CDSS) Web App

Aplikasi web interaktif berbasis Streamlit untuk dokter gigi dan spesialis radiologi kedokteran gigi (drg. Sp.RKG) dalam meninjau relasi spasial-patologis M3–M2 pada CBCT.

## Fitur Utama
1. Ingest volume CBCT (.nii.gz / DICOM) dan segmentasi 3D gigi FDI.
2. Ekstraksi otomatis 2D ROI sagittal $224 \times 224$ berbasis KD-Tree $D_{\min}$.
3. Klasifikasi hierarkis relasi gigi: `Contact`, `Independent`, `Resorption`.
4. Clinical Triage Gate ($\tau = 0.70$) untuk memisahkan kasus `Prediction Meets Threshold` vs `Review Required`.
5. Export laporan radiologi terstandar dalam format PDF.

## Menjalankan Aplikasi
```powershell
streamlit run streamlit_app.py
```
