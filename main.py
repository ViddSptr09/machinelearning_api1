from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import pandas as pd
import numpy as np

# 1. Inisialisasi FastAPI
app = FastAPI(title="Sistem Prediksi Nilai Siswa")

# 2. Load Model & Encoders
try:
    with open("linear_regression_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("label_encoders.pkl", "rb") as f:
        encoders = pickle.load(f)
    print("✅ Model & Encoders berhasil di-load!")
except Exception as e:
    print(f"❌ Gagal load file: {e}")

# 3. Struktur Data Input
class StudentData(BaseModel):
    student_id: int
    age: int
    gender: str
    school_type: str
    parent_education: str
    study_hours: float
    attendance_percentage: float
    internet_access: str
    travel_time: str
    extra_activities: str
    study_method: str

@app.get("/")
def home():
    return {"message": "API Prediksi Nilai Ready, Bro!"}

# 5. Endpoint Prediksi (Cukup SATU saja)
@app.post("/predict")
def predict_grade(data: StudentData):
    try:
        # a. Convert input ke DataFrame
        df_input = pd.DataFrame([data.dict()])
        
        # b. List kolom yang perlu di-encode (sesuai isi label_encoders.pkl lo)
        kolom_teks = [
            'gender', 'school_type', 'parent_education', 
            'internet_access', 'travel_time', 'extra_activities', 'study_method'
        ]
        
        # c. Proses Encoding
        for col in kolom_teks:
            le = encoders[col]
            # Kita pake .transform() karena encoder sudah "belajar" pas training
            df_input[col] = le.transform(df_input[col])
        
        # d. Pastikan urutan kolom sesuai dengan model (SANGAT PENTING)
        # Sesuai isi model.pkl lo tadi:
        urutan_kolom = [
            'student_id', 'age', 'gender', 'school_type', 'parent_education', 
            'study_hours', 'attendance_percentage', 'internet_access', 
            'travel_time', 'extra_activities', 'study_method'
        ]
        df_input = df_input[urutan_kolom]
    
     # e. Eksekusi Prediksi
        prediction = model.predict(df_input)
        res_numeric = prediction[0]
        
        # f. Konversi angka ke Huruf (Mapping Manual atau Rounding)
        # Karena regresi hasilnya kontinu (misal 3.26), kita buletin ke indeks terdekat
        idx_predicted = int(round(res_numeric))
        
        # Ambil daftar huruf dari encoder final_grade
        # Urutannya [0:a, 1:b, 2:c, 3:d, 4:e, 5:f] berdasarkan data lo [cite: 3]
        grade_classes = encoders['final_grade'].classes_
        
        # Safety check biar gak error kalau angkanya di luar range 0-5
        idx_predicted = max(0, min(idx_predicted, len(grade_classes) - 1))
        final_letter = grade_classes[idx_predicted]
        
        return {
            "prediction_score": float(res_numeric),
            "final_grade": final_letter.upper(),
            "status": "success"
        }
    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }