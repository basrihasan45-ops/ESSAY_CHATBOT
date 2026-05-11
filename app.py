from flask import Flask, render_template, request, jsonify, session
import os
import re
import spacy
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from collections import Counter
import json
from datetime import datetime

# Download resources NLTK
nltk.download('punkt')
nltk.download('stopwords')

app = Flask(__name__)
app.secret_key = 'essay_chatbot_secret_key_2025'
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load model spaCy untuk Bahasa Indonesia (gunakan model multi-language)
try:
    nlp = spacy.load("en_core_web_sm")  # Ganti dengan model Indo jika perlu
except:
    import subprocess
    subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
    nlp = spacy.load("en_core_web_sm")

stop_words = set(stopwords.words('indonesian'))

# Simpan data sementara (pada praktiknya pakai database)
essay_data = {}

def preprocess_text(text):
    """Membersihkan dan memproses teks"""
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def extract_key_phrases(text):
    """Ekstrak frase kunci dari teks menggunakan spaCy"""
    doc = nlp(text)
    phrases = []
    for chunk in doc.noun_chunks:
        if len(chunk.text.split()) >= 2:
            phrases.append(chunk.text.lower())
    return phrases

def calculate_similarity(key_text, answer_text):
    """Menghitung skor kemiripan berdasarkan keyword overlap"""
    key_processed = preprocess_text(key_text)
    answer_processed = preprocess_text(answer_text)
    
    key_tokens = set(key_processed.split())
    answer_tokens = set(answer_processed.split())
    
    if not key_tokens:
        return 0
    
    # Hitung keyword match
    intersection = key_tokens.intersection(answer_tokens)
    similarity = len(intersection) / len(key_tokens) * 100
    
    return min(100, similarity)

def analyze_essay(key_answer, student_answer, subject="Umum"):
    """Fungsi utama analisis essay"""
    
    # Preprocessing
    key_clean = preprocess_text(key_answer)
    student_clean = preprocess_text(student_answer)
    
    # 1. Perhitungan kemiripan
    similarity_score = calculate_similarity(key_answer, student_answer)
    
    # 2. Ekstrak topik kunci
    key_phrases = extract_key_phrases(key_answer)
    student_phrases = extract_key_phrases(student_answer)
    
    # 3. Deteksi poin yang hilang
    missing_points = []
    for phrase in key_phrases:
        if phrase not in student_phrases:
            missing_points.append(phrase)
    
    # 4. Analisis panjang jawaban
    key_length = len(key_answer.split())
    student_length = len(student_answer.split())
    length_ratio = min(100, (student_length / max(key_length, 1)) * 100)
    
    # 5. Perhitungan skor akhir (bobot custom)
    weighted_score = (
        similarity_score * 0.7 +  # Kemiripan konten
        length_ratio * 0.3         # Kelengkapan
    )
    
    # 6. Kategorisasi nilai
    if weighted_score >= 85:
        grade = "A (Sangat Baik)"
        feedback = "Jawaban sangat baik! Hampir semua poin kunci terpenuhi."
    elif weighted_score >= 70:
        grade = "B (Baik)"
        feedback = "Jawaban baik, namun ada beberapa poin yang perlu dilengkapi."
    elif weighted_score >= 50:
        grade = "C (Cukup)"
        feedback = "Jawaban cukup, tapi masih banyak poin penting yang terlewat."
    else:
        grade = "D (Kurang)"
        feedback = "Jawaban perlu perbaikan signifikan. Pelajari kembali materi."
    
    return {
        'similarity_score': round(similarity_score, 2),
        'length_score': round(length_ratio, 2),
        'final_score': round(weighted_score, 2),
        'grade': grade,
        'feedback': feedback,
        'key_phrases': key_phrases[:5],  # Top 5 phrases
        'student_phrases': student_phrases[:5],
        'missing_points': missing_points[:5],
        'key_answer_length': key_length,
        'student_answer_length': student_length
    }

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload_key', methods=['POST'])
def upload_key():
    """Upload kunci jawaban"""
    if 'key_file' in request.files:
        file = request.files['key_file']
        if file.filename:
            content = file.read().decode('utf-8')
            session['key_answer'] = content
            return jsonify({'status': 'success', 'message': 'Kunci jawaban berhasil diupload'})
    
    return jsonify({'status': 'error', 'message': 'Gagal upload kunci jawaban'})

@app.route('/analyze', methods=['POST'])
def analyze():
    """Endpoint untuk analisis jawaban essay"""
    student_answer = request.form.get('essay_text', '')
    subject = request.form.get('subject', 'Umum')
    
    key_answer = session.get('key_answer', '')
    
    if not key_answer:
        return jsonify({'error': 'Kunci jawaban belum diupload!'})
    
    if not student_answer:
        return jsonify({'error': 'Jawaban essay kosong!'})
    
    # Lakukan analisis
    result = analyze_essay(key_answer, student_answer, subject)
    
    # Simpan ke database sederhana
    essay_id = datetime.now().strftime("%Y%m%d%H%M%S")
    essay_data[essay_id] = {
        'student_answer': student_answer,
        'result': result,
        'timestamp': datetime.now().isoformat()
    }
    
    return render_template('result.html', result=result, 
                         key_answer=key_answer[:500],
                         student_answer=student_answer[:500])

@app.route('/chatbot', methods=['POST'])
def chatbot():
    """Endpoint chatbot untuk tanya jawab hasil analisis"""
    user_question = request.json.get('question', '')
    essay_id = request.json.get('essay_id', '')
    
    # Ambil data essay terbaru
    if essay_id and essay_id in essay_data:
        essay = essay_data[essay_id]
        result = essay['result']
    else:
        # Ambil data terakhir
        if essay_data:
            essay = list(essay_data.values())[-1]
            result = essay['result']
        else:
            return jsonify({'answer': 'Belum ada data essay yang dianalisis.'})
    
    # Logika chatbot sederhana
    question_lower = user_question.lower()
    
    if 'skor' in question_lower or 'nilai' in question_lower:
        answer = f"Nilai akhir jawaban Anda adalah {result['final_score']} dengan predikat {result['grade']}."
    elif 'kekurangan' in question_lower or 'kurang' in question_lower:
        if result['missing_points']:
            answer = f"Poin yang kurang: {', '.join(result['missing_points'])}"
        else:
            answer = "Tidak ada poin penting yang kurang, jawaban Anda sudah lengkap!"
    elif 'saran' in question_lower or 'perbaikan' in question_lower:
        answer = result['feedback']
    elif 'panjang' in question_lower:
        answer = f"Panjang jawaban Anda {result['student_answer_length']} kata, sedangkan kunci jawaban {result['key_answer_length']} kata."
    elif 'kesamaan' in question_lower or 'mirip' in question_lower:
        answer = f"Tingkat kemiripan jawaban Anda dengan kunci jawaban adalah {result['similarity_score']}%."
    else:
        answer = f"Anda bisa bertanya tentang: skor, kekurangan, saran perbaikan, panjang jawaban, atau tingkat kesamaan."
    
    return jsonify({'answer': answer})

if __name__ == '__main__':
    app.run(debug=True, port=5000)