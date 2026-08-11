# Klasifikasi NLP: Dark Triad & Taktik Manipulasi Psikologis

Repositori ini memuat kode, dataset, dan catatan eksperimen untuk klasifikasi teks menggunakan metode *Natural Language Processing* (NLP). Eksperimen ini mendeteksi kepribadian Dark Triad (Machiavellianism, Narcissism, Psychopathy) dan taktik manipulasi adaptasi David Buss berdasarkan teks dialog. Korpus data diekstraksi dari skrip seri *Hannibal*.

## Struktur Repositori
*   `TugasAkhir_ADITYA.ipynb`: Notebook utama yang berisi *pipeline* pemrosesan teks, perhitungan bobot kelas, pelatihan, dan evaluasi model komputasi[cite: 1].
*   `DATASET_FIXFINAL.csv`: Dataset primer dengan dua label target, yaitu `Dark_Triad_Label` dan `Buss_Tactic_Label`[cite: 1]. Data dipisah dengan rasio latih dan uji sebesar 80:20[cite: 1].
*   `requirements.txt`: Daftar pustaka dependensi untuk replikasi *environment* Python.
*   `.gitignore`: Aturan pengecualian file. Direktori `results/` tempat model menyimpan *checkpoint* tidak disertakan dalam pelacakan repositori karena ukuran file yang besar[cite: 1].

## Metodologi
Penelitian ini membandingkan kinerja dua arsitektur *pre-trained* Transformer:
1.  **BERT** (`bert-base-uncased`)[cite: 1]
2.  **XLNet** (`xlnet-base-cased`)[cite: 1]

Karakteristik dataset ini menunjukkan distribusi data yang tidak seimbang (*imbalanced data*). Model *baseline* gagal mempelajari pola pada kategori minoritas seperti kepribadian Narcissism dan taktik Hardball[cite: 1]. Untuk mengatasi bias ini, *class weighting* diimplementasikan pada fungsi *loss* (`CrossEntropyLoss`) agar model memberikan penalti yang proporsional pada kesalahan prediksi di kelas minoritas[cite: 1].

## Hasil Observasi
*   **Efek Pembobotan**: Penambahan bobot kelas berhasil menaikkan nilai *recall* pada kelas minoritas. Sebagai contoh, *recall* kelas *psychopathy* naik dari 0,50 ke 0,59[cite: 1]. 
*   **Risiko Overfitting**: Penerapan bobot kelas memicu tren peningkatan *validation loss* seiring berjalannya iterasi epoch[cite: 1]. Penggunaan *early stopping* (patience=2) diaplikasikan untuk menghentikan pelatihan sebelum model kehilangan kapabilitas generalisasi[cite: 1].
*   **Komparasi Arsitektur**: Hasil eksperimen ablasi menunjukkan bahwa XLNet *baseline* memiliki performa makro yang sebanding dengan BERT *baseline*[cite: 1]. Penggunaan arsitektur model yang lebih kompleks tidak menyelesaikan masalah ketidakseimbangan kelas tanpa adanya pembobotan terarah[cite: 1].

## Instruksi Eksekusi
1. Lakukan instalasi dependensi melalui terminal:
   ```bash
   pip install -r requirements.txt
